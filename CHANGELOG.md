# Changelog

All notable changes to Phonon are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/). Speeds are medians of 5 runs on the fixed prompt set (RTX 5080 16 GB); see [docs/benchmarks/](docs/benchmarks/).

## [Unreleased]

## [2.4.0] - 2026-12-26

### Added
- **Prompt-prefix cache with continuous batching:** the prompt-prefix cache now works with `--max-running` above 1. Each concurrent sequence tracks its own cached prefix, and all sequences share one cache, so requests that share a prompt prefix reuse it while running side by side. Snapshots taken by one sequence can be restored by another, including chunk-boundary snapshots made while the first request is still prefilling. Sequences still running are protected from cache eviction. With `--max-running 1` (the default), output and speed are unchanged.
- **More sampling parameters** on `/v1/chat/completions`: `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` and `logit_bias`, next to `temperature`, `top_p` and `seed`. The same parameters are accepted on `/v1/completions` and `/v1/responses`. They work with DFlash 2 speculative decoding, and with `temperature: 0` they still apply (the most likely token after the adjustments is chosen). See [docs/RUN.md](docs/RUN.md#chat-completion-parameters).
- **Log-probabilities:** `logprobs` and `top_logprobs` (0 to 20) return per-token log-probabilities and the most likely alternatives, with token text and bytes, for streaming and non-streaming chat completions.
- **Errors for unsupported parameters:** known parameters that are not supported and would change the output (`n` > 1, `best_of` > 1, and raw grammar / guided-decoding fields such as `guided_json`) now return HTTP 400 naming the parameter instead of being silently ignored. The same check applies to `/v1/chat/completions`, `/v1/completions` and `/v1/responses`. Unknown extra fields are still ignored.
- **Structured output:** `POST /v1/chat/completions` supports `response_format`, and `POST /v1/responses` supports `text.format`, with `text`, `json_object` and `json_schema`. A built-in grammar constrains generation token by token, so replies are valid JSON that matches the schema, with streaming and non-streaming responses, with thinking on (the constraint starts after the reasoning) or off, and with DFlash 2 on or off. Invalid or unsupported schemas return HTTP 400, as does combining structured output with `tools` unless `tool_choice` is `"none"`. See [docs/RUN.md](docs/RUN.md#structured-output-response_format).
- **Responses API:** `POST /v1/responses` (stateless). Accepts a text `input` or a list of `message`, `function_call`, `function_call_output` and `reasoning` items, plus `instructions`, `tools`, `tool_choice`, `reasoning.effort`, sampling fields and `max_output_tokens`. Returns `reasoning`, `message` and `function_call` output items, with streaming events (`response.created`, `response.output_item.added`, `response.reasoning_text.delta`, `response.output_text.delta`, `response.function_call_arguments.delta`, the matching `done` events, `response.completed`). `previous_response_id` and `store: true` return HTTP 400.
- **Text completions:** `POST /v1/completions` with a prompt string or a list of token ids, JSON and SSE streaming (including `stream_options.include_usage`). Batched prompt lists return HTTP 400.
- **Tokenize endpoints:** `POST /tokenize` (raw `content`, or chat `messages` rendered with the chat template) and `POST /detokenize`.
- **Metrics:** `GET /metrics` in Prometheus text format: requests, running and queued requests, prompt and generated tokens, prefix-cache hits and cached tokens, time to first token, decode speed, DFlash 2 draft acceptance, and expert tier placement.
- **API key and CORS (optional, off by default):** `--api-key` / `--api-key-file` / `PHONON_API_KEY` require `Authorization: Bearer <key>` or `x-api-key: <key>` on every endpoint except `GET /health`. `--cors-origins` enables CORS for the listed browser origins. When the server binds to a non-loopback address without a key, it prints a warning.

### Changed
- **`tool_choice`:** a named function (`{"type": "function", "function": {"name": ...}}`) now renders only that tool and instructs the model to call it. `"required"` returns HTTP 400 instead of being treated as `"auto"`. A named function that is not in `tools` returns HTTP 400.
- **Over-long prompts:** a prompt longer than the context, or a prompt plus an explicitly requested `max_tokens` that exceeds the context, now returns HTTP 400 with `code: "context_length_exceeded"` instead of HTTP 500.
- Error bodies can carry the OpenAI-style `code` and `param` fields.

### Performance
- Decode, prefill and time to first token are unchanged from 2.3.0 (within run-to-run noise). While a JSON schema is active, DFlash 2 no longer pauses itself after grammar boundaries, so schema-constrained JSON decodes faster than plain decoding.

## [2.3.0] - 2026-12-25

### Added
- **Phonon format v3:** the expert hotness profile can now be embedded in the pack header, so a downloaded pack gets the profile without a separate sidecar file. Format v2 packs and their sidecar profiles keep working. `phonon repack <in.phonon> <out.phonon> --to v3` converts an existing pack, and `phonon convert --profile v3` writes v3 directly. See [docs/spec/phonon-format-v3.md](docs/spec/phonon-format-v3.md).

### Performance
- **Faster startup:** the pinned expert arena is mapped and prefaulted on a background thread while weights upload, and the tokenizer loads in the background and is reused by the server. On the reference machine (RTX 5080 16 GB), load to first token with the v2 pack went from about 7.0 s to about 5.9 s (median of 4 interleaved starts). The overlap is skipped when it cannot be predicted safely: on GPUs that hold every expert in VRAM, and under memlock or container memory limits. Set `PHONON_PINNED_PREALLOC=0` to disable it.
- Decode, prefill and time to first token are unchanged from 2.2.0 (within run-to-run noise).

### Fixed
- Container memory limits are now detected on cgroup v2 hosts where the process runs in a nested cgroup, so tiering respects the limit there as well as inside containers.

All quality gates pass: KLD 0.049, Top-1 94.7%, MMLU 83.95%, GSM8K 92.4%.

Works with the 2.2.0 pack, and with the new format v3 pack.

## [2.2.0] - 2026-12-25

### Performance
**Faster speculative decoding**
- Faster verify dense and `lm_head` kernels (BF16 tensor-core MMA for `M=1..8` INT8-row projections), with decode/verify metadata staged in VRAM and kept on the GPU.
- Expert prefetch overlaps copies with compute: LRU host-to-device copies start immediately on the copy stream.
- Fewer CPU–GPU syncs: GPU-side tiered hit planner and a zero-sync decode/verify path.
- Expert hit planning runs on a separate GPU stream, overlapping the shared expert.
- A startup warm-up primes the decode and verify CUDA graphs before the first request, so the first decode is about 30 tok/s faster. It is on by default; set `PHONON_STARTUP_WARMUP=0` to disable it.
- Fused prefill hyper-connection combine, MLP RMSNorm + FP8 quantization, and MLP injection in registers.

Measured on the reference machine (RTX 5080 16 GB, 64 GB DDR4), default flags, standard suite. Compared with 2.1.0:
- Decode (`tg128`): 161.9 -> 172.9 tok/s (+7%). Decode at 8K depth (`tg128@d8192`): 154.3 -> 160.9 tok/s (+4%). Chat 1K/256: 162.7 -> 173.7 tok/s (+7%).
- Prefill: `pp512` 1,984 -> 2,114 tok/s (+7%), `pp2048` 4,790 -> 4,821 tok/s (+1%), `pp8192` 7,061 -> 7,155 tok/s (+1%). Time to first token for a 1K prompt: 295.8 -> 297.1 ms (unchanged).

All quality gates pass: KLD 0.049, Top-1 94.7%, MMLU 83.95%, GSM8K 92.4%.

### Fixed
- `phonon run --dflash off` and `phonon run --dflash-block <N>` are now accepted when given before the prompt.
- Startup hang on GPUs that hold every expert in VRAM (for example 32 GB cards such as the RTX 5090), listed as a known issue in 2.1.0. Memlock (`RLIMIT_MEMLOCK`) and container cgroup memory limits are respected, and the unused pinned LRU mirror is skipped on all-VRAM cards.
- Only the last VRAM pointer patch per expert is kept when flushing, avoiding redundant patch work.

### Changed
- Per-layer T=4 verify CUDA graphs are now opt-in (`PHONON_GRAPH_T4=1`); they did not improve the decode metrics.

Works with the same pack as 2.1.0: [pefman/qwen4-35b-a3b-nvfp4-v2-phonon](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v2-phonon).

## [2.1.0] - 2026-12-24

### Added
- **Prompt-prefix cache across requests and conversations:** recurrent KV, GDN and PLE state of prompt prefixes is cached and reused by later requests, including across multiple conversations, with LRU eviction. Controlled by `--prefix-cache fast|exact|off`: `fast` (the default) snapshots at chunk boundaries, prompt ends and after each reply; `exact` restores only chunk-aligned snapshots for bit-identical parity with cold prefill; `off` disables reuse. Optional junction and post-reply snapshots and a prefix trace are available for debugging.
- **Quality evaluation harness:** `cargo xtask eval` for fixed GSM8K-500 and MMLU-1140 subsets, and `cargo xtask golden-g24` with `scripts/capture_golden_g24.py` for 24-prompt x 128-token top-20 logprob golden grading, with pre-registered thresholds in `docs/TESTING.md`.
- CI now runs `cargo clippy`, verifies embedded `sm_120` cubins via `cuobjdump`, compiles all GPU crate tests (`--no-run`), and runs host-only pure-logic tests inside `phonon-engine` and `phonon-server`.
- **Community benchmark submissions** (`scripts/bench.py --submit`, profile `community-1`, schema `phonon-community-bench/1`): runs the fixed standard + batching benchmark profile plus three output-correctness checks (30 Q2 tasks, 3/3 DFlash on/off identity, and 6-prompt reference prefix check), prints the allowlisted JSON for review, and writes a submission under `benchmarks/community/<gpu-slug>/`.
- Configuration-aware community reference-prefix verification (comparing `all-vram` and `offloaded` expert placements separately), automated PR validation (`.github/workflows/community-bench.yml`), validator (`scripts/community_validate.py`), aggregated table generator (`scripts/community_table.py` -> `benchmarks/community/README.md`), contributor guide (`CONTRIBUTING.md`), and initial community submissions for RTX 5080 16 GB and RTX 5090 32 GB.
- `scripts/bench.py` reports warm (prefix-cached) time to first token for agent-style follow-up turns next to the cold rows, and adds a multi-turn agent TTFT benchmark. Cold rows are measured with prompt-prefix reuse disabled.
- Separate timestamped server logs under `logs/server/` for test and benchmark runs (`scripts/logrun.sh`, `scripts/bench.py`, `tests/harness/run_harness.py`), keeping server output out of `logs/test-runs.log`.

### Changed
- `phonon convert` now defaults to the Format v2 (`--profile compact`) profile instead of `--profile v1` (`--profile v1` remains available for legacy packs).
- `phonon verify` now recomputes and checks `pack_id` (BLAKE3-128 over the canonical header JSON) in addition to section dual hashes, bounds, and canonical header serialization.
- Clarified Format v2 spec (`docs/spec/phonon-format-v2.md`) on drafter codebook host-RAM pinning by tensor name (preserving v2.0.0 pack compatibility) and the explicit `1.0` default for `output_multiplier`. The spec is now self-contained.
- Documented installation now uses `cargo install --path phonon-cli --root .` (installing `./bin/phonon`), and README, docs, and benchmark scripts reference `bin/phonon` instead of `target/release/phonon`.
- `--tokenizer` is optional across CLI subcommands and `xtask` tools (defaulting to `tokenizer.json` next to `--model`).
- Faster cold and warm model startup (`phonon serve` / engine loader): expert weights stream in sequential file order with `posix_fadvise` into a single THP-backed pinned host arena (`MADV_HUGEPAGE` + `cudaHostRegister`) overlapped with GPU uploads.

### Performance
**Faster prefill**
- Large-tile 64x64/128x64 `sm_120a` NVFP4 grouped MoE prefill GEMMs, with counting-sort expert bucketing for prefill chunks.
- Expert-amortized macro-batching with deterministic MoE accumulation; the macro-batch workspace is allocated only while needed so VRAM expert residency is preserved.
- Fused prefill hyper-connection (HC) mix/combine and removal of macro-batch hidden-state copies.
- Native FP8 E4M3 cuBLASLt for the HC mix and dense FP8 projections, with a BF16 normed buffer, a cached cuBLASLt plan cache, and shared-input INT8 activation quantization.
- 2D-tiled causal conv1d and TF32 Tensor Core chunkwise GDN prefill.
- Native GPU QSA sparse-attention indexer (budget 2048, top-512 blocks) for long-context prefill and decode.

**Faster decode**
- Device-side MoE decode planner with zero per-layer synchronization, and full-model CUDA graphs (`T=1..8`).
- Faster decode kernels: PDL-chained FP8 hyper-connection kernels, 128-bit loads and Split-K=2 `gate_up` for NVFP4 MoE decode, fused GDN/QSA INT8 projections, multi-row shared expert, shared-KV multi-query GQA, streaming weight loads, PDL across decode GEMVs, and exact-order float4 state access in the GDN decode and verify kernels.
- Expert caching: partial final VRAM slab, O(1) LRU index, dynamic cross-layer slot rebalancing, zero-allocation hot path, scan-resistant fast-decay LFU-LRU eviction, and overlap of ready VRAM experts with LRU PCIe transfers during multi-token decode.
- Fused INT8 `lm_head` with online-softmax `argmax_top5`, bounded stream-sync polling, and reuse of recurrent snapshot buffers.

**DFlash 2** (on by default)
- Confidence-based adaptive verify window (`T=1..8`) with dynamic block size `4 -> 6 -> 8` and a `b=4` floor, and full verify CUDA graphs.
- CUDA-graphed `draft_block` with mapped device parameters, adaptive 64K draft vocab shortlist, overlapped drafter tap KV commit, and immediate abort on a catastrophic first verify step.
- Lower DFlash 2 VRAM overhead: out-of-place split-column GDN verify with in-place commit (-62 MiB) and prefill tap capture capped at 64 tokens (-17.5 MiB).
- Tiered-path fix: per-layer verify CUDA graphs are disabled on the tiered (offloaded) path, and T=1 decode graphs are kept across rollback.

Measured on the reference machine (RTX 5080 16 GB, 64 GB DDR4), default flags, standard suite ([log](docs/benchmarks/v2.1.0-standard-2026-12-24.md)). Compared with 2.0.0:
- Decode (`tg128`): 121.5 -> 161.9 tok/s (+33%). Decode at 8K depth (`tg128@d8192`): 104.7 -> 154.3 tok/s (+47%). Chat 1K/256: 109.1 -> 162.7 tok/s (+49%).
- Prefill: `pp512` 1,678 -> 1,984 tok/s (+18%), `pp2048` 3,340 -> 4,790 tok/s (+43%), `pp8192` 3,319 -> 7,061 tok/s (+113%). Time to first token for a 1K prompt: 388.5 -> 295.8 ms (-24%).
- Warm (prefix-cached) follow-up turns: TTFT p50 410 ms after an 8K shared prefix and 414 ms after a 28K shared prefix (3.0x and 10.3x faster than the cold first turn).

### Fixed
- Deterministic QSA top-k: warp-ballot top-512 block selection no longer depends on tie-breaking order, and the raw indexer tail is included in snapshots.
- GDN batching race: the GDN decode and verify kernels now wait for their programmatic dependency before loading the recurrent state, fixing intermittent bitwise divergence in batched decoding.
- Router top-k softmax preserves the exact binary-tree FP32 summation order.
- DFlash verify regression caused by uint2 scale loads in NVFP4 MoE decode.
- Lossless Leviathan rejection sampling (`min(1, p/q)`) for DFlash 2 when `temperature > 0`, preserving the exact target distribution under stochastic sampling.
- `dflash2_e2e` integration test now honors `PHONON_TOKENIZER` and `PHONON_PACK` environment variables.
- Removed broken links to internal documents from BENCHMARKING and RELEASING.

### Known issues
- On GPUs with enough VRAM to hold every expert (for example 32 GB cards such as the RTX 5090), the server can hang during startup after DFlash initialization. 16 GB cards, where experts are split between VRAM and system RAM, are not affected. A fix is planned for a future release.

## [2.0.0] - 2026-12-22

### Breaking
- New pack format: Phonon format v2 (`.phonon`, spec in [docs/spec/phonon-format-v2.md](docs/spec/phonon-format-v2.md)). The ready-made pack moves to [pefman/qwen4-35b-a3b-nvfp4-v2-phonon](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v2-phonon). The format v1 pack is no longer published as current; use Phonon v1.0.0 if you need it.
- MTP speculative decoding is removed: `--mtp`, `--mtp-draft` and the MTP field in `/v1/models` are gone. DFlash 2 replaces it. Packs that still contain an MTP section load; the section is ignored.
- Deprecated v1.0 compatibility binaries (`phonon-server`, `ph`) and the top-level `phonon --model <PATH> [run <prompt>]` form are removed. Use `phonon serve`, `phonon chat`, `phonon run`, `phonon convert`, `phonon inspect`, `phonon verify` and `phonon card`.

### Added
- **Format v2 compact pack** (`phonon convert --profile compact`): 30.77 GiB, or 31.27 GiB with the bundled drafter, down from 41.75 GiB (-26%). INT8 per-row dense projections, FP8 E4M3 per-row hyper-connection mixing weights and an IQ4_NL n-gram table, with NVFP4 experts unchanged. Dense prefill runs as INT8 W8A8 on Blackwell tensor cores.
- **DFlash 2 speculative decoding, on by default** (`--dflash on|off`, `--dflash-block 4..8`, default `4`). A small INT8 drafter bundled in the pack (`phonon convert --drafter`) proposes several tokens and the model verifies them in one pass. Greedy output is token-identical to `--dflash off` and sampling keeps the exact model distribution. It measures itself while running and falls back to normal decoding when drafting doesn't pay off, and pauses while 2+ requests run.
- **Continuous batching** (`phonon serve --max-running N`, `1..16`, default `1`, env `PHONON_MAX_RUNNING`), with chunked prefill interleaved with decoding and `max_running` reported in `/v1/models`.
- `phonon serve --progress on|off`: a live per-request progress line with prefill progress, tok/s and a summary.
- One program, `phonon`, with the subcommands `serve`, `chat`, `run`, `convert`, `inspect`, `verify` and `card`; `--help` on every subcommand; memory-tiering flags on `phonon serve`.
- Quality gates for compact packs (`cargo xtask quality`): output-distribution comparison (KL divergence, top-1 agreement) and a 30-task greedy accuracy check.
- Standard benchmark suite (`scripts/bench.py`) and a settings sweep (`scripts/sweep.py`) that ranks flag combinations for your machine.
- Basic GitHub Actions CI (formatting, release build, and the tests that need no GPU or model pack).

### Changed
- The docs and the agent harness use `phonon serve`.

### Fixed
- `--tokenizer` is optional: `tokenizer.json` is found next to the `--model` pack.
- `--version` reports the workspace version for every program.
- `--help` no longer mentions the old pack extension or a development-only tokenizer path.
- Leading `\r\n` after a closing `</think>` is trimmed, not just `\n`.

### Deprecated
- Pack files not ending in `.phonon` still load with a warning; rename them to `.phonon`.

### Performance
Reference machine: RTX 5080 16 GB, 64 GB DDR4, default flags, standard suite ([log](docs/benchmarks/post-cleanup-2026-12-22.md)). Compared with 1.0.0:
- Decode (`tg128`): 59.0 -> 121.5 tok/s. Decode at 8K depth: 55.3 -> 104.7 tok/s. Chat 1K/256: 58.7 -> 109.1 tok/s.
- Prefill: `pp512` 970 -> 1,678 tok/s, `pp8192` 1,000 -> 3,319 tok/s. Time to first token for a 1K prompt: 760 -> 389 ms.
- DFlash 2 off vs on per workload: [comparison](docs/benchmarks/dflash2-comparison-2026-12-22.md).

## [1.0.0] - 2026-12-21

First stable release. No engine change since 0.6.0.

### Added
- User guides: docs/BUILD.md, docs/RUN.md, docs/TIERING.md (with the support floor), docs/BENCHMARKING.md.
- Quality card from the pack builder: `ph convert` writes `<pack>.card.md` and `<pack>.card.json` after full verification; `ph card [--verify] [--sample N]` for existing packs.
- Release standard (docs/RELEASING.md) and this changelog.

### Changed
- The v1.0 gate targets the agent harnesses (pi, opencode); the Anthropic-compatible endpoint and MCP server were dropped from v1.0.

### Performance
- Same as 0.6.0: prefill 143.06 tok/s, decode 55.70 tok/s, TTFT 63 ms.

## [0.6.0] - 2026-12-21

### Performance
- GPU activation chaining, tensor-core prefill, Flash-GQA, per-layer LRU VRAM expert cache and per-layer decode CUDA graphs (`PHONON_CUDA_GRAPHS=0` disables them). Prefill 143.06 tok/s (1,344 @ 2K), decode 55.70 tok/s (62.3 @ 8K), TTFT 63 ms. Decode 2.31x vs 0.5.1. OPT-5.

## [0.5.1] - 2026-12-21

### Changed
- Pack layout: contiguous gate|up expert layout and NVFP4 MTP routed experts (41.75 GiB pack). OPT-4.
- Agent harness tests with pi and opencode, tool calls, thinking on/off, minimal-prompt configs.

### Performance
- Prefill 57.10 tok/s, decode 24.12 tok/s, TTFT 158 ms.

## [0.5.0] - 2026-12-21

### Added
- OpenAI-compatible server (`phonon-server`): `/v1/chat/completions` (JSON + SSE), `/v1/models`, `/health`, tool calling, thinking on/off.
- 128K context with an NVFP4 KV cache; GPU attention (CUDA GDN and QSA). OPT-3.

### Changed
- Pack extension renamed to `.phonon` (legacy `.pp1` still loads with a warning); `--model` is required.

### Performance
- Prefill 58.18 tok/s, decode 24.47 tok/s, TTFT 155 ms.

## [0.4.0] - 2026-12-21

### Added
- Auto-sizing 3-tier memory policy (VRAM / pinned RAM / SSD) with a 1 GiB VRAM reserve, overrides and opt-in `--calibrate`. Support floor 12 GB VRAM / 16 GB RAM verified by simulation. OPT-2.

### Performance
- Prefill 38.58 tok/s, decode 16.30 tok/s, TTFT 233 ms.

## [0.3.0] - 2026-12-21

### Performance
- Hand-written sm_120a NVFP4 grouped GEMM for the MoE experts. Prefill 14.14 tok/s, decode 6.93 tok/s, TTFT 637 ms. OPT-1.

## [0.2.0] - 2026-12-21

### Added
- Engine and CLI: full 40-layer forward pass on one Blackwell GPU, greedy decoding, matched to the frozen vLLM golden trace (hard gates G1a-G4).
- Benchmark harness. Baseline: prefill 3.70 tok/s, decode 3.25 tok/s, TTFT 2430 ms.

## [0.1.0] - 2026-12-20

### Added
- Phonon format v1 spec and the `ph` pack tool (`convert`, `inspect`, `verify`): byte-reproducible, dual-hashed packs. Full conversion of nvidia/Qwen4-35B-A3B-NVFP4 in 89 s.

[Unreleased]: https://github.com/pefman/phonon/compare/v2.3.0...HEAD
[2.3.0]: https://github.com/pefman/phonon/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/pefman/phonon/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/pefman/phonon/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/pefman/phonon/releases/tag/v2.0.0
[1.0.0]: https://github.com/pefman/phonon/releases/tag/v1.0.0
