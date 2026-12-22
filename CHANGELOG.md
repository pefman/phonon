# Changelog

All notable changes to Phonon are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/). Speeds are medians of 5 runs on the fixed prompt set (RTX 5080 16 GB); see [docs/benchmarks/](docs/benchmarks/).

## [Unreleased]

### Added
- DFlash 2 block speculative decoding (`--dflash on|off`, `--dflash-block 4..8`, default `4`) bundled in Format v2's `drafter` section (`phonon convert --drafter`, 31.27 GiB total pack; 378.5 MiB VRAM + 242.5 MiB pinned host RAM for selector codebooks): 5-layer INT8 drafter with sliding-window BF16 KV ring, pinned-host two-stage candidate selector, single-snapshot + prefix-replay GDN/PLE/KV rollback (100% bit-exact greedy output and exact target distribution at temperature > 0), self-calibrating adaptive gating (pauses to fast `T=1` decode with periodic context-warmed re-probing when drafting is slower than `T=1`), and automatic pause/resume when 2+ requests run concurrently under `--max-running`.
- Format v2 compact pack (`--profile compact`, `docs/spec/phonon-format-v2.md`): shrinks the Qwen4-35B-A3B pack from 41.75 GiB to **30.77 GiB** (-26.3%) using `INT8_ROW` dense projections (codec 260), `FP8_E4M3_ROW` hyper-connection matrices (codec 261), and `IQ4_NL` PLE n-gram tables (codec 262), omitting the legacy `mtp` section in favor of an optional `drafter` section. Includes `INT8_ROW`/`FP8_E4M3_ROW` decode GEMV kernels, native cuBLASLt INT8 W8A8 Tensor-Core prefill on Blackwell (`sm_120`), `IQ4_NL` PLE lookup, clean `--mtp on` refusal on packs without an `mtp` section, and `cargo xtask quality` (Gate Q1 teacher-forced KLD/Top-1/PPL + Gate Q2 30-task greedy accuracy check).
- Settings sweep benchmark (`scripts/sweep.py`): runs every combination of `--model`, `--context`, `--max-running` (chat at matching concurrency), any serve flag (`--serve-flag NAME=v1,v2`) or server env var, starts the server once per combination, runs a ~1-minute quick subset (or the `--full` standard suite), records "doesn't fit" for refused combinations, and writes one ranked table with a suggested best setting to `docs/benchmarks/sweeps/`. `--dry-run` prints the plan and time estimate. `scripts/bench.py` gains `--serve-arg` pass-through. Offline tests: `scripts/test-sweep.sh`.
- Basic GitHub Actions CI (no GPU): `cargo fmt --check`, release build with the CUDA toolkit, and the tests that need no GPU or model pack; CI badge back in the README. GPU testing stays on the local test gate.
- Continuous batching (`phonon serve --max-running N`, env `PHONON_MAX_RUNNING`, `1..=16`, default `1`): per-sequence `SeqSlot` state (GDN/QSA KV/PLE), dedicated FIFO scheduler thread with chunked prefill interleaving (512-token chunks while other slots decode), bitwise batch-invariant multi-row decode (`T = 2..N`), dynamic MTP pausing while 2+ requests run (resuming automatically at 1), `max_running` in `/v1/models`, multi-slot aggregate live `--progress` line, startup VRAM floor enforcement (1 GiB reserve + `>= 1,024` experts, reporting largest fitting `N` on refusal), and `--max-running` passthrough in `scripts/bench.py`. OPT-13.
- `phonon serve --progress on|off` (env `PHONON_PROGRESS`; on by default when stderr is a terminal): a live stderr line per request with a prefill progress bar, then generated tokens, live tok/s and elapsed time, and a one-line summary (prompt/generated tokens, TTFT, decode tok/s, total time) when it finishes. Shows queued requests. Lock-free on the decode path; redraws at ~10 Hz.
- Opt-in Multi-Token Prediction (MTP) speculative decoding (`--mtp on|off`, `--mtp-draft 1..3`) across `phonon run`, `phonon chat`, `phonon serve`, `xtask golden`, and `scripts/bench.py`, with bit-exact small-batch verify kernels (`T = 2..4`), recurrent state rollback (GDN, QSA KV, PLE), exact rejection sampling for temperature > 0, and automatic disable on low-VRAM cards when the expert cache would drop below floor. OPT-12.
- Standard and extended benchmark suite (`scripts/bench.py`, offline tests in `scripts/test-bench.sh`): exact tokenizer-verified prompt lengths (`pp512`, `tg128`, `pp2048`, `pp8192`, `tg128@d8192`), streaming server latency percentiles (`chat-1k/256` TTFT/TPOT/ITL/E2E at p50/p90/p99), legacy golden continuity, system stats, and JSON + Markdown output. Supports both the unified CLI and legacy v1.0.0 binaries (`--bin`).
- v1.0.0 reference baseline under the new standard suite (`docs/benchmarks/v1.0.0-standard-2026-12-21.md` and `.json`) and refreshed README Performance table.
- `scripts/cloudbench.py`: runs the benchmark on a rented Vast.ai Blackwell GPU (offer filter and ranking, typed approval before renting, guaranteed destroy, time and price caps); results go to `docs/benchmarks/cloud/`. See docs/BENCHMARKING.md, "Cloud runs".
- One program, `phonon`, with subcommands: `serve` (OpenAI-compatible server), `chat` (raw-prompt REPL), `run` (one-shot generation), `convert`, `inspect`, `verify` and `card`. Flag and environment variable names are unchanged.
- `phonon serve` accepts the memory-tiering flags (`--vram-reserve`, `--max-vram`, `--ram-reserve`, `--max-ram`, `--vram-experts`, `--ram-experts`, `--ngram-location`, `--ngram-cache`, `--expert-profile`, `--calibrate`); before, the server read them only from `PHONON_*` variables.
- `--help` works on every pack command (`phonon convert --help` and so on).

### Changed
- README, RUN.md, BUILD.md, TIERING.md, TESTING.md and the agent harness use `phonon serve`. The harness takes `PHONON_BIN` (`PHONON_SERVER_BIN` still works).

### Fixed
- `--help` of `phonon` and `phonon-server` no longer mentions the old pack extension or a default tokenizer path that only existed in a development checkout.
- `--tokenizer` is now optional: when omitted, `tokenizer.json` is looked up in the directory that holds the `--model` pack (the layout `hf download` produces). If it is not there, the programs exit with a clear error asking for `--tokenizer`.
- `--version` reports the workspace version for all programs (`phonon` reported 0.2.0); `phonon-server` and `ph` now accept `--version`.

### Deprecated
- Pack files whose name does not end in `.phonon` (such as the old `.pp1` name) still load, but print a one-line warning on stderr asking you to rename them to `.phonon`.
- `phonon-server`, `ph` and the top-level form `phonon --model P [run <prompt>]` still work and print a one-line hint on stderr. They will be removed in v2.0.0. `ph` stays CUDA-free until then.

### Removed
- GitHub Actions CI (`.github/workflows/ci.yml`). Phonon is CUDA-only; the local test gate is the only gate.


### Performance
- DFlash 2 adaptive block speculative decoding on Format v2 (`--dflash on --dflash-block 4` vs `--dflash off`, `--context 16384`, `--kv-cache nvfp4`, RTX 5080 16 GB, bit-exact greedy): `tg128` decode **121.54 tok/s** (+4.4% vs 116.40), legacy golden continuity **157.95 tok/s** (+31.4% vs 120.18, up to 208.65 tok/s), structured JSON (chat template) **126.76 tok/s** (+6.4% vs 119.17), Rust code (chat template) **114.35 tok/s** (+1.2% vs 113.01; raw Rust completion **138.6 tok/s**, +45.0% vs 95.6), `chat-1k/256` **111.30 tok/s** (-3.0% vs 114.74, up from 75.6 non-adaptive; TTFT p50 388.4 ms vs 378.3 ms), `tg128@d8192` **104.42 tok/s** (-7.6% vs 113.01, up from 84.03 non-adaptive), and `N = 4, c = 4` concurrency **133.49 agg tok/s** (-3.5% vs 138.31 due to 378.5 MiB drafter VRAM on 16 GB; auto-pause verified bit-exact). See [docs/benchmarks/dflash2-comparison-2026-12-22.md](docs/benchmarks/dflash2-comparison-2026-12-22.md).
- Format v2 compact pack with native cuBLASLt INT8 W8A8 Tensor-Core prefill (MTP off, `--context 16384`, `--kv-cache nvfp4`, RTX 5080 16 GB; vs Format v1 on the same binary): `tg128` decode **117.33 tok/s** (+53.1% vs 76.65), `tg128@d8192` decode **102.75 tok/s** (+42.8% vs 71.96), `chat-1k/256` decode **111.32 tok/s** (+47.0% vs 75.73, TTFT p50 379.8 ms vs 456.8 ms), `pp512` **1,754.5 tok/s** (+18.3% vs 1,483.6), `pp2048` **3,204.4 tok/s** (+7.0% vs 2,995.9), `pp8192` **3,362.9 tok/s** (+12.1% vs 2,999.1), `tg128@d8192` prefill **3,437.9 tok/s** (+15.5% vs 2,975.8), golden decode **120.67 tok/s** (+52.4% vs 79.17). VRAM expert residency increases from 4,530 to **5,436/10,240** (`N = 1`) and 4,228 to **5,266/10,240** (`N = 4`). Continuous batching at `N = 4, c = 4` reaches **146.89 agg tok/s** (+21.5% vs 120.93; per-user 41.69 vs 34.40 tok/s, TTFT p50 893.0 ms vs 1,115.2 ms). See [docs/benchmarks/format-v2-standard-2026-12-22.md](docs/benchmarks/format-v2-standard-2026-12-22.md) and [docs/benchmarks/format-v2-batching-n4-2026-12-22.md](docs/benchmarks/format-v2-batching-n4-2026-12-22.md).
- Continuous batching (`--max-running N`, `chat-1k/256`, `--context 16384`, `--kv-cache nvfp4`, MTP off, RTX 5080 16 GB): at `c = 2`, `N = 2` reaches **88.35 agg tok/s** (+57.2%, 1.57x vs `N = 1` 56.21 tok/s; per-request 52.34 tok/s) and cuts TTFT p50 from 5,125 ms to **994 ms** (5.2x lower); at `c = 4`, `N = 4` reaches **115.76 agg tok/s** (+100.8%, 2.01x vs `N = 1` 57.66 tok/s; per-request 32.98 tok/s) and cuts TTFT p50 from 14,177 ms to **1,176 ms** (12.1x lower), with peak VRAM 15,074 MiB (14.72 GiB, 3,926/10,240 VRAM experts). See [OPT-13](docs/notes/OPT-13-continuous-batching.md) and [docs/benchmarks/batching-max-running-4-2026-12-21.md](docs/benchmarks/batching-max-running-4-2026-12-21.md). OPT-13.
- Opt-in MTP speculative decoding (`--mtp on --mtp-draft 2`, bit-exact greedy output vs MTP off): `tg128` 69.12 -> 93.23 tok/s (+34.9%), `tg128@d8192` 69.64 -> 110.04 tok/s (+58.0%; `draft=3` 116.60 tok/s, +67.4%), `chat-1k/256` 72.63 -> 87.84 tok/s (+21.0%; `draft=1` 88.56 tok/s, +21.9%), golden continuity 75.60 -> 104.29 tok/s (+37.9%). OPT-12.
- Tiled Flash-GQA Tensor-Core prefill (`BQ=64, BK=32, D=256`, 2-term BF16 hi+lo MMA, `T >= 16` up to `2048+`) and vectorized warp-GQA decode with native `__hmul2` NVFP4 dequantization (removing the `causal_len < 128` scalar fallback): 8K prefill 1,909.52 -> 3,825.50 tok/s (+100.3%, 2.00x), 2K prefill 2,365.48 -> 2,989.32 tok/s (+26.4%), 16K prefill 3,178.5 tok/s (5.15 s), golden decode 66.71 -> 69.96 tok/s (+4.9%), short-chat decode 73.90 -> 79.04 tok/s (+7.0%), 8K decode 76.08 -> 80.90 tok/s (+6.3%). OPT-11.
- Dense decode kernel fusion (`shared_expert_add` + `hc_combine`, high-occupancy `hc_mix_down` + fused `hc_mix_up`/`sigmoid`/`mean`, and fused shared-expert `gate+up+SiLU+sgate` GEMV for `T < 16`, ~321 fewer launches/tok): golden decode 64.63 -> 66.71 tok/s (+3.2%), short-chat decode 71.03 -> 73.90 tok/s (+4.0%), long-context decode 71.89 -> 76.08 tok/s (+5.8%). OPT-10.
- VRAM-aware `PREFILL_CHUNK = 2048` on >=14 GiB GPUs (keeping 1024 on the 12 GB floor), cross-layer async MoE expert prefetch during GDN/QSA attention, and trimmed legacy MoE scratch: 2K prefill 1,843.35 -> 2,365.89 tok/s (+28.3%), 8K prefill 1,748.81 -> 1,896.94 tok/s (+8.5%). OPT-9.
- Chunkwise-parallel Gated DeltaNet (GDN) prefill (chunk=64 WY formulation with 3-step block triangular inversion, supporting up to T=2048+) and 8-way multi-CTA zero-spill GDN decode: 2K prefill 1,399.88 -> 2,056.08 tok/s (+46.9%), 8K prefill 1,297.31 -> 1,751.06 tok/s (+35.0%), 16K prefill 804.78 -> 970.91 tok/s (+20.6%), golden decode 57.68 -> 60.55 tok/s (+5.0%). OPT-8.
- Fused NVFP4 MoE gate+up+SiLU+quant decode (direct-register 2-warp, 256 CTAs) & prefill (BN_M=32, 2-stage cp.async double-buffered) plus direct-register down GEMM: golden decode 58.39 -> 62.43 tok/s (+6.9%, +12.1% vs v1.0.0), mid-chat prefill 1,344 -> 1,405 tok/s, long-context decode 64.86 -> 69.36 tok/s. OPT-7.
- Zero-copy mapped pinned MoE metadata and concurrent LRU H2D overlap with shared-expert compute (no Copy-Engine contention on compute_stream): golden decode 55.70 -> 58.39 tok/s (+4.8%), golden prefill 143.06 -> 160.85 tok/s (+12.4%), long-context decode 62.31 -> 64.86 tok/s (+4.1%). OPT-6.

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

[1.0.0]: https://github.com/pefman/phonon/releases/tag/v1.0.0
