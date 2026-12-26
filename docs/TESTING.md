# Phonon Testing Guide

Single source of truth for how Phonon is tested, graded, and benchmarked.
Referenced by `AGENTS.md`, `PLAN.md §9.5`, and `docs/superpowers/specs/2026-12-21-phase2-engine-design.md §6`.

---

## 1. Workspace test gate (every change)

```bash
cargo test --workspace --locked
```

- Hermetic unit and integration tests must pass with zero skips on every commit (local gate). A basic build-only GitHub CI (no GPU) also checks formatting, the release build with the CUDA kernels, and the tests that need no GPU or model pack on every push and pull request; GPU and model tests run only on the local gate.
- Real-pack and full-model GPU tests are marked `#[ignore]` so the default workspace gate stays fast and safe in any terminal.

## 1b. Test and server logging

- **Test logs:** Wrap GPU test and benchmark runs with `scripts/logrun.sh "<title>" <cmd...>`, which writes timestamped test harness output to `logs/test-runs.log` (gitignored).
- **Separate server logs:** Whenever `scripts/bench.py` or `tests/harness/run_harness.py` launches `phonon serve`, it writes the server stdout and stderr (merged, line-buffered with `[HH:MM:SS]` timestamps so `tail -f` works live) to a separate file under `logs/server/<YYYY-MM-DD_HHMMSS>-<run-label>.log`. Server output is never mixed into `logs/test-runs.log`; `scripts/logrun.sh` records a single `server log: <path>` pointer line per launched server.

## 2. Real-pack and GPU test rules (GPU machine)

The reference test machine is an RTX 5080 16 GB with an i7-14700K and 64 GB RAM. Where `systemd-oomd` watches `app.slice` (common on systemd desktops), graphical terminals can be killed at >60% memory PSI for 10s; run heavy tests from a TTY or SSH session.

1. **Free the GPU first.** Stop any other inference server that holds VRAM, and confirm nothing else is using the card:
   ```bash
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
   ```
2. **Run outside `app.slice`** — either from a TTY/SSH session, or wrapped in `background.slice`:
   ```bash
   systemd-run --user --scope --slice=background.slice <command>
   ```
3. **Run serially.** Real-pack tests hold ~18 GiB host RAM each (`REAL_PACK_LOCK` serializes `phonon-convert/tests/slice.rs`). Always pass `-- --test-threads=1` for `--ignored` suites.

## 3. Golden-output harness

The golden reference is a frozen capture from vLLM (`0.36.0rc1.dev461+gdd32042a1`, RTX 5090, no offload) on `nvidia/Qwen4-35B-A3B-NVFP4`:
`tests/golden/vllm-0.36.0rc1.dev461-qwen4-nvfp4/` (3 prompts × 64 greedy tokens + prompt-0 hook dumps across calls 0–3).

- **Frozen artifacts:** `tests/golden/` and `docs/spec/phonon-format-v1.md` are never edited.
- **Expert path under test:** W4A4 NVFP4 (`E2M1` + `E4M3` per-16 scales + checkpoint `input_scale`), with NVFP4 KV cache on the 10 QSA layers (`--kv-cache nvfp4` default; `--kv-cache bf16` debug switch).

### Running the golden suite

```bash
systemd-run --user --scope --slice=background.slice \
  cargo run --release -p xtask -- golden --kv-cache nvfp4
```

Optional flags: `--trace DIR`, `--model PATH`, `--tokenizer DIR`, `--kv-cache nvfp4|bf16`.

### Active v0.2.0 gate table

| Gate | Tier | Metric | Hard Limit | v0.2.0 Baseline | What bugs it catches |
|---|---|---|---|---|---|
| **G1a** | **HARD** | Isolated `embed` & `ple_kv_proj` rel L2 (prompt 0, call 0) | `embed == 0`, `ple_kv_proj <= 0.005` | `0.00000`, `0.00181` | Wrong tokenizer IDs, n-gram hash/EOS clamping, FP8 scale bug, bad BF16 GEMM |
| **G1b** | **HARD** | Isolated `L0 hc_mix + router_l000` fed with golden `c000_l000_out` | `rel_l2 <= 0.005` and `max <= 2 ULP` (BF16) | `0.00176`, `100% <= 1 ULP` | Wrong GroupedGemmaRMSNorm (`1+w`), HC low-rank/silu/sigmoid, router weights |
| **G1c** | **HARD** | `L0 GDN` (`l000_out` max rel L2, prompt 0 calls 0–3) | `<= 0.010` | `0.00491` | Wrong conv1d causal shift/state, L2-norm, `A_log`/`dt_bias` softplus, delta rule, gated RMSNorm |
| **G1d** | **HARD** | Isolated `L0 W4A4 MoE + L1 PLE` (`ple_ple` rel L2 from golden `c000_l000_out` + `c000_router_l000`) | `<= 0.020` | `0.01435` (all 11 tok; tok 0 `0.00950`; W4A16 `0.0253`) | Distinguishes W4A4 from W4A16; catches bad E2M1/E4M3 scales, swapped gate/up/down, shared expert, PLE conv |
| **G1e** | **HARD** | Isolated `L2-MLP + L3-QSA` (`l003_out` rel L2 from golden `c000_l002_out` + `c000_router_l002`) | `<= 0.030` | `0.01711` | Wrong Q/gate split, Q/K GemmaRMSNorm, partial mRoPE, causal mask, NVFP4 KV cache quant/dequant |
| **G2** | **HARD** | Free-running vLLM `check_logprobs_close` (3 prompts × 64 steps) | Mutual top-5 containment at first mismatch **and** exact prefix `>= 10` tokens on every prompt | 3/3 PASS (prefixes 17, 26, 64; 5/5 exact top-5 at both divergences) | Standard cross-engine greedy check; any wrong RoPE, norm, or weight breaks top-5 within 1–3 tokens |
| **G3** | **HARD** | Shared-context rank-1 logprob `|delta|` (all pre-divergence steps) | `mean <= 0.15` nats, `max <= 0.75` nats | `mean = 0.057`, `max = 0.542` nats | Bounds logit calibration on identical context without comparing post-divergence sentences |
| **G4** | **HARD** | Early-layer router logits `router_l000` & `router_l001` max `|delta|` (calls 0–3) | `<= 0.10` | `0.03667` (L00), `0.06071` (L01) | Catches router/HC drift before 40-layer W4A4 amplification |
| **G5** | **DIAG** | Full-depth drift (`l039_out` rel L2, L00–L39 router max `|delta|`, T3 preview, exact tokens/192, ranks 2–5) | Logged, not hard-gated | `0.207`, `0.850`, `40/108`, `112/192` | Regression baseline for v0.3.0 hand-written grouped NVFP4 GEMM |

## 4. Rationale, physics floor, and industry sources

### Measured W4A4 1-ULP sensitivity floor (2026-12-21)

Every individual op in Phonon v0.2.0 matches vLLM to ~1 BF16 rounding step (`embed == 0`, `hc_mix + router <= 1 ULP`, `GDN = 0.49%`, isolated `L0 W4A4 MoE + L1 PLE = 0.95%`, isolated `L2-MLP + L3-QSA = 1.71%`). However, 4-bit E2M1 activation quantization amplifies 1-ULP BF16 differences across 40 MoE layers:

- A single 1-ULP BF16 nudge entering layer-0 experts flips E2M1 rounding boundaries and shifts layer-0 expert output by ~5.6%.
- **Self-vs-self proof:** running Phonon against *itself* with forced golden routing and a single extra BF16 rounding on `mlp_in` yields `l039_out rel_l2 = 0.10235` and `max router |delta| = 0.56720` — larger than Phonon-vs-vLLM forced-router drift (`0.09930` / `0.43354`) and more than 2× over the original `0.25` router limit.
- Matching 64 free-running greedy tokens across an independent engine without copying cuBLAS/Triton reduction order bit-for-bit is physically unachievable on 40-layer W4A4.

### Established engine testing standards

- **vLLM `check_logprobs_close` & `check_logprobs_shift`** ([`tests/models/utils.py`](https://github.com/vllm-project/vllm/blob/main/tests/models/utils.py)): accepts a greedy token mismatch across engines when each engine's pick is inside the other's top-k logprobs (default `k=5`), then `break`s immediately because subsequent tokens are on a different context. Logprob shifts are bounded only on shared-context positions.
- **Thinking Machines Lab** ([*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)) & **vLLM Batch Invariance** ([docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)): even the *same* vLLM server at `temperature=0` produced 80 unique completions out of 1,000 runs from floating-point reduction-order differences; vLLM requires opt-in `VLLM_BATCH_INVARIANT=1` kernels for self-determinism.
- **vLLM NVFP4 / FP8 kernel tolerances** (`tests/kernels/moe/test_nvfp4_moe.py`, `test_flashinfer_cutedsl_nvfp4_moe.py`, `test_trtllm_nvfp4_moe.py`, `test_block_fp8.py`): single NVFP4 MoE layers are tested at `atol=0.03–0.2, rtol=0.1–0.2, cosine > 0.99`; block FP8 MoE at `atol=0.035, rtol=0.035`.
- **llama.cpp** ([`tests/test-backend-ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp), [`tools/perplexity/README.md`](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md)): per-op NMSE checks plus perplexity delta / KL divergence / correct-token probability shifts over a fixed context.
- **SGLang** ([evaluating new models](https://docs.sglang.io/docs/developer_guide/evaluating_new_models)) & **TensorRT-LLM** ([precision reference](https://nvidia.github.io/TensorRT-LLM/reference/precision.html)): benchmark accuracy retention (MMLU, GSM8K, etc.), perplexity, and per-layer cosine/relative error.

## 5. Benchmark protocol (PLAN.md §6)

Speed history is append-only under `docs/benchmarks/vX.Y.Z-<commit>.md`.

```bash
systemd-run --user --scope --slice=background.slice \
  cargo run --release -p xtask -- bench --label v0.2.0-<sha> --engine
```

- **Fixed prompt set:** the 3 golden prompts (additions documented in the entry).
- **Sampling:** 3 warmups + median of 5 timed runs.
- **Recorded fields:** hardware snapshot (GPU, driver, CPU, threads, RAM, kernel, CUDA toolkit, UTC date), all 8 metrics (`prefill tok/s`, `decode tok/s (batch 1)`, `time-to-first-token`, `load->first-token`, `expert residency %`, `swap rate`, `VRAM high-water`, `RAM high-water`), delta vs previous version (or `baseline` for v0.2.0), and observed golden gate margins.
- Every speed improvement (v0.3.0+) ships with an OPT note in `docs/notes/OPT-<n>-<slug>.md`.

- **README speed table:** Every version's exit gate must also add that version's benchmark medians (prefill, decode, TTFT, hardware) and a link to its `docs/benchmarks/` file to the README roadmap speed table; earlier rows stay unchanged (append-only).

### Cold vs warm (prompt-prefix cache)

- **Cold rows (headline table):** `pp512`, `tg128`, `pp2048`, `pp8192`, `tg128@d8192` and `chat-1k/256` always run with the prompt-prefix cache off (`bench.py` passes `--prefix-cache off` when the server supports it), because the suite repeats identical prompts. These numbers measure full prefill and stay comparable with older releases.
- **Warm rows:** the standard suite then starts a second server pass with `--prefix-cache fast` (the server default; `--prefix-cache exact` restricts restores to chunk-aligned boundaries for bit-exact cold parity) and reports `warm-8k+turn/64` and `warm-28k+turn/64`, labeled **warm (prefix cached)**: a shared ~8K / ~28K-token system prompt followed by a different short user turn per request (agent-style follow-ups). Each row shows prompt tokens, `cached_tok` (from `usage.prompt_tokens_details.cached_tokens`), the cold TTFT of the first request and the warm TTFT p50/p99 of the follow-ups.
- **Older binaries** without the `--prefix-cache` flag skip the warm rows; never compare a warm row with a cold row as if they were the same workload.

## 6. Agent harness gate (advisory in v0.5.1)

End-to-end tests drive real coding-agent harnesses (`pi` and `opencode`) against a live `phonon serve` instance on port `18082` (`--context 131072`) using isolated repo-local configs under `tests/harness/` (user configs in `~/.pi` and `~/.config/opencode` are never touched).

```bash
systemd-run --user --scope --slice=background.slice \
  ./scripts/logrun.sh "agent harness gate" ./scripts/harness-test.sh
```

- **Default mode (minimal prompt):** Uses a short system prompt and core tools (`read`, `edit`, `bash`/`shell`) via `pi --system-prompt ... --tools read,bash,edit --no-context-files` and `opencode run --agent minimal` (defined in `tests/harness/opencode-config/opencode.json`). This cuts prompt size from ~1,336 to ~799 tokens/turn on `pi` (1.67x) and from ~7,313 to ~1,474 tokens/turn on `opencode` (4.96x), keeping the full 20-case suite under ~13 minutes.
- **Full-prompt mode:** Pass `--full-prompt` (`./scripts/harness-test.sh --full-prompt`) to test each harness with its stock system prompt and default tool set.
- **Matrix (20 checks):** Both `--thinking on` and `--thinking off` server modes; direct API checks for server default + per-request `chat_template_kwargs: {"enable_thinking": bool}` streaming override + `reasoning_content` separation; and 4 headless sandbox tasks per harness (`read-file`, `edit-file`, `shell-cmd`, `multi-turn`).
- **Tier:** **Advisory** in v0.5.1 (eligible for promotion to hard gate per §7 after >= 3 consecutive green runs).

## 6b. Continuous batching gates (B1–B4, `--max-running`)

Verified in `phonon-engine/tests/batching.rs` (run serially under `/tmp/phonon-gpu.lock` with `cargo test --release -p phonon-engine --test batching -- --ignored --nocapture --test-threads=1`):

- **B1 (Solo invariance):** `--max-running 1` and `--max-running 4` with a single active request produce tokens bit-identical to the golden trace.
- **B2 (Bitwise batch invariance):** At `N = 2` and `N = 4` (mixed prompt lengths, staggered arrivals, shrinking batches `4 -> 3 -> 2 -> 1`), every sequence in the batch produces greedy output 100% bitwise-identical to its solo `N = 1` run.
- **B3 (Cancellation & slot reuse):** Cancelling a slot mid-decode and immediately reusing it for a new prompt causes zero state leakage and leaves uninterrupted sibling slots bit-identical to solo `N = 1`.
- **B4 (12 GiB VRAM floor & refusal):** Simulated 12 GiB VRAM (`--max-vram 12G`) at `N = 2` and `N = 4` @ 16K context starts cleanly with the 1 GiB reserve and `>= 1,024` VRAM experts intact; over-budget `N` refuses cleanly and prints the largest fitting `--max-running`.
- **Dynamic DFlash 2 invariance:** On a Format v2 pack with `--dflash on` (the default) and `--max-running 2`, greedy output remains 100% token-identical across `1 -> 2 -> 1` active-slot transitions (DFlash 2 active -> paused -> resumed; `gate_dynamic_dflash_pause_resume_invariance`).
- **DFlash 2 exactness:** `cargo test --release -p phonon-engine --test dflash2_e2e -- --ignored --nocapture` checks that DFlash 2 greedy output is token-identical to `--dflash off` at `--dflash-block 4` and `8`, and that sampling at temperature > 0 runs (honors `PHONON_PACK` and `PHONON_TOKENIZER` when set).

## 6c. Compact-pack quality gates (Q1 & Q2, Format v2)

Verified in `xtask/src/quality.rs` (`cargo xtask quality [--v1 PATH] [--v2 PATH] [--tokenizer DIR]`):

- **Gate Q1 (Teacher-forced logit drift vs Format v1):** Scores 2,836 continuation tokens across 25 fixed prompts in 5 domains (`chat`, `code`, `long_context`, `multilingual`, `reasoning`) in `tests/quality/prompts.json`:
  - **Mean KLD:** `<= 0.052` (Control B 1-ULP floor `0.0467` + ~10% margin)
  - **Top-1 token agreement:** `>= 93.5%`
  - **Perplexity ratio (`PPL_v2 / PPL_v1`):** `<= 1.010`
- **Measured sensitivity floor (2026-12-22):** Ablations on the unmodified Format v1 pack established that the 40-layer MoE model has an inherent early-layer routing sensitivity floor on chat and multilingual prompts:
  - *Control A (v1 BF16 KV cache vs v1 NVFP4 KV cache, zero weight changes):* KLD `0.0427`, Top-1 `94.75%`.
  - *Control B (v1 + 1-ULP perturbation on a single layer-0 tensor):* KLD `0.0467`, Top-1 `95.20%`.
  - *Long-context run-to-run noise floor:* `~0.016` KLD.
  - *Full Format v2 compact pack (`INT8_ROW` dense + `FP8_E4M3_ROW` HC + `IQ4_NL` PLE):* KLD `0.0466-0.0470`, Top-1 `94.57-94.61%`, PPL ratio `0.9922-0.9936` - right on the harmless 1-ULP control floor with slightly better perplexity than v1.
- **Gate Q2 (Greedy task-accuracy check):** Evaluates 30 fixed greedy tasks (`tests/quality/tasks.json`: 12 arithmetic, 10 logic/reasoning, 8 code tracing & Python assert tasks) on both Format v1 and Format v2 with thinking disabled:
  - **Pass rule:** `v2_correct >= v1_correct - 1` (v2 accuracy must match v1 within at most 1 item).

## 6d. Prompt-prefix cache gates (`--prefix-cache`)

Verified in `phonon-engine/tests/prefix_cache.rs` (run serially under `/tmp/phonon-gpu.lock` with `cargo test --release -p phonon-engine --test prefix_cache -- --ignored --nocapture --test-threads=1`):

- **Exact mode (`--prefix-cache exact`):** `prefix_cache_exact_dflash_off` and `prefix_cache_exact_dflash_on` verify that chunk-aligned restores produce greedy output 100% token-identical to `--prefix-cache off` with DFlash off and on.
- **Fast mode (`--prefix-cache fast`, default):** `prefix_cache_fast_warm_vs_cold_quality` snapshots at chunk boundaries, prompt ends, and after replies across 6 multi-turn prompts (284 reference continuation tokens):
  - **Snapshot/restore exactness:** restoring a post-reply snapshot must be bit-identical to continuing live in VRAM (`live_vs_restore_max_kld < 1e-7`; measured `0.0000000000`).
  - **Quality vs cold prefill (PPL-based criterion):** splitting a prompt mid-chunk changes per-chunk activation quantization scales across 40 MoE layers, producing the same rounding noise as two cold runs with `--prefix-cache off` that differ only in chunk split or chunk size:
    - *Warm fast vs cold (`chunk=2048`):* mean KLD `0.1000`, Top-1 `89.08%`, PPL ratio `0.9993`.
    - *Cold split at the exact same boundary (`--prefix-cache off`):* mean KLD `0.1072`, Top-1 `89.79%`, PPL ratio `0.9920`.
    - *Cold `chunk=512` vs `chunk=2048` (`--prefix-cache off`):* mean KLD `0.0898`, Top-1 `88.03%`, PPL ratio `0.9823`.
  - **Gate thresholds:** `live_vs_restore_max_kld < 1e-7`, `PPL_warm / PPL_cold <= 1.010`, and `mean_kld <= cold_split_kld + 0.02`.

- **Batched prefix cache (`--max-running` > 1):** three more tests in the same file cover the prefix cache under continuous batching:
  - `prefix_cache_batched_exact_bit_identical`: with `--prefix-cache exact` and several slots, a restored prefix gives greedy output bit-identical to cold prefill, including a partial chunk-boundary hit and reuse of a prefix cached by a different slot.
  - `prefix_cache_batched_cancel_eviction_and_fast`: cancellation and slot reuse leave no stale state, eviction never drops a prefix that a running slot still uses, and `fast` mode hits across slots.
  - `prefix_cache_batched_dflash_transition`: with DFlash 2, output stays identical when the number of active slots changes between 1 and 2 and prefix hits happen in between.

## 7. Governance & decision log

- **Changing any gate limit or tier requires explicit owner sign-off** (PLAN.md §9.5).
- Never loosen a gate to hide a bug; every change must cite measured evidence and be logged below with date and owner approval.
- Diagnostic → hard promotion requires ≥ 3 consecutive green runs and ≥ 2× headroom.

### Decision log

- **2026-12-21:** Replaced the initial v0.2.0 golden gates (T1 192/192 exact tokens, T2 0.25 nats across all steps incl. post-divergence, T3 108/108 preview pairs, T3b 0.25 across all 40 layers) with the active G1a–G1e, G2 (`check_logprobs_close` + prefix ≥ 10), G3 (shared-context logprob mean/max), G4 (early router L00/L01 ≤ 0.10), and G5 (full-depth diagnostics) table above, based on the measured 40-layer W4A4 1-ULP sensitivity floor and industry practice. Superseded tier table retained for history in `docs/superpowers/specs/2026-12-21-phase2-engine-design.md §6`.
- **2026-12-21:** Added §6 Agent harness gate (`scripts/harness-test.sh`, `pi` + `opencode`, thinking on/off, default minimal system prompt with optional `--full-prompt`) as an advisory gate in v0.5.1.
- **2026-12-23:** Made the community benchmark `reference_prefix` check configuration-aware (`all-vram` vs `offloaded` expert residency). `benchmarks/community/reference/v<version>.json` (`phonon-community-reference/2`) now stores per-configuration references; `--capture-reference` merges new configurations without overwriting existing ones. Submissions are checked against the matching configuration's reference (mandatory whenever present, `>= 5/6` prompts matching 32-token greedy prefix). When no reference has been captured for a submission's configuration yet, `reference_prefix` records `pass: null` with `status: "no_reference_for_config"` (or `"config_mismatch"`), and `q2_tasks` (`>= 24/30`) plus `dflash_identity` (`3/3`) remain mandatory hard gates for `overall: "pass"`. Owner-approved 2026-12-23.
- **2026-12-22:** Recalibrated Format v2 Gate Q1 thresholds (`KLD <= 0.052`, `Top-1 >= 93.5%`, `PPL ratio <= 1.010`, replacing the initial pre-measurement `0.015` / `97.5%` draft limits) based on the measured 40-layer MoE sensitivity controls (v1 BF16-KV vs NVFP4-KV: KLD `0.0427` / Top-1 `94.75%`; single layer-0 1-ULP flip: KLD `0.0467` / Top-1 `95.20%`; full v2: KLD `0.0466-0.0470` / Top-1 `94.57-94.61%` / PPL `0.9922-0.9936`), and added Gate Q2 greedy task-accuracy check (`tests/quality/tasks.json`, 30 tasks, pass if `v2 >= v1 - 1`). Owner-approved 2026-12-22.
- **2026-12-23:** Benchmarks now report cold and warm separately: the headline table is cold (prefix cache off); a second pass adds **warm (prefix cached)** rows with `cached_tok` (§5).

## 8. Standard eval subsets, G-24 golden, and CI coverage

### Pre-registered thresholds (fixed 2026-12-22)

Every release candidate is compared paired against the v2.0.0 baseline on the same GPU card:

| Gate | Command | Pass rule |
|---|---|---|
| **GSM8K-500** | `cargo xtask eval --model <pack> --suite gsm8k500 --baseline <json>` | Paired accuracy Δ ≥ **−3.0 pp** |
| **MMLU-1140** | `cargo xtask eval --model <pack> --suite mmlu1140 --baseline <json>` | Paired accuracy Δ ≥ **−2.0 pp** |
| **G-24 golden** | `cargo xtask golden-g24 --trace <dir> --model <pack>` | Teacher-forced top-1 ≥ **93.0%** overall, ≥ **90.0%** per domain, median first-divergence ≥ **16** tokens |
| **Q1 / Q2** | `cargo xtask quality ...` | Unchanged (KLD ≤ 0.052, top-1 ≥ 93.5%, PPL ratio ≤ 1.010; Q2 ≥ v1 − 1) |

- Fixed item ID lists are committed in `tests/eval/gsm8k-500.json` and `tests/eval/mmlu-1140.json` (sorted by `SHA-256(item_id + "phonon-eval-1")`).
- Fixed 24-prompt G-24 specification is committed in `tests/golden/g24-prompts.json` (4 prompts × 6 domains: chat, code, math, multilingual, JSON/tool call, long context 4K–32K; first 3 match the original 3-prompt golden suite).
- **Miss policy:** one re-run is allowed only for a documented infrastructure fault (GPU busy, OOM kill, crash) with the faulty log preserved. Otherwise the miss stands: fix the cause and re-run the whole gate, or record an explicit signed waiver in the decision log and release notes. Thresholds are never lowered in the same release as a miss.

### CI coverage (`.github/workflows/ci.yml`)

GitHub-hosted Linux runners have no Blackwell GPU, so CI verifies everything possible without GPU execution:
- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets --release --locked -- -D warnings`
- `cargo build --release --locked` (real `nvcc` CUDA kernel compilation for `sm_120a`)
- `cuobjdump --list-elf target/release/phonon | grep -q 'sm_120'` (guards against PTX-only fallback)
- `cargo test --release --locked -p phonon-kernels -p phonon-engine -p phonon-server --no-run` (compiles all GPU crate tests so they cannot rot)
- `cargo test --release --locked --workspace --exclude phonon-kernels --exclude phonon-engine --exclude phonon-server`
- `cargo test --release --locked -p phonon-engine -p phonon-server --lib host_` (runs pure-logic host tests inside the GPU crates)

Numerics, speed, and golden/eval gates remain on the local GPU gate and community benchmark submissions.
