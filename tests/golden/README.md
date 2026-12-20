# Golden traces (the answer key)

Frozen reference outputs that phonon's v0.2.0 gate grades itself against
(PLAN.md §7 phase 2, §5 rule 2, §9.5). One directory per capture:
`<engine>-<revision>-<model>/`. A trace is **the spec** — it ships with its
pinned revision (this file) and is never edited after check-in.

## vllm-0.36.0rc1.dev461-qwen4-nvfp4/

Captured 2026-12-20 (UTC evening), first clean full trace.

### Pinned revision

| pin | value |
|---|---|
| engine | vLLM `0.36.0rc1.dev461+gdd32042a1` (nightly wheel, `wheels.vllm.ai/nightly`) |
| torch | `2.14.0+cu132` (CUDA 13.2) |
| model | `nvidia/Qwen4-35B-A3B-NVFP4` — HF repo sha `00b1f612ea8c24739c2fc38d010d92ce54349e22` (ungated; verified 2026-12-20). The repo sha pins the 44 GB safetensors shards; `trace.json` additionally hashes the 5 config/tokenizer files. |
| GPU | NVIDIA GeForce RTX 5090 (sm_120), driver 595.112.13, 32607 MiB — Vast.ai instance, rented for the capture (§9.5 allows any hardware that can run the reference; the 5080 dev box is also sm_120) |
| host RAM | 108 GiB cgroup limit (Vast); capture working set ~25 GiB, fully GPU-resident |

### What's inside

- `trace.json` — provenance (versions, driver, GPU, model hashes, the exact
  engine kwargs that worked), prompts + tokenizations, greedy token ids
  (`temperature=0.0`, `seed=42`, `max_new_tokens=64`), top-5 logprobs per
  step, `routed_experts_repr` (uint8, `(prompt_len + 63, 40, 8)` — every
  processed token × 40 layers × top-8), coherence canary, capture manifest,
  timings.
- `captures/*.pt` — 196 hook dumps: embeddings, decoder-layer outputs for
  layers 0/1/2/3/39 (first Gated DeltaNet, PLE layer, first QSA, final),
  PLE modules (`ple`, `ple_embedding`, `kv_proj`), and **all 40 MoE router
  gates** (raw pre-softmax logits) — **prompt 0 only, first 4 forwards per
  tag** (prefill + first 3 decode steps; the kit's `GOLDEN_MAX_CALLS=4`
  budget exhausts on the first prompt of sequential generation). The lm_head
  hook was registered but captured **zero** dumps (the kit's tensor walk
  skipped its output — corrected 2026-12-21); the logit-level answer key is
  the per-step top-5 logprob vectors in `trace.json`.
  `captures/manifest.jsonl` maps file → module tag/shape/dtype.
- Prompts (3, the kit default): "Explain in one sentence what a phonon is.",
  "The capital of France is", "List the first five prime numbers, one per line."

### Quality gates this trace passed

- **Coherence canary** (`trace.json → coherence_canary`): mean first-token
  logprob **−0.486** (per prompt −0.047 / −1.191 / −0.221). Coherent greedy
  runs sit at ≈ −0.0x; the offloader-bug run sat at −3.8..−4.9 (token soup).
  Texts: " Paris." first token on prompt 2; "2, 3, 5, 7, and 11" on prompt 3;
  a correct one-sentence phonon definition on prompt 1.
- **Non-degraded**: 95 modules hooked (layer dumps + routers + PLE all
  captured) — the §7 spec requires the layer dumps, not just token ids.
- Engine kwargs (all recorded in `trace.json → engine_kwargs_succeeded`):
  `enable_return_routed_experts`, `enable_prefix_caching`,
  `kv_cache_dtype=nvfp4`, `attention_config={"indexer_kv_dtype": "fp8"}`,
  `enforce_eager`, `max_num_seqs=1`, `seed=42`, `max_model_len=8192`.
  **No offload ladder** — full residency (see below).

### The offloader bug (why there is no offload in this trace)

The kit's first ladder rung (vLLM 0.36.0rc1 `prefetch` offloader, group
40/38, `{experts}`) **corrupts expert numerics** on this revision. Isolated
by bisect on the same instance, same prompts, same seed:

| config | text |
|---|---|
| plain, fully resident | coherent (" Paris.", "2, 3, 5, 7, 11") |
| + `kv_cache_dtype=nvfp4` only | coherent |
| + routed experts + prefix caching only | coherent |
| + **prefetch offloader only** | **token soup** (first-token logprobs −3.8..−4.9; layer-39 dumps explode to std ~5000) |

On a ≥28 GiB card dense (~5 GiB) + experts (~18.4 GiB) + KV fit fully
resident, so the frozen trace needs no offloader at all. `capture.py` now
prefers a full-residency rung whenever `memory.total ≥ 28 GiB`, keeps the
offload rungs for 16 GiB cards, and flags any trace whose canary mean is
< −2.0 (`coherence_canary` in the provenance — a trace that fails it is NOT
checkable-in). The first (offloaded) capture is kept as evidence under the
kit's `out/run1-offloader-bug/` on the capture instance, not here.

### Regenerating

Kit: `golden/` (gitignored) — `run.sh` + `capture.py` + README. On any
sm_120 box with ≥28 GiB VRAM (or the 16 GiB local route with no other GPU server running,
TTY/SSH outside app.slice — see AGENTS.md Environment facts):

```sh
golden/run.sh            # preflight → venv → capture → out/trace.json
```

A re-capture that changes numbers means a new revision pin → new directory
here, never an edit of an existing one.
