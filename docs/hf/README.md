---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - nvidia/Qwen4-35B-A3B-NVFP4
pipeline_tag: text-generation
tags:
  - phonon
  - phonon-format-v1
  - moe
  - nvfp4
  - fp4
  - blackwell
  - qwen4
  - quantized
---

# Qwen4-35B-A3B-NVFP4 (Phonon format v1)

Pre-converted **Phonon format v1** (`.phonon`) weight pack of [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) — NVIDIA Model Optimizer's NVFP4 quantization of Alibaba's [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) — ready for zero-copy inference with [Phonon](https://github.com/pefman/phonon) on NVIDIA Blackwell (`sm_120`, RTX 50-series) GPUs.

## Pack details

| Field | Value |
|---|---|
| File | `qwen4-35b-a3b-nvfp4.phonon` |
| Format | **Phonon format v1** ([spec](https://github.com/pefman/phonon/blob/main/docs/spec/phonon-format-v1.md), CC-BY-4.0) |
| Header magic / version | `PHONONPKG1` / `version = 1` (preheader + canonical JSON header) |
| Size | `45,986,021,376` bytes (`42.83 GiB`) |
| `pack_id` (BLAKE3-128) | `4373e1d410c1390556338bbaad14dd6c` |
| Architecture | 40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, text-only |
| Contents | 62,490 tensor records, 10,240 experts, 4 sections (`dense`, `experts`, `mtp`, `ngram`) |
| Precision | W4A4 NVFP4 routed experts (`128×4` tiled E4M3 scales), FP8 E4M3 n-gram PLE table, BF16 dense layers |
| Integrity | Per-section dual hashes (BLAKE3 + SHA-256), 2 MiB section alignment |

**Versioning contract:** This repository (`pefman/qwen4-35b-a3b-nvfp4-v1-phonon`) holds **format v1** packs only. Future breaking format changes will live in their own repository (e.g. `...-v2-phonon`). Re-quantizations or pack rebuilds within format v1 are published as git tags in this repository while the filename stays `qwen4-35b-a3b-nvfp4.phonon`.

## Download

```bash
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon qwen4-35b-a3b-nvfp4.phonon --local-dir models/packs
```

Verify integrity and scale tiling locally with `ph`:

```bash
./target/release/ph inspect models/packs/qwen4-35b-a3b-nvfp4.phonon
./target/release/ph verify models/packs/qwen4-35b-a3b-nvfp4.phonon --sample 8
```

## Running with Phonon

Build Phonon from source on Linux with CUDA (Blackwell `sm_120`):

```bash
git clone https://github.com/pefman/phonon.git
cd phonon
cargo build --release
```

### CLI (one-shot and interactive REPL)

```bash
# One-shot greedy generation
./target/release/phonon \
  --model models/packs/qwen4-35b-a3b-nvfp4.phonon \
  run "Explain what a phonon is."

# Interactive REPL with optional startup calibration (~3 s startup for higher decode speed)
./target/release/phonon \
  --model models/packs/qwen4-35b-a3b-nvfp4.phonon \
  --calibrate --max-tokens 256
```

### OpenAI-compatible HTTP server (port 8080)

```bash
# Default 8K context (use --context 131072 for 128K context; ~720 MiB NVFP4 KV cache in VRAM)
./target/release/phonon-server \
  --model models/packs/qwen4-35b-a3b-nvfp4.phonon \
  --host 127.0.0.1 \
  --port 8080 \
  --context 8192
```

Endpoints:
- `GET http://127.0.0.1:8080/health` (reports active `context` limit)
- `GET http://127.0.0.1:8080/v1/models` (includes `context_length` and `max_model_len`)
- `POST http://127.0.0.1:8080/v1/chat/completions` (JSON and SSE streaming)

## Benchmarks (Phonon v0.5.0)

Measured on the Phonon dev box (`dev-machine`: NVIDIA RTX 5080 16 GB, Intel i7-14700K, 62 GiB RAM, Linux, `--kv-cache nvfp4`), median of 5 timed runs after 3 warmups on the fixed 3-prompt golden set ([benchmark log](https://github.com/pefman/phonon/blob/main/docs/benchmarks/v0.5.0-e35f531.md)):

| Configuration | Prefill (tok/s) | Decode (tok/s, batch 1) | TTFT | Load → first token |
|---|---:|---:|---:|---:|
| RTX 5080 16 GB (default) | 58.18 | 24.47 | 155 ms | 6.4 s |
| RTX 5080 16 GB (`--calibrate`) | 68.93 | 26.67 | 131 ms | 9.6 s |
| Simulated 12 GB VRAM / 16 GB RAM floor* | 24.34 | 8.86 | 370 ms | 5.7 s |

Longer contexts on RTX 5080 16 GB (v0.5.0):
- **~2K mid-chat prompt (2,183 tok):** `86.28 tok/s` prefill, `20.26 tok/s` decode
- **~8K long-context prompt (7,900 tok):** `74.16 tok/s` prefill, `14.30 tok/s` decode
- **128K context (`--context 131072`):** fits in `720 MiB` VRAM NVFP4 KV cache without OOM

*\*The 12 GB / 16 GB floor was simulated on the RTX 5080 via `--max-vram 12G --max-ram 16G`; physical 12 GB / 16 GB hardware has not been tested.*

**Hardware note:** The dev box uses standard DDR4 host RAM, so startup load times (`cudaMallocHost` pinning/packing of ~8.7 GiB of RAM-tier experts) and RAM-tier throughput numbers above are likely pessimistic compared to dual-channel systems.

## Golden-gate fidelity

This pack passes all 8 hard numerical and behavioral gates in [docs/TESTING.md](https://github.com/pefman/phonon/blob/main/docs/TESTING.md) against a frozen vLLM (`0.36.0rc1.dev461`) reference capture of `nvidia/Qwen4-35B-A3B-NVFP4`:

- **G1a–G1e (isolated single-layer checks):** `embed` exact (`0.00000`), `ple_kv_proj`, `hc_mix + router`, `L0 GDN`, `L0 W4A4 MoE + L1 PLE`, and `L2-MLP + L3-QSA` all within hard tolerances.
- **G2 (free-running greedy):** vLLM `check_logprobs_close` mutual top-5 containment + exact prefix ≥ 10 tokens across all 3 prompts.
- **G3 (shared-context logprobs):** rank-1 `|delta|` mean ≤ 0.15 nats, max ≤ 0.75 nats.
- **G4 (early-layer router logits):** L00 and L01 max `|delta|` ≤ 0.10.
- **Bit-identical across memory tiers:** default VRAM/RAM tiering, `--calibrate`, and simulated 12 GB / 16 GB SSD tiering produce bit-identical outputs.

## License & Attribution

- **Model weights:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), inherited from the upstream models.
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Qwen (Apache 2.0).
- **Quantized source checkpoint:** [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) quantized by NVIDIA using [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (Apache 2.0).
- **Changes made in this derivative pack:** Repacked losslessly from the `nvidia/Qwen4-35B-A3B-NVFP4` safetensors shards into Phonon format v1 (`.phonon`) using `phonon-tool` (`ph convert`): text-only (`model.visual.*` vision tower tensors omitted), 2 MiB-aligned sections with dual BLAKE3 + SHA-256 hashes, and NVFP4 expert scales pre-tiled (`128×4`) for Blackwell tensor cores. No re-quantization or weight fine-tuning was performed.
- **Phonon engine & format spec:** Engine/tooling are MIT; the Phonon format v1 specification is CC-BY-4.0.
