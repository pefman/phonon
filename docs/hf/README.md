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

Pre-converted **Phonon format v1** (`.phonon`) weight pack of [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) — NVIDIA Model Optimizer NVFP4 quantization of Alibaba [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (including Qwen 2026-12-07 updated MTP weights via NVIDIA commit `00b1f612`) — ready for zero-copy inference with [Phonon](https://github.com/pefman/phonon) on NVIDIA Blackwell (`sm_120`, RTX 50-series) GPUs.

## Pack details

| Field | Value |
|---|---|
| File | `qwen4-35b-a3b-nvfp4.phonon` |
| Format | **Phonon format v1** ([spec](https://github.com/pefman/phonon/blob/main/docs/spec/phonon-format-v1.md), CC-BY-4.0) |
| Header magic / version | `PHONONPKG1` / `version = 1` (preheader + canonical JSON header) |
| Size | `44,828,393,472` bytes (`41.75 GiB`) |
| `pack_id` (BLAKE3-128) | `6342731e481059096153bddb4c1b53cc` |
| Architecture | 40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, text-only |
| Contents | 62,496 tensor records, 10,240 main experts, 4 sections (`dense` 5.26 GiB, `experts` 16.88 GiB, `mtp` 533.70 MiB, `ngram` 19.07 GiB) |
| Precision | W4A4 NVFP4 routed experts (`128×4` tiled E4M3 scales, contiguous gate\|up per 4 KiB-aligned expert blob), FP8 E4M3 n-gram PLE table, BF16 dense layers, NVFP4 MTP routed experts + BF16 MTP dense/attention |
| Tokenizer | Included in this repo (`tokenizer.json`, `tokenizer_config.json`, `tiktoken.model`, `tokenization_qwen4.py`, `generation_config.json`, `chat_template.jinja`, `merges.txt`, `vocab.json`) |
| Integrity | Per-section dual hashes (BLAKE3 + SHA-256), 2 MiB section alignment |

**MTP quantization note:** The 29 dense/norm/attention/shared-expert MTP tensors are verbatim BF16 from `nvidia/Qwen4-35B-A3B-NVFP4` (`00b1f612`, synced with Qwen 2026-12-07 MTP weights). The two MTP routed-expert tensors (`mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}`) are quantized to `NVFP4_PLANES` (codec 256, ModelOpt amax-based block scaling), shrinking the `mtp` section from `1,637.70 MiB` to `533.70 MiB` (saving `1.08 GiB`). This quantization is lossy for the draft head only; the target model verifies every drafted token.

**Versioning contract:** This repository (`pefman/qwen4-35b-a3b-nvfp4-v1-phonon`) holds **format v1** packs only. Future breaking format changes will live in their own repository (e.g. `...-v2-phonon`). Re-quantizations or pack rebuilds within format v1 are published as git tags in this repository while the filename stays `qwen4-35b-a3b-nvfp4.phonon`.

## Download

Download the pack and tokenizer files together:

```bash
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon --local-dir models/qwen4-35b-a3b-nvfp4
```

Verify integrity and scale tiling locally with `ph`:

```bash
./target/release/ph inspect models/qwen4-35b-a3b-nvfp4/qwen4-35b-a3b-nvfp4.phonon
./target/release/ph verify models/qwen4-35b-a3b-nvfp4/qwen4-35b-a3b-nvfp4.phonon --sample 8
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
  --model models/qwen4-35b-a3b-nvfp4/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer models/qwen4-35b-a3b-nvfp4 \
  run "Explain what a phonon is."

# Interactive REPL with optional startup calibration (~3 s startup for higher decode speed)
./target/release/phonon \
  --model models/qwen4-35b-a3b-nvfp4/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer models/qwen4-35b-a3b-nvfp4 \
  --calibrate --max-tokens 256
```

### OpenAI-compatible HTTP server (port 8080)

```bash
# Default 8K context (use --context 131072 for 128K context; ~720 MiB NVFP4 KV cache in VRAM)
./target/release/phonon-server \
  --model models/qwen4-35b-a3b-nvfp4/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer models/qwen4-35b-a3b-nvfp4 \
  --host 127.0.0.1 \
  --port 8080 \
  --context 8192
```

Endpoints:
- `GET http://127.0.0.1:8080/health` (reports active `context` limit)
- `GET http://127.0.0.1:8080/v1/models` (includes `context_length` and `max_model_len`)
- `POST http://127.0.0.1:8080/v1/chat/completions` (JSON and SSE streaming)

## Benchmarks (Phonon v0.5.0 / v0.5.1)

Measured on the Phonon dev box (`dev-machine`: NVIDIA RTX 5080 16 GB, Intel i7-14700K, 62 GiB RAM, Linux, `--kv-cache nvfp4`), median of 5 timed runs after 3 warmups on the fixed 3-prompt golden set ([v0.5.0 log](https://github.com/pefman/phonon/blob/main/docs/benchmarks/v0.5.0-e35f531.md), [v0.5.1 layout log](https://github.com/pefman/phonon/blob/main/docs/benchmarks/v0.5.1-layout.md)):

| Configuration | Prefill (tok/s) | Decode (tok/s, batch 1) | TTFT | Load -> first token |
|---|---:|---:|---:|---:|
| RTX 5080 16 GB (default, v0.5.1 pack) | 57.10 | 24.12 | 158 ms | 7.4 s |
| RTX 5080 16 GB (default, v0.5.0) | 58.18 | 24.47 | 155 ms | 6.4 s |
| RTX 5080 16 GB (`--calibrate`, v0.5.0) | 68.93 | 26.67 | 131 ms | 9.6 s |
| Simulated 12 GB VRAM / 16 GB RAM floor* | 24.34 | 8.86 | 370 ms | 5.7 s |

Longer contexts on RTX 5080 16 GB (v0.5.0):
- **~2K mid-chat prompt (2,183 tok):** `86.28 tok/s` prefill, `20.26 tok/s` decode
- **~8K long-context prompt (7,900 tok):** `74.16 tok/s` prefill, `14.30 tok/s` decode
- **128K context (`--context 131072`):** fits in `720 MiB` VRAM NVFP4 KV cache without OOM

*The 12 GB / 16 GB floor was simulated on the RTX 5080 via `--max-vram 12G --max-ram 16G`; physical 12 GB / 16 GB hardware has not been tested.*

**Hardware note:** The dev box uses standard DDR4 host RAM, so startup load times (`cudaMallocHost` pinning/packing of ~8.7 GiB of RAM-tier experts) and RAM-tier throughput numbers above are likely pessimistic compared to dual-channel systems.

## Golden-gate fidelity

This pack passes all 8 hard numerical and behavioral gates in [docs/TESTING.md](https://github.com/pefman/phonon/blob/main/docs/TESTING.md) against a frozen vLLM (`0.36.0rc1.dev461`) reference capture of `nvidia/Qwen4-35B-A3B-NVFP4`, bit-identical to v0.5.0:

- **G1a–G1e (isolated single-layer checks):** `embed` exact (`0.00000`), `ple_kv_proj` (`0.00181`), `hc_mix + router` (`0.00176`), `L0 GDN` (`0.00491`), `L0 W4A4 MoE + L1 PLE` (`0.01435`), and `L2-MLP + L3-QSA` (`0.01711`) all within hard tolerances.
- **G2 (free-running greedy):** vLLM `check_logprobs_close` mutual top-5 containment + exact prefix `17/64`, `20/64`, `64/64` (limit >= 10).
- **G3 (shared-context logprobs):** rank-1 `|delta|` mean `0.05063` nats (limit <= 0.15), max `0.46819` nats (limit <= 0.75).
- **G4 (early-layer router logits):** L00 `0.03667`, L01 `0.06072` (limit <= 0.10).
- **Bit-identical across memory tiers:** default VRAM/RAM tiering, `--calibrate`, and simulated 12 GB / 16 GB SSD tiering produce bit-identical outputs.

## License & Attribution

- **Model weights:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), inherited from the upstream models.
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Qwen (Apache 2.0).
- **Quantized source checkpoint:** [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) quantized by NVIDIA using [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (Apache 2.0).
- **Changes made in this derivative pack:** Repacked from `nvidia/Qwen4-35B-A3B-NVFP4` (`00b1f612`) into Phonon format v1 (`.phonon`) using `ph convert`: text-only (`model.visual.*` omitted), 2 MiB-aligned sections with dual BLAKE3 + SHA-256 hashes, NVFP4 main expert scales pre-tiled (`128×4`) with contiguous gate|up expert layout (4 KiB aligned), and the two MTP routed-expert tensors quantized from BF16 to `NVFP4_PLANES` (lossy for the draft head only). All main model weights are lossless copies of the NVIDIA NVFP4 checkpoint.
- **Phonon engine & format spec:** Engine/tooling are MIT; the Phonon format v1 specification is CC-BY-4.0.
