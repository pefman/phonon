---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - nvidia/Qwen4-35B-A3B-NVFP4
pipeline_tag: text-generation
tags:
  - phonon
  - moe
  - nvfp4
  - blackwell
  - qwen4
---

<p align="center">
  <img src="https://raw.githubusercontent.com/pefman/phonon/main/docs/assets/banner.jpg" alt="Phonon" width="920">
</p>

# Qwen4-35B-A3B-NVFP4 — Phonon format v1

A pre-converted **Phonon format v1** (`.phonon`) pack of [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), custom built for the [Phonon](https://github.com/pefman/phonon) inference engine. The pack is laid out for direct, zero-copy loading by Phonon and targets NVIDIA Blackwell GPUs.

## Why this pack

- **A 35B model on a 16 GB card.** Qwen4-35B-A3B is a sparse mixture-of-experts model with about 3B active parameters per token. With Phonon it runs end-to-end on a single 16 GB consumer Blackwell GPU, with up to 128K context.
- **Ready to serve.** Phonon ships an OpenAI-compatible HTTP server, so existing clients and tools work out of the box.
- **No conversion step.** Download one file and start serving. Everything the engine needs is already laid out for the GPU.

## Model details

| | |
|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Quantized source | [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) |
| Architecture | 40 layers (30 Gated DeltaNet, 10 sparse attention), 256 experts with top-8 routing, ~3B active parameters, text-only |
| Precision | NVFP4 (W4A4) experts, BF16 dense weights, FP8 n-gram table; MTP head included with NVFP4 experts |
| File | `qwen4-35b-a3b-nvfp4.phonon` (41.75 GiB) |
| Context | Up to 128K tokens |

## How it was built

The pack is produced by Phonon's own converter (`ph convert`) directly from NVIDIA's NVFP4 safetensors. All weights are copied byte-for-byte from the source checkpoint, except the MTP draft head's routed experts, which are quantized from BF16 to NVFP4 so the whole draft head fits the same fast path. Every section of the file carries both a BLAKE3 and a SHA-256 hash, so the pack can be verified end to end.

## Techniques

- **Expert-major layout.** Each expert is a single contiguous, 4 KiB-aligned blob with its gate and up projections stored side by side, so an expert loads in one read or DMA and gate+up can run as one fused projection.
- **Pre-tiled NVFP4 scales.** Block scales are stored in the 128×4 tiled layout Blackwell tensor cores consume, so nothing is repacked at load time.
- **Hot / warm / cold sections.** Dense weights, experts and the n-gram table live in separately tiered sections, letting the engine automatically place experts across VRAM, pinned host RAM and SSD to fit the machine it runs on.
- **Zero-copy loading.** Sections are 2 MiB-aligned for direct memory mapping.
- **Speculative-decoding ready.** The MTP draft head is included in the pack.
- **Self-describing.** A single file with a versioned header that records every tensor, section and hash.

## Quality

Phonon's output for this pack is validated against a reference run of the source checkpoint in vLLM, with results matching within tight numerical tolerances.

## Download and usage

```bash
# 1. Clone and build Phonon
git clone https://github.com/pefman/phonon.git
cd phonon
cargo build --release

# 2. Download this pack and tokenizer
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon --local-dir qwen4-35b-a3b-nvfp4-v1-phonon

# 3. Start the OpenAI-compatible server (128K context)
./target/release/phonon-server \
  --model qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer qwen4-35b-a3b-nvfp4-v1-phonon \
  --context 131072 --port 8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

## Files

- `qwen4-35b-a3b-nvfp4.phonon` — the model pack
- Tokenizer files from the source model are included.

## Versioning

This pack implements the **Phonon format v1 contract** ([spec](https://github.com/pefman/phonon/blob/main/docs/spec/phonon-format-v1.md)). Any Phonon release that supports format v1 can load it, and the format version is recorded in the file header. Breaking format changes will never land here: they get their own repository (for example `...-v2-phonon`). Rebuilds of the pack within format v1 are published as tags in this repository.

## License and attribution

The model weights are licensed under Apache 2.0. Credit to the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and to [NVIDIA](https://huggingface.co/nvidia) for the NVFP4 quantization. The Phonon engine is MIT-licensed and the Phonon format specification is CC-BY-4.0.

This pack is a repack of NVIDIA's checkpoint, with the MTP routed experts quantized to NVFP4.
