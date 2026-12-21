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

## Model details

| | |
|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Quantized source | [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) |
| Architecture | 40 layers (30 Gated DeltaNet, 10 sparse attention), 256 experts with top-8 routing, ~3B active parameters, text-only |
| Precision | NVFP4 (W4A4) experts, BF16 dense weights, FP8 n-gram table; MTP head included with NVFP4 experts |
| File | `qwen4-35b-a3b-nvfp4.phonon` (41.75 GiB) |
| Context | Up to 128K tokens |

## Download and usage

```bash
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon --local-dir qwen4-35b-a3b-nvfp4-v1-phonon
```

Build Phonon from [GitHub](https://github.com/pefman/phonon), then start the OpenAI-compatible server:

```bash
phonon-server --model qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon --port 8080 --context 131072
```

## Files

- `qwen4-35b-a3b-nvfp4.phonon` — the model pack
- Tokenizer files from the source model are included.

## Versioning

There is one repository per Phonon format version. Rebuilds of the pack within a format version are published as tags.

## License and attribution

The model weights are licensed under Apache 2.0. Credit to the [Qwen team](https://huggingface.co/Qwen) for Qwen4-35B-A3B and to [NVIDIA](https://huggingface.co/nvidia) for the NVFP4 quantization. The Phonon engine is MIT-licensed and the Phonon format specification is CC-BY-4.0.

This pack is a repack of NVIDIA's checkpoint, with the MTP routed experts quantized to NVFP4.
