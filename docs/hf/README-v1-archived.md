---
license: apache-2.0
base_model: nvidia/Qwen4-35B-A3B-NVFP4
base_model_relation: quantized
library_name: phonon
language:
  - en
new_version: pefman/qwen4-35b-a3b-nvfp4-v2-phonon
pipeline_tag: text-generation
tags:
  - phonon
  - moe
  - nvfp4
  - blackwell
  - qwen4
  - archived
---

# Qwen4-35B-A3B-NVFP4 — Phonon format v1 (archived)

> **This pack is superseded.** Use **[pefman/qwen4-35b-a3b-nvfp4-v2-phonon](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v2-phonon)** with Phonon 2.0.0 or later. The format v2 pack is smaller (31.27 GiB vs 41.75 GiB) and includes the DFlash 2 speculative-decoding drafter.

This repository holds the **Phonon format v1** (§.phonon§) pack of [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (based on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)), custom built for the [Phonon](https://github.com/pefman/phonon) inference engine. It is kept online, unchanged, so existing links and downloads keep working. It receives no further updates.

## Using this pack

The format v1 pack works with [Phonon v1.0.0](https://github.com/pefman/phonon/releases/tag/v1.0.0). Phonon 2.0.0 and later are built and tested for format v2; download the v2 pack instead.

```bash
git clone --branch v1.0.0 https://github.com/pefman/phonon.git
cd phonon
cargo build --release
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon --local-dir qwen4-35b-a3b-nvfp4-v1-phonon
./target/release/phonon serve \
  --model qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer qwen4-35b-a3b-nvfp4-v1-phonon \
  --context 131072 --port 8080
```

## Files

| File | Size |
|---|---|
| `qwen4-35b-a3b-nvfp4.phonon` | 41.75 GiB |
| [quality card](quality-card.md) ([JSON](quality-card.json)) | section hashes (BLAKE3 + SHA-256) and verification results |

## License

The model weights follow the base model's Apache-2.0 license. The Phonon engine is MIT licensed; see the [Phonon repository](https://github.com/pefman/phonon).
