<p align="center">
  <img src="docs/assets/banner.jpg" alt="phonon" width="920">
</p>

<p align="center">
  <a href="https://github.com/pefman/phonon/actions/workflows/ci.yml"><img src="https://github.com/pefman/phonon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1f6feb" alt="MIT license"></a>
  &nbsp;
  <a href="docs/spec/pp1.md"><img src="https://img.shields.io/badge/format-PhononPack%20PP1-0b3d91" alt="PhononPack PP1"></a>
</p>

# phonon

A MoE-only inference engine for NVIDIA Blackwell, written in Rust, with hand-written CUDA on the hot path and its own open weight format, [PhononPack (PP1)](docs/spec/pp1.md).

**Pre-alpha.** [v0.1.0](docs/benchmarks/v0.1.0-ca0c9b1.md) is a verified pack on disk. `ph` converts, inspects, and verifies it. The first tokens are v0.2.0. There is no chat server yet, and no speed number to quote.

## What you can run

Linux. Rust. The converter is host-only. GPU tests need CUDA and an sm_120 card (RTX 50-series).

```bash
cargo build -p phonon-tool --release
./target/release/ph convert <source-dir> out.pp1
./target/release/ph inspect out.pp1
./target/release/ph verify out.pp1 --sample 8
```

The v1 checkpoint is [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (Apache 2.0). Weights are not in this repository. A full conversion of that checkpoint finished in 89 s and wrote a 42.83 GiB pack (`docs/benchmarks/v0.1.0-ca0c9b1.md`). Two runs were byte-identical.

## Design

- **MoE models only.** Dense kernels stay (attention, embeddings, the router, shared experts). Dense models are not a target.
- **Blackwell first.** Hot-path kernels are hand-written CUDA for sm_120. cuBLAS is a correctness reference, never the hot path.
- **Measured speed.** Each version appends a benchmark log under [docs/benchmarks/](docs/benchmarks/). Each optimization ships with the delta it actually measured. Nothing is fast until that file says so.
- **One open format at runtime.** The engine reads PhononPack only. Safetensors is an import source. There is no GGUF runtime in v1. The spec is [docs/spec/pp1.md](docs/spec/pp1.md) (CC-BY-4.0): sectioned, dual-hash (BLAKE3 and SHA-256), expert-aware.

Text only, one GPU, Linux only. A version ships when its exit gate passes. There is no calendar. The full record is [PLAN.md](PLAN.md).

## The checkpoint

40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, NVFP4 W4A4 experts, an FP8 n-gram table, NVFP4 KV on the ten attention layers. Correctness for tokens will be a frozen vLLM trace of this checkpoint, already checked in under [tests/golden/](tests/golden/README.md).

## Hardware

| Machine | What v1 promises |
|---|---|
| Under 12 GB VRAM | Out of scope. A smaller pack is a later, demand-driven option. |
| 12 GB VRAM, 16 GB RAM | Support floor. It runs, slower. |
| 16 GB VRAM, 32 GB RAM | The mainstream case (RTX 5070 Ti / 5080 class). |
| 16 GB VRAM, 64 GB RAM | Experts and the n-gram table fit in host RAM. This is the dev and test machine (RTX 5080). |

## Roadmap

| Version | Exit gate | Status | Prefill tok/s | Decode tok/s (batch 1) | TTFT | Hardware | Benchmark |
|---|---|---|---|---|---|---|---|
| **v0.1.0** | Pack on disk. Done. | Done | — | — | — | n/a (no engine) | [v0.1.0-ca0c9b1](docs/benchmarks/v0.1.0-ca0c9b1.md) (import 89 s, pack only) |
| **v0.2.0** | Greedy tokens on one Blackwell GPU, matched to the frozen trace. Allowed to be slow. | Done | 3.70 | 3.25 | 2430 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.2.0-f7d3997](docs/benchmarks/v0.2.0-f7d3997.md) |
| **v0.3.0** | Hand-written NVFP4 grouped GEMM, same numerics, with a measured delta. | Done | 14.14 | 6.93 | 637 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.3.0-1f2dc99](docs/benchmarks/v0.3.0-1f2dc99.md) ([OPT-1](docs/notes/OPT-1-nvfp4-grouped-gemm.md)) |
| **v0.4.0** | Memory tiering so smaller machines run. | Done | 38.58 | 16.30 | 233 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.4.0-690802c](docs/benchmarks/v0.4.0-690802c.md) ([OPT-2](docs/notes/OPT-2-memory-tiering.md)) |
| **v0.5.0** | OpenAI-compatible chat completions, 128K context, GPU attention. | Done | 58.18 | 24.47 | 155 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.5.0-e35f531](docs/benchmarks/v0.5.0-e35f531.md) ([OPT-3](docs/notes/OPT-3-gpu-attention.md)) |
| v1.0.0 | Anthropic-compatible messages and an MCP server. | — | — | — | — | — | — |

Speeds are the median of 5 timed runs (after 3 warmups) on the fixed prompt set, per [docs/TESTING.md](docs/TESTING.md) §5. TTFT is the mean across the 3 prompts. Rows are append-only. In the v0.3.0 benchmark, the §6 mid-chat and long-context results are **reduced size (approved by Peter 2026-12-21)**: mid-chat ran at 293 prompt tokens instead of ~2K and long-context at 620 instead of ~8K (commit 1f2dc99), because GDN/QSA attention still runs single-threaded on the CPU and the full-size prompts were impractically slow. The full ~2K / ~8K prompts returned in v0.5.0 once GDN/QSA attention moved to the GPU. The reduced-size v0.3.0/v0.4.0 mid-chat and long-context rows are not comparable to the full-size v0.5.0+ §6 results. The table numbers above (3 golden prompts) are unaffected.

Later, and only if someone needs them: speculative decoding, a slim pack, the vision tower, multi-GPU.

## License

Engine and tooling are [MIT](LICENSE). Docs and the PP1 spec are [CC-BY-4.0](docs/spec/LICENSE).

---

*Not the speech projects that share this name. phonon is text mixture-of-experts inference on NVIDIA Blackwell.*
