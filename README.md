# phonon

> A lightning-fast, MoE-only Rust LLM engine for Blackwell GPUs (sm_120 / RTX 50-series) that reads its own open model format — **BarePack (BP1)** — with ironclad test-and-measure discipline.

**Status:** pre-alpha. Design settled — see [PLAN.md](PLAN.md). Phase 0 (toolchain + repo foundations) is next.

*Not related to other "phonon" projects (fermionresearch/phonon speech recognition, gradium Phonon TTS). Different niche: text-MoE inference on NVIDIA Blackwell.*

## Why phonon

- **MoE-only.** Built for mixture-of-experts models (Qwen4-35B-A3B class) on a single consumer GPU. Dense *models* are not a target — dense *kernels* (attention, embeddings, router) still are.
- **Blackwell-first.** Hand-written CUDA hot-path kernels: grouped GEMM, NVFP4 MMA/dequant, attention, gather/scatter. cuBLAS is a correctness reference only, never the hot path.
- **Honest speed.** Every version ships a reproducible benchmark log ([docs/benchmarks/](docs/benchmarks/)); every optimization ships an OPT note with its measured delta ([docs/notes/](docs/notes/)). The answer to the community's "684 tok/s is a trap" culture war.
- **Open format.** [BarePack (BP1)](docs/spec/): sectioned, dual-hash verified, expert-aware, open codec registry — NVFP4 on Blackwell, MXFP4 elsewhere, GGUF K/IQ byte-mirror import.

## Canonical target

`nvidia/Qwen4-35B-A3B-NVFP4` (Apache 2.0) — 40 layers, 256 experts top-8, NVFP4 W4A4 experts, FP8 PLE table. Golden-output reference: vLLM / SGLang on the same checkpoint, same prompts, same seed policy.

## Hardware

- Support floor: 12 GB VRAM / 16 GB RAM — runs, degraded speed.
- Sweet spot: 16 GB+ VRAM / 32 GB+ RAM (RTX 5070 Ti / 5080 class).
- Linux-first, WSL2 dev loop, single GPU.

## License

- Code (engine + tooling): **MIT** — see [LICENSE](LICENSE).
- Docs and the BP1 spec: **CC-BY-4.0** (the spec's license file lands with the spec, phase 1).

## Roadmap

No calendar deadlines. Phases and versions gated by quality exit gates — see [PLAN.md](PLAN.md) §7.