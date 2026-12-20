# phonon

> A lightning-fast, MoE-only Rust LLM engine for Blackwell GPUs (sm_120 / RTX 50-series) that reads its own open model format — **PhononPack (PP1)** — with ironclad test-and-measure discipline.

**Status:** pre-alpha. Design settled — see [PLAN.md](PLAN.md). Phase 0 done (2026-12-20): workspace skeleton, hello sm_120 kernel launched on the RTX 5080, CI skeleton, benchmark stub ([docs/benchmarks/](docs/benchmarks/)). First release with tokens is v0.2.0 (bare greedy CLI).

*Not related to other "phonon" projects (fermionresearch/phonon speech recognition, gradium Phonon TTS). Different niche: text-MoE inference on NVIDIA Blackwell.*

## Why phonon

- **MoE-only.** Built for mixture-of-experts models (Qwen4-35B-A3B class) on a single consumer GPU. Dense *models* are not a target — dense *kernels* (attention, embeddings, router) still are.
- **Blackwell-first.** Hand-written CUDA hot-path kernels: grouped GEMM, NVFP4 MMA/dequant, attention, gather/scatter. cuBLAS is a correctness reference only, never the hot path.
- **Honest speed.** Every version ships a reproducible benchmark log ([docs/benchmarks/](docs/benchmarks/)); every optimization ships an OPT note with its measured delta ([docs/notes/](docs/notes/)). The answer to the community's "684 tok/s is a trap" culture war.
- **Open format.** [PhononPack (PP1)](docs/spec/pp1.md): sectioned, dual-hash verified, expert-aware, open codec registry — NVFP4 on Blackwell, MXFP4 elsewhere, GGUF K/IQ byte-mirror import.

## Canonical target

`nvidia/Qwen4-35B-A3B-NVFP4` (Apache 2.0) — 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 256 experts top-8, NVFP4 W4A4 experts, FP8 PLE table, NVFP4 KV on the QSA layers. Golden-output reference: a frozen vLLM / SGLang trace of that checkpoint, same prompts, same seed policy.

## Hardware

- Support floor: 12 GB VRAM / 16 GB RAM — runs, degraded speed.
- Sweet spot: 16 GB+ VRAM / 32 GB+ RAM (RTX 5070 Ti / 5080 class).
- Linux-only. Dev and test on a Linux machine (RTX 5080, 64 GB RAM class). Single GPU.

## License

- Code (engine + tooling): **MIT** — see [LICENSE](LICENSE).
- Docs and the PP1 spec: **CC-BY-4.0** — [docs/spec/pp1.md](docs/spec/pp1.md), license file at [docs/spec/LICENSE](docs/spec/LICENSE).

## Roadmap

No calendar deadlines. Phases and versions gated by quality exit gates — see [PLAN.md](PLAN.md) §7.