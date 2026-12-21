<p align="center">
  <img src="docs/assets/banner.jpg" alt="phonon" width="920">
</p>

<p align="center">
  <a href="https://github.com/pefman/phonon/actions/workflows/ci.yml"><img src="https://github.com/pefman/phonon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1f6feb" alt="MIT license"></a>
  &nbsp;
  <a href="docs/spec/phonon-format-v1.md"><img src="https://img.shields.io/badge/format-Phonon%20v1-0b3d91" alt="Phonon format v1"></a>
</p>

# phonon

A MoE-only inference engine for NVIDIA Blackwell, written in Rust, with hand-written CUDA on the hot path and its own open weight format, [Phonon format v1](docs/spec/phonon-format-v1.md) (`.phonon`).

**v1.0.0 (stable).** Runs `nvidia/Qwen4-35B-A3B-NVFP4` end-to-end on a single RTX 5080 (16 GB VRAM) with GPU attention, 3-tier memory auto-sizing, 128K context, CLI REPL, and an OpenAI-compatible HTTP server.

## Quick start

Grab the ready-made pack from Hugging Face ([model card](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v1-phonon)) instead of converting it yourself:

```bash
# 1. Clone and build Phonon
git clone https://github.com/pefman/phonon.git
cd phonon
cargo build --release

# 2. Download the pack (~42 GiB) and tokenizer
hf download pefman/qwen4-35b-a3b-nvfp4-v1-phonon --local-dir qwen4-35b-a3b-nvfp4-v1-phonon

# 3. Start the OpenAI-compatible server (128K context)
./target/release/phonon-server \
  --model qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer qwen4-35b-a3b-nvfp4-v1-phonon \
  --context 131072 --port 8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

## What you can run

Linux. Rust. The converter is host-only. GPU tests need CUDA and an sm_120 card (RTX 50-series).

```bash
cargo build --release

# Convert, inspect, and verify a Phonon format v1 pack (.phonon)
./target/release/ph convert <source-dir> qwen4-35b-a3b-nvfp4.phonon
./target/release/ph inspect qwen4-35b-a3b-nvfp4.phonon
./target/release/ph verify qwen4-35b-a3b-nvfp4.phonon --sample 8
./target/release/ph card qwen4-35b-a3b-nvfp4.phonon        # quality card (also written by convert)

# Run one-shot generation, interactive REPL, or OpenAI-compatible server (--model is required)
./target/release/phonon --model models/packs/qwen4-35b-a3b-nvfp4.phonon run "Explain what a phonon is."
./target/release/phonon --model models/packs/qwen4-35b-a3b-nvfp4.phonon --max-tokens 256
./target/release/phonon-server --model models/packs/qwen4-35b-a3b-nvfp4.phonon --port 8080 --context 131072 --thinking on  # or --thinking off / PHONON_THINKING=off
```

The v1 checkpoint is [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (Apache 2.0). Weights are not in this repository. A full conversion of that checkpoint finished in 89 s and wrote a 42.83 GiB pack (`docs/benchmarks/v0.1.0-ca0c9b1.md`). Two runs were byte-identical.

### OpenAI-compatible server (`phonon-server`)

- **Endpoints:** `GET /health`, `GET /v1/models` (reports `context_length` and `max_model_len`), `POST /v1/chat/completions` (JSON and SSE streaming, including `stream_options: {"include_usage": true}`).
- **Thinking on/off:** Set the startup default with `--thinking on|off` (or `PHONON_THINKING=on|off`, default `on`), or override per request via `chat_template_kwargs: {"enable_thinking": false}` (or `reasoning_effort`). Thinking text is returned in `reasoning_content` (and SSE `delta.reasoning_content`), separate from the final answer in `content`.
- **Tool calling:** Supports OpenAI `tools`, `tool_choice`, assistant `tool_calls`, and `role: "tool"` messages (both JSON and streaming) using Qwen4's native chat template and XML tool-call format. Verified end-to-end with `pi` and `opencode` via `./scripts/harness-test.sh`.

## Documentation

- [docs/BUILD.md](docs/BUILD.md): requirements, building, tests, converting a pack, the quality card
- [docs/RUN.md](docs/RUN.md): server and CLI flags, environment overrides, using Phonon with pi and opencode
- [docs/TIERING.md](docs/TIERING.md): the VRAM / RAM / SSD memory policy, overrides, `--calibrate`, the support floor
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md): running and logging the benchmark suite
- [docs/TESTING.md](docs/TESTING.md): the test gate and golden-output suite
- [docs/spec/phonon-format-v1.md](docs/spec/phonon-format-v1.md): the Phonon format v1 spec

## Design

- **MoE models only.** Dense kernels stay (attention, embeddings, the router, shared experts). Dense models are not a target.
- **Blackwell first.** Hot-path kernels are hand-written CUDA for sm_120. cuBLAS is a correctness reference, never the hot path.
- **Measured speed.** Each version appends a benchmark log under [docs/benchmarks/](docs/benchmarks/). Each optimization ships with the delta it actually measured. Nothing is fast until that file says so.
- **One open format at runtime.** The engine reads `.phonon` packs (Phonon format v1; legacy `.pp1` accepted with a deprecation warning) only. Safetensors is an import source. There is no GGUF runtime in v1. The spec is [docs/spec/phonon-format-v1.md](docs/spec/phonon-format-v1.md) (CC-BY-4.0): sectioned, dual-hash (BLAKE3 and SHA-256), expert-aware.

Text only, one GPU, Linux only. A version ships when its exit gate passes. There is no calendar. The full record is [PLAN.md](PLAN.md).

## The checkpoint

40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, NVFP4 W4A4 experts, an FP8 n-gram table, NVFP4 KV on the ten attention layers. Correctness for tokens will be a frozen vLLM trace of this checkpoint, already checked in under [tests/golden/](tests/golden/README.md).

## Hardware

| Machine | What v1 promises |
|---|---|
| Under 12 GB VRAM | Out of scope. A smaller pack is a later, demand-driven option. |
| 12 GB VRAM, 16 GB RAM | Support floor. It runs, slower. |
| 16 GB VRAM, 32 GB RAM | The mainstream case (RTX 5070 Ti / 5080 class). |
| 16 GB VRAM, 64 GB RAM | Experts and the n-gram table fit in host RAM. This is the test machine (RTX 5080, i7-14700K, 64 GB RAM). |

## Roadmap

| Version | Exit gate | Status | Prefill tok/s | Decode tok/s (batch 1) | TTFT | Hardware | Benchmark |
|---|---|---|---|---|---|---|---|
| **v0.1.0** | Pack on disk. Done. | Done | — | — | — | n/a (no engine) | [v0.1.0-ca0c9b1](docs/benchmarks/v0.1.0-ca0c9b1.md) (import 89 s, pack only) |
| **v0.2.0** | Greedy tokens on one Blackwell GPU, matched to the frozen trace. Allowed to be slow. | Done | 3.70 | 3.25 | 2430 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.2.0-f7d3997](docs/benchmarks/v0.2.0-f7d3997.md) |
| **v0.3.0** | Hand-written NVFP4 grouped GEMM, same numerics, with a measured delta. | Done | 14.14 | 6.93 | 637 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.3.0-1f2dc99](docs/benchmarks/v0.3.0-1f2dc99.md) ([OPT-1](docs/notes/OPT-1-nvfp4-grouped-gemm.md)) |
| **v0.4.0** | Memory tiering so smaller machines run. | Done | 38.58 | 16.30 | 233 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.4.0-690802c](docs/benchmarks/v0.4.0-690802c.md) ([OPT-2](docs/notes/OPT-2-memory-tiering.md)) |
| **v0.5.0** | OpenAI-compatible chat completions, 128K context, GPU attention. | Done | 58.18 | 24.47 | 155 ms | RTX 5080 16 GB, `--kv nvfp4` | [v0.5.0-e35f531](docs/benchmarks/v0.5.0-e35f531.md) ([OPT-3](docs/notes/OPT-3-gpu-attention.md)) |
| **v0.5.1** | Contiguous gate\|up expert layout & NVFP4 MTP routed experts (41.75 GiB pack). | Done | 57.10 | 24.12 | 158 ms | RTX 5080 16 GB, `--kv-cache nvfp4` | [v0.5.1-layout](docs/benchmarks/v0.5.1-layout.md) ([OPT-4](docs/notes/OPT-4-pack-layout-mtp-nvfp4.md)) |
| **v0.6.0** | GPU activation chaining, tensor-core prefill, Flash-GQA, per-layer LRU VRAM cache & CUDA graphs. | Done | 143.06 (1,344 @ 2K) | 55.70 (62.3 @ 8K) | 63 ms | RTX 5080 16 GB, `--kv-cache nvfp4` | [v0.6.0-26cbf7d](docs/benchmarks/v0.6.0-26cbf7d.md) ([OPT-5](docs/notes/OPT-5-gpu-chaining.md)) |
| **v1.0.0** | Stable: support floor documented, OpenAI-compatible server passes the pi and opencode harnesses, complete docs, quality card from the pack builder. | Done | 143.06 (1,344 @ 2K) | 55.70 (62.3 @ 8K) | 63 ms | RTX 5080 16 GB, `--kv-cache nvfp4` (no engine change since v0.6.0; v0.6.0 medians) | [v0.6.0-26cbf7d](docs/benchmarks/v0.6.0-26cbf7d.md) |

Speeds are the median of 5 timed runs (after 3 warmups) on the fixed prompt set, per [docs/TESTING.md](docs/TESTING.md) §5. TTFT is the mean across the 3 prompts. Rows are append-only. In the v0.3.0 benchmark, the §6 mid-chat and long-context results are **reduced size (approved by Peter 2026-12-21)**: mid-chat ran at 293 prompt tokens instead of ~2K and long-context at 620 instead of ~8K (commit 1f2dc99), because GDN/QSA attention still runs single-threaded on the CPU and the full-size prompts were impractically slow. The full ~2K / ~8K prompts returned in v0.5.0 once GDN/QSA attention moved to the GPU. The reduced-size v0.3.0/v0.4.0 mid-chat and long-context rows are not comparable to the full-size v0.5.0+ §6 results. The table numbers above (3 golden prompts) are unaffected.

**Hardware note:** All speeds above were measured on an RTX 5080 16 GB with an i7-14700K and 64 GB RAM. Load times and RAM-tier throughput depend on host memory bandwidth and will vary between systems.

Later, and only if someone needs them: speculative decoding, a slim pack, the vision tower, multi-GPU.

## License

Engine and tooling are [MIT](LICENSE). Docs and the Phonon format v1 spec are [CC-BY-4.0](docs/spec/LICENSE).

---

*Not the speech projects that share this name. phonon is text mixture-of-experts inference on NVIDIA Blackwell.*
