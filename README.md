<p align="center">
  <img src="docs/assets/banner.jpg" alt="phonon" width="920">
</p>

<p align="center">
  &nbsp;
  <a href="https://github.com/pefman/phonon/actions/workflows/ci.yml"><img src="https://github.com/pefman/phonon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1f6feb" alt="MIT license"></a>
  &nbsp;
  <a href="docs/spec/phonon-format-v1.md"><img src="https://img.shields.io/badge/format-Phonon%20v1-0b3d91" alt="Phonon format v1"></a>
</p>

# phonon

A MoE-only inference engine for NVIDIA Blackwell, written in Rust, with hand-written CUDA on the hot path and its own open weight format, [Phonon format v1](docs/spec/phonon-format-v1.md) (`.phonon`).

**v1.0.1 (stable).** Runs `nvidia/Qwen4-35B-A3B-NVFP4` end-to-end on a single RTX 5080 (16 GB VRAM) with GPU attention, 3-tier memory auto-sizing, 128K context, CLI REPL, and an OpenAI-compatible HTTP server.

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
./target/release/phonon serve \
  --model qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon \
  --tokenizer qwen4-35b-a3b-nvfp4-v1-phonon \
  --context 131072 --port 8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

## What you can run

Linux. Rust. Everything runs through one program, `phonon`, with the subcommands `serve`, `chat`, `run`, `convert`, `inspect`, `verify` and `card` (`phonon --help`). The converter is host-only. GPU tests need CUDA and an sm_120 card (RTX 50-series).

```bash
cargo build --release

# Convert, inspect, and verify a Phonon format v1 pack (.phonon)
./target/release/phonon convert <source-dir> qwen4-35b-a3b-nvfp4.phonon
./target/release/phonon inspect qwen4-35b-a3b-nvfp4.phonon
./target/release/phonon verify qwen4-35b-a3b-nvfp4.phonon --sample 8
./target/release/phonon card qwen4-35b-a3b-nvfp4.phonon        # quality card (also written by convert)

# Run one-shot generation, interactive REPL, or OpenAI-compatible server (--model is required)
PACK=qwen4-35b-a3b-nvfp4-v1-phonon/qwen4-35b-a3b-nvfp4.phonon
TOK=qwen4-35b-a3b-nvfp4-v1-phonon
./target/release/phonon run --model $PACK --tokenizer $TOK "Explain what a phonon is."
./target/release/phonon chat --model $PACK --tokenizer $TOK --max-tokens 256
./target/release/phonon serve --model $PACK --tokenizer $TOK --port 8080 --context 131072 --thinking on  # or --thinking off / PHONON_THINKING=off
```

The v1 checkpoint is [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (Apache 2.0). Weights are not in this repository. The converted pack is 41.75 GiB and is available ready-made on [Hugging Face](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v1-phonon).

### OpenAI-compatible server (`phonon serve`)

- **Endpoints:** `GET /health`, `GET /v1/models` (reports `context_length` and `max_model_len`), `POST /v1/chat/completions` (JSON and SSE streaming, including `stream_options: {"include_usage": true}`).
- **Thinking on/off:** Set the startup default with `--thinking on|off` (or `PHONON_THINKING=on|off`, default `on`), or override per request via `chat_template_kwargs: {"enable_thinking": false}` (or `reasoning_effort`). Thinking text is returned in `reasoning_content` (and SSE `delta.reasoning_content`), separate from the final answer in `content`.
- **Tool calling:** Supports OpenAI `tools`, `tool_choice`, assistant `tool_calls`, and `role: "tool"` messages (both JSON and streaming) using Qwen4's native chat template and XML tool-call format. Verified end-to-end with `pi` and `opencode` via `./scripts/harness-test.sh`.

## Documentation

- [docs/BUILD.md](docs/BUILD.md): requirements, building, tests, converting a pack, the quality card
- [docs/RUN.md](docs/RUN.md): server and CLI flags, environment overrides, using Phonon with pi and opencode
- [docs/TIERING.md](docs/TIERING.md): the VRAM / RAM / SSD memory policy, overrides, `--calibrate`, the support floor
- [docs/spec/phonon-format-v1.md](docs/spec/phonon-format-v1.md): the Phonon format v1 spec

### Contributing

- [docs/TESTING.md](docs/TESTING.md): the test suite and output checks
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md): running and logging the benchmark suite
- [CHANGELOG.md](CHANGELOG.md): version history

## Design

- **MoE models only.** Dense kernels stay (attention, embeddings, the router, shared experts). Dense models are not a target.
- **Blackwell first.** The MoE and attention hot path is hand-written CUDA for sm_120. Dense prefill GEMMs run on cuBLAS BF16 tensor cores.
- **Measured speed.** Each version appends a benchmark log under [docs/benchmarks/](docs/benchmarks/). Each optimization ships with the delta it actually measured.
- **DFlash 2 speculative decoding, on by default.** On Format v2 packs a small bundled drafter proposes 4 tokens at a time and the model checks them in one pass. Greedy output is identical to normal decoding, and it switches back to one-token decoding when guessing does not pay off. `--dflash off` disables it.
- **One open format at runtime.** The engine reads `.phonon` packs (Phonon format v1) only. Safetensors is an import source. There is no GGUF runtime in v1. The spec is [docs/spec/phonon-format-v1.md](docs/spec/phonon-format-v1.md) (CC-BY-4.0): sectioned, dual-hash (BLAKE3 and SHA-256), expert-aware.

Text only, one GPU, Linux only.

## The checkpoint

40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, NVFP4 W4A4 experts, an FP8 n-gram table, NVFP4 KV on the ten attention layers. Output is validated against a vLLM reference run of this checkpoint.

## Hardware

| Machine | What v1 promises |
|---|---|
| Under 12 GB VRAM | Out of scope. A smaller pack is a later, demand-driven option. |
| 12 GB VRAM, 16 GB RAM | Support floor. It runs, slower. |
| 16 GB VRAM, 32 GB RAM | The mainstream case (RTX 5070 Ti / 5080 class). |
| 16 GB VRAM, 64 GB RAM | Experts and the n-gram table fit in host RAM. |

## Performance

Starting with **v1.2.0**, Phonon reports speed under the new **standard benchmark suite** (exact tokenizer-verified prompt lengths, streaming server latencies, NVFP4 KV cache, greedy decoding; see [docs/BENCHMARKING.md](docs/BENCHMARKING.md)). **v1.0.0** has been backfilled under the new standard as the reference baseline; earlier pre-v1.2.0 logs remain in [docs/benchmarks/](docs/benchmarks/).

| Version | pp512 (tok/s) | tg128 (tok/s) | pp2048 (tok/s) | pp8192 (tok/s) | tg128@d8192 (tok/s) | TTFT 1K p50 (ms) | Full log |
|---|---:|---:|---:|---:|---:|---:|---|
| v1.0.0 | 969.5 | 59.04 | 1,272.7 | 1,000.0 | 55.28 | 759.9 | [v1.0.0-standard](docs/benchmarks/v1.0.0-standard-2026-12-21.md) |

Reference machine: RTX 5080 16 GB, 64 GB DDR4. Results vary with GPU, host memory and prompt length. See [docs/BENCHMARKING.md](docs/BENCHMARKING.md) to measure your own system and [CHANGELOG.md](CHANGELOG.md) for version history.

Later, and only if someone needs them: speculative decoding, a slim pack, the vision tower, multi-GPU.

## License

Engine and tooling are [MIT](LICENSE). Docs and the Phonon format v1 spec are [CC-BY-4.0](docs/spec/LICENSE).

---

*Not the speech projects that share this name. phonon is text mixture-of-experts inference on NVIDIA Blackwell.*
