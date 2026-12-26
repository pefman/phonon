<p align="center">
  <img src="docs/assets/banner.jpg" alt="phonon" width="920">
</p>

<p align="center">
  &nbsp;
  <a href="https://github.com/pefman/phonon/actions/workflows/ci.yml"><img src="https://github.com/pefman/phonon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1f6feb" alt="MIT license"></a>
  &nbsp;
  <a href="docs/spec/phonon-format-v2.md"><img src="https://img.shields.io/badge/format-Phonon%20v2-0b3d91" alt="Phonon format v2"></a>
</p>

# phonon

A MoE-only inference engine for NVIDIA Blackwell, written in Rust, with hand-written CUDA on the hot path and its own open weight format, [Phonon format v2](docs/spec/phonon-format-v2.md) (`.phonon`).

**v2.3.0 (stable).** Runs `nvidia/Qwen4-35B-A3B-NVFP4` end-to-end on a single 16 GB Blackwell GPU (RTX 5080 class) from a 31 GiB compact pack, with DFlash 2 speculative decoding, continuous batching, GPU attention, 3-tier memory auto-sizing, 128K context, CLI REPL, and an OpenAI-compatible HTTP server.

## Quick start

Grab the ready-made Format v3 pack from Hugging Face ([model card](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v3-phonon)) instead of converting it yourself:

```bash
# 1. Clone and build Phonon (installs ./bin/phonon)
git clone https://github.com/pefman/phonon.git
cd phonon
cargo install --path phonon-cli --root .

# 2. Download the pack (~31 GiB) and tokenizer
hf download pefman/qwen4-35b-a3b-nvfp4-v3-phonon --local-dir qwen4-35b-a3b-nvfp4-v3-phonon

# 3. Start the OpenAI-compatible server (128K context)
./bin/phonon serve \
  --model qwen4-35b-a3b-nvfp4-v3-phonon/qwen4-35b-a3b-nvfp4-v3.phonon \
  --context 131072 --port 8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

The Format v3 pack carries the expert hotness profile inside the pack; see [docs/spec/phonon-format-v3.md](docs/spec/phonon-format-v3.md). Phonon 2.3.0 also reads Format v2 and Format v1 packs. The [Format v2 pack](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v2-phonon) still works with Phonon 2.3.0 and is the one to use with Phonon versions before 2.3.0, which cannot read Format v3.

## What you can run

Linux. Rust. Everything runs through one program, `phonon`, with the subcommands `serve`, `chat`, `run`, `convert`, `repack`, `inspect`, `verify` and `card` (`phonon --help`). The converter is host-only. GPU tests need CUDA and an sm_120 card (RTX 50-series).

```bash
cargo install --path phonon-cli --root .

# Convert, inspect, and verify a Phonon format v2 pack (.phonon)
./bin/phonon convert <source-dir> qwen4-35b-a3b-nvfp4-v2.phonon --profile compact --drafter <drafter-dir>
./bin/phonon inspect qwen4-35b-a3b-nvfp4-v2.phonon
./bin/phonon verify qwen4-35b-a3b-nvfp4-v2.phonon --sample 8
./bin/phonon card qwen4-35b-a3b-nvfp4-v2.phonon        # quality card (also written by convert)

# Repack an existing v2 pack to Format v3 with an embedded expert hotness profile (byte-for-byte section copy)
./bin/phonon repack qwen4-35b-a3b-nvfp4-v2.phonon qwen4-35b-a3b-nvfp4-v3.phonon --to v3 --expert-profile <profile.json>

# Run one-shot generation, interactive REPL, or OpenAI-compatible server (--model is required;
# --tokenizer defaults to the pack's directory and is only needed if tokenizer.json lives elsewhere)
PACK=qwen4-35b-a3b-nvfp4-v3-phonon/qwen4-35b-a3b-nvfp4-v3.phonon
./bin/phonon run --model $PACK "Explain what a phonon is."
./bin/phonon chat --model $PACK --max-tokens 256
./bin/phonon serve --model $PACK --port 8080 --context 131072 --thinking on  # or --thinking off / PHONON_THINKING=off
```

The source checkpoint is [`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (Apache 2.0). Weights are not in this repository. The converted format v3 pack is 31.27 GiB (including the DFlash 2 drafter and the embedded expert hotness profile) and is available ready-made on [Hugging Face](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v3-phonon); the [format v2 pack](https://huggingface.co/pefman/qwen4-35b-a3b-nvfp4-v2-phonon) remains available for Phonon versions before 2.3.0.

### OpenAI-compatible server (`phonon serve`)

- **Endpoints:** `GET /health`, `GET /v1/models` (reports `context_length` and `max_model_len`), `POST /v1/chat/completions` (JSON and SSE streaming, including `stream_options: {"include_usage": true}`). Also `POST /v1/completions`, `POST /v1/responses` (stateless), `POST /tokenize`, `POST /detokenize` and `GET /metrics` (Prometheus). Optional API key (`--api-key`) and CORS (`--cors-origins`); set an API key when binding to `0.0.0.0`. See [docs/RUN.md](docs/RUN.md).
- **Thinking on/off:** Set the startup default with `--thinking on|off` (or `PHONON_THINKING=on|off`, default `on`), or override per request via `chat_template_kwargs: {"enable_thinking": false}` (or `reasoning_effort`). Thinking text is returned in `reasoning_content` (and SSE `delta.reasoning_content`), separate from the final answer in `content`.
- **Tool calling:** Supports OpenAI `tools`, `tool_choice`, assistant `tool_calls`, and `role: "tool"` messages (both JSON and streaming) using Qwen4's native chat template and XML tool-call format. Verified end-to-end with `pi` and `opencode` via `./scripts/harness-test.sh`.

## Documentation

- [docs/BUILD.md](docs/BUILD.md): requirements, building, tests, converting a pack, the quality card
- [docs/RUN.md](docs/RUN.md): server and CLI flags, environment overrides, using Phonon with pi and opencode
- [docs/TIERING.md](docs/TIERING.md): the VRAM / RAM / SSD memory policy, overrides, `--calibrate`, the support floor
- [docs/spec/phonon-format-v3.md](docs/spec/phonon-format-v3.md): the Phonon format v3 spec (embedded expert hotness profile)
- [docs/spec/phonon-format-v2.md](docs/spec/phonon-format-v2.md): the Phonon format v2 spec
- [docs/spec/phonon-format-v1.md](docs/spec/phonon-format-v1.md): the Phonon format v1 spec (retired)

### Contributing

- [docs/TESTING.md](docs/TESTING.md): the test suite and output checks
- [CONTRIBUTING.md](CONTRIBUTING.md): submitting community benchmarks and code contributions
- [benchmarks/community/README.md](benchmarks/community/README.md): community benchmark table across GPUs
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md): running and logging the benchmark suite
- [CHANGELOG.md](CHANGELOG.md): version history

## Design

- **MoE models only.** Dense kernels stay (attention, embeddings, the router, shared experts). Dense models are not a target.
- **Blackwell first.** The MoE and attention hot path is hand-written CUDA for sm_120. Dense prefill GEMMs run as INT8 W8A8 on Blackwell tensor cores (cuBLASLt).
- **Measured speed.** Each version appends a benchmark log under [docs/benchmarks/](docs/benchmarks/). Each optimization ships with the delta it actually measured.
- **DFlash 2 speculative decoding, on by default.** On Format v2 packs a small bundled drafter proposes 4 tokens at a time and the model checks them in one pass. Greedy output is identical to normal decoding, and it switches back to one-token decoding when guessing does not pay off. `--dflash off` disables it.
- **Prompt-prefix caching, fast mode on by default.** Consecutive turns that share a prompt prefix restore the saved recurrent and KV state from pinned host RAM and prefill only the newly added tokens. `--prefix-cache fast` (default) snapshots at chunk boundaries, prompt ends, and after replies for minimum follow-up TTFT; `--prefix-cache exact` restricts restores to chunk boundaries for bit-identical cold parity; `--prefix-cache off` disables it. The cache is shared by all concurrent requests, so it also works with `--max-running` above 1: requests that share a prompt prefix, such as the same system prompt, reuse it even when they run at the same time.
- **One open format at runtime.** The engine reads `.phonon` packs only. Safetensors is an import source. There is no GGUF runtime. The current specs are [docs/spec/phonon-format-v3.md](docs/spec/phonon-format-v3.md) and [docs/spec/phonon-format-v2.md](docs/spec/phonon-format-v2.md) (CC-BY-4.0): sectioned, dual-hash (BLAKE3 and SHA-256), expert-aware; v1, v2, and v3 packs remain readable.

Text only, one GPU, Linux only.

## The checkpoint

40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts top-8, NVFP4 W4A4 experts, INT8 dense projections, an IQ4_NL n-gram table, NVFP4 KV on the ten attention layers. Output is validated against a reference implementation run of this checkpoint, and the compact pack against Phonon's quality gates.

## Hardware

| Machine | What Phonon promises |
|---|---|
| Under 12 GB VRAM | Out of scope. A smaller pack is a later, demand-driven option. |
| 12 GB VRAM, 16 GB RAM | Support floor. It runs, slower. |
| 16 GB VRAM, 32 GB RAM | The mainstream case (RTX 5070 Ti / 5080 class). |
| 16 GB VRAM, 64 GB RAM | Experts and the n-gram table fit in host RAM. |

## Performance

Speeds use the **standard benchmark suite** (exact tokenizer-verified prompt lengths, streaming server latencies, NVFP4 KV cache, greedy decoding, default flags; see [docs/BENCHMARKING.md](docs/BENCHMARKING.md)). Earlier logs remain in [docs/benchmarks/](docs/benchmarks/).

| Version | pp512 (tok/s) | tg128 (tok/s) | pp2048 (tok/s) | pp8192 (tok/s) | tg128@d8192 (tok/s) | Chat 1K/256 (tok/s) | TTFT 1K p50 (ms) | Full log |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v2.3.0 | 2,136.2 | 171.79 | 4,787.8 | 7,172.9 | 160.91 | 174.04 | 296.6 | [v2.3.0-standard](docs/benchmarks/v2.3.0-standard-2026-12-25.md) |
| v2.2.0 | 2,114.4 | 172.92 | 4,821.0 | 7,155.1 | 160.89 | 173.72 | 297.1 | [v2.2.0-standard](docs/benchmarks/v2.2.0-standard-2026-12-25.md) |
| v2.1.0 | 1,984.4 | 161.92 | 4,790.3 | 7,061.3 | 154.27 | 162.73 | 295.8 | [v2.1.0-standard](docs/benchmarks/v2.1.0-standard-2026-12-24.md) |
| v2.0.0 | 1,678.3 | 121.47 | 3,340.2 | 3,318.5 | 104.66 | 109.14 | 388.5 | [v2.0.0-standard](docs/benchmarks/post-cleanup-2026-12-22.md) |
| v1.0.0 | 969.5 | 59.04 | 1,272.7 | 1,000.0 | 55.28 | 58.66 | 759.9 | [v1.0.0-standard](docs/benchmarks/v1.0.0-standard-2026-12-21.md) |

Reference machine: RTX 5080 16 GB, 64 GB DDR4. Results vary with GPU, host memory and prompt length. For DFlash 2 off vs on per workload, see [the DFlash 2 comparison](docs/benchmarks/dflash2-comparison-2026-12-22.md). See [docs/BENCHMARKING.md](docs/BENCHMARKING.md) to measure your own system and [CHANGELOG.md](CHANGELOG.md) for version history.

Later, and only if someone needs them: the vision tower, multi-GPU.

## License

Engine and tooling are [MIT](LICENSE). Docs and the Phonon format specs are [CC-BY-4.0](docs/spec/LICENSE).

---

*Not the speech projects that share this name. phonon is text mixture-of-experts inference on NVIDIA Blackwell.*
