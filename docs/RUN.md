# Running Phonon

Everything runs through one program, `phonon`. The engine commands are `phonon serve` (OpenAI-compatible HTTP), `phonon chat` (raw-prompt REPL) and `phonon run` (one-shot generation). All three require `--model`; there is no default model path. The pack commands (`convert`, `inspect`, `verify`, `card`) are described in [BUILD.md](BUILD.md). `phonon --help` lists the commands, and `phonon <command> --help` lists a command's flags.

## Server: `phonon serve`

```bash
./bin/phonon serve \
  --model qwen4-35b-a3b-nvfp4-v2-phonon/qwen4-35b-a3b-nvfp4-v2.phonon \
  --context 131072 --port 8080
```

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH` | required | `.phonon` pack |
| `--host ADDR` | `127.0.0.1` | Bind address |
| `--port PORT` | `8080` | Bind port |
| `--tokenizer DIR` | the directory holding `--model` (must contain `tokenizer.json`) | Tokenizer directory (the HF pack repo includes one, so it can be omitted when the pack and tokenizer sit together) |
| `--served-name NAME` | `qwen4-35b-a3b-nvfp4` | Model id reported by `/v1/models` |
| `--kv-cache nvfp4\|bf16` | `nvfp4` | KV-cache representation |
| `--context TOKENS` | `8192` | Context / KV-cache length; `131072` for 128K |
| `--thinking on\|off` | `on` | Default thinking mode (env `PHONON_THINKING`) |
| `--max-running N` | `1` | Maximum concurrent sequences in continuous batching (`1..=16`, env `PHONON_MAX_RUNNING`). At `1`, requests run sequentially. Above `1`, active requests share batched GPU decode passes with chunked prefill interleaving; startup refuses `N` that would breach the 1 GiB VRAM reserve or the 1,024-expert floor and reports the largest fitting `N`. DFlash 2 runs while 1 request is active and pauses automatically while 2+ run |
| `--dflash on\|off` | `on` | DFlash 2 block speculative decoding. Needs a pack with a `drafter` section (Format v2); packs without one use normal decoding. Greedy output is identical to `off`, and sampling at temperature > 0 keeps the exact output distribution. It measures its own speed while running and falls back to one-token decoding when drafting does not pay off. It pauses while 2+ requests run under `--max-running` and resumes at 1 |
| `--dflash-block N` | `4` | Tokens per DFlash 2 draft block (`4..=8`) |
| `--api-key KEY[,KEY...]` | off | Require an API key on every endpoint except `GET /health`, sent as `Authorization: Bearer <key>` or `x-api-key: <key>` (env `PHONON_API_KEY`). `--api-key-file PATH` reads keys from a file, one per line |
| `--cors-origins LIST` | off | Comma-separated browser origins allowed through CORS, or `*` for any origin. Answers `OPTIONS` preflight requests |
| `--progress on\|off` | on when stderr is a terminal | Live per-request line on stderr: a prefill bar (prompt tokens done / total), then tokens generated, live tok/s and elapsed time, replaced by a one-line summary (prompt and generated tokens, TTFT, decode tok/s, total time) when the request ends; shows queued requests. Off when stderr is a file or pipe (env `PHONON_PROGRESS`) |

Endpoints:

- `GET /health`
- `GET /v1/models`: reports `context_length`, `max_model_len`, and `max_running`
- `POST /v1/chat/completions`: JSON and SSE streaming (including `stream_options.include_usage`), OpenAI `tools` / `tool_choice` / `tool_calls` / `role: "tool"`. Per-request thinking via `chat_template_kwargs: {"enable_thinking": false}` or `reasoning_effort`; thinking text is returned in `reasoning_content`.
- `POST /v1/completions`: raw text completion without the chat template. `prompt` is a string or a list of token ids; supports `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream` and `stream_options.include_usage`. A list of several prompts returns HTTP 400.
- `POST /v1/responses`: stateless Responses API. `input` is a string or a list of items (`message` with role user/system/developer/assistant, `function_call`, `function_call_output`, `reasoning`). Also accepts `instructions`, `max_output_tokens`, `temperature`, `top_p`, `seed`, `tools` (Responses format), `tool_choice`, `reasoning: {"effort": ...}` and `stream`. The output list holds `reasoning`, `message` (with `output_text`) and `function_call` items; streaming sends the Responses events. `previous_response_id` and `store: true` return HTTP 400, so resend the conversation in `input`.
- `POST /tokenize`: `{"content": "..."}` or `{"messages": [...]}` (rendered with the chat template, tools optional) returns `{"tokens": [...], "count": N}`.
- `POST /detokenize`: `{"tokens": [...]}` returns `{"content": "..."}`.
- `GET /metrics`: Prometheus text format with request counts, running and queued requests, prompt and generated tokens, prefix-cache hits and cached tokens, time to first token, decode tokens per second, DFlash 2 draft acceptance and expert tier placement.

`tool_choice` accepts `"auto"` (default), `"none"` (tools are not offered to the model), and a named function `{"type": "function", "function": {"name": "..."}}`, which offers only that tool and asks the model to call it. `"required"` returns HTTP 400.

Errors use the OpenAI error shape `{"error": {"message", "type", "code", "param"}}`. A prompt that does not fit the context, or a prompt plus an explicit `max_tokens` that exceeds it, returns HTTP 400 with `code: "context_length_exceeded"`.

### Network access

By default the server listens on `127.0.0.1` and needs no API key. If you bind to `0.0.0.0` or another network address, set `--api-key` (or `PHONON_API_KEY`) so that only clients with the key can use it:

```bash
./bin/phonon serve --model <pack.phonon> --host 0.0.0.0 --api-key "<secret>"
```

The server does not provide TLS; put it behind a reverse proxy if traffic leaves a trusted network.

The server also takes the tiering flags (`--vram-reserve`, `--max-vram`, `--ram-reserve`, `--max-ram`, `--vram-experts`, `--ram-experts`, `--ngram-location`, `--ngram-cache`, `--expert-profile`, `--calibrate`) and their `PHONON_*` environment variables; see [TIERING.md](TIERING.md).

## CLI: `phonon chat` and `phonon run`

```bash
./bin/phonon run --model <pack.phonon> "Explain what a phonon is."   # one-shot greedy
./bin/phonon chat --model <pack.phonon> --max-tokens 256              # raw-prompt REPL
```

| Flag | Default | Meaning |
|---|---|---|
| `--model <PATH>` | required | `.phonon` pack |
| `--tokenizer <DIR>` | the directory holding `--model` (must contain `tokenizer.json`) | Tokenizer directory |
| `--max-tokens <N>` | `64` | Generated tokens per turn |
| `--context <TOKENS>` | `8192` | Context / KV-cache length |
| `--kv-cache <nvfp4\|bf16>` | `nvfp4` | KV-cache representation |
| `--dflash <on\|off>` | `on` | DFlash 2 block speculative decoding (needs a pack with a `drafter` section) |
| `--dflash-block <N>` | `4` | Tokens per DFlash 2 draft block (`4..=8`) |

The CLI also takes the tiering flags (`--vram-reserve`, `--max-vram`, `--ram-reserve`, `--max-ram`, `--vram-experts`, `--ram-experts`, `--ngram-location`, `--ngram-cache`, `--expert-profile`, `--save-expert-profile`, `--calibrate`); see [TIERING.md](TIERING.md). `phonon chat --help` lists everything.

## Environment overrides

| Variable | Effect |
|---|---|
| `PHONON_THINKING=on\|off` | Server default thinking mode |
| `PHONON_PROGRESS=on\|off` | Server live progress line (`--progress`) |
| `PHONON_MAX_RUNNING=N` | Server concurrent sequence slots (`--max-running`, `1..=16`, default `1`) |
| `PHONON_VRAM_RESERVE`, `PHONON_MAX_VRAM`, `PHONON_RAM_RESERVE`, `PHONON_MAX_RAM`, `PHONON_VRAM_EXPERTS`, `PHONON_RAM_EXPERTS`, `PHONON_NGRAM_LOCATION`, `PHONON_NGRAM_CACHE`, `PHONON_EXPERT_PROFILE`, `PHONON_CALIBRATE` | Memory tiering ([TIERING.md](TIERING.md)) |
| `PHONON_CUDA_GRAPHS=0` | Disable the per-layer decode CUDA graphs (on by default) |
| `PHONON_NO_LRU_CACHE=1` | Disable the per-layer LRU VRAM expert cache used during decode |
| `PHONON_NO_CHAIN` (set) | Disable GPU activation chaining (debug / A-B testing) |
| `PHONON_NO_FAST_GREEDY` (set) | Disable the fast greedy decode path (debug) |
| `PHONON_COPY_THREADS=N` | Host copy-pool thread count |

The debug switches exist for diagnosis and A/B measurement; defaults are the tested configuration.

## Using Phonon with coding agents

Phonon is tested end-to-end with two agent harnesses, pi and [opencode](https://opencode.ai), through the OpenAI-compatible API. Ready-to-copy configs live in `tests/harness/`. Both point at `http://127.0.0.1:18082/v1` (the harness test port); change the port to match your server.

**opencode** (`tests/harness/opencode-config/opencode.json`): an `@ai-sdk/openai-compatible` provider named `phonon` with model `qwen4-35b-a3b-nvfp4` (131072 context, 16384 output), plus a `minimal` agent with a one-line system prompt and only the core tools (read, edit, write, bash/shell). Run with:

```bash
OPENCODE_CONFIG=tests/harness/opencode-config/opencode.json \
  opencode run --model phonon/qwen4-35b-a3b-nvfp4 --agent minimal "your task"
```

**pi** (`tests/harness/pi-config/models.json`): copy it into your pi agent directory as `models.json`, then:

```bash
pi --provider phonon --model qwen4-35b-a3b-nvfp4 \
  --system-prompt "You are a concise coding assistant. Use the provided tools (read, edit, bash) to inspect files, edit files, and run commands in the current working directory. Be direct and accurate." \
  --tools read,bash,edit "your task"
```

The minimal prompt and the small tool set keep the prompt short, so time to first token stays low. Drop `--agent minimal` / `--system-prompt ... --tools ...` to use each harness's stock prompt and tools; this works too, with a longer prefill.

To rerun the harness suite (pi + opencode, thinking on and off, tool calls) against a fresh server:

```bash
scripts/logrun.sh "harness" scripts/harness-test.sh                 # minimal prompts
scripts/logrun.sh "harness full" scripts/harness-test.sh --full-prompt
```

`scripts/harness-test.sh` documents its own environment variables (`PHONON_MODEL`, `PHONON_TOKENIZER`, `PHONON_HARNESS_PORT`, `PHONON_HARNESS_CONTEXT`, `PHONON_HARNESS_MODES`, `PHONON_HARNESS_TIMEOUT`). It needs the GPU to itself.

## Older command names

In v2.0.0, the older separate binaries (`phonon-server`, `ph`) and top-level `phonon --model ...` form were removed in favor of the single `phonon` subcommand interface:

| Old | New |
|---|---|
| `phonon-server --model P ...` | `phonon serve --model P ...` |
| `phonon --model P ...` | `phonon chat --model P ...` |
| `phonon --model P ... run "<prompt>"` | `phonon run --model P ... "<prompt>"` |
| `ph convert` / `inspect` / `verify` / `card` | `phonon convert` / `inspect` / `verify` / `card` |

