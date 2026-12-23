# Benchmarking

Every version records its speed with one fixed protocol, so numbers are comparable across the history in [benchmarks/](benchmarks/). Starting with v1.2.0 (with v1.0.0 backfilled as the baseline), Phonon uses the **standard benchmark suite** (`scripts/bench.py`) with exact tokenizer-verified prompt lengths, streaming server latency percentiles, and JSON + Markdown output.

## Standard suite (~3–15 minutes)

All workloads run greedy decoding (`temperature=0`, fixed `seed=42`) against the OpenAI-compatible HTTP server (`phonon serve`; legacy `phonon-server` is also supported via `--bin`) with thinking disabled so every generated token streams directly.

| Workload | Prompt tokens | Output tokens | Warmup + Timed runs | Primary metrics |
|---|---:|---:|---|---|
| `pp512` | 512 | 1 | 2 + 5 | Prefill tok/s, TTFT |
| `tg128` | ~38 | 128 | 2 + 5 | Decode tok/s, TPOT, ITL p50/p99 |
| `pp2048` | 2,048 | 1 | 1 + 5 | Prefill tok/s, TTFT |
| `pp8192` | 8,192 | 1 | 1 + 3 | Prefill tok/s, TTFT |
| `tg128@d8192` | 8,192 | 128 | 1 + 3 | Decode tok/s at 8K depth, ITL p50/p99 |
| `chat-1k/256` | 1,024 | 256 | 1 + 10 | Streaming TTFT, TPOT, ITL, E2E (p50/p90/p99) |
| `golden` (legacy) | 3 frozen prompts | 64 each | 3 + 5 | Continuity with pre-v1.2.0 history |

Each run also records:
- **System stats:** load → first token, cold first decode vs warm steady-state decode, VRAM high-water, process/host RAM high-water, expert residency, and expert cache hit rate (when exposed by the server).
- **Variance & wall time:** median, min–max, mean, stddev, and CV% for throughput; p50, p90, p99, mean, min, and max for latencies; total suite wall time in the report header.
- **Hardware snapshot:** GPU, VRAM, driver, CUDA, PCIe max link, CPU, threads, host memory total and type, and UTC timestamp.

### Metric definitions

- **TTFT (Time to First Token):** time from HTTP request send to the first SSE chunk containing non-empty content (ignoring the initial role-only chunk), in ms.
- **E2E latency:** time from HTTP request send to stream completion, in ms.
- **TPOT (Time Per Output Token):** `(E2E - TTFT) / (output_tokens - 1)`, in ms/tok.
- **ITL (Inter-Token Latency):** per-gap distribution of intervals between consecutive emitted token chunks (`t[i] - t[i-1]`), pooled across timed runs and reported at p50/p90/p99, in ms.
- **Prefill tok/s:** `prompt_tokens / (TTFT / 1000)`.
- **Decode tok/s:** `1000 / TPOT` = `(output_tokens - 1) / ((E2E - TTFT) / 1000)`.

## Extended suite (optional, ~15–45 minutes)

Pass `--suite extended` to add:
- **Context depth sweep:** `pp4096`, `tg128@d4096`, `pp16384`, `tg128@d16384`, `pp32768`, `tg128@d32768` (default context 36,864).
- **Input/output length grid:** `128/128`, `128/2048`, `2048/128`, `2048/2048`, `8192/1024`.
- **Server concurrency:** `chat-1k/256` at concurrency 1, 2, and 4 (reporting aggregate output tok/s, per-user decode tok/s, and TTFT/E2E p99).

## Running it

Ensure the GPU is otherwise idle (check with `nvidia-smi`). Log every run with `scripts/logrun.sh`:

```bash
cargo install --path phonon-cli --root .

# Correctness first: the golden suite must pass before speed counts
scripts/logrun.sh "golden" cargo run --release -p xtask -- golden --kv-cache nvfp4 --model <pack.phonon>

# Standard suite (writes docs/benchmarks/<label>.md and .json)
scripts/logrun.sh "bench vX.Y.Z" python3 scripts/bench.py \
  --bin ./bin/phonon \
  --suite standard \
  --label vX.Y.Z-standard-$(date +%Y-%m-%d) \
  --model <pack.phonon> \
  --kv-cache nvfp4

# Extended suite
scripts/logrun.sh "bench vX.Y.Z ext" python3 scripts/bench.py \
  --bin ./bin/phonon \
  --suite extended \
  --label vX.Y.Z-extended-$(date +%Y-%m-%d) \
  --model <pack.phonon> \
  --kv-cache nvfp4
```

To benchmark the support floor, pass the caps from [TIERING.md](TIERING.md):

```bash
python3 scripts/bench.py --bin ./bin/phonon --suite standard \
  --label vX.Y.Z-floor --model <pack.phonon> \
  --extra-env PHONON_MAX_VRAM=12G --extra-env PHONON_MAX_RAM=16G
```

To benchmark an older release (such as v1.0.0), point `--bin` at its `phonon` or `phonon-server` binary; `scripts/bench.py` auto-detects both the unified and legacy CLIs.

Offline tests (no GPU required): `scripts/test-bench.sh`.

The legacy in-process runner (`cargo run --release -p xtask -- bench --engine ...`) remains available for direct engine-only golden runs.

## Settings sweep (~2 minutes per combination)

`scripts/sweep.py` finds the best server settings for a card. It runs every combination of the settings you list, starting `phonon serve` once per combination, runs a quick workload subset, and ends with one ranked table and a suggested best setting. It reuses the measurement code from `scripts/bench.py`.

Every axis takes comma-separated values; the sweep runs all combinations:

| Option | Axis |
|---|---|
| `--model a.phonon,b.phonon` | Model pack, to compare packs |
| `--context 16k,64k,128k` | Context length (`k` = 1,024 tokens) |
| `--max-running 1,2,4` | Concurrent sequence slots; the chat workload runs at the same concurrency (c = max-running) |
| `--serve-flag 'NAME=v1,v2'` | Any `phonon serve` flag, passed as `--NAME <value>` (repeatable), so new flags can be swept without changing the script |
| `--axis NAME=v1,v2` | Generic form of all of the above (built-in name or serve flag) |
| `--env-axis KEY=v1,v2` | A server environment variable, such as `PHONON_MAX_VRAM` |

Per combination, quick mode records decode `tg128`, `tg128@d8192` (when the context holds it), `chat-1k/256` with TTFT p50 and output tok/s (aggregate at c > 1), `pp2048`, peak VRAM, VRAM-resident experts and load time. Combinations the engine refuses because they don't fit in VRAM are recorded as "doesn't fit" and skipped. The ranking uses decode `tg128`, or aggregate chat throughput when `--max-running` varies; change it with `--rank-by {tg128,d8192,agg,ttft,pp2048}`. Quick-mode numbers are for comparing settings, not for the speed history.

```bash
# Print the plan and an estimated time, without running anything
python3 scripts/sweep.py --model <pack.phonon> --context 16k,64k,128k --max-running 1,2,4 --dry-run

# Context sweep on one pack (log it like any benchmark)
scripts/logrun.sh "sweep context" python3 scripts/sweep.py \
  --model <pack.phonon> --context 16k,64k,128k --name context

# Concurrency: max-running 1,2,4 paired with c=1,2,4
python3 scripts/sweep.py --model <pack.phonon> --max-running 1,2,4 --name batching

# Compare two packs
python3 scripts/sweep.py --model <old.phonon>,<new.phonon> --name packs

# Sweep any serve flag
python3 scripts/sweep.py --model <pack.phonon> --serve-flag 'dflash-block=4,5,6,7,8' --serve-flag 'dflash=on,off'

# Full standard suite per combination (~7 minutes each); each run's report is kept next to the sweep
python3 scripts/sweep.py --model <pack.phonon> --context 16k,64k --full --name context-full
```

Results go to `docs/benchmarks/sweeps/<date>-<name>.md` and `.json`. Use `--bin` for a binary other than `bin/phonon`, `--tokenizer` when `tokenizer.json` is not next to the pack, and `--extra-env KEY=VAL` for a fixed environment variable. `scripts/bench.py --serve-arg` passes extra arguments to the server the same way.

Offline tests (no GPU required): `scripts/test-sweep.sh`.

## Rules for the speed history

- Files in `docs/benchmarks/` are append-only; a new version gets a new file.
- Each release adds a row to the README Performance table with its standard-suite medians and a link to its log.
- Every speed change ships with an OPT note in [notes/](notes/) (what changed, why, measured delta, commit range).

## Cloud runs

`scripts/cloudbench.py` runs the standard benchmark suite on a rented [Vast.ai](https://vast.ai) GPU, so results from other Blackwell cards can sit next to the reference machine. It needs the `vastai` CLI (`pip install --user vastai`), and your API key in `VAST_API_KEY`.

```bash
# See which offer would be picked, without renting or calling Vast (fixture offers)
scripts/cloudbench.py --dry-run --offers-json scripts/testdata/vast-offers.json

# Real run: best RTX 5070 (12 GB floor test), at most $0.50/h, destroyed after 90 min at the latest
scripts/cloudbench.py --gpu "RTX 5070" --max-price 0.5 --max-minutes 90 --ref main
```

- **Offers:** single Blackwell GPUs Phonon supports (RTX 50-series, RTX PRO 6000 Blackwell; compute capability 12.0), at least 64 GB system RAM, 120 GB disk and CUDA 12.8. Ranked by download speed first, then price. Default price cap $1/h (`--max-price`).
- **Approval:** the script prints the chosen offer (GPU, VRAM, RAM, download speed, $/h, estimated and maximum cost) and rents only after you type `yes` in a terminal. There is no flag to skip this.
- **On the instance:** clones the public repository at `--ref`, runs `cargo install --path phonon-cli --root . --locked`, downloads the model pack from Hugging Face at a pinned revision, and runs `scripts/bench.py --suite standard` (override with `--bench-cmd`).
- **Results:** copied to `docs/benchmarks/cloud/<date>-<gpu>/`: the benchmark Markdown + JSON output, `hardware.txt` (GPU, driver, PCIe link, CPU, RAM, disk, CUDA) and `offer.json`.
- **Cleanup:** the instance is destroyed when the run ends, fails, is interrupted (Ctrl-C, SIGTERM) or hits `--max-minutes` (default 120). The script prints the destroy confirmation; if destroying fails it prints a warning to remove the instance by hand.

Tests (offline, never call Vast): `scripts/test-cloudbench.sh`.

## Community submissions

`scripts/bench.py --submit` runs the fixed `community-1` profile (9 speed workloads + 3 correctness checks: 30-task Q2 accuracy, 3-prompt DFlash greedy identity, and 6-prompt greedy reference prefix) and writes a schema-validated JSON under `benchmarks/community/<gpu-slug>/`.

- **Configuration-aware reference prefix:** `benchmarks/community/reference/v<version>.json` (`phonon-community-reference/2`) keys reference outputs by expert residency (`all-vram` when all experts reside in VRAM, `offloaded` when experts are partially offloaded to host RAM), because different expert-residency paths can legitimately diverge on long greedy prefixes in a 40-layer quantized MoE model. `--capture-reference` merges the current configuration into the release reference file without overwriting other configurations.
- **Validation:** `scripts/community_validate.py` requires `reference_prefix` to pass (`>= 5/6` at 32 tokens) whenever a reference exists for the submission's configuration. If no reference has been captured for that configuration yet, `reference_prefix` is recorded as `pass: null` (`no_reference_for_config` or `config_mismatch`) and `q2_tasks` (`>= 24/30`) plus `dflash_identity` (`3/3`) still gate `overall: "pass"`.

Tests (offline, no GPU required): `scripts/test-community-bench.sh`.
