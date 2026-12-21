# Benchmarking

Every version records its speed with one fixed protocol, so numbers are comparable across the history in [benchmarks/](benchmarks/). The protocol is defined in [TESTING.md](TESTING.md) §5; this page is the how-to.

## Protocol in brief

- Prompt set: the 3 frozen golden prompts, 64 greedy tokens each (`--full` adds the short-chat, ~2K mid-chat and ~8K long-context prompts).
- 3 warmups, then the **median of 5** timed runs.
- Recorded: hardware snapshot (GPU, driver, CPU, threads, RAM, kernel, CUDA, date) and 8 metrics: prefill tok/s, decode tok/s (batch 1), time to first token, load to first token, expert residency, swap rate, VRAM high-water, RAM high-water, each with its delta against the previous version.
- The GPU must be otherwise idle. Stop any other inference server first and check with `nvidia-smi`.

## Running it

Log every run with `scripts/logrun.sh`: it prefixes each output line with `[HH:MM:SS]` and appends the run, with header and exit code, to `logs/test-runs.log` (gitignored; override with `PHONON_TEST_LOG`).

```bash
cargo build --release

# Correctness first: the golden suite must pass before speed counts
scripts/logrun.sh "golden" cargo run --release -p xtask -- golden --kv-cache nvfp4 --model <pack.phonon>

# Benchmark: the engine on the golden prompts
scripts/logrun.sh "bench vX.Y.Z" cargo run --release -p xtask -- bench --engine --label vX.Y.Z-<sha> --model <pack.phonon> --kv-cache nvfp4

# Full suite with deltas against the previous entry
scripts/logrun.sh "bench vX.Y.Z full" cargo run --release -p xtask -- bench --engine --full --label vX.Y.Z-<sha> \
  --prev-label vA.B.C-<sha> --prev-prefill <tok/s> --prev-decode <tok/s> --prev-ttft <ms> \
  --opt-note docs/notes/OPT-<n>-<slug>.md --model <pack.phonon>
```

Other `bench` options: `--out DIR` (default `docs/benchmarks/`), `--trace DIR`, `--tokenizer DIR`, `--warmups N`, `--runs N`. The benchmark writes `docs/benchmarks/<label>.md`.

To benchmark the support floor, add the caps from [TIERING.md](TIERING.md): `PHONON_MAX_VRAM=12G PHONON_MAX_RAM=16G`.

## Rules for the speed history

- Files in `docs/benchmarks/` are append-only; a new version gets a new file.
- Each version adds a row to the README speed table with its medians and a link to its file.
- Every speed change ships with an OPT note in [notes/](notes/) (what changed, why, measured delta, commit range).
