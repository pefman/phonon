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

## Cloud runs

`scripts/cloudbench.py` runs the benchmark on a rented [Vast.ai](https://vast.ai) GPU, so results from other Blackwell cards can sit next to the reference machine. It needs the `vastai` CLI (`pip install --user vastai`), and your API key in `VAST_API_KEY`.

```bash
# See which offer would be picked, without renting or calling Vast (fixture offers)
scripts/cloudbench.py --dry-run --offers-json scripts/testdata/vast-offers.json

# Real run: best RTX 5070 (12 GB floor test), at most $0.50/h, destroyed after 90 min at the latest
scripts/cloudbench.py --gpu "RTX 5070" --max-price 0.5 --max-minutes 90 --ref main
```

- **Offers:** single Blackwell GPUs Phonon supports (RTX 50-series, RTX PRO 6000 Blackwell; compute capability 12.0), at least 64 GB system RAM, 120 GB disk and CUDA 12.8. Ranked by download speed first, then price. Default price cap $1/h (`--max-price`).
- **Approval:** the script prints the chosen offer (GPU, VRAM, RAM, download speed, $/h, estimated and maximum cost) and rents only after you type `yes` in a terminal. There is no flag to skip this.
- **On the instance:** clones the public repository at `--ref`, runs `cargo build --release`, downloads the model pack from Hugging Face at a pinned revision, and runs the standard benchmark suite (override with `--bench-cmd`).
- **Results:** copied to `docs/benchmarks/cloud/<date>-<gpu>/`: the benchmark output, `hardware.txt` (GPU, driver, PCIe link, CPU, RAM, disk, CUDA) and `offer.json`.
- **Cleanup:** the instance is destroyed when the run ends, fails, is interrupted (Ctrl-C, SIGTERM) or hits `--max-minutes` (default 120). The script prints the destroy confirmation; if destroying fails it prints a warning to remove the instance by hand.

Tests (offline, never call Vast): `scripts/test-cloudbench.sh`.
