# Contributing to Phonon

Thank you for contributing to Phonon!

## Submitting benchmark results

Thanks for helping us measure Phonon on more hardware!

1. Check out a release tag and build: `git checkout v2.0.0 && cargo install --path phonon-cli --root .`
2. Download the model pack (see [README.md](README.md)).
3. Close other GPU programs, then run:
   ```bash
   python3 scripts/bench.py --submit --model <pack.phonon>
   ```
   Optional flags: `--tokenizer <dir>` (only if `tokenizer.json` is not next to the pack), `--ram-channels <N>` (if auto-detection reports `unknown`), and `--notes "..."` (max 200 chars, shown in review).
   It takes about 20 minutes and runs the fixed `community-1` speed profile plus three output-correctness checks.
4. Read the JSON it prints. It contains your GPU, CPU, RAM size, OS, and results — no hostnames, usernames, or file paths. Answer `y` to save it under `benchmarks/community/<gpu-slug>/`.
5. Open a pull request that adds only that one file under `benchmarks/community/`.
   CI checks the schema, privacy rules, and sanity bounds automatically; after merge, the aggregated table in [benchmarks/community/README.md](benchmarks/community/README.md) updates automatically.

Results that fail the correctness check are still welcome — they help us find bugs across GPUs and drivers.

## Code contributions

Before opening a pull request with code changes:

- Run `cargo fmt --all --check`
- Run `cargo clippy --workspace --all-targets --release -- -D warnings`
- Run `cargo test --workspace --release --locked`
- See [docs/TESTING.md](docs/TESTING.md) for GPU and model-pack test gates.
