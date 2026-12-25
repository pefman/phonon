# Building Phonon

Phonon is Linux-only and targets a single NVIDIA Blackwell consumer GPU (sm_120, RTX 50-series).

## Requirements

| Component | Version used for v1.0.0 |
|---|---|
| Rust (stable, edition 2024) | 1.100 |
| CUDA toolkit (`nvcc`) | 13.5 |
| NVIDIA driver | 620.x |
| GPU | sm_120 (RTX 50-series) for the engine; the pack tools (`ph`) need no GPU |

The CUDA kernels in `phonon-kernels` are compiled by `build.rs` with `nvcc`, so `nvcc` must be on `PATH`.

## Build

```bash
git clone https://github.com/pefman/phonon.git
cd phonon
cargo install --path phonon-cli --root .
```

This builds in release mode and installs `./bin/phonon`, the one program you need (developers working on the workspace can still run `cargo build --release` to build into `target/release/phonon`):

| Command | Purpose |
|---|---|
| `phonon serve` | OpenAI-compatible HTTP server ([RUN.md](RUN.md)) |
| `phonon chat` / `phonon run` | Raw-prompt REPL and one-shot generation ([RUN.md](RUN.md)) |
| `phonon convert` / `repack` / `inspect` / `verify` / `card` | Build, repack, inspect and check `.phonon` packs |

Plus `xtask` (golden suite and benchmarks, see [BENCHMARKING.md](BENCHMARKING.md)).

## Test

```bash
cargo test --workspace --locked
```

The default workspace gate is hermetic: real-pack and GPU tests are `#[ignore]`d. See [TESTING.md](TESTING.md) for the full test gate, the golden-output suite and the GPU test rules.

## Getting a pack

Either download the ready-made pack (see the README quick start), or convert the source checkpoint yourself:

```bash
# <source-dir> is a local copy of nvidia/Qwen4-35B-A3B-NVFP4 (safetensors + hf_quant_config.json)
./bin/phonon convert <source-dir> qwen4-35b-a3b-nvfp4.phonon
./bin/phonon inspect qwen4-35b-a3b-nvfp4.phonon
./bin/phonon verify  qwen4-35b-a3b-nvfp4.phonon --sample 8
```

`phonon convert` verifies the fresh pack and writes its quality card next to it (see below). Conversion is deterministic: the same source produces byte-identical packs. The pack formats are specified in [spec/phonon-format-v3.md](spec/phonon-format-v3.md), [spec/phonon-format-v2.md](spec/phonon-format-v2.md), and [spec/phonon-format-v1.md](spec/phonon-format-v1.md). To build a Format v3 pack directly, pass `--profile v3` (and optionally `--expert-profile <path>`). To upgrade an existing v1 or v2 pack to Format v3 without re-quantizing:

```bash
./bin/phonon repack <in.phonon> <out-v3.phonon> --to v3 --expert-profile <profile.json>
```

`phonon repack` copies every weight section byte-for-byte, embeds the optional expert hotness profile in the v3 header, verifies that every section's BLAKE3 and SHA-256 digests match the input pack, and writes a quality card.

## Quality card

Every pack ships with a quality card: `<pack>.card.md` (human-readable) and `<pack>.card.json` (machine-readable). It is built only from the pack header and the checks that were actually run:

- model name, architecture and license; Phonon format version; `pack_id`
- file size, tensor count, routed experts (MoE layers x experts per layer)
- per-codec tensor counts and bytes
- every section with tier, size, BLAKE3 and SHA-256
- verification results: structural (always), section hashes and canonical header (when recomputed), NVFP4 scale re-tile sampling (when requested)

`phonon convert` writes the card automatically after a full verification. For an existing pack:

```bash
phonon card qwen4-35b-a3b-nvfp4.phonon                       # header-only: fast, hashes listed as recorded
phonon card qwen4-35b-a3b-nvfp4.phonon --verify --sample 8   # recompute all section hashes + sample 8 experts
```

Without `--verify` the card states that section hashes were not recomputed; it never claims a check it did not run.
