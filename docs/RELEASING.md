# Releasing Phonon

This is the standard for every Phonon release. A version is released only when all of it is done.

Releases are bundled (AGENTS.md hard rule 9):

- **Fewer, larger releases.** Several features and fixes ship together; never one release per feature.
- **Work accumulates on main** under `## [Unreleased]` in CHANGELOG.md, with no version bump, tag or GitHub release until the bundle ships.
- **The agent proposes the bundle and the version number** (with a one-line SemVer reason) when it is ready.
- **Peter gates every release.** Never tag, publish a GitHub release or upload to Hugging Face without his explicit yes for that release. At release time the `[Unreleased]` section becomes `## [X.Y.Z] - YYYY-MM-DD`.

## Versioning (SemVer)

Phonon is an engine plus an on-disk pack format. Versions are `MAJOR.MINOR.PATCH`:

| Bump | When |
|---|---|
| **MAJOR** | A breaking change for users: a new Phonon format version the previous engine cannot read, removed or renamed CLI flags, env variables or API fields, or a dropped supported platform. |
| **MINOR** | New capability or a measured speed improvement that stays compatible: new endpoints, flags, kernels, tiering changes, a new optimization with its OPT note. |
| **PATCH** | Bug fixes, docs, tooling and tests with no behaviour change for existing users. |

Format rules:

- The format version lives in the pack header. The engine reads format N and N-1; migration tooling ships in the same change as any breaking format change.
- **A format version bump means a new Hugging Face repo** (one repo per format version, e.g. `pefman/qwen4-35b-a3b-nvfp4-v1-phonon` for format v1). Pack rebuilds within a format version are tags in that repo.

## Exit gate first

A release happens only after that version's exit gate in [PLAN.md](../PLAN.md) §7 is green:

1. `cargo build --release` and `cargo test --workspace --locked` pass.
2. The golden suite passes all hard gates ([TESTING.md](TESTING.md)) whenever the engine changed, on the default config and on the simulated support floor.
3. The agent harnesses pass (`scripts/harness-test.sh`, pi and opencode).
4. The CHANGELOG.md entry has the version's medians (plus a link to its benchmark file in [benchmarks/](benchmarks/)), and the README Performance section shows the current numbers. A release with no engine change reuses the previous medians and says so. The README has no per-version speed table.
5. Every speed change has an OPT note in [notes/](notes/).

All test runs are logged with `scripts/logrun.sh`.

## What a release consists of

1. **CHANGELOG.md entry** in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) style: `## [X.Y.Z] - YYYY-MM-DD` with Added / Changed / Fixed / Removed / Performance sections as needed.
2. **Annotated tag** `vX.Y.Z` on main, pushed to GitHub. Tags are never moved or reused.
3. **GitHub Release** titled `Phonon vX.Y.Z` with notes from the template below.

## Binaries: source only

Releases ship **source only** unless the release notes say otherwise. The hot path is hand-written CUDA compiled for `sm_120a` (RTX 50-series) against a specific CUDA toolkit and driver, and pinned-memory behaviour depends on the host. A prebuilt binary would only work on a narrow set of driver and toolkit combinations and would be hard to support. Building from source is one command (see [BUILD.md](BUILD.md)). We revisit this if a portable build (e.g. a container image) becomes practical.

## Hugging Face packs and model cards

The pack and its model card are uploaded only when the pack or the card actually changes, and only after Peter approves an upload plan (what files, which repo and tag, what changes). A code-only release does not touch Hugging Face.

## Release notes template

```markdown
## Highlights
- 2-5 bullets: what users get.

## Speed vs previous release
| | Prefill tok/s | Decode tok/s (batch 1) | TTFT |
|---|---|---|---|
| vPREV | ... | ... | ... |
| vX.Y.Z | ... | ... | ... |
Median of 5 on the fixed prompt set, RTX 5080 16 GB. Full log: docs/benchmarks/<file>.md

## Compatibility
- Pack format: Phonon format vN
- Model pack: <HF repo> (tag <tag>)
- Hardware: sm_120 GPU (RTX 50-series), Linux; support floor 12 GB VRAM / 16 GB RAM
- Build: source only (see docs/BUILD.md)

## Upgrade notes / breaking changes
- None, or what to change.

## Gate evidence
- Workspace tests, golden gates, harness result, benchmark file, OPT note.

See CHANGELOG.md for the full list.
```

Public text (notes, CHANGELOG, model cards) never contains private machine details such as host names or local paths.

## Checklist

1. Confirm the exit gate in PLAN.md §7 is green and the evidence is recorded there.
2. Check the CHANGELOG speeds, the README Performance section, and the benchmark file and OPT note links.
3. Bump crate versions only where a crate's version tracks releases.
4. Get Peter's explicit yes for this release, then rename the CHANGELOG.md [Unreleased] section to the version entry; commit and push to main.
5. `git tag -a vX.Y.Z -m "Phonon vX.Y.Z: <one line>"` on the release commit; `git push origin vX.Y.Z`.
6. Write the notes from the template; `gh release create vX.Y.Z --title "Phonon vX.Y.Z" --notes-file <notes.md>` (no binaries).
7. If the pack or card changed: write an upload plan, get Peter's approval, then upload to Hugging Face (new repo if the format version changed).
8. Record the release in AGENTS.md (current state and decision log).
