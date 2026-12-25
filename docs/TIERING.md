# Memory tiering

The pack is ~42 GiB; a 16 GB card cannot hold it. Phonon places weights across three tiers automatically at startup:

| Tier | What goes there |
|---|---|
| **VRAM** | Dense weights (attention, embeddings, router, shared experts, the DFlash 2 drafter on Format v2/v3 packs), workspaces, the KV cache, then as many routed experts as fit |
| **Pinned host RAM** | Remaining routed experts (page-locked, copied to the GPU without CPU staging), and the FP8 n-gram table if it fits |
| **SSD** | Experts that fit nowhere else (read with `pread` into double-buffered pinned slots) and, on tight machines, the n-gram table behind an LRU row cache |

## How the planner sizes the tiers

1. It measures free VRAM (`cudaMemGetInfo`), host RAM (`/proc/meminfo`) and `RLIMIT_MEMLOCK`.
2. **VRAM:** it keeps a safety reserve of **1 GiB** free (`--vram-reserve`), reserves dense weights + workspaces + KV cache, and fills the rest with experts. VRAM slabs are allocated in 256 MiB chunks; free memory is re-checked before each slab, and allocation demotes cleanly to RAM if the reserve would be hit.
3. **RAM:** it keeps a host reserve (default: the smaller of 4 GiB and a quarter of RAM; `--ram-reserve`). On machines with 24 GiB RAM or less, pinned experts are capped at about 53% of RAM so the OS keeps page-cache headroom. Pinned RAM is clamped to `RLIMIT_MEMLOCK`; run with `ulimit -l unlimited` for full RAM tiering.
4. **n-gram table:** in `auto` mode it stays in RAM if it fits after the experts, otherwise it moves to SSD with a 64 MiB LRU row cache.
5. During decode a per-layer LRU cache promotes hot experts into spare VRAM (`PHONON_NO_LRU_CACHE=1` disables it; it is disabled automatically under a 16 GiB RAM cap).

The resulting placement is printed at startup. Placement never changes results: output is bit-identical across tier layouts.

## Overrides

Sizes accept suffixes such as `512M` or `12G`. Every flag below exists on `phonon serve`, `phonon chat` and `phonon run` (`--save-expert-profile` only on chat and run); every variable works for all three. A flag overrides its variable.

| CLI flag | Environment | Default | Meaning |
|---|---|---|---|
| `--vram-reserve <SIZE>` | `PHONON_VRAM_RESERVE` | `1G` | Free VRAM kept untouched |
| `--max-vram <SIZE>` | `PHONON_MAX_VRAM` | whole card | Cap total VRAM budget |
| `--ram-reserve <SIZE>` | `PHONON_RAM_RESERVE` | min(4G, RAM/4) | Host RAM kept for the OS |
| `--max-ram <SIZE>` | `PHONON_MAX_RAM` | all RAM | Cap total host RAM budget |
| `--vram-experts <N>` | `PHONON_VRAM_EXPERTS` | auto | Exact expert count in VRAM |
| `--ram-experts <N>` | `PHONON_RAM_EXPERTS` | auto | Exact expert count in pinned RAM |
| `--ngram-location <auto\|ram\|ssd>` | `PHONON_NGRAM_LOCATION` | `auto` | n-gram table placement |
| `--ngram-cache <SIZE>` | `PHONON_NGRAM_CACHE` | `64M` | LRU row cache in SSD mode |
| `--expert-profile <PATH>` | `PHONON_EXPERT_PROFILE` | none | Static JSON expert-frequency profile used to pick VRAM experts |
| `--save-expert-profile <PATH>` | | | Write observed routing counts after a run |
| `--calibrate` | `PHONON_CALIBRATE` | off | Short prefill pass at startup (~1-2 s) to rank hot experts into VRAM |

`--calibrate` is opt-in. It helps most when VRAM holds only part of the experts and no expert profile is given.

**Embedded and sidecar expert profiles.** Format v3 packs can carry an embedded `expert_profile` directly in the pack header (added via `phonon repack --to v3 --expert-profile <path>` or `phonon convert --profile v3 --expert-profile <path>`). When `--calibrate` is off, Phonon resolves the initial hotness profile in strict precedence order:

1. Explicit `--expert-profile <PATH>` (or `PHONON_EXPERT_PROFILE`).
2. Embedded Format v3 `expert_profile` header (skip with `PHONON_NO_PACK_PROFILE=1`).
3. Sidecar `<pack>.profile.json` next to the pack file (skip with `PHONON_NO_SIDECAR_PROFILE=1`).
4. None (default placement).

The most frequently routed experts are placed in VRAM first and seeded into LRU recency, speeding up initial requests after startup when VRAM holds only part of the experts. Create a profile by running a representative, diverse prompt set with `phonon run --save-expert-profile <path>` (or `phonon chat`). An unreadable or malformed profile is ignored with a warning. Results are bit-identical with or without a profile.

## Support floor

| Machine | Status |
|---|---|
| Under 12 GB VRAM | Out of scope for v1 |
| **12 GB VRAM, 16 GB RAM** | **Support floor.** Runs all three tiers (VRAM + pinned RAM + SSD experts, n-gram table on SSD); slower |
| 16 GB VRAM, 32 GB RAM | Mainstream case (RTX 5070 Ti / 5080 class) |
| 16 GB VRAM, 64 GB RAM | Experts and n-gram table fit in VRAM + host RAM; the configuration used for the speed history |

**How the floor is verified.** The floor is tested by simulation on an RTX 5080 16 GB / 64 GB machine with hard budget caps:

```bash
PHONON_MAX_VRAM=12G PHONON_MAX_RAM=16G ./bin/phonon serve --model <pack.phonon> ...
```

Under these caps the full golden-output suite (all hard gates in [TESTING.md](TESTING.md)) passed at every engine release since v0.4.0 (v0.4.0, v0.5.0, v0.6.0; v1.0.0 has no engine change), and the v0.4.0 and v0.5.0 benchmark logs include a simulated-floor section. **Physical 12 GB / 16 GB hardware is untested.** The caps bound Phonon's own allocations, but they cannot reproduce a smaller card's bandwidth, a slower SSD or other processes on a real 16 GB machine. Reports from real floor hardware are welcome.
