# Phonon pack format v3

- **Status:** format 3 (drafted for Phonon 2.3.0). Normative for packs written by `phonon-core`'s `PackWriter` via `phonon convert --profile v3` or `phonon repack --to v3` and read by `phonon-mmap`.
- **License:** CC-BY-4.0 (see [LICENSE](LICENSE)). Engine and tooling code is MIT.
- **File extension:** `.phonon`
- This document specifies format 3 relative to [format 2](phonon-format-v2.md) and [format 1](phonon-format-v1.md). Format 1 and format 2 specs stay frozen; readers accept versions `1`, `2`, and `3`.

All integers are little-endian. "Section-relative" and "pack-absolute" refer to byte offsets from the start of a section or of the file.

---

## 1. Physical layout

Format 3 keeps the exact physical container of formats 1 and 2:

| Offset | Size | Field | Value |
|---|---|---|---|
| `0..10` | 10 | magic | ASCII `PHONONPKG1` |
| `10..14` | 4 | version | `u32`, `3` for this format |
| `14..18` | 4 | header_len | `u32`, byte length of the canonical JSON header |
| `18..22` | 4 | flags | `u32`, must be `0` |

- The preheader is 22 bytes. The canonical JSON header starts at byte 22 and is zero-padded to `HEADER_ALIGN = 4096` bytes.
- Sections start at `align_up(22 + align_up(header_len, 4096), SECTION_ALIGN)` with `SECTION_ALIGN = 2 MiB` (2,097,152 bytes). Each section starts at a 2 MiB boundary; gaps are zero-filled.
- **Reader checks (`phonon-mmap`):** magic matches `PHONONPKG1`; version is `1`, `2`, or `3`; flags are `0`; `0 < header_len <= 64 MiB` and fits the file; JSON `version` equals the preheader version; every section is 2 MiB-aligned, non-overlapping, and inside the file. `Pack::open` does not hash sections or the profile so startup stays fast; `phonon verify` checks all hashes.

---

## 2. Codecs and sections

Format 3 uses the exact same codecs and section layout as [format 2](phonon-format-v2.md):

- `dense` (`hot`): `INT8_ROW` (260) dense projections, `FP8_E4M3_ROW` (261) hyper-connection weights, `BF16` (259) norms/embeddings/routers.
- `experts` (`warm`): `NVFP4_PLANES` (256) routed experts in ascending `(layer, expert)` order. No expert reordering is performed in format 3.
- `ngram` (`cold`): `IQ4_NL` (262) PLE n-gram shards.
- `drafter` (`hot`, optional): bundled DFlash 2 speculative drafter weights.

Repacking a format 2 pack to format 3 with `phonon repack <in.phonon> <out.phonon> --to v3` copies every section byte-for-byte without re-quantizing. Every section's `blake3` and `sha256` digests are identical between v2 and v3.

---

## 3. Embedded `expert_profile` header object

Format 3 adds one optional top-level key to the canonical JSON header: `expert_profile` (omitted when absent via `skip_serializing_if`). It is rejected on format versions `< 3`.

```json
{
  "layers": 40,
  "experts_per_layer": 256,
  "counts": [[34, 43, ...], ...],
  "calibration": {
    "tokens": 1060,
    "mix": "diverse multi-domain calibration corpus",
    "generator": "phonon 2.2.0"
  },
  "blake3": "<64 lowercase hex chars>"
}
```

- `layers`: number of MoE layers (`usize`).
- `experts_per_layer`: number of routed experts per MoE layer (`usize`).
- `counts`: rectangular `layers x experts_per_layer` matrix of `u64` routing hit counts.
- `calibration`: calibration provenance (`tokens`: approximate calibration token count; `mix`: short description of the calibration corpus; `generator`: profile generator version). No local paths or hostnames.
- `blake3`: 64-char lowercase hex BLAKE3 digest over:
  `layers (u32 LE) || experts_per_layer (u32 LE) || counts[0][0] (u64 LE) || counts[0][1] (u64 LE) || ...` in row-major order.

Because `expert_profile` is part of the canonical JSON header, `pack_id` (BLAKE3-128 over canonical header JSON with `pack_id` zeroed) covers it automatically. `phonon verify` validates the matrix dimensions, `expert_profile.blake3`, bounds against `experts_layout`, canonical header re-serialization, `pack_id`, and all per-section BLAKE3 + SHA-256 hashes.

---

## 4. Runtime profile precedence

When planning initial expert placement across VRAM and host RAM, the engine resolves the hotness profile in strict precedence order:

1. Explicit `--expert-profile <PATH>` (or `PHONON_EXPERT_PROFILE`).
2. Embedded `expert_profile` from the v3 pack header (skipped when `--calibrate` or `PHONON_NO_PACK_PROFILE` is set).
3. Sidecar `<pack>.profile.json` next to the pack file (skipped when `--calibrate` or `PHONON_NO_SIDECAR_PROFILE` is set).
4. None (default layer/index placement).

The profile only affects initial VRAM/RAM placement and initial LRU recency; it does not change any arithmetic or token outputs.
