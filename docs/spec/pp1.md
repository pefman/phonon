# PhononPack (PP1) — format 1

**Status:** format 1 frozen 2026-12-20. This document is normative for the
PP1 pack format as written by `phonon-core`'s `PackWriter` and read by
`phonon-mmap`. Every constant below is pasted from proven, verified pack
bytes — never retyped from memory. The frozen example (§3) is pinned
byte-for-byte by `phonon-core/tests/spec.rs`: it must parse as `Header` and
re-serialize through `canonical_json()` byte-identically.

**License:** this spec is CC-BY-4.0 — see [LICENSE](LICENSE) in this
directory (verbatim legal code). Engine + tooling code is MIT.

---

## 1. Physical layout

A `.pp1` file is a sequence of 2 MiB-aligned sections behind a fixed
preheader and a zero-padded JSON header. All integers are
little-endian unsigned.

| Offset  | Size | Field         | Value                                          |
|---------|------|---------------|------------------------------------------------|
| `0..10` | 10   | magic         | ASCII `PHONONPKG1`                             |
| `10..14`| 4    | version       | format version, `u32` (v1: `1`)                |
| `14..18`| 4    | header_len    | byte length of the canonical JSON header, `u32`|
| `18..22`| 4    | flags         | `u32` (v1: `0`; see below)                     |

The preheader is exactly **22 bytes**. The canonical JSON header starts at
byte 22 and is zero-padded up to `HEADER_ALIGN = 4096` bytes. The first
section starts at `align_up(22 + padded_header, SECTION_ALIGN)`; every
section starts at a `SECTION_ALIGN = 2 MiB` boundary. Sections follow the
header `sections` array order; empty sections (`size = 0`) are allowed and
occupy no bytes.

**Flags bits** (all reserved in v1, value `0`): bit 0 multi-part pack,
bit 1 scales sidecar, bit 2 quality card.

The writer resolves the header length fixed-point (section offsets depend
on the JSON length, which depends on the offsets' digit widths) by
iterating `create` ≤ 8 rounds; the file length is stable from `create`
onward.

## 2. Header schema v1

The header is **canonical JSON**: `serde_json::to_vec` — `BTreeMap` keys
sorted lexicographically, struct fields in declaration order, no extra
whitespace, no timestamps, UTF-8. `header_len` in the preheader is the
byte length of exactly these bytes.

Annotated schema (field order = wire order):

```text
version        u32                    format version, = 1
pack_id        string                 BLAKE3-128 hex (32 lowercase chars) over the
                                      canonical JSON of this header with pack_id
                                      zeroed ("0" x 32). Set at finalize.
model          {arch, name, license}  all strings; e.g. arch
                                      "Qwen4MoeForConditionalGeneration",
                                      name "nvidia/Qwen4-35B-A3B-NVFP4",
                                      license "Apache-2.0"
codecs         map u16 -> string      codec id -> name; every id any tensor
                                      uses must be present here
tensors        map name -> record     keyed by tensor name, verbatim from the
                                      source model; sorted (canonical JSON)
  record = {
    codec      u16                    codec id (§4)
    dtype      string                 "U8" | "F8_E4M3" | "BF16" (v1 set)
    shape      [usize, ...]           see §5 for NVFP4 shape semantics
    section    string                 section name (§7)
    offset     usize                  SECTION-RELATIVE byte offset
    size       usize                  byte size
    alias      string | null          reserved; null in v1
  }
sections       [record, ...]          header order: dense, experts, mtp, ngram (§7)
  record = {
    name       string
    tier       string                 "hot" | "warm" | "cold" (§7)
    offset     usize                  PACK-ABSOLUTE byte offset
    size       usize
    blake3     string                 64 lowercase hex chars
    sha256     string                 64 lowercase hex chars
  }
experts_layout [record, ...]          (layer, expert) ascending
  record = {
    layer      u32
    expert     u32
    gate, up, down  projection        each:
      projection = {
        codes_off    usize            PACK-ABSOLUTE byte offset of packed codes
        codes_len    usize
        scales_off   usize            PACK-ABSOLUTE byte offset of tiled scales
        scales_len   usize
        scale2       f32              NVFP4 weight_scale_2 (global scale)
        input_scale  f32              stored, NOT applied to weights (§5)
      }
  }
ngram          object | null          PLE sidecar (aux tensors lifted into the
                                      header; the FP8 shards live in the
                                      "ngram" section):
  { shards: usize,                    number of ngram shards
    shard_shape: [usize, ...],
    heads_offsets: [i64, ...],
    heads_vocab_sizes: [i64, ...],
    layer_multipliers: [i64, ...],
    embedding_weight_scale: f32 }
```

**Reserved-but-absent keys** (later format releases; absent from v1
headers): `routing_priors`, `quality`, `parts`.

## 3. Frozen example

The exact canonical header JSON of a verified slice pack — the header the
test in `phonon-core/tests/spec.rs` parses and round-trips byte-identically.
Generated by `cargo run -p phonon-convert --example dump-frozen-header`
(fixture synthetic model, sliced exactly like the real-pack slice
conversion: layer 0 expert 0 + `embed_tokens`), pack verified end-to-end
(convert → open → verify → sampled dequant). Note `ngram` is `null` in
this example because the slice subset carries no PLE tensors.

```json
{"version":1,"pack_id":"ec0e9b95c39bd6d58de50b6283661ece","model":{"arch":"Qwen4MoeForConditionalGeneration","name":"nvidia/Qwen4-35B-A3B-NVFP4","license":"Apache-2.0"},"codecs":{"256":"NVFP4_PLANES","257":"MXFP4_RESERVED","258":"FP8_E4M3","259":"BF16"},"tensors":{"model.language_model.embed_tokens.weight":{"codec":259,"dtype":"BF16","shape":[8,4],"section":"dense","offset":0,"size":64,"alias":null},"model.language_model.layers.0.mlp.experts.0.down_proj.weight":{"codec":256,"dtype":"U8","shape":[4,8],"section":"experts","offset":1088,"size":32,"alias":null},"model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale":{"codec":256,"dtype":"F8_E4M3","shape":[4,1],"section":"experts","offset":1120,"size":512,"alias":null},"model.language_model.layers.0.mlp.experts.0.gate_proj.weight":{"codec":256,"dtype":"U8","shape":[4,8],"section":"experts","offset":0,"size":32,"alias":null},"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale":{"codec":256,"dtype":"F8_E4M3","shape":[4,1],"section":"experts","offset":32,"size":512,"alias":null},"model.language_model.layers.0.mlp.experts.0.up_proj.weight":{"codec":256,"dtype":"U8","shape":[4,8],"section":"experts","offset":544,"size":32,"alias":null},"model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale":{"codec":256,"dtype":"F8_E4M3","shape":[4,1],"section":"experts","offset":576,"size":512,"alias":null}},"sections":[{"name":"dense","tier":"hot","offset":2097152,"size":64,"blake3":"55c4b3bac7d8e3b55395ee5212d6dc736d9bf2ad99230e4c467daf80e10ca095","sha256":"114d2f901f98d68ccc53a38646f908b8a635bf67617a6b4fb36a5b254c67b59f"},{"name":"experts","tier":"warm","offset":4194304,"size":1632,"blake3":"de57061dd191463368ecd6e462f9bbf6e773da189110b508f2b1837792664d34","sha256":"356e6af68db34daa408eee1f5512ccfe49c20f4d5579f7d7c70086280cc61293"},{"name":"mtp","tier":"hot","offset":6291456,"size":0,"blake3":"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262","sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},{"name":"ngram","tier":"cold","offset":6291456,"size":0,"blake3":"af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262","sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}],"experts_layout":[{"layer":0,"expert":0,"gate":{"codes_off":4194304,"codes_len":32,"scales_off":4194336,"scales_len":512,"scale2":0.75,"input_scale":1.5},"up":{"codes_off":4194848,"codes_len":32,"scales_off":4194880,"scales_len":512,"scale2":0.5,"input_scale":1.5},"down":{"codes_off":4195392,"codes_len":32,"scales_off":4195424,"scales_len":512,"scale2":0.75,"input_scale":1.5}}],"ngram":null}
```

## 4. Codec registry

| ID      | Name             | Meaning                                    |
|---------|------------------|--------------------------------------------|
| `0..255`| (reserved)       | GGUF type mirror — reserved in format 1, unimplemented |
| `256`   | `NVFP4_PLANES`   | NVFP4: K-packed E2M1 codes + re-tiled E4M3 block scales (§5) |
| `257`   | `MXFP4_RESERVED` | MXFP4 — reserved for a later format version; spec text only, no tensor uses it in v1 |
| `258`   | `FP8_E4M3`       | FP8 E4M3FN (PLE ngram shards) (§6)         |
| `259`   | `BF16`           | BF16 passthrough (dense, MTP) (§6)         |

## 5. NVFP4_PLANES (codec 256) — normative

Quantization group: **16 elements** per scale (NVFP4).

- **codes**: `U8`, logical shape `[n, k2]` row-major, where `k2 = k16 * 8`
  bytes per row and `k16 = k / 16` is the number of scale groups per row.
  The **low nibble** of each byte is the even element, the **high nibble**
  the odd one: element `e` of row `r` lives in byte column `e / 2`,
  nibble `e % 2` (0 = low, 1 = high).
- **nibble decode** (E2M1): `sign = nibble >> 3`; magnitude index
  `nibble & 7` into `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`; sign
  applied. Nibble `8` decodes to `-0.0`.
- **scales**: E4M3FN bytes (§6), logically `[n, k16]`, stored **re-tiled**
  as a row-major grid of 128×4 tiles: grid extent
  `[ceil(n/128), ceil(k16/4)]`, tiles stacked row-major, within a tile
  row-major, tile rows keep their absolute row index; everything outside
  `[n, k16]` is zero-filled. Stored length
  `ceil(n/128)*128 * ceil(k16/4)*4`. The `shape` of a scales tensor
  record is the logical `[n, k16]`.
- **scale2**: one FP32 global scale per tensor (NVFP4 `weight_scale_2`),
  carried in `experts_layout`.
- **dequant formula**: `out[r*k16*16 + c] = E2M1(nibble(r, c)) ×
  E4M3(scale(r, c/16)) × scale2`.
- **input_scale**: stored in `experts_layout` but deliberately **not**
  applied to weights — weight-side dequant only; the runtime applies
  activations separately.
- Invariant checked at import: `k2 == k16 * 8` and the scales record has
  the same row count `n`.

## 6. FP8_E4M3 (codec 258) and BF16 (codec 259)

- **FP8_E4M3**: E4M3FN — `S.EEEE.MMMM`, exponent bias 7, **no
  infinities**. `0x7F`/`0xFF` are NaN; exponent 0 is subnormal
  (`man × 2^-9`); max normal `0x7E` = 448.0. Used for PLE ngram shards.
- **BF16**: raw bytes, passthrough — no transform on write or read. Used
  for dense tensors and the MTP block.

## 7. Sections, tiers, offsets

Section names are frozen strings; the header `sections` array is in this
order:

| section   | tier   | contents                                |
|-----------|--------|-----------------------------------------|
| `dense`   | `hot`  | embeddings, `lm_head.weight` (own dense record), shared/dense tensors |
| `experts` | `warm` | expert NVFP4 quartets                   |
| `mtp`     | `hot`  | MTP block tensors                       |
| `ngram`   | `cold` | PLE FP8 ngram shards                    |

Tier vocabulary is frozen: `hot | warm | cold`.

Offset semantics:

- `SectionRecord.offset` — **pack-absolute**.
- `TensorRecord.offset` — **section-relative**.
- `ProjectionRecord.{codes_off, scales_off}` — **pack-absolute**
  (`experts_layout` addresses the `experts` section directly).

The `experts` section is laid out in write order: `(layer, expert)`
ascending, then `gate`, `up`, `down`, then within each projection codes
followed by scales.

## 8. Determinism (normative)

Re-conversion of the same source is byte-stable **by construction**:

- canonical JSON: sorted map keys, fixed struct field order, no
  whitespace, no timestamps;
- fixed-width 64-hex hashes — the writer emits zero placeholders during
  phase 1 and rewrites the header **in place** with the real dual hashes
  at finalize; the JSON length never changes, so section offsets and file
  length are stable from `create` onward;
- 2 MiB section alignment; deterministic section order;
- tensor names verbatim from the source model.

## 9. Hashes and pack identity

- **Per-section dual hash**: BLAKE3 and SHA-256 over the section bytes,
  64 lowercase hex chars each, in `SectionRecord.{blake3, sha256}`. An
  empty section hashes the empty input (BLAKE3
  `af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262`,
  SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`).
- **pack_id**: BLAKE3-128 (32 lowercase hex chars) over the canonical
  header JSON with `pack_id` set to `"0"` × 32.
- `verify` recomputes every section hash and the `pack_id`.

## 10. Versioning

Readers accept format version **N and N−1**. A breaking format change
ships the spec update + migration tooling in the **same change** (the
AGENTS.md format rule). Format 1 is the only version in v1; the N−1 rule
takes effect from format 2.

## 11. Import mapping (v0.1.0: `nvidia/Qwen4-35B-A3B-NVFP4`)

The importer keys off `hf_quant_config.json` (source of truth) and
`model.safetensors.index.json`:

- expert NVFP4 quartet `{weight, weight_scale, weight_scale_2,
  input_scale}` per projection per expert;
- PLE: one FP8 block under `layers.1.ple.*` → `ngram` section + `ngram`
  header object (aux tensors lifted, not tensor records); `ple_layer_ids`
  is 1-based against the index;
- MTP: top-level `mtp.*` prefix, fused `gate_up_proj`/`down_proj` keys;
- `model.visual.*` (333 tensors) skipped — text-only v1;
- `embed_tokens` + `lm_head.weight` → dense BF16 records.

## Provenance

Frozen 2026-12-20. The §3 example carries the exact header of a
**fixture-synthetic slice pack** (same shape as the real-pack slice
conversion), verified end-to-end before freezing. The real slice pack's
header — frozen 2026-12-20 from the v0.1.0 slice pack of
`nvidia/Qwen4-35B-A3B-NVFP4` (Apache-2.0), verified by sampled dequant
against the safetensors reference — swaps in after the post-rename
real-pack gate is green, **before task 9** (full conversion); nothing
ships between task 7 and task 9, and `phonon-core/tests/spec.rs` pins the
swap.
