# Phonon pack format v2

- **Status:** format 2, frozen with Phonon 2.0.0 (2026-12-22). Normative for packs written by `phonon-core`'s `PackWriter` via `phonon-convert` (`--profile compact`) and read by `phonon-mmap`.
- **License:** CC-BY-4.0 (see [LICENSE](LICENSE)). Engine and tooling code is MIT.
- **File extension:** `.phonon`
- This document is self-contained: a reader for format 2 (and format 1, which it shares a container with) can be written from it alone. The format 1 document (`phonon-format-v1.md`) stays authoritative for format 1 history, the frozen v1 example header and the v1 importer mapping.

All integers are little-endian. "Section-relative" and "pack-absolute" refer to byte offsets from the start of a section or of the file.

---

## 1. Physical layout

| Offset | Size | Field | Value |
|---|---|---|---|
| `0..10` | 10 | magic | ASCII `PHONONPKG1` (unchanged from v1; the "1" is part of the magic, not the version) |
| `10..14` | 4 | version | `u32`, `2` for this format |
| `14..18` | 4 | header_len | `u32`, byte length of the canonical JSON header |
| `18..22` | 4 | flags | `u32`, must be `0` |

- The preheader is exactly **22 bytes**. The canonical JSON header starts at byte 22; `header_len` counts only the JSON bytes. The header region is zero-padded to `align_up(header_len, 4096)` bytes (`HEADER_ALIGN = 4096`).
- The first section starts at `align_up(22 + align_up(header_len, 4096), SECTION_ALIGN)` with `SECTION_ALIGN = 2 MiB` (2,097,152). Each following section starts at `align_up(prev.offset + prev.size, SECTION_ALIGN)`. Gaps are zero-filled. Sections appear in the file in the order of the header `sections` array. A section of size 0 is allowed and occupies no bytes.
- **Flags:** all bits are reserved (bit 0 multi-part, bit 1 scales sidecar, bit 2 quality card in the v1 text). The reference reader rejects any non-zero value.
- **Reader checks (reference implementation, `phonon-mmap`):** magic matches; version is `1` or `2`; flags are `0`; `0 < header_len <= 64 MiB` and fits the file; the JSON `version` equals the preheader version; every section offset is 2 MiB-aligned, does not overlap the previous section and ends inside the file.

## 2. Header

The header is **canonical JSON** as produced by `serde_json::to_vec` of the `Header` struct: no whitespace, UTF-8, struct fields in the order below, map keys sorted (maps are `BTreeMap`; integer map keys are serialized as JSON strings and sorted as numbers by the writer's map, e.g. `"256"`, `"257"`...). No timestamps. Re-serializing a parsed header must give identical bytes.

```text
version        u32                    2
pack_id        string                 BLAKE3-128, 32 lowercase hex chars (§7)
model          {arch, name, license}  strings, e.g. "Qwen4MoeForConditionalGeneration",
                                      "nvidia/Qwen4-35B-A3B-NVFP4", "Apache-2.0"
codecs         map u16 -> string      codec id -> name; every id used by a tensor is present
tensors        map name -> record     sorted by name
  record = { codec u16, dtype string, shape [usize...], section string,
             offset usize (SECTION-RELATIVE), size usize, alias string|null (always null) }
sections       [record...]            in file order (§4)
  record = { name string, tier "hot"|"warm"|"cold", offset usize (PACK-ABSOLUTE),
             size usize, blake3 string (64 hex), sha256 string (64 hex) }
experts_layout [record...]            (layer, expert) ascending
  record = { layer u32, expert u32, gate P, up P, down P }
  P      = { codes_off usize, codes_len usize, scales_off usize, scales_len usize,
             scale2 f32, input_scale f32 }   offsets PACK-ABSOLUTE
ngram          object | null          PLE sidecar; always serialized (null if absent)
  { shards usize, shard_shape [usize...], heads_offsets [i64...],
    heads_vocab_sizes [i64...], layer_multipliers [i64...], embedding_weight_scale f32 }
drafter        object                 NEW in v2, OPTIONAL: the key is omitted entirely
                                      when the pack has no drafter (§5)
```

**Tensor `dtype` strings** used by the reference writer: `"U8"` and `"F8_E4M3"` (NVFP4 codes and scales), `"BF16"`, `"I8_ROW"` (codec 260), `"F8_E4M3_ROW"` (codec 261), `"IQ4_NL"` (codec 262). Readers should dispatch on `codec`, not `dtype`.

**`shape`** is the logical shape of the source tensor (for codecs 260–262 the unquantized `[N, K]`). `size` is the exact stored byte length.

**Reserved-but-absent keys:** `routing_priors`, `quality`, `parts`.

## 3. Codec registry

| ID | Name | Used in format 2 for | Defined in |
|---:|---|---|---|
| `0..255` | reserved | GGUF type mirror, never emitted | — |
| `256` | `NVFP4_PLANES` | routed MoE experts | §3.1 |
| `257` | `MXFP4_RESERVED` | nothing (listed in `codecs`, unused) | — |
| `258` | `FP8_E4M3` | nothing in compact packs (v1: PLE n-gram shards) | §3.2 |
| `259` | `BF16` | 1D tensors, embeddings, router gates, PLE dense tensors, drafter small tensors | §3.2 |
| `260` | `INT8_ROW` | dense 2D projections, drafter 2D projections | §3.3 |
| `261` | `FP8_E4M3_ROW` | hyper-connection 2D weights | §3.4 |
| `262` | `IQ4_NL` | PLE n-gram table shards | §3.5 |

A compact pack's `codecs` map contains 256, 257, 258, 259, 260, 261 and 262.

### 3.1 NVFP4_PLANES (256)

Unchanged from v1. Group size 16. For a weight `[n, k]` with `k16 = k/16`:
- **codes:** `U8` `[n, k16*8]` row-major; element `e` of a row is in byte `e/2`, low nibble for even `e`, high nibble for odd.
- **nibble (E2M1):** sign = bit 3; magnitude = `[0, 0.5, 1, 1.5, 2, 3, 4, 6][nibble & 7]`.
- **scales:** E4M3FN bytes, logical `[n, k16]`, stored re-tiled as a row-major grid of 128×4 tiles (grid `[ceil(n/128), ceil(k16/4)]`, each tile row-major, padding zero-filled). Stored length `ceil(n/128)*128 * ceil(k16/4)*4`. The tensor record `shape` for scales is the logical `[n, k16]`.
- **dequant:** `w = E2M1(code) × E4M3(scale[r, c/16]) × scale2`. `input_scale` is stored but not applied to weights.
- Expert tensors are addressed through `experts_layout`. The `experts` section is written as `(layer, expert)` ascending, then `gate`, `up`, `down`, each as codes followed by scales.

### 3.2 FP8_E4M3 (258) and BF16 (259)

- **E4M3FN:** 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities; `0x7F`/`0xFF` are NaN; exponent 0 is subnormal (`m × 2^-9`); max normal 448.0.
- **BF16:** raw source bytes, no transform.

### 3.3 INT8_ROW (260)

For a 2D `[N, K]` tensor:
- `scale[r] = max(max_c |w[r,c]| / 127, 1e-12)` (f32).
- `q[r,c] = clamp(round_half_to_even(w[r,c] / scale[r]), -127, 127)` as `i8` (the writer multiplies by `1/scale`).
- **Bytes:** `N*K` codes row-major, then zero padding to `align_up(N*K, 16)`, then `N` little-endian `f32` scales. `size = align_up(N*K, 16) + 4*N`.
- **Dequant:** `w = q × scale[r]`.

### 3.4 FP8_E4M3_ROW (261)

Same byte layout as 3.3, with E4M3FN codes:
- `scale[r] = max(max_c |w[r,c]| / 448, 1e-12)`; `q = f32_to_e4m3fn(w / scale[r])` (round to nearest even, saturating at 448).
- `size = align_up(N*K, 16) + 4*N`. **Dequant:** `w = e4m3fn(q) × scale[r]`.

### 3.5 IQ4_NL (262)

For a 2D `[N, K]` tensor with `K % 32 == 0`: each row is `K/32` consecutive 18-byte blocks (4.5 bits per weight). `size = N × (K/32) × 18`.
- Bytes `0..2`: scale `d`, IEEE-754 binary16, little-endian (may be negative).
- Bytes `2..18`: 32 4-bit indices; byte `2+j` holds element `2j` in its low nibble and `2j+1` in its high nibble.
- Codebook: `[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`.
- **Dequant:** `v[i] = f16_to_f32(d) × KVALUES[idx[i]]`. The PLE lookup then multiplies by `ngram.embedding_weight_scale`, as in v1.
- The reference writer quantizes from the source FP8 E4M3 shards (dequantized first). The block search is an implementation detail; readers only need the decode above.

## 4. Sections

| Order | Name | Tier | Contents in a compact pack |
|---:|---|---|---|
| 1 | `dense` | `hot` | every non-expert, non-PLE-table tensor of the target model (codec chosen per §6) |
| 2 | `experts` | `warm` | NVFP4 expert codes + scales (§3.1) |
| 3 | `ngram` | `cold` | PLE n-gram shards, IQ4_NL |
| 4 | `drafter` | `hot` | optional; speculative drafter tensors (§5) |

**Changed from v1:** compact packs have **no `mtp` section** (v1 always wrote `dense, experts, mtp, ngram`, with `mtp` possibly empty). MTP weights are not carried. Readers must look sections up **by name**, not by position, and ignore sections they do not use.

Inside `dense`, `ngram` and `drafter`, tensors are packed back to back in write order with **no per-tensor alignment**: each record's `offset` is the running sum of the previous sizes. Tier vocabulary stays `hot | warm | cold`.

## 5. The `drafter` section and header object

Present only when the pack was converted with a drafter (`phonon convert --drafter <dir>`; `--profile compact` / `v2` is the converter default, `--profile v1` selects legacy v1 without a drafter). Phonon 2.0.0 packs carry the DFlash 2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0).

**Tensors.** Every drafter tensor has a record in `tensors` named `"drafter." + <upstream safetensors name>` with `section: "drafter"`. Source tensors must be BF16. Classification (by upstream name):

| Upstream names | Codec | dtype |
|---|---|---|
| `fc.weight`; `layers.<i>.self_attn.{q,k,v,o}_proj.weight`; `layers.<i>.mlp.{gate,up,down}_proj.weight` | 260 INT8_ROW | `I8_ROW` |
| `hidden_norm.weight`, `norm.weight`, `candidate_selector.hidden_projection.weight`; `layers.<i>.{attention_conv,mlp_conv}.{base_kernel,kernel_projection.weight}`; `layers.<i>.{input_layernorm,post_attention_layernorm}.weight`; `layers.<i>.self_attn.{q,k}_norm.weight` | 259 BF16 | `BF16` |
| `candidate_selector.predecessor_codebook`, `candidate_selector.successor_codebook` | 259 BF16 | `BF16` |

Any other name is a conversion error. **Write order:** all tensors of the first two rows sorted by upstream name, then the two codebooks sorted by upstream name (**codebook pinning rule:** readers keep `drafter.candidate_selector.predecessor_codebook` and `drafter.candidate_selector.successor_codebook` in pinned host RAM rather than VRAM; because v2.0.0 canonical header verification rejects unknown header fields, placement is defined by tensor name rather than an extra wire field). Offsets are packed back to back from 0 with no padding; `section.size` = sum of tensor sizes.

**Header object `drafter`** (field order = wire order):

```text
kind                 string      "dflash2"
source               string      "RadixArk/Qwen4-35B-A3B-Dflash2"
license              string      "Apache-2.0"
hidden_size          usize       \
intermediate_size    usize        |
vocab_size           usize        |
num_hidden_layers    usize        |
num_attention_heads  usize        |
num_key_value_heads  usize        |
head_dim             usize        |  copied from the drafter's config.json
rms_norm_eps         f32          |
rope_theta           f64          |
sliding_window       usize        |
block_size           usize        |
mask_token_id        u32          |
target_layer_ids     [usize...]   |  e.g. [19, 23, 27, 31, 35]
conv_kernel_size     usize        |
conv_group_size      usize        |
selector_rank        usize        |
selector_top_k       usize        |
output_multiplier    f32         /   (explicit default `1.0` via `DFLASH2_DEFAULT_OUTPUT_MULTIPLIER` if absent from config.json)
```

`target_layer_ids` are the upstream drafter's ids. In Phonon's 0-indexed 40-layer loop, tap `tid` is captured as the input to the attention block of layer `tid + 1`. `block_size` is the drafter's trained block size from its config; the number of tokens the runtime drafts per step is a runtime setting, not part of the format.

## 6. Compact conversion mapping (`nvidia/Qwen4-35B-A3B-NVFP4`)

The reference converter chooses codecs as follows (for BF16 source tensors in `dense`):
- not 2D → BF16;
- name contains `hyper_connection` and ends with `.weight` → FP8_E4M3_ROW;
- `model.language_model.embed_tokens.weight`, names ending `.mlp.gate.weight` (routers) or containing `.ple.` → BF16;
- every other 2D tensor (attention, GDN, QSA indexer, shared experts, `lm_head.weight`) → INT8_ROW.

Non-BF16 dense sources keep codec 259 with their source dtype. Experts are NVFP4 exactly as in v1. PLE shards go to `ngram` as IQ4_NL; the PLE aux tensors are lifted into the `ngram` header object as in v1. The vision tower and `mtp.*` are skipped. The shipped pack is 31.27 GiB.

## 7. Hashes, identity, determinism

- **Per-section dual hash:** BLAKE3 and SHA-256 over each section's bytes (exactly `size` bytes from `offset`), 64 lowercase hex chars each. Empty input: BLAKE3 `af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262`, SHA-256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
- **pack_id:** BLAKE3 truncated to 128 bits (32 hex chars) over the canonical header JSON with `pack_id` set to `"0"` × 32 (section hashes already filled in).
- **Verify** (`phonon verify`): recompute every section's two hashes, check every tensor lies inside its section and every expert projection inside `experts`, re-serialize the header and require byte-identical canonical JSON, and recompute `pack_id` (BLAKE3-128 over canonical header JSON with `pack_id` zeroed) and require an exact match.
- **Determinism:** the writer emits zero placeholders for hashes, then rewrites the header in place at finalize. Hash strings are fixed width, so the JSON length and every offset are stable. The header length is resolved by fixed-point iteration (at most 8 rounds). The same source + drafter + converter version gives byte-identical packs.

## 8. Versioning

- Format version `N` = 2. Readers accept **N and N−1**, i.e. formats 1 and 2; the reference writer can write either (`--profile v1` writes format 1 without codecs 260–262 and with the `mtp` section).
- Adding codecs, sections or optional header keys that older readers can ignore stays within a format version only if the key is optional (`drafter` is `skip_serializing_if = None`). Anything that changes the meaning of existing bytes or required fields is a new format version, shipped with its spec and migration tooling in the same change.
- The magic stays `PHONONPKG1` for all versions; only the `version` field changes.

## 9. What changed from format 1 (summary)

1. `version` = 2.
2. New codecs 260 INT8_ROW, 261 FP8_E4M3_ROW, 262 IQ4_NL.
3. Dense projections are INT8_ROW, hyper-connections FP8_E4M3_ROW, the PLE table IQ4_NL (v1: BF16 / BF16 / FP8_E4M3).
4. No `mtp` section; MTP weights are not carried.
5. Optional `drafter` section and header object.
6. Container, header schema (apart from `drafter`), NVFP4 experts, hashing and the `ngram` object are unchanged.
