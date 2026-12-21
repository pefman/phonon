# Phonon Pack Format v2 Specification

- **Status:** Frozen (CC-BY-4.0)
- **Format version:** `2` (readers accept `N` and `N-1`, i.e. versions `1` and `2`)
- **File extension:** `.phonon`
- **Preheader magic:** `PHONONPKG1` (10 bytes), followed by little-endian `version: u32 = 2`, `header_len: u32`, `flags: u32 = 0` (22 bytes total)

## 1. Relationship to Format v1

Phonon format v2 preserves the exact physical container layout of Format v1 (`docs/spec/phonon-format-v1.md`):

1. 22-byte preheader (`PHONONPKG1` || `version` || `header_len` || `flags`).
2. Canonical JSON header zero-padded to a 4,096-byte boundary.
3. 2 MiB-aligned sections (`dense`, `experts`, `ngram`, plus optional `drafter`) with per-section BLAKE3 and SHA-256 digests.

Format v2 extends the codec registry with three compact codecs (`260..=262`) designed for Blackwell (`sm_120`) GPUs while keeping v1 codecs (`256..=259`) valid so a single reader handles both Format v1 and Format v2 packs.

## 2. Codec Registry Extensions

| Codec ID | Name | Target Tensors | Storage Layout |
|---:|---|---|---|
| `256` | `NVFP4_PLANES` | Routed MoE experts | Unchanged from v1 |
| `257` | `MXFP4_RESERVED` | Reserved | Unchanged from v1 |
| `258` | `FP8_E4M3` | PLE n-gram shards (v1) | Unchanged from v1 |
| `259` | `BF16` | Embeddings, routers, PLE dense, norms, GDN params | Unchanged from v1 |
| `260` | `INT8_ROW` | Dense 2D projections (GDN, QSA, indexer, shared experts, `lm_head`) | Row-major `i8` codes `[N, K]` + zero-pad to 16 B + `f32` LE scales `[N]` |
| `261` | `FP8_E4M3_ROW` | Hyper-connection 2D matrices | Row-major E4M3FN `u8` codes `[N, K]` + zero-pad to 16 B + `f32` LE scales `[N]` |
| `262` | `IQ4_NL` | PLE n-gram table shards (v2) | 32-element blocks, 18 bytes/block (4.5 bpw) |

### 2.1 `INT8_ROW` (Codec 260)

For a 2D weight tensor of shape `[N, K]`:
- Per-row scale: `scale[r] = max(max(|w[r, :]|) / 127.0, 1e-12)` stored as IEEE-754 `f32` little-endian.
- Codes: `q[r, c] = round_ties_even(w[r, c] / scale[r]).clamp(-127, 127)` stored as `i8` in row-major order (`N * K` bytes).
- Padding: `0..15` zero bytes so the scales array starts at `align_up(N * K, 16)`.
- Scales: `N` little-endian `f32` values (`4 * N` bytes).
- Dequantization: `w_hat[r, c] = (q[r, c] as f32) * scale[r]`.

### 2.2 `FP8_E4M3_ROW` (Codec 261)

For a 2D weight tensor of shape `[N, K]`:
- Per-row scale: `scale[r] = max(max(|w[r, :]|) / 448.0, 1e-12)` stored as IEEE-754 `f32` little-endian.
- Codes: `q[r, c] = f32_to_e4m3fn(w[r, c] / scale[r])` stored as `u8` in row-major order (`N * K` bytes).
- Padding: `0..15` zero bytes so the scales array starts at `align_up(N * K, 16)`.
- Scales: `N` little-endian `f32` values (`4 * N` bytes).
- Dequantization: `w_hat[r, c] = e4m3fn_to_f32(q[r, c]) * scale[r]`.

### 2.3 `IQ4_NL` (Codec 262)

For a 2D tensor of shape `[N, K]` where `K % 32 == 0`:
- Each row is divided into `K / 32` contiguous 32-element blocks of 18 bytes each (`4.5` bits/weight).
- Block layout:
  - Bytes `0..2`: signed IEEE-754 binary16 (FP16) little-endian scale `d`.
  - Bytes `2..18`: 16 packed bytes where byte `2 + j` holds low nibble `idx[2*j]` and high nibble `idx[2*j + 1]`.
- Codebook: `KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`.
- Dequantization: `val[i] = f16_to_f32(d) * (KVALUES[idx[i]] as f32)`, multiplied by `ngram.embedding_weight_scale` at PLE lookup.

## 3. Optional `drafter` Section

Format v2 omits the legacy `mtp` section. Packs may include an optional `drafter` section (`tier: "hot"`, 2 MiB-aligned) to carry a speculative drafter model (for example, a DFlash 2 drafter with `INT8_ROW` 2D projections, `BF16` convolutions/selector, and embedding codebooks). Readers that do not use a drafter ignore unknown sections per the Format v1/v2 forward-compatibility rule.
