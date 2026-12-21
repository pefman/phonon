//! NVFP4 reference: E2M1 nibble decode, 128×4 scale tiling, row dequant.
//!
//! On-disk layout (Phonon format v1 `NVFP4_PLANES`, codec 256):
//! - codes: U8, `[n, k2]` row-major, `k2 = k16 * 8` bytes per row; the LOW
//!   nibble of each byte is the even element (`c % 2 == 0`), the high nibble
//!   the odd one.
//! - scales: E4M3, logically `[n, k16]`, stored re-tiled as a row-major grid
//!   of 128×4 tiles, zero-padded to the grid extent.
//! - `scale2`: one FP32 global scale per tensor (NVFP4 `weight_scale_2`).
//!
//! `input_scale` is stored in the header but deliberately NOT applied here —
//! weight-side dequant only; the runtime applies activations separately.

/// Elements per quantization group.
pub const GROUP: usize = 16;
/// Scale tile rows.
pub const TILE_ROWS: usize = 128;
/// Scale tile columns.
pub const TILE_COLS: usize = 4;

/// E2M1 magnitudes, indexed by `nibble & 7`.
const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decode one E2M1 nibble: sign = `nibble >> 3`, magnitude index =
/// `nibble & 7`. Nibble 8 decodes to `-0.0`.
pub fn e2m1(nibble: u8) -> f32 {
    let mag = E2M1_MAG[(nibble & 7) as usize];
    if nibble & 8 != 0 {
        -mag
    } else {
        mag
    }
}

/// Tile `[n, k16]` row-major scale bytes into the 128×4 tile grid.
///
/// Grid is `[ceil(n/128), ceil(k16/4)]`, tiles stacked row-major; within a
/// tile, row-major; everything outside `[n, k16]` zero-filled. Output length
/// is `ceil(n/128)*128 * ceil(k16/4)*4`.
pub fn tile_scales(rows: &[u8], n: usize, k16: usize) -> Vec<u8> {
    assert_eq!(
        rows.len(),
        n * k16,
        "tile_scales: rows must be n*k16 bytes"
    );
    let grid_r = n.div_ceil(TILE_ROWS);
    let grid_c = k16.div_ceil(TILE_COLS);
    let out_cols = grid_c * TILE_COLS;
    let mut out = vec![0u8; grid_r * TILE_ROWS * out_cols];
    for tr in 0..grid_r {
        for tc in 0..grid_c {
            let rows_here = TILE_ROWS.min(n - tr * TILE_ROWS);
            let cols_here = TILE_COLS.min(k16 - tc * TILE_COLS);
            for ir in 0..rows_here {
                let src_row = tr * TILE_ROWS + ir;
                let dst_row = src_row; // tile rows keep absolute row index
                for ic in 0..cols_here {
                    let src = src_row * k16 + tc * TILE_COLS + ic;
                    let dst = dst_row * out_cols + tc * TILE_COLS + ic;
                    out[dst] = rows[src];
                }
            }
        }
    }
    out
}

/// Inverse of [`tile_scales`]: read the tiled grid back, truncate to `n*k16`.
pub fn untile_scales(tiled: &[u8], n: usize, k16: usize) -> Vec<u8> {
    let grid_r = n.div_ceil(TILE_ROWS);
    let grid_c = k16.div_ceil(TILE_COLS);
    let out_cols = grid_c * TILE_COLS;
    assert!(
        tiled.len() >= grid_r * TILE_ROWS * out_cols,
        "untile_scales: tiled buffer too small for the {grid_r}×{grid_c} tile grid"
    );
    let mut out = vec![0u8; n * k16];
    for r in 0..n {
        let tr = r / TILE_ROWS;
        let ir = r % TILE_ROWS;
        for c in 0..k16 {
            let tc = c / TILE_COLS;
            let ic = c % TILE_COLS;
            out[r * k16 + c] = tiled[(tr * TILE_ROWS + ir) * out_cols + tc * TILE_COLS + ic];
        }
    }
    out
}

/// A dequantizable NVFP4 weight block: packed codes + tiled E4M3 scales.
pub struct Nvfp4View<'a> {
    /// `[n, k2]` packed codes, `k2 = k16 * 8`.
    pub codes: &'a [u8],
    /// Tiled E4M3 scales (output of [`tile_scales`]).
    pub scales_tiled: &'a [u8],
    /// Logical rows.
    pub n: usize,
    /// Groups of [`GROUP`] elements along K.
    pub k16: usize,
    /// FP32 global scale (`weight_scale_2`).
    pub scale2: f32,
}

/// Dequant one row-block: `out[r*k16*16 + c] = E2M1(nibble(r, c)) ×
/// E4M3(scale(r, c/16)) × scale2`. `out.len()` must be `n * k16 * 16`.
pub fn dequant(view: &Nvfp4View<'_>, out: &mut [f32]) {
    let k2 = view.k16 * 8;
    assert_eq!(
        out.len(),
        view.n * view.k16 * GROUP,
        "dequant: out must be n*k16*16 elements"
    );
    assert!(
        view.codes.len() >= view.n * k2,
        "dequant: codes too small for n×k2"
    );
    let scales = untile_scales(view.scales_tiled, view.n, view.k16);
    for r in 0..view.n {
        for c in 0..view.k16 * GROUP {
            let byte = view.codes[r * k2 + c / 2];
            let nibble = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let scale = crate::e4m3::e4m3_to_f32(scales[r * view.k16 + c / GROUP]);
            out[r * view.k16 * GROUP + c] = e2m1(nibble) * scale * view.scale2;
        }
    }
}
