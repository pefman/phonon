//! Phonon format v1 codec mirrors -- pure std, zero runtime deps.
//!
//! These are the reference mirrors of the pack on-disk layouts: the
//! importer tiles with them, the v0.2.0 golden-output tests dequantize with
//! them, and the GPU kernels must agree with them element-for-element.

pub mod bf16;
pub mod e4m3;
pub mod nvfp4;

pub use bf16::{bf16_bytes_to_f32, bf16_to_f32};
pub use e4m3::{e4m3_to_f32, f32_to_e4m3};
pub use nvfp4::{
    GROUP, Nvfp4Quantized, Nvfp4View, TILE_COLS, TILE_ROWS, dequant, e2m1, f32_to_e2m1,
    quantize_nvfp4_bf16, quantize_nvfp4_f32, tile_scales, untile_scales,
};
