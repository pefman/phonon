//! Phonon format codec mirrors -- pure std, zero runtime deps.
//!
//! These are the reference mirrors of the pack on-disk layouts: the
//! importer tiles/quantizes with them, the golden/quality tests dequantize with
//! them, and the GPU kernels must agree with them element-for-element.

pub mod bf16;
pub mod e4m3;
pub mod fp8_row;
pub mod int8_row;
pub mod iq4_nl;
pub mod nvfp4;

pub use bf16::{bf16_bytes_to_f32, bf16_to_f32};
pub use e4m3::{e4m3_to_f32, f32_to_e4m3};
pub use fp8_row::{
    dequant_fp8_row, fp8_row_byte_len, fp8_row_scales_offset, quantize_fp8_row_bf16,
    quantize_fp8_row_f32,
};
pub use int8_row::{
    dequant_int8_row, int8_row_byte_len, int8_row_scales_offset, quantize_int8_row_bf16,
    quantize_int8_row_f32,
};
pub use iq4_nl::{
    IQ4_NL_BLOCK, IQ4_NL_BLOCK_BYTES, IQ4_NL_KVALUES, f16_to_f32, f32_to_f16, iq4_nl_dequant_row,
    iq4_nl_row_bytes, quantize_iq4_nl_block, quantize_iq4_nl_row_from_e4m3,
};
pub use nvfp4::{
    GROUP, Nvfp4Quantized, Nvfp4View, TILE_COLS, TILE_ROWS, dequant, e2m1, f32_to_e2m1,
    quantize_nvfp4_bf16, quantize_nvfp4_f32, tile_scales, untile_scales,
};
