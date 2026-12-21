//! Phonon format v1 codec mirrors — pure `std`, zero runtime deps.
//!
//! These are the *reference* mirrors of the pack's on-disk layouts: the
//! importer tiles with them, the v0.2.0 golden-output tests dequantize with
//! them, and the GPU kernels must agree with them element-for-element.

pub mod bf16;
pub mod e4m3;
pub mod nvfp4;

pub use bf16::{bf16_bytes_to_f32, bf16_to_f32};
pub use e4m3::e4m3_to_f32;
pub use nvfp4::{dequant, e2m1, tile_scales, untile_scales, Nvfp4View, GROUP, TILE_COLS, TILE_ROWS};
