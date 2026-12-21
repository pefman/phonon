//! Phonon format v1 pack core: header types, codec registry, dual hash, pack writer.
//!
//! Physical layout (format 1, frozen in docs/spec/phonon-format-v1.md):
//! 22-byte preheader → JSON header (zero-padded to 4096) → 2 MiB-aligned sections.

pub mod codec;
pub mod error;
pub mod hash;
pub mod header;
pub mod writer;

pub use codec::*;
pub use error::{PhError, Result};
pub use hash::{DualHasher, blake3_128_hex, dual_hash};
pub use header::{
    ExpertRecord, Header, ModelInfo, NgramInfo, ProjectionRecord, SectionRecord, TensorRecord,
};
pub use writer::PackWriter;

/// Round `x` up to the next multiple of `a` (`a` must be a power of two).
pub fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

/// Pack file magic, bytes 0..10. Owner-approved name "PHONONPKG1" is 10 bytes,
/// so the preheader is 22 bytes (magic ‖ version ‖ header_len ‖ flags), not 20.
pub const MAGIC: [u8; 10] = *b"PHONONPKG1";
/// Phonon pack format version this crate writes. Readers accept N and N−1.
pub const FORMAT_VERSION: u32 = 1;
/// JSON header is zero-padded to a multiple of this many bytes.
pub const HEADER_ALIGN: usize = 4096;
/// Sections start at multiples of this many bytes and are never split.
pub const SECTION_ALIGN: usize = 2 * 1024 * 1024;
/// Header flags for format version 1.
pub const FLAGS_V1: u32 = 0;
