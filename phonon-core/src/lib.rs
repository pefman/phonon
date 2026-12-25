//! Phonon format pack core: header types, codec registry, dual hash, pack writer.
//!
//! Physical layout (formats 1, 2 and 3, frozen in docs/spec/phonon-format-v{1,2,3}.md):
//! 22-byte preheader -> JSON header (zero-padded to 4096) -> 2 MiB-aligned sections.

pub mod codec;
pub mod error;
pub mod hash;
pub mod header;
pub mod writer;

pub use codec::*;
pub use error::{PhError, Result};
pub use hash::{DualHasher, blake3_128_hex, dual_hash};
pub use header::{
    ExpertProfileCalibration, ExpertProfileHeader, ExpertRecord, Header, ModelInfo, NgramInfo,
    ProjectionRecord, SectionRecord, TensorRecord, compute_profile_counts_blake3,
};
pub use writer::PackWriter;

/// Round x up to the next multiple of a (a must be a power of two).
pub fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// Pack file magic, bytes 0..10. Owner-approved name "PHONONPKG1" is 10 bytes,
/// so the preheader is 22 bytes (magic || version || header_len || flags), not 20.
pub const MAGIC: [u8; 10] = *b"PHONONPKG1";
/// Phonon format version 1 (reference bit-exact pack).
pub const FORMAT_VERSION_V1: u32 = 1;
/// Phonon format version 2 (compact dense + IQ4_NL PLE + optional DFlash 2 drafter).
pub const FORMAT_VERSION_V2: u32 = 2;
/// Phonon format version 3 (v2 layout + optional embedded expert hotness profile).
pub const FORMAT_VERSION_V3: u32 = 3;
/// Minimum pack format version accepted by readers (v1, v2 and v3 all remain readable).
pub const MIN_FORMAT_VERSION: u32 = FORMAT_VERSION_V1;
/// Current Phonon pack format version. Readers accept versions 1, 2, and 3.
pub const FORMAT_VERSION: u32 = FORMAT_VERSION_V3;
/// JSON header is zero-padded to a multiple of this many bytes.
pub const HEADER_ALIGN: usize = 4096;
/// Sections start at multiples of this many bytes and are never split.
pub const SECTION_ALIGN: usize = 2 * 1024 * 1024;
/// Header flags for format versions 1, 2, and 3.
pub const FLAGS_V1: u32 = 0;

/// Returns true if `version` is accepted by this build (versions 1, 2, and 3).
pub fn is_supported_version(version: u32) -> bool {
    (MIN_FORMAT_VERSION..=FORMAT_VERSION).contains(&version)
}
