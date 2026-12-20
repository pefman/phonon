//! Codec registry. IDs 0–255 are reserved for the GGUF mirror path (never
//! emitted by v0.1.0); 256+ are phonon-native codecs.

/// NVFP4 planes: E2M1 codes K-packed row-major + re-tiled E4M3 block scales.
pub const CODEC_NVFP4_PLANES: u16 = 256;
/// MXFP4 — reserved for a later format version; present in the registry, no
/// tensor uses it in v0.1.0.
pub const CODEC_MXFP4_RESERVED: u16 = 257;
/// FP8 E4M3 (PLE ngram shards).
pub const CODEC_FP8_E4M3: u16 = 258;
/// BF16 passthrough (dense, MTP).
pub const CODEC_BF16: u16 = 259;

/// Human-readable name for a codec ID (spec registry).
pub fn codec_name(id: u16) -> &'static str {
    match id {
        CODEC_NVFP4_PLANES => "NVFP4_PLANES",
        CODEC_MXFP4_RESERVED => "MXFP4_RESERVED",
        CODEC_FP8_E4M3 => "FP8_E4M3",
        CODEC_BF16 => "BF16",
        _ => "UNKNOWN",
    }
}
