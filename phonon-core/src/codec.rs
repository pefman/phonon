//! Codec registry. IDs 0-255 are reserved for the GGUF mirror path (never
//! emitted by Phonon); 256+ are phonon-native codecs.

/// NVFP4 planes: E2M1 codes K-packed row-major + re-tiled E4M3 block scales.
pub const CODEC_NVFP4_PLANES: u16 = 256;
/// MXFP4 — reserved for a later format version; present in the registry, no
/// tensor uses it yet.
pub const CODEC_MXFP4_RESERVED: u16 = 257;
/// FP8 E4M3 (PLE ngram shards in v1).
pub const CODEC_FP8_E4M3: u16 = 258;
/// BF16 passthrough (dense, MTP).
pub const CODEC_BF16: u16 = 259;
/// Per-row symmetric INT8 (v2): row-major i8 codes [N, K] + 16B-aligned f32 scales [N].
pub const CODEC_INT8_ROW: u16 = 260;
/// Per-row FP8 E4M3FN (v2): row-major E4M3FN u8 codes [N, K] + 16B-aligned f32 scales [N].
pub const CODEC_FP8_E4M3_ROW: u16 = 261;
/// IQ4_NL 4.5 bpw (v2): 32-element blocks (2B FP16 signed scale + 16B packed 4-bit indices).
pub const CODEC_IQ4_NL: u16 = 262;

/// Human-readable name for a codec ID (spec registry).
pub fn codec_name(id: u16) -> &'static str {
    match id {
        CODEC_NVFP4_PLANES => "NVFP4_PLANES",
        CODEC_MXFP4_RESERVED => "MXFP4_RESERVED",
        CODEC_FP8_E4M3 => "FP8_E4M3",
        CODEC_BF16 => "BF16",
        CODEC_INT8_ROW => "INT8_ROW",
        CODEC_FP8_E4M3_ROW => "FP8_E4M3_ROW",
        CODEC_IQ4_NL => "IQ4_NL",
        _ => "UNKNOWN",
    }
}
