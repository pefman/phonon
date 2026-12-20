//! BF16 mirror: the top 16 bits of an f32. Decode is a shift + bit-cast.

/// Decode one BF16 bit pattern to f32 (`bits << 16`, bit-cast).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Decode LE byte pairs (`src[2i] | src[2i+1] << 8`) to f32.
pub fn bf16_bytes_to_f32(src: &[u8]) -> Vec<f32> {
    assert!(src.len() % 2 == 0, "bf16 bytes must be an even count");
    src.chunks_exact(2)
        .map(|p| bf16_to_f32(u16::from_le_bytes([p[0], p[1]])))
        .collect()
}
