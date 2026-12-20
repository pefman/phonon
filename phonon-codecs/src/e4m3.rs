//! E4M3FN mirror: S.EEEE.MMMM, exponent bias 7, no infinities.
//! `0x7F`/`0xFF` are NaN; exponent 0 is subnormal (`man × 2^-9`).
//! Max normal = `0x7E` = 448.0.

/// Decode one E4M3FN byte to f32.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b & 0x80) as u32; // → bit 31 after << 24
    let exp = ((b >> 3) & 0x0F) as u32;
    let man = (b & 0x07) as u32;
    let mag = if exp == 0x0F && man == 0x07 {
        0x7FC0_0000u32 // NaN (sign-agnostic)
    } else if exp == 0 {
        // Subnormal or zero: man × 2^-9 — exact in f32 for man ≤ 7.
        let v = (man as f32) * 2.0f32.powi(-9);
        v.to_bits()
    } else {
        // Normal: 2^(exp - 7) × (1 + man/8) → f32 bias 127 = 7 + 120.
        ((exp + 120) << 23) | (man << 20)
    };
    f32::from_bits(mag | (sign << 24))
}
