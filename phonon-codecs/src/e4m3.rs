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

/// Round x to nearest FP8 E4M3FN byte (1 sign, 4 exp bias 7, 3 mantissa;
/// no infinities, max finite = 448.0, 0x7F/0xFF = NaN), ties-to-even.
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    let bits = ax.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f_man = bits & 0x7FFFFF;
    if f_exp < -6 {
        let scaled = ax * 512.0;
        let rounded = scaled.round_ties_even() as u32;
        if rounded >= 8 {
            return sign | 0x08;
        }
        return sign | (rounded as u8);
    }
    let exp_bits = (f_exp + 7) as u32;
    let top3 = f_man >> 20;
    let rem = f_man & 0xFFFFF;
    let half = 0x80000;
    let inc = rem > half || (rem == half && (top3 & 1) == 1);
    let mut raw = (exp_bits << 3) | top3;
    if inc {
        raw += 1;
    }
    if raw >= 0x7F {
        raw = 0x7E;
    }
    sign | (raw as u8)
}
