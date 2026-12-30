//! Minimal IEEE-754 binary16 helpers (no external crates).

/// Convert a `f32` to binary16 bits (round to nearest, ties to even via `f64` rounding).
pub fn from_f32(x: f32) -> u16 {
    let x = x as f64;
    let sign: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    let ax = x.abs();
    if ax.is_nan() {
        return sign | 0x7e00;
    }
    if ax.is_infinite() || ax >= 65520.0 {
        return sign | 0x7c00;
    }
    if ax == 0.0 {
        return sign;
    }
    let exp = ax.log2().floor() as i32;
    if exp >= -14 {
        let scale = 2f64.powi(10 - exp);
        let m = (ax * scale).round() as i32;
        if m >= 2048 {
            let e = exp + 1;
            if e > 15 {
                return sign | 0x7c00;
            }
            return sign | (((e + 15) as u16) << 10);
        }
        sign | (((exp + 15) as u16) << 10) | ((m - 1024) as u16)
    } else {
        let f = (ax * 2f64.powi(24)).round() as i32;
        if f >= 1024 {
            return sign | (1 << 10);
        }
        sign | (f as u16)
    }
}

/// Convert binary16 bits to `f32`.
pub fn to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            let exp32 = (e + 127) as u32;
            (sign << 31) | (exp32 << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | if frac != 0 { 0x0040_0000 } else { 0 }
    } else {
        let exp32 = (exp as i32 - 15 + 127) as u32;
        (sign << 31) | (exp32 << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_exact_values() {
        for v in [0.0f32, 1.0, -1.0, 2.0, 0.5, 3.0, 4.0, 5.0, 7.0, 8.0, 0.25, 1234.0] {
            let bits = from_f32(v);
            assert_eq!(to_f32(bits), v, "v={v} bits={bits:#x}");
        }
    }

    #[test]
    fn known_bit_patterns() {
        assert_eq!(from_f32(1.0), 0x3c00);
        assert_eq!(from_f32(-2.0), 0xc000);
        assert_eq!(from_f32(0.5), 0x3800);
        assert_eq!(to_f32(0x3c00), 1.0);
        assert_eq!(to_f32(0x7c00), f32::INFINITY);
    }
}
