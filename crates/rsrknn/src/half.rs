//! Minimal IEEE-754 binary16 helpers (no external crates), implemented with
//! integer bit manipulation (no floats/log/pow calls).

/// Convert a `f32` to binary16 bits (round to nearest, ties to even).
#[inline]
pub fn from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased >= -14 {
        let mut m = (mant >> 13) as u32;
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                let e = unbiased + 1;
                if e > 15 {
                    return sign | 0x7c00;
                }
                return sign | (((e + 15) as u16) << 10);
            }
        }
        return sign | (((unbiased + 15) as u16) << 10) | (m as u16);
    }
    // subnormal
    let shift = (-(unbiased + 1)) as u32; // 1..=10
    let full = mant | (1 << 23);
    let mut f = full >> shift;
    let rem = full & ((1 << shift) - 1);
    let half_bit = 1 << (shift - 1);
    if rem > half_bit || (rem == half_bit && (f & 1) == 1) {
        f += 1;
    }
    if f >= 0x400 {
        return sign | (1 << 10);
    }
    sign | (f as u16)
}

/// Convert binary16 bits to `f32`.
#[inline]
pub fn to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp != 0 && exp != 31 {
        return f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13));
    }
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // subnormal: value = frac * 2^-24
        let v = (frac as f32) * (1.0 / 16777216.0);
        return if sign != 0 { -v } else { v };
    }
    // inf / nan
    let f = f32::from_bits(0x7f80_0000 | (frac << 13));
    if sign != 0 {
        -f
    } else {
        f
    }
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
        assert_eq!(from_f32(6.0), 0x4600);
        assert_eq!(to_f32(0x3c00), 1.0);
        assert_eq!(to_f32(0x7c00), f32::INFINITY);
    }

    #[test]
    fn rounding_and_specials() {
        // 1 + 2^-11 rounds to 1.0 (ties to even), 1 + 2^-10 rounds up to 1.0009765625
        assert_eq!(from_f32(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(from_f32(1.0 + 1.0 / 1024.0), 0x3c01);
        // overflow
        assert_eq!(from_f32(70000.0), 0x7c00);
        // subnormal: 2^-24 = 0x0001
        assert_eq!(from_f32(1.0 / 16777216.0), 0x0001);
        assert_eq!(to_f32(0x0001), 1.0 / 16777216.0);
        assert_eq!(from_f32(-1.0 / 16777216.0), 0x8001);
        // exact round trip over all finite positive half values
        for b in 0u16..0x7c00 {
            let f = to_f32(b);
            let b2 = from_f32(f);
            assert_eq!(b, b2, "half {b:#06x} roundtrip");
        }
    }
}
