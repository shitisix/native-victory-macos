//! How a translation's result is compared with the interpreter's, dword by dword.

/// The tolerance of a dword derived from an approximate operation, in f32 ULPs: the
/// interpreter's transcendental results are exact ones rounded, the console's and Metal's are
/// within 1 ULP of the exact (RDNA2 ISA), so two such results may be 2 apart.
pub const ULPS: u32 = 2;

pub fn ulps(a: u32, b: u32) -> u32 {
    let key = |x: u32| if x >> 31 != 0 { 0x8000_0000u32.wrapping_sub(x & 0x7FFF_FFFF) } else { x | 0x8000_0000 };
    key(a).abs_diff(key(b))
}

/// Whether two f32 results derived from approximate operations agree: within [`ULPS`]; zero
/// against a denormal (whether a filter or the transcendental unit flushes is each GPU's own);
/// or, for filtered texels, within 2^-8 of their magnitude (both GPUs weigh texels in 1/256
/// steps; how each rounds the blend is its own).
pub fn close(a: u32, b: u32) -> bool {
    if ulps(a, b) <= ULPS || a & 0x7F80_0000 == 0 && b & 0x7F80_0000 == 0 {
        return true;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    x.is_finite() && y.is_finite() && (x - y).abs() <= x.abs().max(y.abs()) / 256.0
}

/// Whether two dwords differ only in denormal or zero values: as f32s, or as two f16s each of
/// whose differing halves are both denormal or zero (how a side treats denormals, not the
/// program's logic).
pub fn denormal_only(a: u32, b: u32) -> bool {
    if a & 0x7F80_0000 == 0 && b & 0x7F80_0000 == 0 {
        return true;
    }
    let half = |x: u32, k: u32| x >> (16 * k) & 0xFFFF;
    (0..2).all(|k| {
        let (x, y) = (half(a, k), half(b, k));
        x == y || (x & 0x7C00 == 0 && y & 0x7C00 == 0)
    })
}

/// The tolerance of an f16 derived from an approximate operation, in f16 ULPs.
pub const HALF_ULPS: u32 = 1;

pub fn half_ulps(a: u32, b: u32) -> u32 {
    let key = |x: u32| if x >> 15 & 1 != 0 { 0x8000u32 - (x & 0x7FFF) } else { x | 0x8000 };
    key(a & 0xFFFF).abs_diff(key(b & 0xFFFF))
}

/// Whether two dwords holding two packed f16 each (a typed buffer of halves in u32s) agree
/// half by half within [`HALF_ULPS`]; two NaNs agree.
pub fn packed_f16_close(a: u32, b: u32) -> bool {
    let nan = |x: u32| x & 0x7C00 == 0x7C00 && x & 0x3FF != 0;
    (0..2).all(|k| {
        let (x, y) = (a >> (16 * k) & 0xFFFF, b >> (16 * k) & 0xFFFF);
        x == y || nan(x) && nan(y) || !nan(x) && !nan(y) && half_ulps(x, y) <= HALF_ULPS
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_half_is_compared_alone() {
        // 1.0 (0x3C00) and the next half up (0x3C01) in the low half, 2.0 in the high one.
        assert!(packed_f16_close(0x4000_3C00, 0x4000_3C01));
        assert!(packed_f16_close(0x4001_3C01, 0x4000_3C00));
        assert!(!packed_f16_close(0x4000_3C00, 0x4000_3C02));
        // A difference of 1 ULP in the high half does not excuse 2 in the low one.
        assert!(!packed_f16_close(0x4001_3C02, 0x4000_3C00));
    }

    #[test]
    fn ulps_cross_zero_and_binades() {
        assert_eq!(half_ulps(0x0000, 0x8000), 0);
        assert_eq!(half_ulps(0x0001, 0x8001), 2);
        assert_eq!(half_ulps(0x3BFF, 0x3C00), 1);
        assert_eq!(half_ulps(0xBC00, 0xBBFF), 1);
        assert!(packed_f16_close(0x8001, 0x0000_0000));
        assert!(!packed_f16_close(0x7E00, 0x7C00));
        assert!(packed_f16_close(0x7E00, 0x7E01));
    }
}
