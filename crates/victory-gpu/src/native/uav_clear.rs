//! `ClearUnorderedAccessViewUint` / `...Float` on the native host: what value a view's texels or
//! elements get (D3D12's rules), decided on the CPU; the GPU work is `Cmd::ClearTexture` /
//! `Cmd::ClearBuffer` (a kernel in `victory_metal::gfx`) or a byte fill.
//!
//! D3D12: `...Uint` copies the low n bits of value i into channel i, n the channel's width,
//! whatever the format's kind (so a float target gets the bits); `...Float` converts value i to the
//! channel's kind. A raw or structured buffer takes value 0 in every dword.

use victory_backend::resources::{ClearValue, Format};

/// The format the clear writes a texture view of `format` in, and the value it writes, or `None`
/// when the host has no way to write those bits (logged by the caller).
pub(crate) fn texture_value(format: Format, values: [u32; 4], float: bool) -> Option<(Format, ClearValue)> {
    use Format::*;
    let uint = |f: Format, bits: [u32; 4]| {
        let v = std::array::from_fn(|i| if bits[i] >= 32 { values[i] } else { values[i] & ((1 << bits[i]) - 1) });
        (f, ClearValue::Uint(v))
    };
    let floats = values.map(f32::from_bits);
    // Integer formats: the value as it is (masked to the channel), or the float converted.
    let integer = match format {
        Rgba8Uint | R8Uint | Rg8Uint => Some([8; 4]),
        R32Uint | Rg32Uint | Rgba32Uint => Some([32; 4]),
        Rg16Uint | R16Uint | Rgba16Uint => Some([16; 4]),
        Rgb10a2Uint => Some([10, 10, 10, 2]),
        _ => None,
    };
    if let Some(bits) = integer {
        let v = if float { floats.map(|f| f as u32) } else { values };
        let v: [u32; 4] = std::array::from_fn(|i| if bits[i] >= 32 { v[i] } else { v[i].min((1 << bits[i]) - 1) });
        return Some(if float { (format, ClearValue::Uint(v)) } else { uint(format, bits) });
    }
    if matches!(format, D32Float | D32FloatS8 | D16Unorm) || format.block().0 != 1 {
        return None;
    }
    if float {
        return Some((format, ClearValue::Float(floats)));
    }
    // `...Uint` of a float, normalized or packed format: the bits, through a view of an integer
    // format of the same layout.
    let bgra = |v: [u32; 4]| [v[2], v[1], v[0], v[3]];
    Some(match format {
        R32Float => uint(R32Uint, [32; 4]),
        Rg32Float => uint(Rg32Uint, [32; 4]),
        Rgba32Float => uint(Rgba32Uint, [32; 4]),
        Rgba16Float | Rgba16Unorm | Rgba16Snorm => uint(Rgba16Uint, [16; 4]),
        Rg16Float | Rg16Unorm | Rg16Snorm => uint(Rg16Uint, [16; 4]),
        R16Float | R16Unorm | R16Snorm => uint(R16Uint, [16; 4]),
        Rgba8Unorm | Rgba8UnormSrgb | Rgba8Snorm => uint(Rgba8Uint, [8; 4]),
        // Channel 0 is red in the value, blue in memory.
        Bgra8Unorm | Bgra8UnormSrgb => {
            let (f, v) = uint(Rgba8Uint, [8; 4]);
            let ClearValue::Uint(v) = v else { unreachable!() };
            (f, ClearValue::Uint(bgra(v)))
        }
        Rg8Unorm | Rg8Snorm => uint(Rg8Uint, [8; 4]),
        R8Unorm => uint(R8Uint, [8; 4]),
        Rgb10a2Unorm => uint(Rgb10a2Uint, [10, 10, 10, 2]),
        Rg11b10Float => (R32Uint, ClearValue::Uint([pack(&values, &[11, 11, 10]) as u32, 0, 0, 0])),
        Rgb9e5Float => (R32Uint, ClearValue::Uint([pack(&values, &[9, 9, 9, 5]) as u32, 0, 0, 0])),
        // Zero bits are 0.0 in every float and normalized format.
        _ if values == [0; 4] => (format, ClearValue::Float([0.0; 4])),
        _ => return None,
    })
}

/// The low `bits[i]` bits of each value, channel 0 lowest.
fn pack(values: &[u32], bits: &[u32]) -> u128 {
    let mut out = 0u128;
    let mut at = 0;
    for (v, &n) in values.iter().zip(bits) {
        out |= (u128::from(*v) & ((1u128 << n) - 1)) << at;
        at += n;
    }
    out
}

/// The nearest half float of `f` (round to nearest even, overflow to infinity).
fn half(f: f32) -> u32 {
    let b = f.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        return sign | (r + u32::from(rem > mid || (rem == mid && r & 1 == 1)));
    }
    let r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    sign | (r + u32::from(rem > 0x1000 || (rem == 0x1000 && r & 1 == 1)))
}

/// One element of a buffer view (DXGI `dxgi`, structure `stride`, `raw` flag) cleared to
/// `values`: the dwords it repeats in (`pattern`, `words`), or `None` for a format the host does
/// not pack.
pub(crate) fn buffer_pattern(dxgi: u32, stride: u32, raw: bool, values: [u32; 4], float: bool) -> Option<([u32; 4], usize)> {
    if raw || stride > 0 {
        return Some(([values[0]; 4], 1));
    }
    // Channels, bits each, kind: u(int), s(int), f(loat), n (unorm), m (snorm).
    let code = crate::resource::pc_format(dxgi);
    let (channels, bits, kind) = match code {
        1 | 3 => (4, 32, 'u'),
        2 => (4, 32, 'f'),
        4 => (4, 32, 's'),
        5 | 7 => (3, 32, 'u'),
        6 => (3, 32, 'f'),
        8 => (3, 32, 's'),
        9 | 12 => (4, 16, 'u'),
        10 => (4, 16, 'f'),
        11 => (4, 16, 'n'),
        13 => (4, 16, 'm'),
        14 => (4, 16, 's'),
        15 | 17 => (2, 32, 'u'),
        16 => (2, 32, 'f'),
        18 => (2, 32, 's'),
        27 | 30 => (4, 8, 'u'),
        28 => (4, 8, 'n'),
        31 => (4, 8, 'm'),
        32 => (4, 8, 's'),
        33 | 36 => (2, 16, 'u'),
        34 => (2, 16, 'f'),
        35 => (2, 16, 'n'),
        37 => (2, 16, 'm'),
        38 => (2, 16, 's'),
        39 | 42 => (1, 32, 'u'),
        41 => (1, 32, 'f'),
        43 => (1, 32, 's'),
        48 | 50 => (2, 8, 'u'),
        49 => (2, 8, 'n'),
        51 => (2, 8, 'm'),
        52 => (2, 8, 's'),
        53 | 57 => (1, 16, 'u'),
        54 => (1, 16, 'f'),
        56 => (1, 16, 'n'),
        58 => (1, 16, 'm'),
        59 => (1, 16, 's'),
        60 | 62 => (1, 8, 'u'),
        61 => (1, 8, 'n'),
        63 => (1, 8, 'm'),
        64 => (1, 8, 's'),
        23 | 25 if !float => return Some(spread(pack(&values, &[10, 10, 10, 2]), 4)),
        24 if float => {
            let v = values.map(|v| f32::from_bits(v).clamp(0.0, 1.0));
            let n = [1023.0, 1023.0, 1023.0, 3.0];
            let q: [u32; 4] = std::array::from_fn(|i| (v[i] * n[i]).round() as u32);
            return Some(spread(pack(&q, &[10, 10, 10, 2]), 4));
        }
        23..=26 if values == [0; 4] => return Some(([0; 4], 1)),
        24 | 26 if !float => return Some(spread(pack(&values, if code == 26 { &[11, 11, 10] } else { &[10, 10, 10, 2] }), 4)),
        _ => return None,
    };
    let max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let channel = |v: u32| -> u32 {
        if !float {
            return v;
        }
        let f = f32::from_bits(v);
        match (kind, bits) {
            ('f', 32) => v,
            ('f', _) => half(f),
            ('u', _) => f as u32,
            ('s', _) => (f as i32) as u32,
            ('n', _) => (f.clamp(0.0, 1.0) * max as f32).round() as u32,
            _ => ((f.clamp(-1.0, 1.0) * (max >> 1) as f32).round() as i32) as u32,
        }
    };
    let v: Vec<u32> = values[..channels].iter().map(|&v| channel(v)).collect();
    Some(spread(pack(&v, &vec![bits; channels]), (channels as u32 * bits / 8) as usize))
}

/// An element of `bytes` bytes held in `packed` as whole dwords (1- and 2-byte elements
/// repeated to fill one).
fn spread(packed: u128, bytes: usize) -> ([u32; 4], usize) {
    let (packed, bytes) = match bytes {
        1 => (packed * 0x0101_0101, 4),
        2 => (packed * 0x0001_0001, 4),
        b => (packed, b),
    };
    (std::array::from_fn(|i| (packed >> (32 * i)) as u32), bytes.div_ceil(4))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_elements_are_packed_as_d3d12_clears_them() {
        // Raw and structured: value 0 in every dword.
        assert_eq!(buffer_pattern(39, 0, true, [7, 8, 9, 10], false), Some(([7; 4], 1)));
        assert_eq!(buffer_pattern(0, 16, false, [7, 8, 9, 10], false), Some(([7; 4], 1)));
        // R32_UINT, R16_UINT (two per dword), R8G8B8A8_UNORM from floats.
        assert_eq!(buffer_pattern(42, 0, false, [5, 0, 0, 0], false).unwrap(), ([5, 0, 0, 0], 1));
        assert_eq!(buffer_pattern(57, 0, false, [0x1_2345, 0, 0, 0], false).unwrap().0[0], 0x2345_2345);
        let rgba = [1.0f32, 0.0, 0.5, 1.0].map(f32::to_bits);
        assert_eq!(buffer_pattern(28, 0, false, rgba, true).unwrap().0[0], 0xFF80_00FF);
        // R16G16_FLOAT of (1, -2).
        assert_eq!(buffer_pattern(34, 0, false, [1.0f32, -2.0, 0.0, 0.0].map(f32::to_bits), true).unwrap().0[0], 0xC000_3C00);
        // R32G32B32A32_UINT: four dwords.
        assert_eq!(buffer_pattern(3, 0, false, [1, 2, 3, 4], false), Some(([1, 2, 3, 4], 4)));
    }

    #[test]
    fn a_uint_clear_of_a_float_texture_writes_its_bits() {
        assert_eq!(
            texture_value(Format::R32Float, [0x3F80_0000, 0, 0, 0], false),
            Some((Format::R32Uint, ClearValue::Uint([0x3F80_0000, 0, 0, 0])))
        );
        assert_eq!(
            texture_value(Format::Rgba16Float, [0x1_3C00, 0, 0, 0], false),
            Some((Format::Rgba16Uint, ClearValue::Uint([0x3C00, 0, 0, 0])))
        );
        assert_eq!(
            texture_value(Format::R32Uint, [2.5f32.to_bits(), 0, 0, 0], true),
            Some((Format::R32Uint, ClearValue::Uint([2, 0, 0, 0])))
        );
        assert_eq!(texture_value(Format::Bc1, [0; 4], false), None);
    }
}
