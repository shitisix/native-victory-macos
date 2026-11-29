//! Block-compressed (BC1-BC7) and shared-exponent (RGB9E5) texels, as image reads return them.
//!
//! GFX10's unified image format numbers ([Mesa] `GFX10_FORMAT_*`): 132 is 5_9_9_9 float, 169-182
//! the BC formats. A BC image's addresses are block addresses (a block is the element: 8 bytes
//! for BC1 and BC4, 16 for the rest); a texel's channels are decoded from its block. The host
//! decodes these on the GPU, so there is no host decoder to share; the algorithms are the public
//! D3D11 ones (BC6H and BC7 per the Khronos Data Format Specification).

use crate::bc_tables::{ANCHOR2, ANCHOR3A, ANCHOR3B, PART2, PART3};
use crate::float;
use std::sync::OnceLock;

pub const RGB9E5: u32 = 132;
/// 16-bit B5G5R5A1 (DXGI's layout: blue in bits 4:0, green 9:5, red 14:10, alpha 15), unorm.
pub const B5G5R5A1: u32 = 133;
/// RGBA8 with sRGB colour channels, as reads return them (linear).
pub const RGBA8_SRGB: u32 = 134;
/// A depth and stencil texel of 8 bytes: the f32 depth, the stencil byte, 3 zeros; reads give
/// the depth in x and the stencil (an integer) in y.
pub const D32_S8: u32 = 135;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bc {
    /// 1 to 7 (BC6H is 6).
    pub kind: u8,
    pub srgb: bool,
    /// BC4, BC5 (snorm) and BC6H (signed float).
    pub signed: bool,
}

pub fn bc_format(format: u32) -> Option<Bc> {
    let (kind, srgb, signed) = match format {
        169 | 170 => (1, format == 170, false),
        171 | 172 => (2, format == 172, false),
        173 | 174 => (3, format == 174, false),
        175 | 176 => (4, false, format == 176),
        177 | 178 => (5, false, format == 178),
        179 | 180 => (6, false, format == 180),
        181 | 182 => (7, format == 182, false),
        _ => return None,
    };
    Some(Bc { kind, srgb, signed })
}

impl Bc {
    pub fn block_bytes(self) -> usize {
        if matches!(self.kind, 1 | 4) { 8 } else { 16 }
    }

    /// The four channels (f32 bits) of texel (x, y) of a block, x and y in 0..4.
    pub fn texel(self, block: &[u8], x: usize, y: usize) -> [u32; 4] {
        let mut b = [0u8; 16];
        let n = block.len().min(16);
        b[..n].copy_from_slice(&block[..n]);
        let i = y * 4 + x;
        // Colour channels are exact (f32 of the rational value): the 8-bit endpoints are
        // interpolated without rounding back to 8 bits, and sRGB colour (never alpha) goes
        // through the exact transfer function after the decode.
        let color = |c: [f64; 4], srgb: bool| -> [u32; 4] {
            let ch = |v: f64| if srgb { srgb_to_linear_f(v) } else { (v as f32).to_bits() };
            [ch(c[0]), ch(c[1]), ch(c[2]), (c[3] as f32).to_bits()]
        };
        match self.kind {
            1 => color(bc1(&b[..8], false)[i], self.srgb),
            2 => {
                let mut c = bc1(&b[8..16], true)[i];
                c[3] = f64::from(b[i / 2] >> (4 * (i % 2)) & 15) / 15.0;
                color(c, self.srgb)
            }
            3 => {
                let mut c = bc1(&b[8..16], true)[i];
                c[3] = alpha_block(&b[..8], false)[i];
                color(c, self.srgb)
            }
            4 => single(&b[..8], self.signed, i),
            5 => {
                let r = single(&b[..8], self.signed, i);
                let g = single(&b[8..16], self.signed, i);
                [r[0], g[0], 0, 1f32.to_bits()]
            }
            6 => bc6h(&b, self.signed)[i],
            _ => color(bc7(&b)[i].map(|v| f64::from(v) / 255.0), self.srgb),
        }
    }
}
pub(crate) fn srgb_to_linear(v: u8) -> u32 {
    srgb_to_linear_f(f64::from(v) / 255.0)
}
/// The exact sRGB decoding (IEC 61966-2-1) of an encoded value in 0..=1.
pub(crate) fn srgb_to_linear_f(c: f64) -> u32 {
    let l = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    (l as f32).to_bits()
}

fn expand565(c: u16) -> [u8; 3] {
    let (r, g, b) = (u32::from(c >> 11), u32::from(c >> 5 & 63), u32::from(c & 31));
    [(r << 3 | r >> 2) as u8, (g << 2 | g >> 4) as u8, (b << 3 | b >> 2) as u8]
}

/// The 16 texels of an 8-byte colour block, channels in 0..=1. Endpoints are the 5:6:5 values
/// replicated to 8 bits; the two interpolated colours are exact ((2a+b)/3), not truncated.
/// BC1's three-colour mode (`c0 <= c1`) has a transparent black fourth colour (punch-through
/// alpha); BC2 and BC3 colour blocks are always four-colour.
fn bc1(b: &[u8], four: bool) -> [[f64; 4]; 16] {
    let (c0, c1) = (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]));
    let (e0, e1) = (expand565(c0), expand565(c1));
    let mix = |wa: u32, wb: u32, d: u32| -> [f64; 4] {
        let c: [f64; 3] = std::array::from_fn(|k| {
            f64::from(wa * u32::from(e0[k]) + wb * u32::from(e1[k])) / f64::from(d * 255)
        });
        [c[0], c[1], c[2], 1.0]
    };
    let full = |e: [u8; 3]| [0, 1, 2].map(|k| f64::from(e[k]) / 255.0);
    let (f0, f1) = (full(e0), full(e1));
    let mut pal = [[f0[0], f0[1], f0[2], 1.0], [f1[0], f1[1], f1[2], 1.0], [0.0; 4], [0.0; 4]];
    if four || c0 > c1 {
        pal[2] = mix(2, 1, 3);
        pal[3] = mix(1, 2, 3);
    } else {
        pal[2] = mix(1, 1, 2);
    }
    let bits = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    std::array::from_fn(|i| pal[(bits >> (2 * i) & 3) as usize])
}
/// The 16 values (0..=1) of an 8-byte BC3 alpha / BC4 block: the 8 palette entries are exact
/// interpolations, not rounded to 8 bits. `signed` is BC4 snorm (-1..=1; -128 is -1).
fn alpha_block(b: &[u8], signed: bool) -> [f64; 16] {
    let (a0, a1, hi) = if signed {
        let s = |x: u8| f64::from((x as i8).max(-127)) / 127.0;
        (s(b[0]), s(b[1]), b[0] as i8 > b[1] as i8)
    } else {
        (f64::from(b[0]) / 255.0, f64::from(b[1]) / 255.0, b[0] > b[1])
    };
    let mut pal = [0f64; 8];
    pal[0] = a0;
    pal[1] = a1;
    if hi {
        for k in 1..7 {
            pal[k + 1] = ((7 - k) as f64 * a0 + k as f64 * a1) / 7.0;
        }
    } else {
        for k in 1..5 {
            pal[k + 1] = ((5 - k) as f64 * a0 + k as f64 * a1) / 5.0;
        }
        pal[6] = if signed { -1.0 } else { 0.0 };
        pal[7] = 1.0;
    }
    let bits = b[2..8].iter().enumerate().fold(0u64, |acc, (i, &v)| acc | u64::from(v) << (8 * i));
    std::array::from_fn(|i| pal[(bits >> (3 * i) & 7) as usize])
}
/// One channel of BC4 or BC5 (the other channels of the caller's texel are set by it).
fn single(b: &[u8], signed: bool, i: usize) -> [u32; 4] {
    let v = alpha_block(b, signed)[i] as f32;
    [v.to_bits(), 0, 0, 1f32.to_bits()]
}
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn new(b: &[u8; 16]) -> Bits {
        Bits { v: u128::from_le_bytes(*b), at: 0 }
    }

    fn take(&mut self, n: u32) -> u32 {
        let x = (self.v >> self.at & ((1u128 << n) - 1)) as u32;
        self.at += n;
        x
    }
}

const WEIGHTS2: [u32; 4] = [0, 21, 43, 64];
const WEIGHTS3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

fn weight(bits: u32, i: u32) -> u32 {
    match bits {
        2 => WEIGHTS2[i as usize],
        3 => WEIGHTS3[i as usize],
        _ => WEIGHTS4[i as usize],
    }
}

fn lerp(a: u32, b: u32, w: u32) -> u32 {
    (a * (64 - w) + b * w + 32) >> 6
}

fn subset_of(subsets: u32, part: usize, i: usize) -> usize {
    match subsets {
        1 => 0,
        2 => (PART2[part] >> i & 1) as usize,
        _ => (PART3[part] >> (2 * i) & 3) as usize,
    }
}

fn anchors(subsets: u32, part: usize) -> [usize; 3] {
    match subsets {
        1 => [0, 99, 99],
        2 => [0, usize::from(ANCHOR2[part]), 99],
        _ => [0, usize::from(ANCHOR3A[part]), usize::from(ANCHOR3B[part])],
    }
}

/// The 16 RGBA texels of a BC7 block (an invalid mode decodes to zeros).
fn bc7(b: &[u8; 16]) -> [[u8; 4]; 16] {
    let mode = b[0].trailing_zeros();
    if mode > 7 {
        return [[0; 4]; 16];
    }
    // subsets, partition bits, rotation bits, index-selection bit, colour bits, alpha bits,
    // p-bit per endpoint, shared p-bit, index bits, second index bits.
    type Layout = (u32, u32, u32, u32, u32, u32, bool, bool, u32, u32);
    const M: [Layout; 8] = [
        (3, 4, 0, 0, 4, 0, true, false, 3, 0),
        (2, 6, 0, 0, 6, 0, false, true, 3, 0),
        (3, 6, 0, 0, 5, 0, false, false, 2, 0),
        (2, 6, 0, 0, 7, 0, true, false, 2, 0),
        (1, 0, 2, 1, 5, 6, false, false, 2, 3),
        (1, 0, 2, 0, 7, 8, false, false, 2, 2),
        (1, 0, 0, 0, 7, 7, true, false, 4, 0),
        (2, 6, 0, 0, 5, 5, true, false, 2, 0),
    ];
    let (subsets, pb, rb, isb, cb, ab, pbit, shared, ib, ib2) = M[mode as usize];
    let mut r = Bits::new(b);
    r.take(mode + 1);
    let part = r.take(pb) as usize;
    let rot = r.take(rb);
    let isb = r.take(isb) != 0;
    let n = subsets as usize * 2;
    let mut ep = [[0u32; 4]; 6];
    for c in 0..3 {
        for e in ep.iter_mut().take(n) {
            e[c] = r.take(cb);
        }
    }
    if ab > 0 {
        for e in ep.iter_mut().take(n) {
            e[3] = r.take(ab);
        }
    }
    let mut p = [0u32; 6];
    if pbit {
        for q in p.iter_mut().take(n) {
            *q = r.take(1);
        }
    } else if shared {
        for s in 0..subsets as usize {
            let v = r.take(1);
            p[2 * s] = v;
            p[2 * s + 1] = v;
        }
    }
    let (cbits, abits) = if pbit || shared { (cb + 1, if ab > 0 { ab + 1 } else { 0 }) } else { (cb, ab) };
    for (k, e) in ep.iter_mut().enumerate().take(n) {
        for (c, v) in e.iter_mut().enumerate() {
            let bits = if c < 3 { cbits } else { abits };
            if bits == 0 {
                *v = 255;
                continue;
            }
            if pbit || shared {
                *v = *v << 1 | p[k];
            }
            *v = *v << (8 - bits) | *v >> (2 * bits - 8);
        }
    }
    let anc = anchors(subsets, part);
    let read_indices = |r: &mut Bits, bits: u32| -> [u32; 16] {
        std::array::from_fn(|i| {
            let s = subset_of(subsets, part, i);
            r.take(if anc[s] == i { bits - 1 } else { bits })
        })
    };
    let idx = read_indices(&mut r, ib);
    let idx2 = if ib2 > 0 { read_indices(&mut r, ib2) } else { idx };
    std::array::from_fn(|i| {
        let s = subset_of(subsets, part, i);
        let (e0, e1) = (ep[2 * s], ep[2 * s + 1]);
        let (cbits_i, abits_i, ci, ai) = if ib2 == 0 {
            (ib, ib, idx[i], idx[i])
        } else if isb {
            (ib2, ib, idx2[i], idx[i])
        } else {
            (ib, ib2, idx[i], idx2[i])
        };
        let mut o = [0u32; 4];
        for c in 0..3 {
            o[c] = lerp(e0[c], e1[c], weight(cbits_i, ci));
        }
        o[3] = if ab == 0 { 255 } else { lerp(e0[3], e1[3], weight(abits_i, ai)) };
        match rot {
            1 => o.swap(0, 3),
            2 => o.swap(1, 3),
            3 => o.swap(2, 3),
            _ => {}
        }
        o.map(|v| v as u8)
    })
}

// BC6H. Each mode's header is the stream of (field, bit range) of the D3D11 tables: a field is
// a component letter (r, g, b), an endpoint letter (w x y z: the base, then the three others
// of a transformed block) and a bit range; `[a:b]` with a >= b lists bits b upwards, with
// a < b the bits b down to a.
const BC6_MODES: [&str; 14] = [
    "m[1:0] gy[4] by[4] bz[4] rw[9:0] gw[9:0] bw[9:0] rx[4:0] gz[4] gy[3:0] gx[4:0] bz[0] gz[3:0] bx[4:0] bz[1] by[3:0] ry[4:0] bz[2] rz[4:0] bz[3] d[4:0]",
    "m[1:0] gy[5] gz[4] gz[5] rw[6:0] bz[0] bz[1] by[4] gw[6:0] by[5] bz[2] gy[4] bw[6:0] bz[3] bz[5] bz[4] rx[5:0] gy[3:0] gx[5:0] gz[3:0] bx[5:0] by[3:0] ry[5:0] rz[5:0] d[4:0]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[4:0] rw[10] gy[3:0] gx[3:0] gw[10] bz[0] gz[3:0] bx[3:0] bw[10] bz[1] by[3:0] ry[4:0] bz[2] rz[4:0] bz[3] d[4:0]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[3:0] rw[10] gz[4] gy[3:0] gx[4:0] gw[10] gz[3:0] bx[3:0] bw[10] bz[1] by[3:0] ry[3:0] bz[0] bz[2] rz[3:0] gy[4] bz[3] d[4:0]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[3:0] rw[10] by[4] gy[3:0] gx[3:0] gw[10] bz[0] gz[3:0] bx[4:0] bw[10] by[3:0] ry[3:0] bz[1] bz[2] rz[3:0] bz[4] bz[3] d[4:0]",
    "m[4:0] rw[8:0] by[4] gw[8:0] gy[4] bw[8:0] bz[4] rx[4:0] gz[4] gy[3:0] gx[4:0] bz[0] gz[3:0] bx[4:0] bz[1] by[3:0] ry[4:0] bz[2] rz[4:0] bz[3] d[4:0]",
    "m[4:0] rw[7:0] gz[4] by[4] gw[7:0] bz[2] gy[4] bw[7:0] bz[3] bz[4] rx[5:0] gy[3:0] gx[4:0] bz[0] gz[3:0] bx[4:0] bz[1] by[3:0] ry[5:0] rz[5:0] d[4:0]",
    "m[4:0] rw[7:0] bz[0] by[4] gw[7:0] gy[5] gy[4] bw[7:0] gz[5] bz[4] rx[4:0] gz[4] gy[3:0] gx[5:0] gz[3:0] bx[4:0] bz[1] by[3:0] ry[4:0] bz[2] rz[4:0] bz[3] d[4:0]",
    "m[4:0] rw[7:0] bz[1] by[4] gw[7:0] by[5] gy[4] bw[7:0] bz[5] bz[4] rx[4:0] gz[4] gy[3:0] gx[4:0] bz[0] gz[3:0] bx[5:0] by[3:0] ry[4:0] bz[2] rz[4:0] bz[3] d[4:0]",
    "m[4:0] rw[5:0] gz[4] bz[0] bz[1] by[4] gw[5:0] gy[5] by[5] bz[2] gy[4] bw[5:0] gz[5] bz[3] bz[5] bz[4] rx[5:0] gy[3:0] gx[5:0] gz[3:0] bx[5:0] by[3:0] ry[5:0] rz[5:0] d[4:0]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[9:0] gx[9:0] bx[9:0]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[8:0] rw[10] gx[8:0] gw[10] bx[8:0] bw[10]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[7:0] rw[10:11] gx[7:0] gw[10:11] bx[7:0] bw[10:11]",
    "m[4:0] rw[9:0] gw[9:0] bw[9:0] rx[3:0] rw[10:15] gx[3:0] gw[10:15] bx[3:0] bw[10:15]",
];

/// Per mode: endpoint precision, the deltas' bits (r, g, b), whether endpoints are deltas, two
/// subsets.
const BC6_INFO: [(u32, [u32; 3], bool, bool); 14] = [
    (10, [5, 5, 5], true, true),
    (7, [6, 6, 6], true, true),
    (11, [5, 4, 4], true, true),
    (11, [4, 5, 4], true, true),
    (11, [4, 4, 5], true, true),
    (9, [5, 5, 5], true, true),
    (8, [6, 5, 5], true, true),
    (8, [5, 6, 5], true, true),
    (8, [5, 5, 6], true, true),
    (6, [6, 6, 6], false, true),
    (10, [10, 10, 10], false, false),
    (11, [9, 9, 9], true, false),
    (12, [8, 8, 8], true, false),
    (16, [4, 4, 4], true, false),
];

type Field = (u8, u8, u8);

fn bc6_layouts() -> &'static [Vec<Field>; 14] {
    static L: OnceLock<[Vec<Field>; 14]> = OnceLock::new();
    L.get_or_init(|| {
        std::array::from_fn(|m| {
            let mut out = Vec::new();
            for tok in BC6_MODES[m].split(' ') {
                let (name, range) = tok.split_once('[').unwrap();
                let range = range.trim_end_matches(']');
                let (a, b) = range.split_once(':').map_or_else(|| (range.parse().unwrap(), range.parse().unwrap()), |(a, b)| (a.parse::<u8>().unwrap(), b.parse::<u8>().unwrap()));
                let n = name.as_bytes();
                let (comp, end) = (n[0], n.get(1).copied().unwrap_or(0));
                if a >= b {
                    for bit in b..=a {
                        out.push((comp, end, bit));
                    }
                } else {
                    for bit in (a..=b).rev() {
                        out.push((comp, end, bit));
                    }
                }
            }
            out
        })
    })
}

fn unquantize(v: i32, bits: u32, signed: bool) -> i32 {
    if signed {
        if bits >= 16 {
            return v;
        }
        let (neg, a) = (v < 0, v.abs());
        let x = if a == 0 {
            0
        } else if a >= (1 << (bits - 1)) - 1 {
            0x7FFF
        } else {
            ((a << 15) + 0x4000) >> (bits - 1)
        };
        if neg { -x } else { x }
    } else if bits >= 15 {
        v
    } else if v == 0 {
        0
    } else if v == (1 << bits) - 1 {
        0xFFFF
    } else {
        ((v << 16) + 0x8000) >> bits
    }
}

fn finish(v: i32, signed: bool) -> u32 {
    let half = if signed {
        if v < 0 { (((-v) * 31) >> 5) as u32 | 0x8000 } else { ((v * 31) >> 5) as u32 }
    } else {
        ((v * 31) >> 6) as u32
    };
    float::f16_to_f32(half).to_bits()
}

fn bc6h(b: &[u8; 16], signed: bool) -> [[u32; 4]; 16] {
    let one = 1f32.to_bits();
    let zero = [[0, 0, 0, one]; 16];
    let code = b[0] & 31;
    let mode = if code & 3 < 2 {
        (code & 3) as usize
    } else {
        match code {
            2 => 2,
            6 => 3,
            10 => 4,
            14 => 5,
            18 => 6,
            22 => 7,
            26 => 8,
            30 => 9,
            3 => 10,
            7 => 11,
            11 => 12,
            15 => 13,
            _ => return zero,
        }
    };
    let (prec, dbits, transformed, two) = BC6_INFO[mode];
    let mut r = Bits::new(b);
    // [comp r g b][endpoint w x y z] raw bits, then partition.
    let mut raw = [[0i32; 4]; 3];
    let mut part = 0usize;
    for &(comp, end, bit) in &bc6_layouts()[mode] {
        let v = r.take(1) as i32;
        match comp {
            b'm' => {}
            b'd' => part |= (v as usize) << bit,
            _ => {
                let c = usize::from(comp == b'g') + 2 * usize::from(comp == b'b');
                let e = usize::from(end - b'w').min(3);
                raw[c][e] |= v << bit;
            }
        }
    }
    let ext = |v: i32, bits: u32| -> i32 { v << (32 - bits) >> (32 - bits) };
    let ends = if two { 4 } else { 2 };
    let mut ep = [[0i32; 3]; 4];
    for c in 0..3 {
        let base = if signed { ext(raw[c][0], prec) } else { raw[c][0] };
        ep[0][c] = base;
        for e in 1..ends {
            let d = raw[c][e];
            ep[e][c] = if transformed {
                let v = (base + ext(d, dbits[c])) & ((1 << prec) - 1);
                if signed { ext(v, prec) } else { v }
            } else if signed {
                ext(d, prec)
            } else {
                d
            };
        }
    }
    let un: Vec<[i32; 3]> = ep.iter().take(ends).map(|e| [0, 1, 2].map(|c| unquantize(e[c], prec, signed))).collect();
    let (ib, subsets) = if two { (3, 2) } else { (4, 1) };
    let anc = anchors(subsets, part);
    let mut idx = [0u32; 16];
    for (i, x) in idx.iter_mut().enumerate() {
        let s = subset_of(subsets, part, i);
        *x = r.take(if anc[s] == i { ib - 1 } else { ib });
    }
    std::array::from_fn(|i| {
        let s = subset_of(subsets, part, i);
        let w = weight(ib, idx[i]) as i32;
        let ch = |c: usize| -> u32 {
            let (e0, e1) = (un[2 * s][c], un[2 * s + 1][c]);
            finish((e0 * (64 - w) + e1 * w + 32) >> 6, signed)
        };
        [ch(0), ch(1), ch(2), one]
    })
}

/// R9G9B9E5: three 9-bit mantissas and a shared 5-bit exponent (bias 15) in a dword, as
/// (r, g, b, 1.0) f32 bits.
pub fn rgb9e5(v: u32) -> [u32; 4] {
    let scale = (2f64).powi((v >> 27) as i32 - 15 - 9);
    let ch = |k: u32| ((f64::from(v >> (9 * k) & 0x1FF)) * scale) as f32;
    [ch(0).to_bits(), ch(1).to_bits(), ch(2).to_bits(), 1f32.to_bits()]
}
