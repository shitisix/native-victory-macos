//! Images (MIMG): loads and stores at integer coordinates, `image_get_resinfo`, and sampling
//! (`image_sample*`, `image_gather4*`) with point and bilinear filters at the base mip.
//!
//! The memory layout of a console texture (its swizzle mode) is the host's knowledge:
//! [`Images`] gives the address of a texel. [`LinearImages`] serves descriptors whose
//! swizzle mode is 0 (linear: rows `width` texels apart, slices `height` rows apart, one
//! mip), as a harness makes them.
//!
//! Filtered results are marked approximate (see [`crate::memory::Store::approximate`]): the
//! weights here are the RDNA2 ones (the coordinate times the size rounded to 1/256 of a
//! texel, half up: the repo's `synthetic_tests.rs` measured this on RDNA2), but the blend's
//! own rounding is the hardware's and the host's, neither public.

use crate::exec::{Ctx, Decoded, Event, Stop, read_bytes};
use crate::float::{self, fl};
use crate::memory::{Store, StoreKind};
use crate::wave::Wave;
use victory_shader::gfx10::{Fields, Operand};

/// Image types (T# word 3 [31:28], [ISA] 8.2.5 "Image resource": SQ_RSRC_IMG_*).
pub const IMG_1D: u32 = 8;
pub const IMG_2D: u32 = 9;
pub const IMG_3D: u32 = 10;
pub const IMG_CUBE: u32 = 11;
pub const IMG_1D_ARRAY: u32 = 12;
pub const IMG_2D_ARRAY: u32 = 13;
pub const IMG_2D_MSAA: u32 = 14;
pub const IMG_2D_MSAA_ARRAY: u32 = 15;

/// An image descriptor (T#, GFX10 layout as Mesa's `sid.h` names the fields): words 0-1
/// the address >> 8, word 1 [28:20] the format (GFX10's unified format numbers, the same as
/// buffers'), width - 1 in word 1 [31:30] and word 2 [13:0], height - 1 in word 2 [27:14],
/// word 3 the channel selects [11:0], the swizzle mode [24:20] and the type [31:28], word 4
/// depth - 1 (3D) or the last array slice [12:0].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tsharp {
    pub base: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D image, slices of an array (1 otherwise).
    pub depth: u32,
    pub dst_sel: u32,
    pub sw_mode: u32,
    pub kind: u32,
    /// Samples of an MSAA image (T# word 3 [19:16], LAST_LEVEL, holds log2 of them); 1 otherwise.
    pub samples: u32,
    /// Mip levels (T# word 3 LAST_LEVEL [19:16] + 1; 1 for MSAA images, whose LAST_LEVEL is the sample count).
    pub levels: u32,
    /// BASE_LEVEL [15:12]: the level the view starts at (the sizes above are its own).
    pub base_level: u32,
}

impl Tsharp {
    pub fn decode(w: &[u32; 8]) -> Tsharp {
        let kind = w[3] >> 28;
        Tsharp {
            base: (u64::from(w[0]) | u64::from(w[1] & 0xFF) << 32) << 8,
            format: w[1] >> 20 & 0x1FF,
            width: (w[1] >> 30 | (w[2] & 0x3FFF) << 2) + 1,
            height: (w[2] >> 14 & 0x3FFF) + 1,
            depth: if matches!(kind, IMG_3D | IMG_CUBE | IMG_1D_ARRAY | IMG_2D_ARRAY | IMG_2D_MSAA_ARRAY) { (w[4] & 0x1FFF) + 1 } else { 1 },
            dst_sel: w[3] & 0xFFF,
            sw_mode: w[3] >> 20 & 0x1F,
            kind,
            samples: if matches!(kind, IMG_2D_MSAA | IMG_2D_MSAA_ARRAY) { 1 << (w[3] >> 16 & 0xF).min(4) } else { 1 },
            levels: if matches!(kind, IMG_2D_MSAA | IMG_2D_MSAA_ARRAY) { 1 } else { (w[3] >> 16 & 0xF) + 1 },
            base_level: w[3] >> 12 & 0xF,
}
    }

    /// The words of an image of `kind` at `base` (256-byte aligned), linear, channels x y z w.
    pub fn encode(kind: u32, base: u64, format: u32, width: u32, height: u32, depth: u32) -> [u32; 8] {
        let (wd, ht) = (width - 1, height - 1);
        let a = base >> 8;
        [
            a as u32,
            (a >> 32) as u32 & 0xFF | format << 20 | (wd & 3) << 30,
            wd >> 2 & 0x3FFF | ht << 14,
            4 | 5 << 3 | 6 << 6 | 7 << 9 | kind << 28,
            depth.max(1) - 1,
            0,
            0,
            0,
        ]
    }

    /// As [`Tsharp::encode`] with `levels` mip levels (level k is `max(1, size >> k)` a side, the
    /// levels one after the other: see [`LinearImages`]).
    pub fn encode_mips(kind: u32, base: u64, format: u32, width: u32, height: u32, depth: u32, levels: u32) -> [u32; 8] {
        let mut w = Tsharp::encode(kind, base, format, width, height, depth);
        w[3] |= (levels.clamp(1, 16) - 1) << 16;
        w
    }
    /// The words of an MSAA image (`array`: a 2D array of `depth` slices), `samples` a power of two.
    pub fn encode_msaa(base: u64, format: u32, width: u32, height: u32, depth: u32, samples: u32, array: bool) -> [u32; 8] {
        let mut w = Tsharp::encode(if array { IMG_2D_MSAA_ARRAY } else { IMG_2D_MSAA }, base, format, width, height, depth);
        w[3] |= samples.trailing_zeros() << 16;
        w
    }

    pub fn encode_2d(base: u64, format: u32, width: u32, height: u32) -> [u32; 8] {
        Tsharp::encode(IMG_2D, base, format, width, height, 1)
    }
}

/// A sampler descriptor (S#, GFX10 layout as Mesa's `sid.h`): word 0 the address modes x y z
/// [8:0], FORCE_UNNORMALIZED [15], TRUNC_COORD [27]; word 2 XY_MAG_FILTER [21:20],
/// XY_MIN_FILTER [23:22], Z_FILTER [25:24], MIP_FILTER [27:26]; word 3 BORDER_COLOR_TYPE
/// [31:30].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ssharp {
    pub clamp: [u32; 3],
    pub unnormalized: bool,
    pub mag: u32,
    pub min: u32,
    pub border: u32,
    pub compare: u32,
    /// MIP_FILTER [27:26] of word 2: 0 none (the base level), 1 point, 2 linear.
    pub mip_filter: u32,
    /// MIN_LOD and MAX_LOD (word 1 [11:0] and [23:12], unsigned 4.8 fixed point) and LOD_BIAS
    /// (word 2 [13:0], signed 6.8), in levels.
    pub min_lod: f64,
    pub max_lod: f64,
    pub lod_bias: f64,
}

impl Ssharp {
    pub fn decode(w: &[u32; 4]) -> Ssharp {
        Ssharp {
            clamp: [w[0] & 7, w[0] >> 3 & 7, w[0] >> 6 & 7],
            unnormalized: w[0] >> 15 & 1 != 0,
            mag: w[2] >> 20 & 3,
            min: w[2] >> 22 & 3,
            border: w[3] >> 30,
            compare: w[0] >> 12 & 7,
            mip_filter: w[2] >> 26 & 3,
            min_lod: f64::from(w[1] & 0xFFF) / 256.0,
            max_lod: f64::from(w[1] >> 12 & 0xFFF) / 256.0,
            lod_bias: f64::from(((w[2] & 0x3FFF) << 18) as i32 >> 18) / 256.0,
        }
    }
}

/// Where the texels of an image descriptor are.
pub trait Images {
    /// The address of texel (x, y, z or slice) of `mip`; an error names what is not supported.
    fn texel(&mut self, t: &Tsharp, x: u32, y: u32, z: u32, mip: u32) -> Result<u64, String>;

    /// The address of sample `frag` of texel (x, y) of slice `z` of an MSAA image.
    fn texel_msaa(&mut self, _: &Tsharp, _: u32, _: u32, _: u32, _: u32) -> Result<u64, String> {
        Err("MSAA images (no sample layout given)".into())
    }
}

/// No images: every image instruction is unsupported.
pub struct NoImages;

impl Images for NoImages {
    fn texel(&mut self, _: &Tsharp, _: u32, _: u32, _: u32, _: u32) -> Result<u64, String> {
        Err("images (no image layout given)".into())
    }
}

/// Linear images (with mips: see `texel`): texel (x, y, z) at base + ((z * height + y) * width + x) * bytes.
pub struct LinearImages;

impl Images for LinearImages {
    fn texel(&mut self, t: &Tsharp, x: u32, y: u32, z: u32, mip: u32) -> Result<u64, String> {
        if t.sw_mode != 0 {
            return Err(format!("image swizzle mode {}", t.sw_mode));
        }
        let bytes = texel_bytes(t.format).ok_or_else(|| format!("image format {}", t.format))?;
        let b = block_size(t.format);
        // Level k: width and height halved k times (at least 1), a 3D image's depth too, an array
        // keeping its slices; the levels follow each other, each its slices one after the other.
        let level = |k: u32| {
            let side = |n: u32| n.checked_shr(k).unwrap_or(0).max(1);
            let depth = if t.kind == IMG_3D { side(t.depth) } else { t.depth };
            (side(t.width).div_ceil(b), side(t.height).div_ceil(b), depth)
        };
        let before: u64 = (0..mip).map(|k| { let (w, h, d) = level(k); u64::from(w) * u64::from(h) * u64::from(d) }).sum();
        let (w, h, _) = level(mip);
        Ok(t.base + (before + (u64::from(z) * u64::from(h) + u64::from(y)) * u64::from(w) + u64::from(x)) * u64::from(bytes))
    }

    /// A harness layout: one plane per sample, each laid out as the image's slices.
    fn texel_msaa(&mut self, t: &Tsharp, x: u32, y: u32, z: u32, frag: u32) -> Result<u64, String> {
        let plane = self.texel(t, x, y, z + frag * t.depth, 0)?;
        Ok(plane)
    }
}

/// Bytes of an image element: a texel, or a block of 4x4 for BC formats.
pub fn texel_bytes(format: u32) -> Option<u32> {
    if let Some(bc) = crate::bc::bc_format(format) {
        return Some(bc.block_bytes() as u32);
    }
    if format == crate::bc::RGB9E5 || format == crate::bc::RGBA8_SRGB {
        return Some(4);
    }
    if format == crate::bc::B5G5R5A1 {
        return Some(2);
    }
    if format == crate::bc::D32_S8 {
        return Some(8);
    }
    let (bits, _) = crate::mem::buffer_format(u8::try_from(format).ok()?)?;
    Some(bits.iter().sum::<u32>() / 8)
}

/// Texels along an element's edge: 4 for BC formats, whose [`Images::texel`] addresses are
/// those of the block holding the texel (x / 4, y / 4).
pub fn block_size(format: u32) -> u32 {
    if crate::bc::bc_format(format).is_some() { 4 } else { 1 }
}

/// Whether a format's channels are integers (not the f32 bits of floats and normalised values).
fn integer_format(format: u32) -> bool {
    u8::try_from(format).ok().and_then(crate::mem::buffer_format).is_some_and(|(_, n)| matches!(n, crate::mem::Numeric::Uint | crate::mem::Numeric::Sint))
}

/// The channels of the texel (x, y) in `raw`, the bytes of its element.
pub fn decode_raw(format: u32, raw: &[u8], x: u32, y: u32) -> Option<[u32; 4]> {
    if let Some(bc) = crate::bc::bc_format(format) {
        return Some(bc.texel(raw, (x % 4) as usize, (y % 4) as usize));
    }
    if format == crate::bc::RGB9E5 {
        return Some(crate::bc::rgb9e5(u32::from_le_bytes(raw.get(..4)?.try_into().ok()?)));
    }
    if format == crate::bc::B5G5R5A1 {
        let v = u32::from(u16::from_le_bytes(raw.get(..2)?.try_into().ok()?));
        let n = |x: u32, max: u32| (x as f32 / max as f32).to_bits();
        return Some([n(v >> 10 & 31, 31), n(v >> 5 & 31, 31), n(v & 31, 31), n(v >> 15, 1)]);
    }
    if format == crate::bc::D32_S8 {
        let r = u32::from_le_bytes(raw.get(..4)?.try_into().ok()?);
        return Some([r, u32::from(*raw.get(4)?), 0, 1f32.to_bits()]);
    }
    if format == crate::bc::RGBA8_SRGB {
        let b = raw.get(..4)?;
        return Some([crate::bc::srgb_to_linear(b[0]), crate::bc::srgb_to_linear(b[1]), crate::bc::srgb_to_linear(b[2]), (f32::from(b[3]) / 255.0).to_bits()]);
    }
    crate::mem::unpack(u8::try_from(format).ok()?, raw)
}

/// Coordinates per dimension of an image instruction's DIM ([ISA] MIMG DIM: 0 1D, 1 2D,
/// 2 3D, 3 cube, 4 1D array, 5 2D array, 6 2D MSAA, 7 2D MSAA array).
fn coord_count(dim: u8) -> usize {
    match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        _ => 4,
    }
}

/// The texel channels at (x, y, z) as f32 bits or integers, out of range per `sampler`'s
/// address mode (None: border).
fn fetch(cx: &mut Ctx, pc: usize, t: &Tsharp, x: i64, y: i64, z: u32, mip: u32) -> Result<([u32; 4], bool), String> {
    let bytes = texel_bytes(t.format).ok_or_else(|| format!("image format {}", t.format))? as usize;
    let b = block_size(t.format);
    let at = cx.images.texel(t, x as u32 / b, y as u32 / b, z, mip)?;
    let mut raw = vec![0u8; bytes];
    read_bytes(cx, pc, at, &mut raw);
    let taint = (at / 4..(at + bytes as u64).div_ceil(4)).any(|dw| cx.taint.contains(&dw));
    Ok((decode_raw(t.format, &raw, x as u32, y as u32).ok_or_else(|| format!("image format {}", t.format))?, taint))
}

/// A texel index after an address mode ([ISA] SQ_TEX_CLAMP: 0 wrap, 1 mirror, 2 clamp to the
/// last texel, 3 mirror once then clamp, 4-7 clamp to the border (half or whole)); None: the
/// border colour.
fn address(mode: u32, i: i64, n: u32) -> Option<i64> {
    let n = i64::from(n);
    Some(match mode {
        0 => i.rem_euclid(n),
        1 => {
            let p = i.rem_euclid(2 * n);
            if p < n { p } else { 2 * n - 1 - p }
        }
        2 => i.clamp(0, n - 1),
        3 => {
            let m = if i < 0 { -i - 1 } else { i };
            m.clamp(0, n - 1)
        }
        _ => {
            if i < 0 || i >= n {
                return None;
            }
            i
        }
    })
}

/// The sampler's depth-compare function ([ISA] SQ_TEX_DEPTH_COMPARE: never, less, equal, lequal,
/// greater, notequal, gequal, always) on the reference and a texel.
fn depth_pass(func: u32, r: f32, t: f32) -> bool {
    match func {
        0 => false,
        1 => r < t,
        2 => r == t,
        3 => r <= t,
        4 => r > t,
        5 => r != t,
        6 => r >= t,
        _ => true,
    }
}

fn border(s: &Ssharp) -> [u32; 4] {
    let (z, o) = (0, 1f32.to_bits());
    match s.border {
        1 => [z, z, z, o],
        2 => [o, o, o, o],
        _ => [z; 4],
    }
}

/// Bilinear weights: the texel-space coordinate (x * size - 0.5) with its fraction rounded
/// to 1/256, half up (the RDNA2 measurement of `synthetic_tests.rs`).
fn split(x: f64) -> (i64, f64) {
    split_bits(x, filter_bits())
}

/// Fraction bits of the filter weights: VICTORY_INTERP_FILTER_BITS=N (0..=24; exact or off: no rounding);
/// unset: 8 (the measured RDNA2 behaviour).
fn filter_bits() -> Option<u32> {
    static BITS: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| match std::env::var("VICTORY_INTERP_FILTER_BITS") {
        Ok(v) if v == "exact" || v == "off" => None,
        Ok(v) => Some(v.trim().parse::<u32>().ok().filter(|n| *n <= 24).unwrap_or(8)),
        Err(_) => Some(8),
    })
}

thread_local! {
    static F16_UNROUNDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Interval judge, second bias: on, filtered taps of half-class formats stay unrounded (whether
/// the console rounds them to f16 is unknown; Metal does). The judge runs both ways.
pub fn set_f16_unrounded(on: bool) {
    F16_UNROUNDED.with(|f| f.set(on));
}
/// Formats whose filtered results Apple GPUs round to f16 (measured: Metal `sample` of Rgba16Float,
/// Rg16Float, BC6H, RG11B10 and RGB9E5 gave RNE f16 of the f32 blend, 251 of 252 taps for Rgba16Float).
/// The judge models that so a filtered tap compares at the GPU's precision (`VICTORY_INTERP_F16FILTER=off`: f32).
pub(crate) fn filters_in_half(format: u32) -> bool {
    if F16_UNROUNDED.with(|f| f.get()) {
        return false;
    }
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| matches!(std::env::var("VICTORY_INTERP_F16FILTER").as_deref(), Ok("off" | "0")));
    !off && matches!(format, 71 | 13 | 29 | 36 | 179 | 180 | crate::bc::RGB9E5)
}
pub(crate) fn round_to_half(m: crate::float::Mode, bits: u32) -> u32 {
    float::f16_to_f32(float::f32_to_f16(m, fl(bits))).to_bits()
}

fn split_bits(x: f64, bits: Option<u32>) -> (i64, f64) {
    let q = match bits {
        Some(n) => {
            let m = f64::from(1u32 << n);
            (x * m + 0.5).floor() / m
        }
        None => x,
    };
    let i = q.floor();
    (i as i64, q - i)
}

/// Cube faces by [ISA] V_CUBEID_F32: 0 +X, 1 -X, 2 +Y, 3 -Y, 4 +Z, 5 -Z; a face's coordinates
/// (sc, tc) in [-1, 1] are the V_CUBESC_F32 and V_CUBETC_F32 ones over the major axis, so the
/// direction at (sc, tc) of `face` is:
fn cube_direction(face: u32, sc: f32, tc: f32) -> [f32; 3] {
    match face {
        0 => [1.0, -tc, -sc],
        1 => [-1.0, -tc, sc],
        2 => [sc, 1.0, tc],
        3 => [sc, -1.0, -tc],
        4 => [sc, -tc, 1.0],
        _ => [-sc, -tc, -1.0],
    }
}

/// The face and texel of the direction `d` on a cube of `n` texels a face: V_CUBEID, V_CUBESC,
/// V_CUBETC and V_CUBEMA, then s = sc / |ma| + 0.5 ([ISA]: ma is twice the major axis).
fn cube_texel(d: [f32; 3], n: u32) -> (u32, i64, i64) {
    let [x, y, z] = d;
    let face = float::cube("cubeid", x, y, z) as u32;
    let ma = float::cube("cubema", x, y, z).abs();
    let st = |op: &str| ((float::cube(op, x, y, z) / ma + 0.5) * n as f32).floor() as i64;
    let max = i64::from(n) - 1;
    (face, st("cubesc").clamp(0, max), st("cubetc").clamp(0, max))
}

/// The bilinear tap (i, j) of `face`, possibly one texel off it: on the face as it is, off it
/// the texel of the neighbouring face the tap's centre direction falls on (GUESS for the corner
/// tap off both edges, which has no texel: its direction is a tie of two axes, and V_CUBEID's
/// order (z, then y, then x) picks the face).
#[cfg(test)]
pub(crate) fn cube_texel_of(d: [f32; 3], n: u32) -> (u32, i64, i64) {
    cube_texel(d, n)
}

pub(crate) fn cube_tap(face: u32, i: i64, j: i64, n: u32) -> (u32, i64, i64) {
    if (0..i64::from(n)).contains(&i) && (0..i64::from(n)).contains(&j) {
        return (face, i, j);
    }
    let c = |k: i64| (k as f32 + 0.5) / n as f32 * 2.0 - 1.0;
    cube_texel(cube_direction(face, c(i), c(j)), n)
}

pub fn mimg(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let un = |what: String| Stop::Unsupported { pc, what };
    let Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, d16, tfe, lwe, a16, .. } = d.fields.clone() else { unreachable!() };
    if tfe || lwe {
        return Err(un(format!("{name} with tfe or lwe")));
    }
    let msaa = matches!(dim, 6 | 7);
    if msaa && !matches!(name, "image_load" | "image_store") {
        // [ISA] only image_load (and image_store) take the fragment; sampling an MSAA image is invalid.
        return Err(un(format!("{name} of dimension {dim} (MSAA)")));
    }
    let Operand::Scalar { code: rc, .. } = rsrc else { unreachable!() };
    let mut words = [0u32; 8];
    for (k, x) in words.iter_mut().enumerate() {
        *x = w.sreg(rc + k as u8);
    }
    let t = Tsharp::decode(&words);
    cx.log.uses.insert((t.base, name));
    cx.log.uses.insert((t.base, ["dim1d", "dim2d", "dim3d", "dimcube", "dim1darray", "dim2darray", "dimmsaa", "dimmsaaarray"][usize::from(dim)]));
    // A depth and stencil texel: which plane the program takes (the T#'s selects of the dmask's
    // channels name x, the depth, or y, the stencil), for the harness to view the texture as.
    if t.format == crate::bc::D32_S8 && name != "image_get_resinfo" {
        for c in (0..4).filter(|c| dmask >> c & 1 != 0) {
            match t.dst_sel >> (3 * c) & 7 {
                4 => cx.log.uses.insert((t.base, "plane-depth")),
                5 => cx.log.uses.insert((t.base, "plane-stencil")),
                _ => false,
            };
        }
    }
    {
        let c = cx.log.channels.entry(t.base).or_insert(0);
        *c = (*c).max(dmask.count_ones());
    }
    let Operand::Vector { reg: dreg, .. } = data else { unreachable!() };
    let dreg = usize::from(dreg);
    // Address dwords: one range, or one VGPR each (NSA); with a16 two 16-bit values a dword.
    let raw_addr = |w: &Wave, lane: usize, k: usize| -> u32 {
        match addr.as_slice() {
            [Operand::Vector { reg, .. }] => w.vreg(usize::from(*reg) + k, lane),
            many => match many.get(k) {
                Some(Operand::Vector { reg, .. }) => w.vreg(usize::from(*reg), lane),
                _ => 0,
            },
        }
    };
    let exec = w.exec();
    // A null descriptor (all zero words: type 0, as an unwritten heap entry or a slot the title
    // left empty): loads, samples and size queries return 0 in every channel and stores do
    // nothing (GUESS: radeonsi and radv bind such descriptors for unbound slots and rely on
    // this; not measured on the console).
    if t.kind == 0 && words.iter().all(|&x| x == 0) && !name.contains("atomic") {
        if !name.contains("store") {
            let n = if name.starts_with("image_gather4") { 4 } else { dmask.count_ones() as usize };
            let regs = if d16 { n.div_ceil(2) } else { n };
            for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
                for k in 0..regs {
                    w.set_vreg(usize::from(dreg) + k, lane, 0, false);
                }
            }
        }
        return Ok(Event::Next);
    }
    texel_bytes(t.format).ok_or_else(|| un(format!("{name}: image format {} (T# in s[{rc}..+8] = {words:08x?})", t.format)))?;
    let int = integer_format(t.format);
    let m = w.mode;
    let ncoord = coord_count(dim);
    // Writes a lane's channels (dmask order, through T#'s selects for loads and samples).
    let put = |w: &mut Wave, lane: usize, vals: &[u32], taint: bool| {
        if d16 {
            for k in 0..vals.len().div_ceil(2) {
                let h = |i: usize| -> u32 {
                    let x = vals.get(i).copied().unwrap_or(0);
                    if int { x & 0xFFFF } else { float::f32_to_f16(m, fl(x)) }
                };
                let v = h(2 * k) | if 2 * k + 1 < vals.len() { h(2 * k + 1) << 16 } else { 0 };
                w.set_vreg(dreg + k, lane, v, taint);
            }
        } else {
            for (k, &v) in vals.iter().enumerate() {
                w.set_vreg(dreg + k, lane, v, taint);
            }
        }
    };
    let sel = |ch: &[u32; 4], s: u32| -> u32 {
        match s {
            0 => 0,
            1 => {
                if int { 1 } else { 1f32.to_bits() }
            }
            4..=7 => ch[(s - 4) as usize],
            _ => 0,
        }
    };
    let select = |ch: &[u32; 4]| -> Vec<u32> { (0..4).filter(|c| dmask >> c & 1 != 0).map(|c| sel(ch, t.dst_sel >> (3 * c) & 7)).collect() };
    if name == "image_get_resinfo" {
        // [ISA] IMAGE_GET_RESINFO: width, height, depth or slices, mip count.
        for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
            let info = [t.width, t.height, t.depth, 1];
            let vals: Vec<u32> = (0..4).filter(|c| dmask >> c & 1 != 0).map(|c| info[c]).collect();
            for (k, v) in vals.into_iter().enumerate() {
                w.set_vreg(dreg + k, lane, v, false);
            }
        }
        return Ok(Event::Next);
    }
    let lod_query = name == "image_get_lod";
    if let Some(rest) = name
        .strip_prefix("image_sample")
        .or_else(|| name.strip_prefix("image_gather4"))
        .or_else(|| lod_query.then_some(""))
    {
        let gather = name.starts_with("image_gather4");
        let tokens: Vec<&str> = rest.split('_').filter(|s| !s.is_empty()).collect();
        let explicit_d = tokens.iter().any(|t| matches!(*t, "d" | "cd"));
        let clamp_op = tokens.contains(&"cl");
        let lz = tokens.contains(&"lz");
        if gather && (explicit_d || clamp_op) || explicit_d && a16 || t.base_level != 0 {
            return Err(un(format!("{name} (a16 derivatives, a view from a base level, or a clamped gather)")));
        }
        // Depth compare (image_sample_c*): the reference is one whole dword after the offset and
        // bias; each texel's channel 0 is compared with it and the 0/1 results are filtered.
        let cmp = tokens.contains(&"c");
        if cmp && gather {
            return Err(un(name.into()));
        }
        let Some(Operand::Scalar { code: sc, .. }) = sampler else { return Err(un(format!("{name} without a sampler"))) };
        let s = Ssharp::decode(&[w.sreg(sc), w.sreg(sc + 1), w.sreg(sc + 2), w.sreg(sc + 3)]);
        let offset = tokens.contains(&"o");
        let bias = tokens.contains(&"b");
        let lod_given = tokens.contains(&"l");
        if gather && dmask.count_ones() != 1 {
            return Err(un(format!("{name} dmask {dmask:#x}")));
        }
        // Address operands in order: offset, bias, coordinates, lod ([LLVM] MIMG address
        // layout; the decoder's `image_addr_dwords`). a16 packs two 16-bit values a dword
        // (floats as f16) from the coordinates on; offset and bias stay whole dwords.
        let pre = usize::from(offset) + usize::from(bias);
        let whole = pre + usize::from(cmp);
        // Derivatives of an explicit-gradient sample: d(coordinate)/dx for each component, then
        // d/dy, between the dwords above and the coordinates (cube: the 2 face coordinates).
        let ngrad = match dim {
            0 | 4 => 1,
            2 => 3,
            _ => 2,
        };
        let cbase = whole + if explicit_d { 2 * ngrad } else { 0 };
        let norm = !(unorm || s.unnormalized);
        let sizes0 = [t.width, t.height, t.depth];
        let mut out: Vec<(usize, Vec<u32>, bool)> = Vec::new();
        // Implicit LOD (image_sample, image_gather4): compute has no screen derivatives on
        // the console other than the quad's; GUESS: base mip, the magnification filter.
        let packed = |w: &Wave, lane: usize, i: usize| -> f32 {
            if a16 {
                let x = raw_addr(w, lane, cbase + i / 2) >> (16 * (i % 2)) & 0xFFFF;
                float::f16_to_f32(x)
            } else {
                fl(raw_addr(w, lane, cbase + i))
            }
        };
        // A lane's coordinates, a cube's in the face's own [0, 1]: the shader computed them as
        // sc / |ma| + 1.5 (ma is twice the major axis), i.e. in [1, 2]: one less is the position
        // on the face.
        let coords_of = |w: &Wave, lane: usize| -> Vec<f32> {
            let mut c: Vec<f32> = (0..ncoord).map(|i| packed(w, lane, i)).collect();
            if dim == 3 && norm {
                c[0] -= 1.0;
                c[1] -= 1.0;
            }
            c
        };
        for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
            let off = if offset { raw_addr(w, lane, 0) } else { 0 };
            let cube = dim == 3;
            let offs = [(off & 0x3F) as i64, (off >> 8 & 0x3F) as i64, (off >> 16 & 0x3F) as i64].map(|o| if o >= 32 { o - 64 } else { o });
            // A cube takes no offsets (the face and the 2D coordinates come from v_cube*).
            let offs = if cube { [0; 3] } else { offs };
            let c = coords_of(w, lane);
            // The level of detail, as the log2 of the larger gradient length in texels of level 0
            // (D3D's rule; GUESS: no anisotropy). Gradients: the shader's own (`_d`), or the
            // quad's coordinate differences (GUESS: per row and per column, as v_interp does).
            let implicit = !lod_given && !lz && !explicit_d && !gather;
            let scaled = |g: f32, i: usize| f64::from(g) * if norm { f64::from(sizes0[i]) } else { 1.0 };
            let grads: Option<([f64; 3], [f64; 3])> = if explicit_d {
                let g = |k: usize| fl(raw_addr(w, lane, whole + k));
                let (mut dx, mut dy) = ([0.0; 3], [0.0; 3]);
                for i in 0..ngrad {
                    (dx[i], dy[i]) = (scaled(g(i), i), scaled(g(ngrad + i), i));
                }
                Some((dx, dy))
            } else if implicit || lod_query {
                let at = |l: usize| coords_of(w, l.min(w.lanes - 1));
                let (x0, x1, y0, y1) = (at(lane & !1), at(lane | 1), at(lane & !2), at(lane | 2));
                let (mut dx, mut dy) = ([0.0; 3], [0.0; 3]);
                for i in 0..ngrad {
                    (dx[i], dy[i]) = (scaled(x1[i] - x0[i], i), scaled(y1[i] - y0[i], i));
                }
                Some((dx, dy))
            } else {
                None
            };
            let raw_lod = match grads {
                Some((dx, dy)) => {
                    let len = |d: &[f64; 3]| d.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let rho = len(&dx).max(len(&dy));
                    if rho.is_nan() { 0.0 } else { rho.log2() }
                }
                None if lod_given => f64::from(packed(w, lane, ncoord)),
                None => 0.0,
            };
            // A mip filter of none reads the base level only: the translator clamps the LOD to 0
            // there (so the magnification filter is the one used), and so does this.
            let (lo, hi) = if s.mip_filter == 0 { (0.0, 0.0) } else { (s.min_lod, s.max_lod) };
            let sampler_clamp = |v: f64| v.max(lo).min(hi);
            if lod_query {
                // [ISA] IMAGE_GET_LOD as the translator takes it (D3D CalculateLevelOfDetail):
                // x the clamped level of detail, y the unclamped one.
                let vals: Vec<u32> = [sampler_clamp(raw_lod), raw_lod]
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| dmask >> k & 1 != 0)
                    .map(|(_, v)| (*v as f32).to_bits())
                    .collect();
                out.push((lane, vals, false));
                continue;
            }
            let bias_v = if bias { f64::from(fl(raw_addr(w, lane, usize::from(offset)))) } else { 0.0 };
            let lam = if lz { 0.0 } else { raw_lod + bias_v + s.lod_bias };
            let clamp_max = if clamp_op { f64::from(packed(w, lane, ncoord)) } else { f64::INFINITY };
            let lam = sampler_clamp(lam).min(clamp_max);
            let zref = if cmp { fl(raw_addr(w, lane, pre)) } else { 0.0 };
            // Spatial axes and the slice.
            let (axes, slice) = match dim {
                0 => (1, None),
                1 => (2, None),
                2 => (3, None),
                4 => (1, Some(c[1])),
                _ => (2, Some(c[2])),
            };
            let z = slice.map_or(0, |sl| {
                let r = f64::from(sl).round_ties_even();
                r.clamp(0.0, f64::from(t.depth - 1)) as u32
            });
            // The magnification filter at a level of detail <= 0, the minification one above.
            let filter = if lam > 0.0 { s.min } else { s.mag };
            // The levels read, with their weights: none or point mip filter one level, linear two.
            let top = f64::from(t.levels - 1);
            let at_level = lam.max(0.0).min(top);
            let taps: Vec<(u32, f64)> = if gather || t.levels == 1 || s.mip_filter == 0 {
                vec![(0, 1.0)]
            } else if s.mip_filter == 1 {
                vec![((at_level + 0.5).floor() as u32, 1.0)]
            } else {
                let (l0, f) = (at_level.floor(), at_level.fract());
                if f == 0.0 { vec![(l0 as u32, 1.0)] } else { vec![(l0 as u32, 1.0 - f), (l0 as u32 + 1, f)] }
            };
            if std::env::var_os("VICTORY_INTERP_TRACE").is_some() && lane == exec.trailing_zeros() as usize {
                eprintln!("SAMPLE lam {lam:.3} raw {raw_lod:.3} levels {} mipf {} {name} fmt {} dim {dim} {}x{}x{} lod_given {lod_given} mag {} min {} mipbits {:08x?}", t.levels, s.mip_filter, t.format, t.width, t.height, t.depth, s.mag, s.min, words);
            }
            let linear = filter & 1 == 1 || gather;
            let mut blend = [0f64; 4];
            let mut taint_all = false;
            let mut result = [0u32; 4];
            let mut gathered = false;
            for &(mip, weight) in &taps {
            let sizes = sizes0.map(|n| n.checked_shr(mip).unwrap_or(0).max(1));
            let tex = |i: usize| -> f64 { f64::from(c[i]) * if norm { f64::from(sizes[i]) } else { 1.0 } };
            let mut taint = false;
            if !linear {
                // Point: the texel the coordinate falls in.
                let mut idx = [0i64; 3];
                let mut inside = true;
                for (i, slot) in idx.iter_mut().enumerate().take(axes) {
                    // A cube face clamps (the faces' seams are crossed only by the bilinear taps).
                    match address(if cube { 2 } else { s.clamp[i] }, tex(i).floor() as i64 + offs[i], sizes[i]) {
                        Some(v) => *slot = v,
                        None => inside = false,
                    }
                }
                let z = if dim == 2 { idx[2] as u32 } else { z };
                let (ch, tt) = if inside { fetch(cx, pc, &t, idx[0], idx[1], z, mip).map_err(un)? } else { (border(&s), false) };
                taint |= tt;
                result = ch;
                if cmp {
                    // GUESS: the reference is on the left: LESS passes when ref < texel (D3D).
                    result = [f32::from(depth_pass(s.compare, zref, fl(ch[0]))).to_bits(); 4];
                }
            } else {
                let (ix, fx) = split(tex(0) - 0.5);
                let (iy, fy) = if axes > 1 { split(tex(1) - 0.5) } else { (0, 0.0) };
                let (iz, fz) = if axes > 2 { split(tex(2) - 0.5) } else { (0, 0.0) };
                // The 2D corners in gather order (0,1) (1,1) (1,0) (0,0); a 3D image blends two
                // such layers, z and z + 1.
                let corners = [(0, 1), (1, 1), (1, 0), (0, 0)];
                let layers = if axes > 2 { 2 } else { 1 };
                let mut texels = [[[0u32; 4]; 4]; 2];
                for (l, layer) in texels.iter_mut().enumerate().take(layers) {
                    let zz = if axes > 2 { address(s.clamp[2], iz + l as i64 + offs[2], sizes[2]) } else { Some(i64::from(z)) };
                    for (k, &(dx, dy)) in corners.iter().enumerate() {
                        if cube {
                            // Seamless: a tap off the face reads the neighbouring face.
                            let (face, x, y) = cube_tap(z, ix + dx, iy + dy, sizes[0]);
                            let (ch, tt) = fetch(cx, pc, &t, x, y, face, mip).map_err(un)?;
                            taint |= tt;
                            layer[k] = ch;
                            continue;
                        }
                        let x = address(s.clamp[0], ix + dx + offs[0], sizes[0]);
                        let y = if axes > 1 { address(s.clamp[1], iy + dy + offs[1], sizes[1]) } else { Some(0) };
                        layer[k] = match (x, y, zz) {
                            (Some(x), Some(y), Some(zz)) => {
                                let (ch, tt) = fetch(cx, pc, &t, x, y, zz as u32, mip).map_err(un)?;
                                taint |= tt;
                                ch
                            }
                            _ => border(&s),
                        };
                    }
                }
                let mut texels3 = texels;
                if cmp {
                    for layer in texels3.iter_mut() {
                        for t4 in layer.iter_mut() {
                            *t4 = [f32::from(depth_pass(s.compare, zref, fl(t4[0]))).to_bits(); 4];
                        }
                    }
                }
                let texels = texels3[0];
                if gather {
                    // Gather4: one channel of the four texels, in the order (0,1) (1,1) (1,0)
                    // (0,0) ([ISA] IMAGE_GATHER4; D3D's Gather order).
                    let c = dmask.trailing_zeros();
                    for k in 0..4 {
                        result[k] = sel(&texels[k], t.dst_sel >> (3 * c) & 7);
                    }
                    out.push((lane, result.to_vec(), taint));
                    gathered = true;
                    break;
                }
                if int {
                    return Err(un(format!("{name}: filtering an integer format")));
                }
                for ch in 0..4 {
                    let plane = |l: usize| {
                        let v = |k: usize| f64::from(fl(texels3[l][k][ch]));
                        let top = v(3) * (1.0 - fx) + v(2) * fx;
                        let bottom = v(0) * (1.0 - fx) + v(1) * fx;
                        if axes > 1 { top * (1.0 - fy) + bottom * fy } else { top }
                    };
                    let r = if axes > 2 { plane(0) * (1.0 - fz) + plane(1) * fz } else { plane(0) };
                    result[ch] = (r as f32).to_bits();
                    if filters_in_half(t.format) {
                        result[ch] = round_to_half(m, result[ch]);
                    }
                }
                taint = true;
            }
            taint_all |= taint;
            if taps.len() > 1 {
                if int {
                    return Err(un(format!("{name}: a mip blend of an integer format")));
                }
                for (b, r) in blend.iter_mut().zip(result) {
                    *b += weight * f64::from(fl(r));
                }
            }
            }
            if gathered {
                continue;
            }
            if taps.len() > 1 {
                for ch in 0..4 {
                    result[ch] = (blend[ch] as f32).to_bits();
                    if filters_in_half(t.format) {
                        result[ch] = round_to_half(m, result[ch]);
                    }
                }
            }
            out.push((lane, select(&result), taint_all));
        }
        for (lane, vals, taint) in out {
            put(w, lane, &vals, taint);
        }
        return Ok(Event::Next);
    }
    // Atomics on a 32-bit texel (R32 uint formats): the old value comes back with glc.
    let aop = name.strip_prefix("image_atomic_").filter(|o| matches!(*o, "or" | "umax" | "umin"));
    if aop.is_none() && !matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip") {
        return Err(un(name.into()));
    }
    // R32 (one dword) or R32G32 (a 64-bit atomic: the data and the old value are two VGPRs).
    if aop.is_some() && !matches!(texel_bytes(t.format), Some(4 | 8)) {
        return Err(un(format!("{name} on image format {}", t.format)));
    }
    let store = name.starts_with("image_store");
    let mip_k = if name.ends_with("_mip") { Some(ncoord) } else { None };
    let bytes = texel_bytes(t.format).unwrap() as usize;
    for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
        // Integer coordinates: 16-bit each with a16.
        let coord = |w: &Wave, i: usize| -> u32 {
            if a16 { raw_addr(w, lane, i / 2) >> (16 * (i % 2)) & 0xFFFF } else { raw_addr(w, lane, i) }
        };
        let x = coord(w, 0);
        let y = if ncoord > 1 && dim != 4 { coord(w, 1) } else { 0 };
        let z = match dim {
            2 | 3 | 5 | 7 => coord(w, 2),
            4 => coord(w, 1),
            _ => 0,
        };
        // MSAA: the fragment follows the coordinates (x, y, [slice,] fragment).
        let frag = match dim {
            6 => coord(w, 2),
            7 => coord(w, 3),
            _ => 0,
        };
        let z = if dim == 6 { 0 } else { z };
        let mip = mip_k.map_or(0, |k| coord(w, k));
        let inside = x < t.width && (dim == 0 || dim == 4 || y < t.height) && z < t.depth && frag < t.samples;
        let blk = block_size(t.format);
        let at = if !inside {
            None
        } else if msaa {
            Some(cx.images.texel_msaa(&t, x, y, z, frag).map_err(un)?)
        } else {
            Some(cx.images.texel(&t, x / blk, y / blk, z, mip).map_err(un)?)
        };
        if let Some(op) = aop {
            let glc = matches!(d.fields, Fields::Image { cache, .. } if cache.glc);
            let Some(at) = at else {
                // Out of range: nothing happens, 0 comes back with glc.
                if glc {
                    w.set_vreg(dreg, lane, 0, false);
                }
                continue;
            };
            let wide = bytes == 8;
            let n = if wide { 8 } else { 4 };
            let src = u64::from(w.vreg(dreg, lane)) | if wide { u64::from(w.vreg(dreg + 1, lane)) << 32 } else { 0 };
            let (old, told) = crate::mem::mem_read(cx, pc, at, n);
            let new = crate::mem::atomic(op, old, src, 0, wide, m).ok_or_else(|| un(name.into()))?;
            let tsrc = w.vtaint(dreg, lane) || wide && w.vtaint(dreg + 1, lane);
            crate::mem::mem_write(cx, w, pc, lane, at, n, new, told || tsrc, StoreKind::Atomic);
            if glc {
                w.set_vreg(dreg, lane, old as u32, told);
                if wide {
                    w.set_vreg(dreg + 1, lane, (old >> 32) as u32, told);
                }
            }
            continue;
        }
        if store {
            // Out of range: dropped ([ISA] 8.2: image stores outside the resource).
            let Some(at) = at else { continue };
            if blk > 1 || t.format == crate::bc::RGB9E5 {
                return Err(un(format!("{name} to image format {}", t.format)));
            }
            let fmt = u8::try_from(t.format).map_err(|_| un(format!("image format {}", t.format)))?;
            let mut ch = [0u32; 4];
            let mut taint = false;
            let mut k = 0;
            for (c, slot) in ch.iter_mut().enumerate() {
                if dmask >> c & 1 == 0 {
                    continue;
                }
                let v = if d16 {
                    let h = w.vreg(dreg + k / 2, lane) >> (16 * (k % 2)) & 0xFFFF;
                    if int { h } else { float::f16_to_f32(h).to_bits() }
                } else {
                    w.vreg(dreg + k, lane)
                };
                taint |= w.vtaint(dreg + if d16 { k / 2 } else { k }, lane);
                *slot = v;
                k += 1;
            }
            // GUESS: channels dmask leaves out are written as 0 (the texel is packed whole).
            let packed = crate::mem::pack(m, fmt, ch).ok_or_else(|| un(format!("image format {}", t.format)))?;
            if cx.mem.write(at, &packed).is_err() {
                cx.log.dropped.push((pc, at));
                continue;
            }
            for dw in at / 4..(at + packed.len() as u64).div_ceil(4) {
                crate::float::note_store(dw, w.near >> lane & 1 != 0);
                if taint {
                    cx.taint.insert(dw);
                } else {
                    cx.taint.remove(&dw);
                }
            }
            if cx.log.keep {
                cx.log.stores.push(Store {
                    group: cx.group,
                    wave: w.index,
                    lane: lane as u32,
                    pc,
                    addr: at,
                    bytes: packed,
                    kind: StoreKind::Image,
                    approximate: taint,
                });
            }
        } else {
            let (ch, taint) = match at {
                None => ([0u32; 4], false),
                Some(at) => {
                    let mut raw = vec![0u8; bytes];
                    read_bytes(cx, pc, at, &mut raw);
                    let tt = (at / 4..(at + bytes as u64).div_ceil(4)).any(|dw| cx.taint.contains(&dw));
                    (decode_raw(t.format, &raw, x, y).ok_or_else(|| un(format!("image format {}", t.format)))?, tt)
                }
            };
            put(w, lane, &select(&ch), taint);
        }
    }
    Ok(Event::Next)
}

#[cfg(test)]
mod filter_bits_tests {
    use super::split_bits;

    #[test]
    fn a_bilinear_fraction_is_rounded_to_the_requested_bits() {
        // x = 3 + 0.3 (texel-space): 8 bits -> 77/256 (0.30078125); 6 bits -> 19/64; exact -> unchanged.
        let x = 3.3;
        let (i, f) = split_bits(x, Some(8));
        assert_eq!((i, f), (3, 77.0 / 256.0));
        let (i, f) = split_bits(x, Some(6));
        assert_eq!((i, f), (3, 19.0 / 64.0));
        let (i, f) = split_bits(x, None);
        assert_eq!(i, 3);
        assert!((f - 0.3).abs() < 1e-12);
        // Half up, and a rounded-up fraction carries into the integer part: 3.999 at 8 bits -> 4.0.
        assert_eq!(split_bits(3.999, Some(8)), (4, 0.0));
    }
}

#[cfg(test)]
mod half_filter_tests {
    use super::*;
    #[test]
    fn half_class_formats_round_filtered_results_to_f16() {
        // Rgba16Float (71), BC6H (179), RGB9E5 (132) filter in half on Apple GPUs; Rgba8Unorm (56) and Rg32Float (64) do not.
        assert!([71, 13, 29, 36, 179, 180, crate::bc::RGB9E5].iter().all(|f| filters_in_half(*f)));
        assert!(![56, 64, 77, 1].iter().any(|f| filters_in_half(*f)));
        // 1 + 3 * 2^-12 sits between the halves 1 + 2^-10 * k: it rounds to nearest even (1 + 2^-10 * 1 = 0x3F802000 above 1.0).
        let x = 1.0f32 + 3.0 * 2f32.powi(-12);
        let r = round_to_half(crate::float::Mode::CONSOLE, x.to_bits());
        assert_eq!(f32::from_bits(r), 1.0 + 2f32.powi(-10));
        assert_eq!(round_to_half(crate::float::Mode::CONSOLE, 0.5f32.to_bits()), 0.5f32.to_bits());
    }
}
