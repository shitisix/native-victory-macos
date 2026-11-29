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
}

impl Tsharp {
    pub fn decode(w: &[u32; 8]) -> Tsharp {
        let kind = w[3] >> 28;
        Tsharp {
            base: (u64::from(w[0]) | u64::from(w[1] & 0xFF) << 32) << 8,
            format: w[1] >> 20 & 0x1FF,
            width: (w[1] >> 30 | (w[2] & 0x3FFF) << 2) + 1,
            height: (w[2] >> 14 & 0x3FFF) + 1,
            depth: if matches!(kind, IMG_3D | IMG_1D_ARRAY | IMG_2D_ARRAY) { (w[4] & 0x1FFF) + 1 } else { 1 },
            dst_sel: w[3] & 0xFFF,
            sw_mode: w[3] >> 20 & 0x1F,
            kind,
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

    pub fn encode_2d(base: u64, format: u32, width: u32, height: u32) -> [u32; 8] {
        Tsharp::encode(IMG_2D, base, format, width, height, 1)
    }
}

/// A sampler descriptor (S#, GFX10 layout as Mesa's `sid.h`): word 0 the address modes x y z
/// [8:0], FORCE_UNNORMALIZED [15], TRUNC_COORD [27]; word 2 XY_MAG_FILTER [21:20],
/// XY_MIN_FILTER [23:22], Z_FILTER [25:24], MIP_FILTER [27:26]; word 3 BORDER_COLOR_TYPE
/// [31:30].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ssharp {
    pub clamp: [u32; 3],
    pub unnormalized: bool,
    pub mag: u32,
    pub min: u32,
    pub border: u32,
    pub compare: u32,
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
        }
    }
}

/// Where the texels of an image descriptor are.
pub trait Images {
    /// The address of texel (x, y, z or slice) of `mip`; an error names what is not supported.
    fn texel(&mut self, t: &Tsharp, x: u32, y: u32, z: u32, mip: u32) -> Result<u64, String>;
}

/// No images: every image instruction is unsupported.
pub struct NoImages;

impl Images for NoImages {
    fn texel(&mut self, _: &Tsharp, _: u32, _: u32, _: u32, _: u32) -> Result<u64, String> {
        Err("images (no image layout given)".into())
    }
}

/// Linear images of one mip: texel (x, y, z) at base + ((z * height + y) * width + x) * bytes.
pub struct LinearImages;

impl Images for LinearImages {
    fn texel(&mut self, t: &Tsharp, x: u32, y: u32, z: u32, mip: u32) -> Result<u64, String> {
        if t.sw_mode != 0 {
            return Err(format!("image swizzle mode {}", t.sw_mode));
        }
        if mip != 0 {
            return Err("image mips".into());
        }
        let bytes = texel_bytes(t.format).ok_or_else(|| format!("image format {}", t.format))?;
        let b = block_size(t.format);
        let (w, h) = (t.width.div_ceil(b), t.height.div_ceil(b));
        Ok(t.base + ((u64::from(z) * u64::from(h) + u64::from(y)) * u64::from(w) + u64::from(x)) * u64::from(bytes))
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
pub(crate) fn decode_raw(format: u32, raw: &[u8], x: u32, y: u32) -> Option<[u32; 4]> {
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
fn fetch(cx: &mut Ctx, pc: usize, t: &Tsharp, x: i64, y: i64, z: u32) -> Result<([u32; 4], bool), String> {
    let bytes = texel_bytes(t.format).ok_or_else(|| format!("image format {}", t.format))? as usize;
    let b = block_size(t.format);
    let at = cx.images.texel(t, x as u32 / b, y as u32 / b, z, 0)?;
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
    let q = (x * 256.0 + 0.5).floor() / 256.0;
    let i = q.floor();
    (i as i64, q - i)
}

pub fn mimg(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let un = |what: String| Stop::Unsupported { pc, what };
    let Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, d16, tfe, lwe, a16, .. } = d.fields.clone() else { unreachable!() };
    if tfe || lwe {
        return Err(un(format!("{name} with tfe or lwe")));
    }
    if matches!(dim, 3 | 6 | 7) {
        return Err(un(format!("{name} of dimension {dim} (cube or MSAA)")));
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
    texel_bytes(t.format).ok_or_else(|| un(format!("image format {}", t.format)))?;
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
    if let Some(rest) = name.strip_prefix("image_sample").or_else(|| name.strip_prefix("image_gather4")) {
        let gather = name.starts_with("image_gather4");
        let tokens: Vec<&str> = rest.split('_').filter(|s| !s.is_empty()).collect();
        if tokens.iter().any(|t| matches!(*t, "c" | "d" | "cd" | "cl")) {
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
        let whole = usize::from(offset) + usize::from(bias);
        let mut out: Vec<(usize, Vec<u32>, bool)> = Vec::new();
        // Implicit LOD (image_sample, image_gather4): compute has no screen derivatives on
        // the console other than the quad's; GUESS: base mip, the magnification filter.
        for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
            let packed = |w: &Wave, i: usize| -> f32 {
                if a16 {
                    let x = raw_addr(w, lane, whole + i / 2) >> (16 * (i % 2)) & 0xFFFF;
                    float::f16_to_f32(x)
                } else {
                    fl(raw_addr(w, lane, whole + i))
                }
            };
            let off = if offset { raw_addr(w, lane, 0) } else { 0 };
            let offs = [(off & 0x3F) as i64, (off >> 8 & 0x3F) as i64, (off >> 16 & 0x3F) as i64].map(|o| if o >= 32 { o - 64 } else { o });
            let c: Vec<f32> = (0..ncoord).map(|i| packed(w, i)).collect();
            let lod = if lod_given { packed(w, ncoord) } else { 0.0 };
            let _ = lod;
            let norm = !(unorm || s.unnormalized);
            let sizes = [t.width, t.height, t.depth];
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
            // GUESS: a mip-0-only texture: the magnification filter at any LOD <= 0, the
            // minification one otherwise; with one mip both read mip 0.
            let filter = if lod_given && lod > 0.0 { s.min } else { s.mag };
            let linear = filter & 1 == 1 || gather;
            let tex = |i: usize| -> f64 { f64::from(c[i]) * if norm { f64::from(sizes[i]) } else { 1.0 } };
            let mut taint = false;
            let mut result = [0u32; 4];
            if !linear {
                // Point: the texel the coordinate falls in.
                let mut idx = [0i64; 3];
                let mut inside = true;
                for (i, slot) in idx.iter_mut().enumerate().take(axes) {
                    match address(s.clamp[i], tex(i).floor() as i64 + offs[i], sizes[i]) {
                        Some(v) => *slot = v,
                        None => inside = false,
                    }
                }
                let z = if dim == 2 { idx[2] as u32 } else { z };
                let (ch, tt) = if inside { fetch(cx, pc, &t, idx[0], idx[1], z).map_err(un)? } else { (border(&s), false) };
                taint |= tt;
                result = ch;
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
                        let x = address(s.clamp[0], ix + dx + offs[0], sizes[0]);
                        let y = if axes > 1 { address(s.clamp[1], iy + dy + offs[1], sizes[1]) } else { Some(0) };
                        layer[k] = match (x, y, zz) {
                            (Some(x), Some(y), Some(zz)) => {
                                let (ch, tt) = fetch(cx, pc, &t, x, y, zz as u32).map_err(un)?;
                                taint |= tt;
                                ch
                            }
                            _ => border(&s),
                        };
                    }
                }
                let texels3 = texels;
                let texels = texels3[0];
                if gather {
                    // Gather4: one channel of the four texels, in the order (0,1) (1,1) (1,0)
                    // (0,0) ([ISA] IMAGE_GATHER4; D3D's Gather order).
                    let c = dmask.trailing_zeros();
                    for k in 0..4 {
                        result[k] = sel(&texels[k], t.dst_sel >> (3 * c) & 7);
                    }
                    out.push((lane, result.to_vec(), taint));
                    continue;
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
                }
                taint = true;
            }
            out.push((lane, select(&result), taint));
        }
        for (lane, vals, taint) in out {
            put(w, lane, &vals, taint);
        }
        return Ok(Event::Next);
    }
    if !matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip") {
        return Err(un(name.into()));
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
            2 | 5 => coord(w, 2),
            4 => coord(w, 1),
            _ => 0,
        };
        let mip = mip_k.map_or(0, |k| coord(w, k));
        let inside = x < t.width && (dim == 0 || dim == 4 || y < t.height) && z < t.depth;
        let blk = block_size(t.format);
        let at = if inside { Some(cx.images.texel(&t, x / blk, y / blk, z, mip).map_err(un)?) } else { None };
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
