//! The title's descriptors, decoded for a native backend.
//!
//! A title writes a view with `CreateShaderResourceView` and friends; `descriptor::record` keeps the
//! description (in the host's layout, as words) and leaves `[tag, index, generation]` in the 32-byte
//! (16 for samplers) slot, so that titles that copy slots as bytes move whole descriptors. The D3D12
//! host builds its views from those records (`descriptor::host`); this module reads the same records
//! and gives the backend's `write_*` calls what they need. Placed views identify a texture by its title address
//! and resource description.

use crate::descriptor::View;
use std::collections::HashMap;
use victory_backend::resources::{Address, BorderColor, Compare, Filter, Format, SamplerDesc};

/// A registered resource: title address and size for buffers, the native texture for images.
pub(super) enum Res<T> {
    Buffer(u64, u64),
    Texture(T),
}

/// What a heap entry holds, in backend terms.
#[derive(Debug, Clone, PartialEq)]
pub enum Decoded {
    /// A buffer SRV, UAV or CBV: `size` bytes at title address `addr`, plus an optional
    /// `(format, writable)` `texture_buffer` view for `buffer_load_format_*` /
    /// `buffer_store_format_*`.
    Buffer {
        addr: u64,
        size: u32,
        typed: Option<(Format, bool)>,
    },
    /// A texture SRV or UAV of a registered resource: optional `(first, count)` mip and array-slice
    /// ranges and an optional format override. A count of `u32::MAX` includes every remaining mip
    /// or slice; the backend clips it to the texture. With no mip, slice, or format override, bind
    /// the original texture, including every mip and slice.
    Image {
        resource: usize,
        mips: Option<(u32, u32)>,
        slices: Option<(u32, u32)>,
        format: Option<Format>,
        /// A cube or cube array SRV: the texture is an array of faces.
        cube: bool,
    },
    Sampler {
        desc: SamplerDesc,
        lod_bias: f32,
    },
}

/// SRV and UAV `ViewDimension` of a buffer.
const BUFFER: u32 = 1;
/// SRV `ViewDimension` of `Texture2D`; UAV's numbering is the same up to 3D.
const TEXTURE_2D: u32 = 4;
const TEXTURE_2D_ARRAY: u32 = 5;
/// SRV `ViewDimension` of `TextureCube` and `TextureCubeArray`.
const TEXTURE_CUBE: u32 = 9;
const TEXTURE_CUBE_ARRAY: u32 = 10;
const FLAG_RAW: u32 = 1;

/// Bytes per element of a buffer view and the range it covers from `base`.
fn buffer_view(
    base: u64,
    format: u32,
    stride: u32,
    flags: u32,
    first: u64,
    count: u32,
) -> Option<(u64, u32)> {
    let element = if stride > 0 {
        u64::from(stride)
    } else if flags & FLAG_RAW != 0 {
        4
    } else {
        crate::resource::element(crate::resource::pc_format(format))?.0
    };
    let size = (u64::from(count) * element).min(u64::from(u32::MAX));
    Some((base + first * element, size as u32))
}

/// The DXGI formats of textures the native host knows.
pub fn format(dxgi: u32) -> Option<Format> {
    Some(match crate::resource::pc_format(dxgi) {
        28 | 27 => Format::Rgba8Unorm,
        39 => Format::R32Float,
        29 => Format::Rgba8UnormSrgb,
        87 => Format::Bgra8Unorm,
        91 => Format::Bgra8UnormSrgb,
        10 => Format::Rgba16Float,
        41 => Format::R32Float,
        40 => Format::D32Float,
        // D32_FLOAT_S8X24_UINT (19), its shader views (20) and the console's variant (45).
        19 | 20 | 45 => Format::D32FloatS8,
        71 => Format::Bc1,
        74 => Format::Bc2,
        77 => Format::Bc3,
        80 => Format::Bc4,
        83 => Format::Bc5,
        95 => Format::Bc6h,
        96 => Format::Bc6hSigned,
        98 => Format::Bc7,
        61 => Format::R8Unorm,
        65 => Format::A8Unorm,
        56 => Format::R16Unorm,
        2 => Format::Rgba32Float,
        16 => Format::Rg32Float,
        24 => Format::Rgb10a2Unorm,
        26 => Format::Rg11b10Float,
        30 => Format::Rgba8Uint,
        34 => Format::Rg16Float,
        35 => Format::Rg16Unorm,
        42 => Format::R32Uint,
        62 => Format::R8Uint,
        67 => Format::Rgb9e5Float,
        99 => Format::Bc7Srgb,
        3 => Format::Rgba32Uint,
        11 => Format::Rgba16Unorm,
        13 => Format::Rgba16Snorm,
        17 => Format::Rg32Uint,
        36 => Format::Rg16Uint,
        49 => Format::Rg8Unorm,
        50 => Format::Rg8Uint,
        51 => Format::Rg8Snorm,
        54 => Format::R16Float,
        // R16_TYPELESS: a depth target when the texture is one (`TextureInfo::desc`).
        53 => Format::R16Unorm,
        57 => Format::R16Uint,
        55 => Format::D16Unorm,
        72 => Format::Bc1Srgb,
        78 => Format::Bc3Srgb,
        86 => Format::Bgr5a1Unorm,
        // B4G4R4A4: its title bytes are converted at upload (`textures::to_host`).
        115 => Format::Abgr4Unorm,
        // Signed-normalized, sint and sRGB/signed BC families (exact Metal equivalents).
        31 => Format::Rgba8Snorm,
        37 => Format::Rg16Snorm,
        58 => Format::R16Snorm,
        63 => Format::R8Snorm,
        75 => Format::Bc2Srgb,
        81 => Format::Bc4Snorm,
        84 => Format::Bc5Snorm,
        4 => Format::Rgba32Sint,
        14 => Format::Rgba16Sint,
        18 => Format::Rg32Sint,
        32 => Format::Rgba8Sint,
        38 => Format::Rg16Sint,
        43 => Format::R32Sint,
        52 => Format::Rg8Sint,
        59 => Format::R16Sint,
        64 => Format::R8Sint,
        code => {
            unmapped::seen(code);
            return None;
        }
    })
}

/// Counts of the DXGI codes `format` could not map, to know which ones the title asks for.
pub(crate) mod unmapped {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const SLOTS: usize = 256;
    static COUNTS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static LOGGED: AtomicU64 = AtomicU64::new(0);

    /// Counts `code`, logging it the first time it is seen.
    pub(crate) fn seen(code: u32) {
        let slot = (code as usize).min(SLOTS - 1);
        if COUNTS[slot].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(dxgi = code, "unmapped DXGI format (first sight)");
        }
    }

    /// (code, count) for every code seen, ascending.
    pub(crate) fn counts() -> Vec<(u32, u64)> {
        (0..SLOTS).map(|c| (c as u32, COUNTS[c].load(Relaxed))).filter(|&(_, n)| n > 0).collect()
    }

    /// One line with every code and its count and the total, when the total grew since the last call.
    pub(crate) fn log_totals() {
        let counts = counts();
        let total: u64 = counts.iter().map(|c| c.1).sum();
        if total == 0 || LOGGED.swap(total, Relaxed) == total {
            return;
        }
        let list: Vec<String> = counts.iter().map(|(c, n)| format!("{c}x{n}")).collect();
        tracing::info!(total, codes = %list.join(" "), "unmapped DXGI formats so far");
    }
}

/// Counts of the texture views `texture_view` drops, by reason and DXGI code (SRV or UAV).
pub(crate) mod drops {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static COUNTS: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());
    static LOGGED: AtomicU64 = AtomicU64::new(0);

    /// Counts a dropped view, logging each new (reason, code, kind) key once.
    pub(crate) fn seen(reason: &str, console_code: u32, unordered: bool) {
        let code = crate::resource::pc_format(console_code);
        let key = format!("{reason}/{}/dxgi{code}", if unordered { "uav" } else { "srv" });
        let mut m = COUNTS.lock().unwrap();
        let n = m.entry(key.clone()).or_insert(0);
        *n += 1;
        if *n == 1 {
            tracing::warn!(key = %key, console = console_code, "dropped texture view (first sight)");
        }
    }

    /// One line with every key and count and the total, when the total grew since the last call.
    pub(crate) fn log_totals() {
        let m = COUNTS.lock().unwrap();
        let total: u64 = m.values().sum();
        if total == 0 || LOGGED.swap(total, Relaxed) == total {
            return;
        }
        let list: Vec<String> = m.iter().map(|(k, n)| format!("{k}={n}")).collect();
        tracing::info!(total, drops = %list.join(" "), "dropped texture views so far");
    }
}

/// The view-stride table's dword for `view` (`victory_shader::emit`, "Buffer views at computed
/// heap indices"; what `descriptor::host::view_stride` and `view_kind` give the D3D12 host): a
/// buffer view's element size in bytes (its structure stride, 4 for a raw view or a constant
/// buffer, else its format's element size; at least 1), with `VIEW_INTEGER` (and `VIEW_SIGNED`)
/// for a typed view of an integer format. 0 for anything [`decode`] makes no buffer of: a shader
/// that takes a buffer at a heap index it computes reads the null view there.
pub(super) fn stride_word<T>(view: &View, resources: &HashMap<usize, Res<T>>) -> u32 {
    use victory_shader::emit::{VIEW_F16, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
    // 16-bit float views (`R16G16B16A16_FLOAT`, `R16G16_FLOAT`, `R16_FLOAT`): shaders round their
    // stores themselves.
    let half = |format: u32| if matches!(crate::resource::pc_format(format), 10 | 34 | 54) { VIEW_F16 } else { 0 };
    let buffer = |r: &usize| matches!(resources.get(r), Some(Res::Buffer(..)));
    let (format, stride, flags) = match view {
        View::Constant(..) => return 4,
        View::Shader(r, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[7], d[8]),
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER && buffer(r) => (d[0], d[5], d[8]),
        View::Placed(true, res, d) if res[0] == BUFFER => (d[0], d[5], d[8]),
        View::Placed(false, res, d) if res[0] == BUFFER => (d[0], d[7], d[8]),
        // A whole buffer: raw.
        View::Shader(r, None) | View::Unordered(r, _, None) if buffer(r) => return 4,
        // A texture view: no stride, only its format's bit.
        View::Shader(_, Some(d)) | View::Unordered(_, _, Some(d)) => return half(d[0]),
        View::Placed(_, _, d) if d.len() >= 10 => return half(d[0]),
        _ => return 0,
    };
    if stride > 0 {
        return stride & VIEW_STRIDE_BITS;
    }
    if flags & FLAG_RAW != 0 {
        return 4;
    }
    let format = crate::resource::pc_format(format);
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes).max(1) as u32;
    // `UINT` and `SINT` formats (the D3D12 host's `integer_format`).
    let kind = match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    };
    element | kind | half(format)
}

/// The view-address table's four dwords for `view` (`victory_shader::emit`, "View addresses"; what
/// `descriptor::host::write_address` gives the D3D12 host): a texture view's size fields
/// (`descriptor::texture_words`), a buffer view's title address (dword 0 the low half, dword 1 bits
/// 0-15 the high), zeros for anything else. A view of an object the host has no texture for (one the
/// title released) gives zeros: its description is not read.
pub(super) fn address_words<T>(view: &View, resources: &HashMap<usize, Res<T>>) -> [u32; 4] {
    let texture = match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => matches!(resources.get(r), Some(Res::Texture(_))),
        View::Placed(..) => true,
        _ => false,
    };
    if texture && let Some(words) = crate::descriptor::texture_words(view) {
        return words;
    }
    match decode(view, resources) {
        Some(Decoded::Buffer { addr, .. }) => [addr as u32, (addr >> 32) as u32 & 0xFFFF, 0, 0],
        _ => [0; 4],
    }
}

/// Object and placed views have the same SRV/UAV union layout.
fn texture_view(resource: usize, unordered: bool, d: &[u32]) -> Option<Decoded> {
    let (mips, layers) = if unordered {
        ((d[2], 1), (d[3], d[4]))
    } else {
        ((d[4], d[5]), (d[6], d[7]))
    };
    // The stencil of a depth and stencil texture (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT
    // and the console's 120 for the first): a shader view only. The console's shaders read it
    // in g (`image_load` dmask 0x2); the host makes an X32_Stencil8 view that gives it there.
    let format = if !unordered && matches!(crate::resource::pc_format(d[0]), 22 | 47) {
        Some(Format::S8Plane)
    } else {
        format(d[0])
    };
    // A cube view: faces 0-5 (cube), or `NumCubes` cubes from face `First2DArrayFace`.
    let cube = !unordered && matches!(d[1], TEXTURE_CUBE | TEXTURE_CUBE_ARRAY);
    let slices = if cube {
        if mips.1 == 0 || format.is_none() {
            drops::seen(if mips.1 == 0 { "empty-cube" } else { "fmt-none-cube" }, d[0], unordered);
            return None;
        }
        Some(if d[1] == TEXTURE_CUBE { (0, 6) } else { (d[6], d[7].saturating_mul(6)) })
    } else if d[1] == TEXTURE_2D_ARRAY {
        // An empty or unrepresentable array view must not fall back to the whole texture.
        if layers.1 == 0 || mips.1 == 0 || format.is_none() {
            let why = if layers.1 == 0 || mips.1 == 0 { "empty-array" } else { "fmt-none-array" };
            drops::seen(why, d[0], unordered);
            return None;
        }
        Some(layers)
    } else {
        None
    };
    Some(Decoded::Image {
        resource,
        mips: Some(mips),
        slices,
        format,
        cube,
    })
}

/// The `texture_buffer` format for a buffer SRV or UAV when shaders may access it through
/// `buffer_load_format_*` / `buffer_store_format_*`.
fn buffer_typed_format(dxgi: u32, stride: u32, flags: u32, writable: bool) -> Option<(Format, bool)> {
    if flags & FLAG_RAW != 0 {
        return None;
    }
    let fmt = if stride > 0 {
        // Guess: on RDNA2 a structured buffer V# of 4-, 8-, or 16-byte elements carries a 1-, 2-,
        // or 4-dword 32-bit data format, so shaders may access it with `buffer_load_format_*` or
        // `buffer_store_format_*` as well as `buffer_load_dword*` / `buffer_store_dword*`.
        match stride {
            4 => Format::R32Float,
            8 => Format::Rg32Float,
            16 => Format::Rgba32Float,
            _ => return None,
        }
    } else {
        match crate::resource::pc_format(dxgi) {
            // Signed 32-bit integer buffer views have the same 32-bit lane width as unsigned;
            // typed-buffer-only DXGI formats stay out of `format` so texture/RTV decoding keeps
            // its own supported-format set.
            4 => Format::Rgba32Uint,
            12 => Format::Rgba16Uint,
            18 => Format::Rg32Uint,
            25 => Format::Rgb10a2Uint,
            31 => Format::Rgba8Snorm,
            37 => Format::Rg16Snorm,
            43 => Format::R32Uint,
            58 => Format::R16Snorm,
            63 => Format::R8Snorm,
            _ => format(dxgi)?,
        }
    };
    Some((fmt, writable))
}

/// A buffer UAV's DXGI format, structure stride and flags (what its element is), for
/// `ClearUnorderedAccessView*`; `None` for anything else.
pub(super) fn unordered_buffer_element(view: &View) -> Option<(u32, u32, u32)> {
    match view {
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => Some((d[0], d[5], d[8])),
        View::Placed(true, res, d) if res[0] == BUFFER => Some((d[0], d[5], d[8])),
        _ => None,
    }
}

pub(super) fn decode<T>(view: &View, resources: &HashMap<usize, Res<T>>) -> Option<Decoded> {
    let buffer_base = |r: &usize| match resources.get(r)? {
        Res::Buffer(addr, _) => Some(*addr),
        Res::Texture(_) => None,
    };
    match view {
        View::Constant(addr, size) => Some(Decoded::Buffer {
            addr: *addr,
            size: *size,
            typed: None,
        }),
        // SRV words: format, dimension, mapping, pad, then the union (buffer: first element (8
        // bytes), count, stride, flags; 2D: first mip, mip count).
        View::Shader(r, Some(d)) if d[1] == BUFFER => {
            let base = buffer_base(r)?;
            let first = u64::from(d[4]) | u64::from(d[5]) << 32;
            let (addr, size) = buffer_view(base, d[0], d[7], d[8], first, d[6])?;
            let typed = buffer_typed_format(d[0], d[7], d[8], false);
            Some(Decoded::Buffer { addr, size, typed })
        }
        // UAV words: format, dimension, then the union (buffer: first element (8 bytes), count,
        // stride, counter offset (8 bytes), flags; 2D: mip slice, plane).
        View::Unordered(r, _, Some(d)) if d[1] == BUFFER => {
            let base = buffer_base(r)?;
            let first = u64::from(d[2]) | u64::from(d[3]) << 32;
            let (addr, size) = buffer_view(base, d[0], d[5], d[8], first, d[4])?;
            let typed = buffer_typed_format(d[0], d[5], d[8], true);
            Some(Decoded::Buffer { addr, size, typed })
        }
        View::Placed(unordered, res, d) if res[0] == BUFFER => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            let w: &[u32] = &d[..10];
            if *unordered {
                let first = u64::from(w[2]) | u64::from(w[3]) << 32;
                let (addr, size) = buffer_view(base, w[0], w[5], w[8], first, w[4])?;
                let typed = buffer_typed_format(w[0], w[5], w[8], true);
                Some(Decoded::Buffer { addr, size, typed })
            } else {
                let first = u64::from(w[4]) | u64::from(w[5]) << 32;
                let (addr, size) = buffer_view(base, w[0], w[7], w[8], first, w[6])?;
                let typed = buffer_typed_format(w[0], w[7], w[8], false);
                Some(Decoded::Buffer { addr, size, typed })
            }
        }
        // A texture the title placed in its own memory: named by address and description.
        View::Placed(unordered, res, d) if res[0] > BUFFER => {
            let base = u64::from(d[10]) | u64::from(d[11]) << 32;
            texture_view(super::textures::placed_key(base, res), *unordered, d)
        }
        View::Shader(r, None) | View::Unordered(r, _, None) => match *resources.get(r)? {
            Res::Buffer(addr, size) => Some(Decoded::Buffer {
                addr,
                size: size.min(u64::from(u32::MAX)) as u32,
                typed: None,
            }),
            // A texture view with no description (D3D12's null description: for a UAV, mip 0 of
            // every slice in the texture's format): the texture itself, whose level 0 a shader
            // writes. Dropped before, the entry kept the view it held.
            Res::Texture(_) => Some(Decoded::Image {
                resource: *r,
                mips: None,
                slices: None,
                format: None,
                cube: false,
            }),
        },
        View::Shader(r, Some(d)) if matches!(d[1], TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY) => {
            texture_view(*r, false, d)
        }
        View::Unordered(r, _, Some(d)) if matches!(d[1], TEXTURE_2D | TEXTURE_2D_ARRAY) => {
            texture_view(*r, true, d)
        }
        View::Shader(r, Some(d)) | View::Unordered(r, _, Some(d)) => Some(Decoded::Image {
            resource: *r,
            mips: None,
            slices: None,
            format: format(d[0]),
            cube: false,
        }),
        View::ConsoleSampler(w) => Some(sampler(&crate::sampler::console_fields(w))),
        // shortcut: the plain D3D12 sampler description (13 words) is not decoded; titles on this
        // console use `CreateSamplerX`.
        View::Sampler(_) | View::Placed(..) => None,
    }
}

/// A comparison sampler's test from the console's (D3D12's) comparison function: less (2) to
/// greater-or-equal (7) compare; never, always and none are plain samplers (`sampler.rs`).
fn compare(code: u32) -> Option<Compare> {
    use Compare::*;
    [Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual].get(code.checked_sub(2)? as usize).copied()
}

fn sampler(f: &crate::sampler::Fields) -> Decoded {
    let linear = |v: u32| {
        if v == 1 || v == 3 {
            Filter::Linear
        } else {
            Filter::Nearest
        }
    };
    let aniso = f.mag >= 2 || f.min >= 2;
    // Metal has three fixed border colors. Keep the existing edge clamp for other colors.
    let border_color = if f.address.contains(&4) {
        match f.border {
            [0.0, 0.0, 0.0, 0.0] => Some(BorderColor::TransparentBlack),
            [0.0, 0.0, 0.0, 1.0] => Some(BorderColor::OpaqueBlack),
            [1.0, 1.0, 1.0, 1.0] => Some(BorderColor::OpaqueWhite),
            _ => None,
        }
    } else {
        None
    };
    let mode = |m: u32| match m {
        1 => Address::Wrap,
        2 => Address::Mirror,
        4 if border_color.is_some() => Address::Border,
        _ => Address::Clamp,
    };
    // As the D3D12 host (`sampler.rs`): NaN bounds are 0 and the minimum; without a mip filter
    // the console samples level `min_lod` alone.
    let lod_min = if f.min_lod.is_nan() { 0.0 } else { f.min_lod.max(0.0) };
    let lod_max = if f.mip == 0 || f.max_lod.is_nan() { lod_min } else { f.max_lod.max(lod_min) };
    Decoded::Sampler {
        desc: SamplerDesc {
            min: linear(f.min),
            mag: linear(f.mag),
            mip: if f.mip == 2 {
                Filter::Linear
            } else {
                Filter::Nearest
            },
            address: f.address.map(mode),
            border_color: border_color.unwrap_or(BorderColor::TransparentBlack),
            max_anisotropy: if aniso {
                f.anisotropy.clamp(1, 16) as usize
            } else {
                1
            },
            compare: compare(f.compare),
            lod_min,
            lod_max,
        },
        lod_bias: if f.bias.is_nan() {
            0.0
        } else {
            f.bias.clamp(-16.0, 15.99)
        },
    }
}

#[cfg(test)]
mod tests {
    /// The snorm, sint and BC sRGB/signed codes map to their exact families, with their block
    /// sizes; typeless and 3-channel codes stay unmapped and are counted.
    #[test]
    fn snorm_sint_and_bc_codes_map_exactly() {
        use super::{Format as F, format};
        for (dxgi, want, block) in [
            (31, F::Rgba8Snorm, (1, 4)),
            (37, F::Rg16Snorm, (1, 4)),
            (58, F::R16Snorm, (1, 2)),
            (63, F::R8Snorm, (1, 1)),
            (75, F::Bc2Srgb, (4, 16)),
            (81, F::Bc4Snorm, (4, 8)),
            (84, F::Bc5Snorm, (4, 16)),
            (4, F::Rgba32Sint, (1, 16)),
            (14, F::Rgba16Sint, (1, 8)),
            (18, F::Rg32Sint, (1, 8)),
            (32, F::Rgba8Sint, (1, 4)),
            (38, F::Rg16Sint, (1, 4)),
            (43, F::R32Sint, (1, 4)),
            (52, F::Rg8Sint, (1, 2)),
            (59, F::R16Sint, (1, 2)),
            (64, F::R8Sint, (1, 1)),
        ] {
            assert_eq!(format(dxgi), Some(want), "dxgi {dxgi}");
            assert_eq!(want.block(), block, "dxgi {dxgi}");
        }
        assert!(format(32).unwrap().is_integer() && !format(31).unwrap().is_integer());
        let before = super::unmapped::counts().iter().find(|c| c.0 == 6).map_or(0, |c| c.1);
        assert_eq!(format(6), None);
        assert_eq!(format(1), None);
        let after = super::unmapped::counts().iter().find(|c| c.0 == 6).map_or(0, |c| c.1);
        assert!(after > before);
    }

    /// A console sampler's comparison function and LOD bounds reach the host sampler: less (2)
    /// compares, never (1) and always (8) do not; without a mip filter the maximum is the minimum.
    #[test]
    fn console_samplers_keep_their_comparison_and_lod_bounds() {
        use super::{Compare, Decoded, sampler};
        let mut words = [0u32; 27];
        (words[3], words[9], words[10], words[16]) = (2, 1.0f32.to_bits(), 4.0f32.to_bits(), 2);
        let desc = |w: &[u32; 27]| match sampler(&crate::sampler::console_fields(w)) {
            Decoded::Sampler { desc, .. } => desc,
            _ => unreachable!(),
        };
        let d = desc(&words);
        assert_eq!((d.compare, d.lod_min, d.lod_max), (Some(Compare::Less), 1.0, 4.0));
        for plain in [1, 8] {
            words[16] = plain;
            assert_eq!(desc(&words).compare, None);
        }
        words[3] = 0;
        assert_eq!((desc(&words).lod_min, desc(&words).lod_max), (1.0, 1.0));
        words[9] = f32::NAN.to_bits();
        assert_eq!(desc(&words).lod_min, 0.0);
    }

    /// The view-stride table's dwords: a structured view's stride, 4 for raw and constant
    /// views, a typed view's element size with its integer kind, and 0 for what is no buffer view
    /// (a texture view, a view of an object the host has no buffer for).
    #[test]
    fn stride_words_of_buffer_views() {
        use super::{BUFFER, FLAG_RAW, Res, TEXTURE_2D, stride_word};
        use crate::descriptor::View;
        use victory_shader::emit::{VIEW_F16, VIEW_INTEGER, VIEW_SIGNED};
        let resources: std::collections::HashMap<usize, Res<()>> = [(7, Res::Buffer(0x1000, 0x1000)), (9, Res::Texture(()))].into();
        let word = |view: View| stride_word(&view, &resources);
        let srv = |format: u32, dimension: u32, stride: u32, flags: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[6], d[7], d[8]) = (format, dimension, 16, stride, flags);
            d
        };
        let uav = |format: u32, stride: u32, flags: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[4], d[5], d[8]) = (format, BUFFER, 16, stride, flags);
            d
        };
        assert_eq!(word(View::Constant(0x1000, 256)), 4);
        assert_eq!(word(View::Shader(7, Some(srv(0, BUFFER, 48, 0)))), 48);
        assert_eq!(word(View::Shader(7, Some(srv(39, BUFFER, 0, FLAG_RAW)))), 4);
        assert_eq!(word(View::Shader(7, None)), 4);
        assert_eq!(word(View::Unordered(7, 0, Some(uav(42, 0, 0)))), 4 | VIEW_INTEGER, "R32_UINT");
        assert_eq!(word(View::Unordered(7, 0, Some(uav(59, 0, 0)))), 2 | VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(word(View::Unordered(7, 0, Some(uav(2, 0, 0)))), 16, "R32G32B32A32_FLOAT");
        // Not buffer views: a texture view, a whole texture, a buffer view of an object the host
        // does not know.
        assert_eq!(word(View::Shader(7, Some(srv(28, TEXTURE_2D, 0, 0)))), 0);
        assert_eq!(word(View::Shader(9, None)), 0);
        assert_eq!(word(View::Shader(8, Some(srv(0, BUFFER, 48, 0)))), 0);
        // 16-bit float views, texture or typed buffer, carry `VIEW_F16` (their stores round in the
        // shader); no other format does.
        let tex_uav = |format: u32| {
            let mut d = [0u32; 10];
            (d[0], d[1]) = (format, TEXTURE_2D);
            word(View::Unordered(9, 0, Some(d)))
        };
        for (format, expected) in [(10, VIEW_F16), (34, VIEW_F16), (54, VIEW_F16), (2, 0), (11, 0), (24, 0), (26, 0), (28, 0), (41, 0), (42, 0), (35, 0), (56, 0), (61, 0)] {
            assert_eq!(tex_uav(format), expected, "texture view of DXGI {format}");
        }
        assert_eq!(word(View::Unordered(7, 0, Some(uav(10, 0, 0)))), 8 | VIEW_F16, "typed buffer R16G16B16A16_FLOAT");
        assert_eq!(word(View::Unordered(7, 0, Some(uav(24, 0, 0)))), 4, "typed buffer R10G10B10A2_UNORM");
        let mut resource = [0u32; 14];
        resource[0] = BUFFER;
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&uav(0, 12, 0));
        assert_eq!(word(View::Placed(true, resource, placed)), 12);
        resource[0] = 3;
        assert_eq!(word(View::Placed(true, resource, placed)), 0);
    }

    /// The view-address table's dwords: a buffer view's title address (high dword bits 0-15),
    /// a placed texture view's size fields, zeros for a view of an object the host does not know
    /// (its description is not read) and for samplers.
    #[test]
    fn address_words_of_buffer_and_texture_views() {
        use super::{BUFFER, FLAG_RAW, Res, TEXTURE_2D, address_words};
        use crate::descriptor::View;
        let resources: std::collections::HashMap<usize, Res<()>> = [(7, Res::Buffer(0x12_3456_7000, 0x1000))].into();
        let words = |view: View| address_words(&view, &resources);
        let mut raw = [0u32; 10];
        (raw[1], raw[4], raw[6], raw[8]) = (BUFFER, 4, 16, FLAG_RAW);
        // First element 4 of a raw view: 16 bytes in.
        assert_eq!(words(View::Shader(7, Some(raw))), [0x3456_7010, 0x12, 0, 0]);
        assert_eq!(words(View::Constant(0xAB_0000_1000, 256)), [0x1000, 0xAB, 0, 0]);
        assert_eq!(words(View::Shader(8, None)), [0; 4], "an object the host does not know");
        let mut resource = [0u32; 14];
        (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, 256, 128, 1 | 9 << 16, 1);
        let mut placed = [0u32; 16];
        (placed[0], placed[1], placed[4], placed[5]) = (28, TEXTURE_2D, 0, u32::MAX);
        let w = 255u32;
        let expected = [0, (w & 3) << 30, (w >> 2) | 127 << 14, 0xFAC | 8 << 16 | 9 << 28];
        assert_eq!(words(View::Placed(false, resource, placed)), expected, "256x128, nine levels, 2D");
        assert_eq!(words(View::ConsoleSampler([0; 27])), [0; 4]);
    }

    #[test]
    fn host_formats_have_the_title_formats_element_size() {
        for dxgi in [2, 3, 10, 11, 13, 16, 17, 24, 26, 28, 30, 34, 35, 36, 41, 42, 49, 50, 51, 53, 54, 55, 56, 57, 61, 62, 65, 67, 71, 72, 77, 78, 86, 91, 98, 99, 115] {
            let f = super::format(dxgi).expect("a host format");
            let (bytes, block) = crate::resource::element(dxgi).expect("a title format");
            assert_eq!(f.block(), (block as usize, bytes as usize), "DXGI {dxgi}");
        }
        assert!(super::format(42).unwrap().is_integer() && !super::format(26).unwrap().is_integer());
    }

    /// Both BC6H formats, apart: the unsigned one (95) and the signed one (96), 16-byte blocks of
    /// 4x4 texels as the title's.
    #[test]
    fn bc6h_keeps_its_signedness() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(95), Some(Format::Bc6h));
        assert_eq!(super::format(96), Some(Format::Bc6hSigned));
        for dxgi in [95, 96] {
            let (bytes, block) = crate::resource::element(dxgi).expect("a title format");
            assert_eq!(
                super::format(dxgi).unwrap().block(),
                (block as usize, bytes as usize)
            );
        }
    }

    #[test]
    fn r8g8_formats_keep_their_numeric_kind() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(49), Some(Format::Rg8Unorm));
        assert_eq!(super::format(50), Some(Format::Rg8Uint));
        assert_eq!(super::format(51), Some(Format::Rg8Snorm));
        assert!(super::format(50).unwrap().is_integer());
        assert!(!super::format(51).unwrap().is_integer());
    }

    #[test]
    fn bgra8_srgb_has_a_host_format() {
        use victory_backend::resources::Format;
        assert_eq!(super::format(91), Some(Format::Bgra8UnormSrgb));
        assert!(!super::format(91).unwrap().is_integer());
    }

    #[test]
    fn b4g4r4a4_texels_become_abgr4() {
        // DXGI: blue 1 in bits 0-3, green 2, red 3, alpha 4 in bits 12-15. Metal: alpha low, red top.
        let mut t = 0x4321u16.to_le_bytes().to_vec();
        crate::native::textures::to_host(115, &mut t);
        assert_eq!(u16::from_le_bytes([t[0], t[1]]), 0x3214);
        let mut t = 0x4321u16.to_le_bytes().to_vec();
        crate::native::textures::to_host(86, &mut t);
        assert_eq!(u16::from_le_bytes([t[0], t[1]]), 0x4321);
    }

    use super::*;

    type Resources = HashMap<usize, Res<()>>;

    #[test]
    fn texture_srvs_keep_all_remaining_mips_from_the_first_requested() {
        let mut srv = [0; 10];
        (srv[0], srv[1], srv[4], srv[5]) = (28, TEXTURE_2D, 2, u32::MAX);
        let mut placed = [0; 16];
        placed[..srv.len()].copy_from_slice(&srv);
        let mut resource = [0; 14];
        resource[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D

        for view in [View::Shader(7, Some(srv)), View::Placed(false, resource, placed)] {
            let Some(Decoded::Image { mips, .. }) = decode(&view, &Resources::new()) else {
                panic!("expected a texture view");
            };
            assert_eq!(mips, Some((2, u32::MAX)));
        }
    }

    /// A cube SRV is a cube view of the array's faces, not the whole array (the host read zeros
    /// from a 2D array where the shader sampled a cube: 06bb6e72 and its family).
    #[test]
    fn cube_srvs_are_cube_views_of_six_slices() {
        let mut srv = [0; 10];
        (srv[0], srv[1], srv[4], srv[5]) = (28, TEXTURE_CUBE, 0, 3);
        let Some(Decoded::Image { mips, slices, cube, .. }) = decode(&View::Shader(7, Some(srv)), &Resources::new()) else {
            panic!("expected a texture view");
        };
        assert_eq!((mips, slices, cube), (Some((0, 3)), Some((0, 6)), true));
        (srv[1], srv[6], srv[7]) = (TEXTURE_CUBE_ARRAY, 2, 3);
        let Some(Decoded::Image { slices, cube, .. }) = decode(&View::Shader(7, Some(srv)), &Resources::new()) else {
            panic!("expected a texture view");
        };
        assert_eq!((slices, cube), (Some((2, 18)), true));
    }
    #[test]
    fn default_srv_uses_the_whole_registered_resource() {
        let resources = Resources::from([(7, Res::Texture(())), (8, Res::Buffer(0x1000, 256))]);
        assert_eq!(
            decode(&View::Shader(7, None), &resources),
            Some(Decoded::Image { resource: 7, mips: None, slices: None, format: None, cube: false })
        );
        assert_eq!(
            decode(&View::Shader(8, None), &resources),
            Some(Decoded::Buffer { addr: 0x1000, size: 256, typed: None })
        );
        assert_eq!(decode(&View::Shader(9, None), &resources), None);
        // A texture UAV with no description is the texture too (mip 0 is its level 0).
        assert_eq!(
            decode(&View::Unordered(7, 0, None), &resources),
            Some(Decoded::Image { resource: 7, mips: None, slices: None, format: None, cube: false })
        );
    }

    #[test]
    fn default_texture_srv_replaces_the_texture_in_the_backend_slot() {
        use crate::native::{host::NativeHost, vertex_tests::Capture};
        use victory_backend::resources::{HeapKind, TexDim, TextureDesc};

        let host = NativeHost::new(Capture::default());
        let mut slot = [0u32; 8];
        let handle = slot.as_mut_ptr() as u64;
        let heap = host.heap(HeapKind::Resource, handle, 1).unwrap();
        let a = host.texture(&TextureDesc {
            dim: TexDim::D3,
            depth_or_layers: 2,
            ..TextureDesc::d2(Format::R8Unorm, 4, 4)
        }).unwrap();
        let key_a = std::sync::Arc::as_ptr(&a) as usize;
        host.register_texture(key_a, &a);

        let mut srv = [0u32; 10];
        srv[0] = 61; // R8_UNORM
        srv[1] = 8; // TEXTURE3D
        srv[2] = 5768; // default component mapping
        srv[5] = 1;
        crate::descriptor::create_srv(std::ptr::null_mut(), key_a as _, &srv, handle);
        assert!(host.mirror(handle).unwrap());
        assert_eq!(heap.heap.borrow()[0].unwrap().format, Format::R8Unorm);

        for format in [Format::Rgba8UnormSrgb, Format::D32Float] {
            let b = host.texture(&TextureDesc {
                dim: TexDim::D2Array,
                mips: 4,
                depth_or_layers: 3,
                render_target: format.is_depth(),
                ..TextureDesc::d2(format, 8, 8)
            }).unwrap();
            let key_b = std::sync::Arc::as_ptr(&b) as usize;
            host.register_texture(key_b, &b);
            crate::descriptor::create_srv(std::ptr::null_mut(), key_b as _, std::ptr::null(), handle);
            assert!(host.mirror(handle).unwrap());
            let bound = heap.heap.borrow()[0].unwrap();
            assert_eq!(bound.format, format);
            assert_eq!((bound.dim, bound.mips, bound.depth_or_layers), (TexDim::D2Array, 4, 3));
            crate::descriptor::forget(key_b);
        }
        crate::descriptor::forget(key_a);
    }

    #[test]
    fn array_texture_views_preserve_remaining_counts_and_refuse_empty_ranges() {
        let mut resource = [0; 14];
        resource[0] = 3;
        for unordered in [false, true] {
            for count in [0, 1, u32::MAX] {
                let mut words = [0; 10];
                words[..2].copy_from_slice(&[28, TEXTURE_2D_ARRAY]);
                let object = if unordered {
                    words[2..5].copy_from_slice(&[1, 2, count]);
                    View::Unordered(7, 0, Some(words))
                } else {
                    words[4..8].copy_from_slice(&[1, u32::MAX, 2, count]);
                    View::Shader(7, Some(words))
                };
                let mut placed = [0; 16];
                placed[..10].copy_from_slice(&words);
                for view in [object, View::Placed(unordered, resource, placed)] {
                    let decoded = decode(&view, &Resources::new());
                    if count == 0 {
                        assert_eq!(decoded, None);
                    } else {
                        let Some(Decoded::Image { mips, slices, .. }) = decoded else {
                            panic!("expected a texture array view");
                        };
                        assert_eq!(mips, Some((1, if unordered { 1 } else { u32::MAX })));
                        assert_eq!(slices, Some((2, count)));
                    }
                }
            }
        }
    }

    #[test]
    fn buffer_views_decode_to_raw_ranges() {
        let base = Resources::from([(7, Res::Buffer(0x1000_0000, 0x1_0000))]);
        // A raw SRV: 16 elements of 4 bytes from element 4.
        let mut srv = [0u32; 10];
        srv[1] = BUFFER;
        srv[4] = 4;
        srv[6] = 16;
        srv[8] = FLAG_RAW;
        assert_eq!(
            decode(&View::Shader(7, Some(srv)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0010,
                size: 64,
                typed: None,
            })
        );
        // A structured UAV: 5 elements of 12 bytes.
        let mut uav = [0u32; 10];
        uav[1] = BUFFER;
        uav[4] = 5;
        uav[5] = 12;
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000,
                size: 60,
                typed: None,
            })
        );
        // A 16-byte structured UAV also carries an Rgba32Float texture_buffer format.
        uav[5] = 16;
        assert_eq!(
            decode(&View::Unordered(7, 0, Some(uav)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000,
                size: 80,
                typed: Some((Format::Rgba32Float, true)),
            })
        );
        // A typed R32_FLOAT view: the format gives the element size and texture_buffer format.
        srv[0] = 41;
        srv[4] = 0;
        srv[8] = 0;
        assert_eq!(
            decode(&View::Shader(7, Some(srv)), &base),
            Some(Decoded::Buffer {
                addr: 0x1000_0000,
                size: 64,
                typed: Some((Format::R32Float, false)),
            })
        );
        assert_eq!(decode(&View::Shader(8, Some(srv)), &base), None);
        assert_eq!(
            decode(&View::Constant(0x2000, 256), &base),
            Some(Decoded::Buffer {
                addr: 0x2000,
                size: 256,
                typed: None,
            })
        );
    }

    #[test]
    fn console_samplers_preserve_supported_border_modes_and_colors() {
        let sampler = |mode, rgba: [f32; 4]| {
            let mut words = [0; 27];
            words[6..9].copy_from_slice(&[mode, 3, 3]);
            words[17..21].copy_from_slice(&rgba.map(f32::to_bits));
            let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(words), &Resources::new()) else {
                panic!("expected a sampler");
            };
            desc
        };

        for (rgba, color) in [
            ([0.0; 4], BorderColor::TransparentBlack),
            ([0.0, 0.0, 0.0, 1.0], BorderColor::OpaqueBlack),
            ([1.0; 4], BorderColor::OpaqueWhite),
        ] {
            let border = sampler(4, rgba);
            let edge = sampler(3, rgba);
            assert_eq!(border.address, [Address::Border, Address::Clamp, Address::Clamp]);
            assert_eq!(border.border_color, color);
            assert_eq!(edge.address, [Address::Clamp; 3]);
            assert_eq!(edge.border_color, BorderColor::TransparentBlack);
            assert_ne!(border, edge);
        }
        let custom = [0.25, 0.5, 0.0, 1.0];
        assert_eq!(sampler(4, custom), sampler(3, custom), "unsupported color retains edge clamp");
    }

    #[test]
    fn console_samplers_preserve_minification_with_nearest_magnification() {
        let sampler = |min| {
            let mut words = [0; 27];
            words[2] = min;
            let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(words), &Resources::new())
            else {
                panic!("expected a sampler");
            };
            desc
        };
        let nearest = sampler(0);
        let linear = sampler(1);
        assert_eq!((nearest.min, nearest.mag), (Filter::Nearest, Filter::Nearest));
        assert_eq!((linear.min, linear.mag), (Filter::Linear, Filter::Nearest));
        assert_ne!(nearest, linear);
    }

    #[test]
    fn console_samplers_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[1, 2, 3]);
        let Some(Decoded::Sampler { desc, .. }) = decode(&View::ConsoleSampler(w), &Resources::new())
        else {
            panic!("not a sampler");
        };
        assert_eq!((desc.min, desc.mag), (Filter::Nearest, Filter::Linear));
        assert_eq!(desc.mip, Filter::Linear);
        assert_eq!(
            desc.address,
            [Address::Wrap, Address::Mirror, Address::Clamp]
        );
    }

    #[test]
    fn typed_and_structured_buffer_views_carry_texture_buffer_formats() {
        let resources = Resources::from([(8, Res::Buffer(0x1000, 4096))]);
        let srv = |fmt, stride, flags| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[6], d[7], d[8]) = (fmt, BUFFER, 8, stride, flags);
            decode(&View::Shader(8, Some(d)), &resources)
        };
        let uav = |fmt, stride, flags| {
            let mut d = [0u32; 10];
            (d[0], d[1], d[4], d[5], d[8]) = (fmt, BUFFER, 8, stride, flags);
            decode(&View::Unordered(8, 0, Some(d)), &resources)
        };
        assert_eq!(
            srv(0, 16, 0),
            Some(Decoded::Buffer { addr: 0x1000, size: 128, typed: Some((Format::Rgba32Float, false)) })
        );
        assert_eq!(
            uav(0, 8, 0),
            Some(Decoded::Buffer { addr: 0x1000, size: 64, typed: Some((Format::Rg32Float, true)) })
        );
        assert_eq!(
            uav(0, 12, 0),
            Some(Decoded::Buffer { addr: 0x1000, size: 96, typed: None })
        );
        assert_eq!(
            uav(41, 0, FLAG_RAW),
            Some(Decoded::Buffer { addr: 0x1000, size: 32, typed: None })
        );
        // Typed-buffer-only DXGI formats decode on buffers without turning into texture formats.
        assert_eq!(super::format(12), None);
        assert_eq!(
            uav(12, 0, 0),
            Some(Decoded::Buffer { addr: 0x1000, size: 64, typed: Some((Format::Rgba16Uint, true)) })
        );
        assert_eq!(
            srv(4, 0, 0),
            Some(Decoded::Buffer { addr: 0x1000, size: 128, typed: Some((Format::Rgba32Uint, false)) })
        );
        for dxgi in [12, 25, 31, 37, 58, 63] {
            let (fmt, _) = super::buffer_typed_format(dxgi, 0, 0, false).expect("typed buffer format");
            let (bytes, block) = crate::resource::element(dxgi).expect("title element");
            assert_eq!(fmt.block(), (block as usize, bytes as usize), "DXGI {dxgi}");
        }
    }
}
