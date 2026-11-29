//! How a capture is written: plain little-endian bytes, fields in order, lengths before what they
//! count. The shape of 64bitmango's replay `wire.rs` (VIctory-macOS, the Wine route's recorder):
//! a [`Wire`] trait with `put` and `get` for every value a capture holds. Nothing here is kept
//! readable across versions beyond the number in [`VERSION`]: a capture is read by the build of
//! the same layout, or refused.

use victory_backend::resources::{
    ClearRect, ClearValue, DrawCall, DrawState, Format, HeapKind, RectList, TexDim, TextureDesc, Topology,
    ViewDesc, Viewport,
};

/// Changes with every change of the layout of `frame.bin` or `bulk.bin`.
pub const VERSION: u32 = 1;
/// The first bytes of `frame.bin`.
pub const FRAME_MAGIC: [u8; 8] = *b"VICFRAME";
/// The first bytes of `bulk.bin`.
pub const BULK_MAGIC: [u8; 8] = *b"VICBULK\0";

/// Why bytes could not be read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bad(pub &'static str);

impl std::fmt::Display for Bad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the capture cannot be read: {}", self.0)
    }
}

impl std::error::Error for Bad {}

/// Bytes being read.
pub struct Dec<'a> {
    pub bytes: &'a [u8],
}

impl<'a> Dec<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Dec { bytes }
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], Bad> {
        if self.bytes.len() < n {
            return Err(Bad("it ends too early"));
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    /// A length written by `put` of a sequence, checked against what is left (each element takes
    /// at least one byte, so a damaged length cannot ask for more memory than the file holds).
    fn len(&mut self) -> Result<usize, Bad> {
        let n = u32::get(self)? as usize;
        if n > self.bytes.len() {
            return Err(Bad("a length past the end"));
        }
        Ok(n)
    }
}

/// A value that can be written and read back.
pub trait Wire: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(from: &mut Dec) -> Result<Self, Bad>;
}

/// `value` written alone.
pub fn to_bytes<T: Wire>(value: &T) -> Vec<u8> {
    let mut out = Vec::new();
    value.put(&mut out);
    out
}

/// A value read from all of `bytes` (nothing may be left over).
pub fn from_bytes<T: Wire>(bytes: &[u8]) -> Result<T, Bad> {
    let mut d = Dec::new(bytes);
    let v = T::get(&mut d)?;
    if !d.bytes.is_empty() {
        return Err(Bad("bytes left over"));
    }
    Ok(v)
}

macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn get(from: &mut Dec) -> Result<Self, Bad> {
                let bytes = from.take(size_of::<$t>())?;
                Ok(<$t>::from_le_bytes(bytes.try_into().map_err(|_| Bad("a number"))?))
            }
        }
    )*};
}
numbers!(u8, u16, u32, u64, i32, f32, f64, u128);

impl Wire for usize {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        usize::try_from(u64::get(from)?).map_err(|_| Bad("a size too large for this host"))
    }
}

impl Wire for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        match u8::get(from)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Bad("a truth value")),
        }
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        (self.len() as u32).put(out);
        for x in self {
            x.put(out);
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let n = from.len()?;
        (0..n).map(|_| T::get(from)).collect()
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(v) => {
                out.push(1);
                v.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        match u8::get(from)? {
            0 => Ok(None),
            1 => Ok(Some(T::get(from)?)),
            _ => Err(Bad("an option")),
        }
    }
}

impl<T: Wire, const N: usize> Wire for [T; N] {
    fn put(&self, out: &mut Vec<u8>) {
        for x in self {
            x.put(out);
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let v: Vec<T> = (0..N).map(|_| T::get(from)).collect::<Result<_, _>>()?;
        v.try_into().map_err(|_| Bad("an array"))
    }
}

impl<A: Wire, B: Wire> Wire for (A, B) {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
        self.1.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok((A::get(from)?, B::get(from)?))
    }
}

impl<A: Wire, B: Wire, C: Wire> Wire for (A, B, C) {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
        self.1.put(out);
        self.2.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok((A::get(from)?, B::get(from)?, C::get(from)?))
    }
}

impl Wire for String {
    fn put(&self, out: &mut Vec<u8>) {
        (self.len() as u32).put(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let n = from.len()?;
        String::from_utf8(from.take(n)?.to_vec()).map_err(|_| Bad("text"))
    }
}

/// Raw bytes, length first (a `Vec<u8>` element by element would be the same bytes, slower).
#[derive(Clone, PartialEq, Eq, Default)]
pub struct Bytes(pub Vec<u8>);

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.0.len())
    }
}

impl Wire for Bytes {
    fn put(&self, out: &mut Vec<u8>) {
        (self.0.len() as u64).put(out);
        out.extend_from_slice(&self.0);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let n = u64::get(from)?;
        let n = usize::try_from(n).map_err(|_| Bad("a length"))?;
        Ok(Bytes(from.take(n)?.to_vec()))
    }
}

/// An enum written as its index in a list of all its values. `index` is an exhaustive match, so
/// a value added to the enum does not build until it has an index here.
macro_rules! listed {
    ($t:ty, $index:expr, [$($v:expr),* $(,)?]) => {
        impl Wire for $t {
            fn put(&self, out: &mut Vec<u8>) {
                let index: fn(&$t) -> u8 = $index;
                out.push(index(self));
            }
            fn get(from: &mut Dec) -> Result<Self, Bad> {
                const ALL: &[$t] = &[$($v),*];
                let i = u8::get(from)?;
                let index: fn(&$t) -> u8 = $index;
                ALL.iter().copied().find(|v| index(v) == i).ok_or(Bad(concat!("a value of ", stringify!($t))))
            }
        }
    };
}

listed!(HeapKind, |k| match k {
    HeapKind::Resource => 0,
    HeapKind::Sampler => 1,
}, [HeapKind::Resource, HeapKind::Sampler]);

listed!(TexDim, |d| match d {
    TexDim::D2 => 0,
    TexDim::D2Array => 1,
    TexDim::D3 => 2,
}, [TexDim::D2, TexDim::D2Array, TexDim::D3]);

listed!(Topology, |t| match t {
    Topology::Triangles => 0,
    Topology::TriangleStrip => 1,
    Topology::Lines => 2,
    Topology::LineStrip => 3,
    Topology::Points => 4,
}, [Topology::Triangles, Topology::TriangleStrip, Topology::Lines, Topology::LineStrip, Topology::Points]);

/// The index of each host format: an exhaustive match, so a new format does not build without one.
pub(crate) fn format_index(f: &Format) -> u8 {
    use Format::*;
    match f {
        Rgba8Unorm => 0,
        Rgba8UnormSrgb => 1,
        Bgra8Unorm => 2,
        Bgra8UnormSrgb => 3,
        Rgba16Float => 4,
        R32Float => 5,
        D32Float => 6,
        D32FloatS8 => 7,
        Bc1 => 8,
        Bc2 => 9,
        Bc3 => 10,
        Bc4 => 11,
        Bc5 => 12,
        Bc6h => 13,
        Bc7 => 14,
        R8Unorm => 15,
        A8Unorm => 16,
        R16Unorm => 17,
        Rgba32Float => 18,
        Rg32Float => 19,
        Rgb10a2Unorm => 20,
        Rg11b10Float => 21,
        Rgba8Uint => 22,
        Rg16Float => 23,
        Rg16Unorm => 24,
        R32Uint => 25,
        R8Uint => 26,
        Rgb9e5Float => 27,
        Bc7Srgb => 28,
        Rgba32Uint => 29,
        Rgba16Unorm => 30,
        Rgba16Snorm => 31,
        Rg32Uint => 32,
        Rg16Uint => 33,
        Rg8Unorm => 34,
        Rg8Uint => 35,
        Rg8Snorm => 36,
        R16Float => 37,
        R16Uint => 38,
        D16Unorm => 39,
        Bc1Srgb => 40,
        Bc3Srgb => 41,
        Bgr5a1Unorm => 42,
        Abgr4Unorm => 43,
        Bc6hSigned => 44,
        Rgba16Uint => 45,
        Rgba8Snorm => 46,
        Rg16Snorm => 47,
        R16Snorm => 48,
        R8Snorm => 49,
        Rgb10a2Uint => 50,
        S8Plane => 51,
        Bc2Srgb => 52,
        Bc4Snorm => 53,
        Bc5Snorm => 54,
        R8Sint => 55,
        Rg8Sint => 56,
        Rgba8Sint => 57,
        R16Sint => 58,
        Rg16Sint => 59,
        Rgba16Sint => 60,
        R32Sint => 61,
        Rg32Sint => 62,
        Rgba32Sint => 63,
    }
}

listed!(Format, format_index, [
    Format::Rgba8Unorm, Format::Rgba8UnormSrgb, Format::Bgra8Unorm, Format::Bgra8UnormSrgb,
    Format::Rgba16Float, Format::R32Float, Format::D32Float, Format::D32FloatS8, Format::Bc1,
    Format::Bc2, Format::Bc3, Format::Bc4, Format::Bc5, Format::Bc6h, Format::Bc7, Format::R8Unorm,
    Format::A8Unorm, Format::R16Unorm, Format::Rgba32Float, Format::Rg32Float, Format::Rgb10a2Unorm,
    Format::Rg11b10Float, Format::Rgba8Uint, Format::Rg16Float, Format::Rg16Unorm, Format::R32Uint,
    Format::R8Uint, Format::Rgb9e5Float, Format::Bc7Srgb, Format::Rgba32Uint, Format::Rgba16Unorm,
    Format::Rgba16Snorm, Format::Rg32Uint, Format::Rg16Uint, Format::Rg8Unorm, Format::Rg8Uint,
    Format::Rg8Snorm, Format::R16Float, Format::R16Uint, Format::D16Unorm, Format::Bc1Srgb,
    Format::Bc3Srgb, Format::Bgr5a1Unorm, Format::Abgr4Unorm, Format::Bc6hSigned,
    Format::Rgba16Uint, Format::Rgba8Snorm, Format::Rg16Snorm, Format::R16Snorm, Format::R8Snorm,
    Format::Rgb10a2Uint, Format::S8Plane,
    Format::Bc2Srgb, Format::Bc4Snorm, Format::Bc5Snorm, Format::R8Sint, Format::Rg8Sint, Format::Rgba8Sint, Format::R16Sint, Format::Rg16Sint, Format::Rgba16Sint, Format::R32Sint, Format::Rg32Sint, Format::Rgba32Sint,
]);

impl Wire for Viewport {
    fn put(&self, out: &mut Vec<u8>) {
        let Viewport { x, y, width, height, min_depth, max_depth } = *self;
        [x, y, width, height, min_depth, max_depth].put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let [x, y, width, height, min_depth, max_depth] = <[f32; 6]>::get(from)?;
        Ok(Viewport { x, y, width, height, min_depth, max_depth })
    }
}

impl Wire for DrawState {
    fn put(&self, out: &mut Vec<u8>) {
        let DrawState { viewport, scissor, stencil_ref, blend_factor } = *self;
        viewport.put(out);
        scissor.put(out);
        stencil_ref.put(out);
        blend_factor.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(DrawState {
            viewport: Wire::get(from)?,
            scissor: Wire::get(from)?,
            stencil_ref: Wire::get(from)?,
            blend_factor: Wire::get(from)?,
        })
    }
}

impl Wire for DrawCall {
    fn put(&self, out: &mut Vec<u8>) {
        match *self {
            DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance } => {
                out.push(0);
                [vertex_count, instance_count, first_vertex, first_instance].put(out);
            }
            DrawCall::Indexed { index_count, instance_count, first_index, base_vertex, first_instance, wide } => {
                out.push(1);
                [index_count, instance_count, first_index].put(out);
                base_vertex.put(out);
                first_instance.put(out);
                wide.put(out);
            }
            DrawCall::Mesh { groups } => {
                out.push(2);
                groups.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => {
                let [vertex_count, instance_count, first_vertex, first_instance] = <[u32; 4]>::get(from)?;
                DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance }
            }
            1 => {
                let [index_count, instance_count, first_index] = <[u32; 3]>::get(from)?;
                DrawCall::Indexed {
                    index_count,
                    instance_count,
                    first_index,
                    base_vertex: Wire::get(from)?,
                    first_instance: Wire::get(from)?,
                    wide: Wire::get(from)?,
                }
            }
            2 => DrawCall::Mesh { groups: Wire::get(from)? },
            _ => return Err(Bad("a draw call")),
        })
    }
}

impl Wire for ClearValue {
    fn put(&self, out: &mut Vec<u8>) {
        match *self {
            ClearValue::Float(v) => {
                out.push(0);
                v.put(out);
            }
            ClearValue::Uint(v) => {
                out.push(1);
                v.put(out);
            }
            ClearValue::Sint(v) => {
                out.push(2);
                v.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => ClearValue::Float(Wire::get(from)?),
            1 => ClearValue::Uint(Wire::get(from)?),
            2 => ClearValue::Sint(Wire::get(from)?),
            _ => return Err(Bad("a clear value")),
        })
    }
}

impl Wire for RectList {
    fn put(&self, out: &mut Vec<u8>) {
        let RectList { max_indices, view_indices, strides } = *self;
        max_indices.put(out);
        view_indices.put(out);
        strides.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(RectList { max_indices: Wire::get(from)?, view_indices: Wire::get(from)?, strides: Wire::get(from)? })
    }
}

impl Wire for ClearRect {
    fn put(&self, out: &mut Vec<u8>) {
        let ClearRect { left, top, right, bottom } = *self;
        [left, top, right, bottom].put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let [left, top, right, bottom] = <[i32; 4]>::get(from)?;
        Ok(ClearRect { left, top, right, bottom })
    }
}

impl Wire for ViewDesc {
    fn put(&self, out: &mut Vec<u8>) {
        let ViewDesc { format, mips, slices, cube: _ } = *self;
        format.put(out);
        mips.put(out);
        slices.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(ViewDesc { cube: false, format: Wire::get(from)?, mips: Wire::get(from)?, slices: Wire::get(from)? })
    }
}

impl Wire for TextureDesc {
    fn put(&self, out: &mut Vec<u8>) {
        let TextureDesc { dim, format, width, height, depth_or_layers, mips, render_target, unordered_access } = *self;
        dim.put(out);
        format.put(out);
        [width, height, depth_or_layers, mips].put(out);
        render_target.put(out);
        unordered_access.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let (dim, format) = (Wire::get(from)?, Wire::get(from)?);
        let [width, height, depth_or_layers, mips] = <[usize; 4]>::get(from)?;
        Ok(TextureDesc {
            dim,
            format,
            width,
            height,
            depth_or_layers,
            mips,
            render_target: Wire::get(from)?,
            unordered_access: Wire::get(from)?,
        })
    }
}

/// How a bulk payload is stored.
pub const STORED: u8 = 0;
pub const DEFLATE: u8 = 1;

/// `raw` deflated (level 1: these are gigabytes, and most of their bytes are textures that do not
/// shrink), or as it is when that is no smaller: `(method, bytes)`.
pub fn pack(raw: &[u8]) -> (u8, Vec<u8>) {
    let packed = miniz_oxide::deflate::compress_to_vec(raw, 1);
    if packed.len() < raw.len() { (DEFLATE, packed) } else { (STORED, raw.to_vec()) }
}

/// The bytes [`pack`] stored, `raw_len` of them.
pub fn unpack(method: u8, stored: &[u8], raw_len: usize) -> Result<Vec<u8>, Bad> {
    let raw = match method {
        STORED => stored.to_vec(),
        DEFLATE => miniz_oxide::inflate::decompress_to_vec_with_limit(stored, raw_len).map_err(|_| Bad("a damaged deflate stream"))?,
        _ => return Err(Bad("an unknown packing")),
    };
    if raw.len() != raw_len {
        return Err(Bad("a payload of the wrong length"));
    }
    Ok(raw)
}
