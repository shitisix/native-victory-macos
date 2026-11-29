//! What `frame.bin` holds: the frame's work as plain records, with the host's objects (pipelines,
//! textures, heaps) named by what the title made them from instead of by pointer, so that a replay
//! can make them again with the code of its own build.

use super::wire::{Bad, Bytes, Dec, Wire};
use crate::descriptor::View;
use victory_backend::resources::{ClearRect, ClearValue, DrawCall, DrawState, Format, HeapKind, RectList, TextureDesc, Topology, ViewDesc};

/// A texture a command names: the title texture's key (an object's address, or a placed
/// texture's [`super::super::textures::placed_key`]) and, for a render-target view the host made
/// over it, that view. Key 0 is a texture the host has no title texture for (`unknown` numbers it).
#[derive(Clone, Debug, PartialEq)]
pub struct TexRef {
    pub key: u64,
    pub view: Option<ViewDesc>,
    pub unknown: u32,
}

/// A root parameter as the title set it.
#[derive(Clone, Debug, PartialEq)]
pub enum RootRec {
    Constants(Vec<u32>),
    View(u64),
    /// The heap (by its first descriptor's address) and the index of the table's first entry.
    Table(u64, u64),
}

/// One recorded command ([`super::super::list::Cmd`]), host objects replaced by references:
/// pipelines by index into the frame's pipeline table, heaps by their start address.
#[derive(Clone, Debug, PartialEq)]
pub enum CmdRec {
    Dispatch {
        pipe: u32,
        root: Vec<Option<RootRec>>,
        heaps: (Option<u64>, Option<u64>),
        groups: [u64; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    },
    Copy {
        dst: u64,
        src: u64,
        len: u64,
    },
    Fill {
        dst: u64,
        len: u64,
        value: u8,
    },
    CopyTexture {
        src: TexRef,
        src_mip: u32,
        src_slice: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: TexRef,
        dst_mip: u32,
        dst_slice: u32,
        dst_origin: [u64; 3],
    },
    CopyBufferToTexture {
        src: u64,
        len: u64,
        row_pitch: u64,
        slice_pitch: u64,
        size: [u64; 3],
        dst: TexRef,
        dst_mip: u32,
        dst_slice: u32,
        dst_origin: [u64; 3],
    },
    CopyTextureToBuffer {
        src: TexRef,
        src_mip: u32,
        src_slice: u32,
        src_origin: [u64; 3],
        size: [u64; 3],
        dst: u64,
        len: u64,
        row_pitch: u64,
        slice_pitch: u64,
    },
    Clear {
        color: Option<(TexRef, [f32; 4])>,
        depth: Option<(TexRef, Option<f32>, Option<u8>)>,
        rects: Option<Vec<ClearRect>>,
    },
    /// A dispatch the host refused (no host pipeline: its translation or Metal refused it), as
    /// recorded: its title pipeline (a `refused compute` entry of the pipeline table, with its
    /// containers), root arguments, heaps and group counts or indirect record. A replay skips it
    /// unless asked to run it (the oracle).
    Refused {
        pipe: u32,
        root: Vec<Option<RootRec>>,
        heaps: (Option<u64>, Option<u64>),
        groups: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    },
    /// `ClearUnorderedAccessView*` of a texture.
    ClearTexture {
        texture: TexRef,
        value: ClearValue,
        rects: Option<Vec<ClearRect>>,
    },
    /// `ClearUnorderedAccessView*` of a buffer view.
    ClearBuffer {
        dst: u64,
        len: u64,
        pattern: [u32; 4],
        words: u64,
    },
    Draw {
        pipe: u32,
        /// The draw had the argument layout of a translated shader (its pipeline's).
        binding: bool,
        topology: Topology,
        root: Vec<Option<RootRec>>,
        heaps: (Option<u64>, Option<u64>),
        color: Vec<TexRef>,
        depth: Option<TexRef>,
        vertex: Vec<(u64, u64)>,
        index: Option<(u64, bool)>,
        state: DrawState,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
        rects: Option<RectList>,
    },
}

/// The number of [`CmdRec`] kinds; [`CmdRec::kind`] gives each its own below it.
pub const CMD_KINDS: usize = 11;

impl CmdRec {
    /// Its kind, `0..CMD_KINDS` (an exhaustive match: a new kind does not build without one).
    pub fn kind(&self) -> usize {
        match self {
            CmdRec::Dispatch { .. } => 0,
            CmdRec::Copy { .. } => 1,
            CmdRec::Fill { .. } => 2,
            CmdRec::CopyTexture { .. } => 3,
            CmdRec::CopyBufferToTexture { .. } => 4,
            CmdRec::CopyTextureToBuffer { .. } => 5,
            CmdRec::Clear { .. } => 6,
            CmdRec::Draw { .. } => 7,
            CmdRec::ClearTexture { .. } => 8,
            CmdRec::ClearBuffer { .. } => 9,
            CmdRec::Refused { .. } => 10,
        }
    }

    pub const KIND_NAMES: [&'static str; CMD_KINDS] =
        ["dispatch", "copy", "fill", "copy_texture", "copy_buffer_to_texture", "copy_texture_to_buffer", "clear", "draw", "clear_texture", "clear_buffer", "refused"];

    /// Whether this is work of a world frame: a mesh dispatch, or an `ExecuteIndirect` record.
    pub fn world(&self) -> bool {
        match self {
            CmdRec::Dispatch { indirect, .. } => indirect.is_some(),
            CmdRec::Draw { call, indirect, .. } => indirect.is_some() || matches!(call, DrawCall::Mesh { .. }),
            _ => false,
        }
    }
}

impl Wire for TexRef {
    fn put(&self, out: &mut Vec<u8>) {
        self.key.put(out);
        self.view.put(out);
        self.unknown.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(TexRef { key: Wire::get(from)?, view: Wire::get(from)?, unknown: Wire::get(from)? })
    }
}

impl Wire for RootRec {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            RootRec::Constants(c) => {
                out.push(0);
                c.put(out);
            }
            RootRec::View(a) => {
                out.push(1);
                a.put(out);
            }
            RootRec::Table(h, i) => {
                out.push(2);
                h.put(out);
                i.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => RootRec::Constants(Wire::get(from)?),
            1 => RootRec::View(Wire::get(from)?),
            2 => RootRec::Table(Wire::get(from)?, Wire::get(from)?),
            _ => return Err(Bad("a root parameter")),
        })
    }
}

impl Wire for CmdRec {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(self.kind() as u8);
        match self {
            CmdRec::Dispatch { pipe, root, heaps, groups, threads, indirect, count } => {
                pipe.put(out);
                root.put(out);
                heaps.put(out);
                groups.put(out);
                threads.put(out);
                indirect.put(out);
                count.put(out);
            }
            CmdRec::Copy { dst, src, len } => [*dst, *src, *len].put(out),
            CmdRec::Fill { dst, len, value } => {
                [*dst, *len].put(out);
                value.put(out);
            }
            CmdRec::CopyTexture { src, src_mip, src_slice, src_origin, size, dst, dst_mip, dst_slice, dst_origin } => {
                src.put(out);
                [*src_mip, *src_slice].put(out);
                src_origin.put(out);
                size.put(out);
                dst.put(out);
                [*dst_mip, *dst_slice].put(out);
                dst_origin.put(out);
            }
            CmdRec::CopyBufferToTexture { src, len, row_pitch, slice_pitch, size, dst, dst_mip, dst_slice, dst_origin } => {
                [*src, *len, *row_pitch, *slice_pitch].put(out);
                size.put(out);
                dst.put(out);
                [*dst_mip, *dst_slice].put(out);
                dst_origin.put(out);
            }
            CmdRec::CopyTextureToBuffer { src, src_mip, src_slice, src_origin, size, dst, len, row_pitch, slice_pitch } => {
                src.put(out);
                [*src_mip, *src_slice].put(out);
                src_origin.put(out);
                size.put(out);
                [*dst, *len, *row_pitch, *slice_pitch].put(out);
            }
            CmdRec::Clear { color, depth, rects } => {
                color.put(out);
                depth.put(out);
                rects.put(out);
            }
            CmdRec::ClearTexture { texture, value, rects } => {
                texture.put(out);
                value.put(out);
                rects.put(out);
            }
            CmdRec::Refused { pipe, root, heaps, groups, indirect, count } => {
                pipe.put(out);
                root.put(out);
                heaps.put(out);
                groups.put(out);
                indirect.put(out);
                count.put(out);
            }
            CmdRec::ClearBuffer { dst, len, pattern, words } => {
                [*dst, *len].put(out);
                pattern.put(out);
                words.put(out);
            }
            CmdRec::Draw { pipe, binding, topology, root, heaps, color, depth, vertex, index, state, call, indirect, count, rects } => {
                pipe.put(out);
                binding.put(out);
                topology.put(out);
                root.put(out);
                heaps.put(out);
                color.put(out);
                depth.put(out);
                vertex.put(out);
                index.put(out);
                state.put(out);
                call.put(out);
                indirect.put(out);
                count.put(out);
                rects.put(out);
            }
        }
    }

    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(match u8::get(g)? {
            0 => CmdRec::Dispatch {
                pipe: Wire::get(g)?,
                root: Wire::get(g)?,
                heaps: Wire::get(g)?,
                groups: Wire::get(g)?,
                threads: Wire::get(g)?,
                indirect: Wire::get(g)?,
                count: Wire::get(g)?,
            },
            1 => {
                let [dst, src, len] = <[u64; 3]>::get(g)?;
                CmdRec::Copy { dst, src, len }
            }
            2 => {
                let [dst, len] = <[u64; 2]>::get(g)?;
                CmdRec::Fill { dst, len, value: Wire::get(g)? }
            }
            3 => {
                let src = Wire::get(g)?;
                let [src_mip, src_slice] = <[u32; 2]>::get(g)?;
                let (src_origin, size, dst) = (Wire::get(g)?, Wire::get(g)?, Wire::get(g)?);
                let [dst_mip, dst_slice] = <[u32; 2]>::get(g)?;
                CmdRec::CopyTexture { src, src_mip, src_slice, src_origin, size, dst, dst_mip, dst_slice, dst_origin: Wire::get(g)? }
            }
            4 => {
                let [src, len, row_pitch, slice_pitch] = <[u64; 4]>::get(g)?;
                let (size, dst) = (Wire::get(g)?, Wire::get(g)?);
                let [dst_mip, dst_slice] = <[u32; 2]>::get(g)?;
                CmdRec::CopyBufferToTexture { src, len, row_pitch, slice_pitch, size, dst, dst_mip, dst_slice, dst_origin: Wire::get(g)? }
            }
            5 => {
                let src = Wire::get(g)?;
                let [src_mip, src_slice] = <[u32; 2]>::get(g)?;
                let (src_origin, size) = (Wire::get(g)?, Wire::get(g)?);
                let [dst, len, row_pitch, slice_pitch] = <[u64; 4]>::get(g)?;
                CmdRec::CopyTextureToBuffer { src, src_mip, src_slice, src_origin, size, dst, len, row_pitch, slice_pitch }
            }
            6 => CmdRec::Clear { color: Wire::get(g)?, depth: Wire::get(g)?, rects: Wire::get(g)? },
            10 => CmdRec::Refused {
                pipe: Wire::get(g)?,
                root: Wire::get(g)?,
                heaps: Wire::get(g)?,
                groups: Wire::get(g)?,
                indirect: Wire::get(g)?,
                count: Wire::get(g)?,
            },
            8 => CmdRec::ClearTexture { texture: Wire::get(g)?, value: Wire::get(g)?, rects: Wire::get(g)? },
            9 => {
                let [dst, len] = <[u64; 2]>::get(g)?;
                CmdRec::ClearBuffer { dst, len, pattern: Wire::get(g)?, words: Wire::get(g)? }
            }
            7 => CmdRec::Draw {
                pipe: Wire::get(g)?,
                binding: Wire::get(g)?,
                topology: Wire::get(g)?,
                root: Wire::get(g)?,
                heaps: Wire::get(g)?,
                color: Wire::get(g)?,
                depth: Wire::get(g)?,
                vertex: Wire::get(g)?,
                index: Wire::get(g)?,
                state: Wire::get(g)?,
                call: Wire::get(g)?,
                indirect: Wire::get(g)?,
                count: Wire::get(g)?,
                rects: Wire::get(g)?,
            },
            _ => return Err(Bad("a command")),
        })
    }
}

/// A descriptor view as the title described it ([`crate::descriptor::View`], resource objects
/// by address).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewRec {
    Constant(u64, u32),
    Shader(u64, Option<[u32; 10]>),
    Unordered(u64, u64, Option<[u32; 10]>),
    Sampler([u32; 13]),
    ConsoleSampler([u32; 27]),
    Placed(bool, [u32; 14], [u32; 16]),
}

impl ViewRec {
    /// An exhaustive match: a new kind of view does not build until a capture can hold it.
    pub(crate) fn of(v: &View) -> ViewRec {
        match *v {
            View::Constant(a, s) => ViewRec::Constant(a, s),
            View::Shader(r, d) => ViewRec::Shader(r as u64, d),
            View::Unordered(r, c, d) => ViewRec::Unordered(r as u64, c as u64, d),
            View::Sampler(w) => ViewRec::Sampler(w),
            View::ConsoleSampler(w) => ViewRec::ConsoleSampler(w),
            View::Placed(u, r, d) => ViewRec::Placed(u, r, d),
        }
    }

    /// The view again, for a replay.
    #[allow(dead_code)] // `victory replay` (stage 2) and the tests
    pub(crate) fn view(&self) -> View {
        match *self {
            ViewRec::Constant(a, s) => View::Constant(a, s),
            ViewRec::Shader(r, d) => View::Shader(r as usize, d),
            ViewRec::Unordered(r, c, d) => View::Unordered(r as usize, c as usize, d),
            ViewRec::Sampler(w) => View::Sampler(w),
            ViewRec::ConsoleSampler(w) => View::ConsoleSampler(w),
            ViewRec::Placed(u, r, d) => View::Placed(u, r, d),
        }
    }
}

impl Wire for ViewRec {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            ViewRec::Constant(a, s) => {
                out.push(0);
                a.put(out);
                s.put(out);
            }
            ViewRec::Shader(r, d) => {
                out.push(1);
                r.put(out);
                d.put(out);
            }
            ViewRec::Unordered(r, c, d) => {
                out.push(2);
                r.put(out);
                c.put(out);
                d.put(out);
            }
            ViewRec::Sampler(w) => {
                out.push(3);
                w.put(out);
            }
            ViewRec::ConsoleSampler(w) => {
                out.push(4);
                w.put(out);
            }
            ViewRec::Placed(u, r, d) => {
                out.push(5);
                u.put(out);
                r.put(out);
                d.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(match u8::get(g)? {
            0 => ViewRec::Constant(Wire::get(g)?, Wire::get(g)?),
            1 => ViewRec::Shader(Wire::get(g)?, Wire::get(g)?),
            2 => ViewRec::Unordered(Wire::get(g)?, Wire::get(g)?, Wire::get(g)?),
            3 => ViewRec::Sampler(Wire::get(g)?),
            4 => ViewRec::ConsoleSampler(Wire::get(g)?),
            5 => ViewRec::Placed(Wire::get(g)?, Wire::get(g)?, Wire::get(g)?),
            _ => return Err(Bad("a descriptor view")),
        })
    }
}

/// What a title pipeline object became a host pipeline for.
#[derive(Clone, Debug, PartialEq)]
pub enum Variant {
    /// The pipeline as it is (`Title::pipelines`).
    Plain,
    /// A console pipeline made for the formats of its draw's targets (`Title::console_pipes`).
    Console { color: Vec<Format>, depth: Option<Format> },
    /// A compute pipeline translated for dispatches of thread counts (`Title::thread_pipes`).
    Threads,
    /// A guessed pipeline made at a draw (`Guessed::made`): the variant it was found under and
    /// its key there (the vertex strides and whether it is a rectangle list, as `glue::guess`
    /// writes it).
    Guess { under: Box<Variant>, key: String },
    /// Not in the host's pipeline caches (made outside them, or released since).
    Unknown,
    /// A described pipeline made for a rectangle-list draw into these targets with these vertex
    /// strides (`Title::rect_pipes`).
    Rect { color: Vec<Format>, depth: Option<Format>, strides: Vec<u32> },
}

impl Wire for Variant {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Variant::Plain => out.push(0),
            Variant::Console { color, depth } => {
                out.push(1);
                color.put(out);
                depth.put(out);
            }
            Variant::Threads => out.push(2),
            Variant::Guess { under, key } => {
                out.push(3);
                under.put(out);
                key.put(out);
            }
            Variant::Unknown => out.push(4),
            Variant::Rect { color, depth, strides } => {
                out.push(5);
                color.put(out);
                depth.put(out);
                strides.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => Variant::Plain,
            1 => Variant::Console { color: Wire::get(from)?, depth: Wire::get(from)? },
            2 => Variant::Threads,
            3 => Variant::Guess { under: Box::new(Wire::get(from)?), key: Wire::get(from)? },
            4 => Variant::Unknown,
            5 => Variant::Rect { color: Wire::get(from)?, depth: Wire::get(from)?, strides: Wire::get(from)? },
            _ => return Err(Bad("a pipeline variant")),
        })
    }
}

impl Wire for Box<Variant> {
    fn put(&self, out: &mut Vec<u8>) {
        (**self).put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(Box::new(Variant::get(from)?))
    }
}

/// One stage of a title pipeline: its name, the container's hash as the log names it, the full
/// BLAKE3 of its bytes (`bulk.bin` holds the bytes under it) and its size.
#[derive(Clone, Debug, PartialEq)]
pub struct StageRec {
    pub stage: String,
    pub hash: String,
    pub blake3: [u8; 32],
    pub size: u64,
}

impl Wire for StageRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.stage.put(out);
        self.hash.put(out);
        self.blake3.put(out);
        self.size.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(StageRec { stage: Wire::get(from)?, hash: Wire::get(from)?, blake3: Wire::get(from)?, size: Wire::get(from)? })
    }
}

/// What a host pipeline the frame ran was made from: the title pipeline object (its address, the
/// device method that made it, its stages and the state it was described with, encoded by
/// `state::capture_wire`), and which of the host's pipelines of it this one is.
#[derive(Clone, Debug, PartialEq)]
pub struct PipeRec {
    pub title: u64,
    pub variant: Variant,
    /// "compute", "render" or "mesh" (as its first command in the frame ran it).
    pub kind: String,
    pub origin: Option<String>,
    pub stages: Vec<StageRec>,
    pub graphics: Option<Bytes>,
    /// The host's name of it (its shaders' hashes), when its arguments are a translation's.
    pub name: String,
    /// A compute pipeline's group size.
    pub threads: [u64; 3],
    /// Whether its shaders find title memory through the page table (`Binding::memory`).
    pub memory: bool,
}

impl Wire for PipeRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.title.put(out);
        self.variant.put(out);
        self.kind.put(out);
        self.origin.put(out);
        self.stages.put(out);
        self.graphics.put(out);
        self.name.put(out);
        self.threads.put(out);
        self.memory.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(PipeRec {
            title: Wire::get(g)?,
            variant: Wire::get(g)?,
            kind: Wire::get(g)?,
            origin: Wire::get(g)?,
            stages: Wire::get(g)?,
            graphics: Wire::get(g)?,
            name: Wire::get(g)?,
            threads: Wire::get(g)?,
            memory: Wire::get(g)?,
        })
    }
}

/// Where a title texture comes from, for a replay to make its description again with its own
/// code (`resource::texture_info`, `resource::placed_info`).
#[derive(Clone, Debug, PartialEq)]
pub enum TexOrigin {
    /// A resource object: its `D3D12_RESOURCE_DESC` words and the address of its memory.
    Object { desc: [u32; 14], memory: u64 },
    /// A texture a view placed in title memory: the address and the view's resource words.
    Placed { address: u64, desc: [u32; 14] },
    /// Neither could be read (a placed texture whose view is gone): only the summary is known.
    Summary,
}

impl Wire for TexOrigin {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            TexOrigin::Object { desc, memory } => {
                out.push(0);
                desc.put(out);
                memory.put(out);
            }
            TexOrigin::Placed { address, desc } => {
                out.push(1);
                address.put(out);
                desc.put(out);
            }
            TexOrigin::Summary => out.push(2),
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => TexOrigin::Object { desc: Wire::get(from)?, memory: Wire::get(from)? },
            1 => TexOrigin::Placed { address: Wire::get(from)?, desc: Wire::get(from)? },
            2 => TexOrigin::Summary,
            _ => return Err(Bad("a texture origin")),
        })
    }
}

/// A title texture the host made a texture for.
#[derive(Clone, Debug, PartialEq)]
pub struct TexRec {
    pub key: u64,
    pub origin: TexOrigin,
    /// The console's DXGI format, size, flags, mips, title memory and its length (`TextureInfo`).
    pub format: u32,
    pub size: [u32; 3],
    pub flags: u32,
    pub mips: u32,
    pub memory: u64,
    pub bytes: u64,
    /// The host texture's description (`TextureInfo::desc`).
    pub desc: Option<TextureDesc>,
    /// Its contents are the GPU's (a render, depth or unordered-access target, or a copy wrote it):
    /// read back from the host texture, not made from title memory.
    pub gpu: bool,
    /// Its title memory lies in a pool (else `bulk.bin` holds the bytes, read at the frame's start).
    pub in_pool: bool,
    pub uploads: u64,
}

impl Wire for TexRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.key.put(out);
        self.origin.put(out);
        self.format.put(out);
        self.size.put(out);
        self.flags.put(out);
        self.mips.put(out);
        self.memory.put(out);
        self.bytes.put(out);
        self.desc.put(out);
        self.gpu.put(out);
        self.in_pool.put(out);
        self.uploads.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(TexRec {
            key: Wire::get(g)?,
            origin: Wire::get(g)?,
            format: Wire::get(g)?,
            size: Wire::get(g)?,
            flags: Wire::get(g)?,
            mips: Wire::get(g)?,
            memory: Wire::get(g)?,
            bytes: Wire::get(g)?,
            desc: Wire::get(g)?,
            gpu: Wire::get(g)?,
            in_pool: Wire::get(g)?,
            uploads: Wire::get(g)?,
        })
    }
}

/// A shader-visible descriptor heap: its descriptors' title address, kind and title entries.
#[derive(Clone, Debug, PartialEq)]
pub struct HeapRec {
    pub start: u64,
    pub kind: HeapKind,
    pub count: u64,
    /// Its descriptor memory lies in a pool (else `bulk.bin` holds it, and its changes).
    pub in_pool: bool,
}

impl Wire for HeapRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.start.put(out);
        self.kind.put(out);
        self.count.put(out);
        self.in_pool.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(HeapRec { start: Wire::get(from)?, kind: Wire::get(from)?, count: Wire::get(from)?, in_pool: Wire::get(from)? })
    }
}

/// A resource object the host registered: a buffer's title range, or a texture.
#[derive(Clone, Debug, PartialEq)]
pub enum ResRec {
    Buffer(u64, u64),
    Texture,
}

impl Wire for ResRec {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            ResRec::Buffer(a, l) => {
                out.push(0);
                a.put(out);
                l.put(out);
            }
            ResRec::Texture => out.push(1),
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(match u8::get(from)? {
            0 => ResRec::Buffer(Wire::get(from)?, Wire::get(from)?),
            1 => ResRec::Texture,
            _ => return Err(Bad("a registered resource")),
        })
    }
}

/// A pool: its id and length. Its bytes are in `bulk.bin` by pool offset.
#[derive(Clone, Debug, PartialEq)]
pub struct PoolRec {
    pub id: u64,
    pub len: u64,
}

impl Wire for PoolRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.id.put(out);
        self.len.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(PoolRec { id: Wire::get(from)?, len: Wire::get(from)? })
    }
}

/// A title mapping: `[at, at + len)` shows pool `pool` from `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MapRec {
    pub at: u64,
    pub len: u64,
    pub pool: u64,
    pub offset: u64,
}

impl Wire for MapRec {
    fn put(&self, out: &mut Vec<u8>) {
        [self.at, self.len, self.pool, self.offset].put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let [at, len, pool, offset] = <[u64; 4]>::get(from)?;
        Ok(MapRec { at, len, pool, offset })
    }
}

/// What happened, in order. The frame's starting state is the first events (everything that
/// existed then, "added"), then the work as the GPU was given it, with every change to the
/// host's objects and the title's mappings before the execution it was first seen at.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// One `NativeHost::execute`: the title queue, the lists' commands, and the title fences it
    /// signals (0 for the host's own fences). `pre` and `post` number the memory deltas of
    /// `bulk.bin` taken before it (what the CPU wrote while the GPU was idle) and after it (what
    /// changed while it ran: its GPU writes, and the CPU writes of other threads meanwhile).
    Execute { index: u32, queue: u64, lists: Vec<Vec<CmdRec>>, signals: Vec<(u64, u64)>, completed: bool, gpu_ms: f32 },
    /// `ExecuteCommandLists` (textures were brought in step with title memory just before it).
    Submit { queue: u64, segments: u32 },
    /// A present the GPU was given (the title texture).
    Present { key: u64 },
    Pools { added: Vec<PoolRec>, removed: Vec<u64> },
    Mappings { added: Vec<MapRec>, removed: Vec<MapRec> },
    Heaps { added: Vec<HeapRec>, removed: Vec<u64> },
    Textures { added: Vec<TexRec>, removed: Vec<u64> },
    Resources { added: Vec<(u64, ResRec)>, removed: Vec<u64> },
    /// Descriptor views the heaps' records name, first seen here: `(index, generation, view)`.
    Views { added: Vec<(u32, u32, ViewRec)> },
    /// Title textures (just added) whose host texture is a view of another's: `(key, writer)`.
    Aliases { pairs: Vec<(u64, u64)> },
    /// After execution `index`: a digest of every GPU texture and depth twin as it left them,
    /// `(key, what, digest)` (`Frame::digests`), for a replay to find the first execution that
    /// leaves the frame.
    Digests { index: u32, textures: Vec<(u64, u8, u128)> },
}

impl Wire for Event {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Event::Execute { index, queue, lists, signals, completed, gpu_ms } => {
                out.push(0);
                index.put(out);
                queue.put(out);
                lists.put(out);
                signals.put(out);
                completed.put(out);
                gpu_ms.put(out);
            }
            Event::Submit { queue, segments } => {
                out.push(1);
                queue.put(out);
                segments.put(out);
            }
            Event::Present { key } => {
                out.push(2);
                key.put(out);
            }
            Event::Pools { added, removed } => {
                out.push(3);
                added.put(out);
                removed.put(out);
            }
            Event::Mappings { added, removed } => {
                out.push(4);
                added.put(out);
                removed.put(out);
            }
            Event::Heaps { added, removed } => {
                out.push(5);
                added.put(out);
                removed.put(out);
            }
            Event::Textures { added, removed } => {
                out.push(6);
                added.put(out);
                removed.put(out);
            }
            Event::Resources { added, removed } => {
                out.push(7);
                added.put(out);
                removed.put(out);
            }
            Event::Views { added } => {
                out.push(8);
                added.put(out);
            }
            Event::Aliases { pairs } => {
                out.push(9);
                pairs.put(out);
            }
            Event::Digests { index, textures } => {
                out.push(10);
                index.put(out);
                textures.put(out);
            }
        }
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(match u8::get(g)? {
            0 => Event::Execute {
                index: Wire::get(g)?,
                queue: Wire::get(g)?,
                lists: Wire::get(g)?,
                signals: Wire::get(g)?,
                completed: Wire::get(g)?,
                gpu_ms: Wire::get(g)?,
            },
            1 => Event::Submit { queue: Wire::get(g)?, segments: Wire::get(g)? },
            2 => Event::Present { key: Wire::get(g)? },
            3 => Event::Pools { added: Wire::get(g)?, removed: Wire::get(g)? },
            4 => Event::Mappings { added: Wire::get(g)?, removed: Wire::get(g)? },
            5 => Event::Heaps { added: Wire::get(g)?, removed: Wire::get(g)? },
            6 => Event::Textures { added: Wire::get(g)?, removed: Wire::get(g)? },
            7 => Event::Resources { added: Wire::get(g)?, removed: Wire::get(g)? },
            8 => Event::Views { added: Wire::get(g)? },
            9 => Event::Aliases { pairs: Wire::get(g)? },
            10 => Event::Digests { index: Wire::get(g)?, textures: Wire::get(g)? },
            _ => return Err(Bad("an event")),
        })
    }
}

/// An `ExecuteIndirect` record or count word the frame's commands read, and its bytes at the
/// frame's end (the baseline a replay's culling passes are compared with).
#[derive(Clone, Debug, PartialEq)]
pub struct RecordRec {
    pub address: u64,
    /// "dispatch", "draw", "draw_indexed", "mesh" or "count".
    pub kind: String,
    pub end: Option<Bytes>,
}

impl Wire for RecordRec {
    fn put(&self, out: &mut Vec<u8>) {
        self.address.put(out);
        self.kind.put(out);
        self.end.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        Ok(RecordRec { address: Wire::get(from)?, kind: Wire::get(from)?, end: Wire::get(from)? })
    }
}

/// All of `frame.bin` after its magic and version.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct FrameFile {
    /// `VICTORY_CAPTURE_FRAME` as given, and the trigger that fired.
    pub settings: String,
    pub trigger: String,
    /// Presents before the frame, and whether it ran world work (mesh dispatches, indirect
    /// executions); seconds from the host's start to the frame's start.
    pub present: u64,
    pub world: bool,
    pub seconds: f64,
    pub console: String,
    pub translator: String,
    pub events: Vec<Event>,
    pub pipes: Vec<PipeRec>,
    pub records: Vec<RecordRec>,
    /// The title texture the frame's closing present shows.
    pub presented: u64,
    /// Every 16 KiB page this frame's memory deltas name is `PAGE` bytes (a replay checks it).
    pub page: u64,
}

impl Wire for FrameFile {
    fn put(&self, out: &mut Vec<u8>) {
        self.settings.put(out);
        self.trigger.put(out);
        self.present.put(out);
        self.world.put(out);
        self.seconds.put(out);
        self.console.put(out);
        self.translator.put(out);
        self.events.put(out);
        self.pipes.put(out);
        self.records.put(out);
        self.presented.put(out);
        self.page.put(out);
    }
    fn get(from: &mut Dec) -> Result<Self, Bad> {
        let g = from;
        Ok(FrameFile {
            settings: Wire::get(g)?,
            trigger: Wire::get(g)?,
            present: Wire::get(g)?,
            world: Wire::get(g)?,
            seconds: Wire::get(g)?,
            console: Wire::get(g)?,
            translator: Wire::get(g)?,
            events: Wire::get(g)?,
            pipes: Wire::get(g)?,
            records: Wire::get(g)?,
            presented: Wire::get(g)?,
            page: Wire::get(g)?,
        })
    }
}

/// `frame.bin`'s bytes.
pub fn frame_bytes(f: &FrameFile) -> Vec<u8> {
    let mut out = super::wire::FRAME_MAGIC.to_vec();
    super::wire::VERSION.put(&mut out);
    f.put(&mut out);
    out
}

/// `frame.bin` read back.
pub fn read_frame(bytes: &[u8]) -> Result<FrameFile, Bad> {
    let mut d = Dec::new(bytes);
    if d.take(8)? != super::wire::FRAME_MAGIC {
        return Err(Bad("not a frame capture"));
    }
    if u32::get(&mut d)? != super::wire::VERSION {
        return Err(Bad("a capture of another layout version"));
    }
    let f = FrameFile::get(&mut d)?;
    if !d.bytes.is_empty() {
        return Err(Bad("bytes after the frame"));
    }
    Ok(f)
}
