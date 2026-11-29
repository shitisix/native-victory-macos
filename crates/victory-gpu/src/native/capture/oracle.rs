//! The GFX10 reference interpreter (`victory-gfx10-interp`) on ONE dispatch of a replayed
//! frame, with the frame's real inputs (`victory replay <capture> --oracle <hash>[:<n>]`).
//!
//! The replay runs the frame up to the `n`th dispatch of the compute program `hash` (the
//! commands before it in its execution included), then:
//! 1. the interpreter runs the dispatch on what the replay holds at that point: title memory
//!    through the pool table (copied page by page on first touch, so the interpreter's writes
//!    stay its own), the root arguments as recorded, and for each descriptor the program reads
//!    the host's view of it made into a console descriptor: buffers over their title memory,
//!    textures read back from Metal into linear copies of their own;
//! 2. the dispatch runs on Metal as the replay translated it (the default mode), then again,
//!    from the same inputs put back, translated in the 32-lane mode (`unaware_for`);
//! 3. every byte of the buffers and textures the program may write is compared, as the corpus
//!    harness does (`oracle_corpus_tests`), with the same verdicts; `oracle.tsv` in the replay's
//!    output folder has one line a mode, and the replay stops there.
//!
//! What it cannot make (a format the interpreter does not unpack, a resource-heap index the
//! program computes) is a HARNESS line saying so.

use super::rec::{CmdRec, PipeRec, RootRec};
use crate::native::glue::MetalTitle;
use crate::native::list::{Cmd, ComputeRef, NativeList, Root};
use crate::native::memory::PoolTable;
use crate::native::title::Pipe;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use victory_backend::resources::{Format, ResourceBackend, TexDim, TextureDesc};
use victory_gfx10_interp as oracle;
use victory_shader::native::{NativeProgram, RootType, StageIo};

/// Which dispatch to judge: a program hash (16 hex digits) and which of its dispatches (1 on).
#[derive(Clone, Debug)]
pub struct Target {
    pub hash: String,
    pub nth: usize,
}

impl Target {
    pub fn parse(s: &str) -> Option<Target> {
        let (h, n) = s.split_once(':').unwrap_or((s, "1"));
        Some(Target { hash: h.to_ascii_lowercase(), nth: n.parse().ok()? })
    }
}

const PAGE: u64 = 4096;

/// Title memory as the interpreter sees it: read through the pool table on first touch, then
/// its own; plus memory of the oracle's own (descriptor tables, texture copies) in `own`.
#[derive(Clone)]
pub(super) struct TitleMemory {
    pub(super) table: Arc<PoolTable>,
    pub(super) pages: HashMap<u64, Option<Box<[u8]>>>,
    pub(super) own: oracle::FlatMemory,
}

impl TitleMemory {
    fn page(&mut self, p: u64) -> Option<&mut Box<[u8]>> {
        let table = self.table.clone();
        self.pages
            .entry(p)
            .or_insert_with(|| {
                let mut b = vec![0u8; PAGE as usize];
                let r = table.read((p * PAGE) as usize, &mut b);
                r.holes.is_empty().then(|| b.into_boxed_slice())
            })
            .as_mut()
    }

    /// Whether the interpreter wrote page `p`.
    fn touched(&self) -> impl Iterator<Item = (&u64, &Box<[u8]>)> {
        self.pages.iter().filter_map(|(k, v)| v.as_ref().map(|v| (k, v)))
    }
}

impl oracle::Memory for TitleMemory {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        if self.own.read(addr, out).is_ok() {
            return Ok(());
        }
        let mut done = 0;
        while done < out.len() {
            let a = addr + done as u64;
            let n = ((PAGE - a % PAGE) as usize).min(out.len() - done);
            let p = self.page(a / PAGE).ok_or(a)?;
            out[done..done + n].copy_from_slice(&p[(a % PAGE) as usize..][..n]);
            done += n;
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        if self.own.write(addr, data).is_ok() {
            return Ok(());
        }
        let mut done = 0;
        while done < data.len() {
            let a = addr + done as u64;
            let n = ((PAGE - a % PAGE) as usize).min(data.len() - done);
            let p = self.page(a / PAGE).ok_or(a)?;
            p[(a % PAGE) as usize..][..n].copy_from_slice(&data[done..done + n]);
            done += n;
        }
        Ok(())
    }
}

/// Where the oracle's own memory goes (above the title's 48-bit space a GPU address reaches is
/// not possible: these are below it, in the top 1 TiB titles do not map on this console).
pub(super) const OWN_BASE: u64 = 0x7F00_0000_0000;
/// Descriptor tables must be 32-bit addresses (a table is one SGPR).
pub(super) const TABLE_BASE: u64 = 0xF000_0000;

/// The GFX10 unified format of a host texture format, with channel selects (x y z w as 4..7
/// of the texel's channels): None when the interpreter cannot unpack it as the host stores it.
pub(crate) fn image_format(f: Format) -> Option<(u32, u32)> {
    let xyzw = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    // Numbers from LLVM's UfmtGFX10 (`SIDefines.h`), as `victory_gfx10_interp::mem::buffer_format`.
    Some(match f {
        Format::Rgba8Unorm => (56, xyzw),
        Format::Bgra8Unorm => (56, 6 | 5 << 3 | 4 << 6 | 7 << 9),
        Format::Rgba8Uint => (60, xyzw),
        Format::Rgba8Snorm => (57, xyzw),
        Format::R8Unorm => (1, xyzw),
        Format::R8Uint => (5, xyzw),
        Format::Rg8Unorm => (14, xyzw),
        Format::Rg8Uint => (18, xyzw),
        Format::R16Unorm => (7, xyzw),
        Format::R16Snorm => (8, xyzw),
        Format::R16Uint => (11, xyzw),
        Format::R16Float => (13, xyzw),
        Format::Rg16Unorm => (23, xyzw),
        Format::Rg16Snorm => (24, xyzw),
        Format::Rg16Uint => (27, xyzw),
        Format::Rg16Float => (29, xyzw),
        Format::R32Uint => (20, xyzw),
        Format::R32Float | Format::D32Float => (22, xyzw),
        Format::Rg11b10Float => (36, xyzw),
        Format::Rgb10a2Unorm => (50, xyzw),
        Format::Rgb10a2Uint => (54, xyzw),
        Format::Rgba16Unorm => (65, xyzw),
        Format::Rgba16Snorm => (66, xyzw),
        Format::Rgba16Uint => (69, xyzw),
        Format::Rgba16Float => (71, xyzw),
        Format::Rg32Uint => (62, xyzw),
        Format::Rg32Float => (64, xyzw),
        Format::Rgba32Uint => (75, xyzw),
        Format::Rgba32Float => (77, xyzw),
        // Block-compressed and shared-exponent formats (`victory_gfx10_interp::bc`).
        Format::Bc1 => (169, xyzw),
        Format::Bc1Srgb => (170, xyzw),
        Format::Bc2 => (171, xyzw),
        Format::Bc3 => (173, xyzw),
        Format::Bc3Srgb => (174, xyzw),
        Format::Bc4 => (175, xyzw),
        Format::Bc5 => (177, xyzw),
        Format::Bc6h => (179, xyzw),
        Format::Bc6hSigned => (180, xyzw),
        Format::Bc7 => (181, xyzw),
        Format::Bc7Srgb => (182, xyzw),
        Format::Rgb9e5Float => (oracle::bc::RGB9E5, xyzw),
        Format::Bgr5a1Unorm => (oracle::bc::B5G5R5A1, xyzw),
        Format::D32FloatS8 => (oracle::bc::D32_S8, xyzw),
        Format::Rgba8UnormSrgb => (oracle::bc::RGBA8_SRGB, xyzw),
        Format::Bgra8UnormSrgb => (oracle::bc::RGBA8_SRGB, 6 | 5 << 3 | 4 << 6 | 7 << 9),
        _ => return None,
    })
}

/// The GFX10 buffer format of a DXGI format a typed buffer view names, with its element bytes.
fn buffer_format(dxgi: u32) -> Option<(u32, u32)> {
    Some(match dxgi {
        2 => (77, 16),
        3 => (75, 16),
        4 => (76, 16),
        6 => (74, 12),
        7 => (72, 12),
        10 => (71, 8),
        11 => (65, 8),
        12 => (69, 8),
        16 => (64, 8),
        17 => (62, 8),
        24 => (50, 4),
        26 => (36, 4),
        28 => (56, 4),
        30 => (60, 4),
        34 => (29, 4),
        35 => (23, 4),
        36 => (27, 4),
        41 => (22, 4),
        42 => (20, 4),
        43 => (21, 4),
        49 => (14, 2),
        50 => (18, 2),
        54 => (13, 2),
        56 => (7, 2),
        57 => (11, 2),
        61 => (1, 1),
        62 => (5, 1),
        _ => return None,
    })
}

/// A texture the program reads or writes: its host texture, the mip and slices shown, and
/// where the interpreter's linear copy is.
struct Image {
    key: usize,
    tex: Arc<<victory_metal::metal::Metal as ResourceBackend>::Texture>,
    desc: TextureDesc,
    mip: usize,
    base: u64,
    /// Bytes of one array layer of the copy (all its depth), rows packed.
    slice: usize,
    /// Array layers (1 for 2D and 3D).
    slices: usize,
    /// Depth of a 3D image (1 otherwise).
    depth: usize,
    row: usize,
    rows: usize,
    writable: bool,
}

/// What the descriptors gave: the console words of each table entry, the buffers and images.
#[derive(Default)]
struct Made {
    images: Vec<Image>,
    /// Writable buffer ranges (title addresses).
    buffers: Vec<(u64, u64)>,
    problems: Vec<String>,
}

/// The console descriptor of the view at heap slot `handle` (32 bytes of words), made from what
/// the host binds there (`NativeHost::view_bound`).
fn descriptor(t: &mut MetalTitle, handle: u64, mem: &mut TitleMemory, made: &mut Made, next: &mut u64, sampler: bool) -> [u32; 8] {
    use crate::native::host::Bound;
    if sampler {
        return match crate::descriptor::view(handle) {
            Some(crate::descriptor::View::ConsoleSampler(w)) => {
                let mut out = [0u32; 8];
                out[..4].copy_from_slice(&w[..4]);
                out
            }
            other => {
                made.problems.push(format!("a sampler entry the oracle does not make: {other:?}"));
                [0; 8]
            }
        };
    }
    let vsharp = |base: u64, stride: u32, records: u32, format: u32, oob: u32| -> [u32; 8] {
        let sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        [base as u32, (base >> 32) as u32 & 0xFFFF | stride << 16, records, sel | format << 12 | oob << 28, 0, 0, 0, 0]
    };
    let Some(bound) = t.host.view_bound(handle) else {
        // An entry with no view: zeros, as the console's would be (a descriptor never written).
        return [0; 8];
    };
    match bound {
        Bound::Buffer { addr, size, typed, stride, unordered } => {
            if unordered {
                made.buffers.push((addr, u64::from(size)));
            }
            match typed {
                Some((f, _)) => match image_format(f) {
                    Some((fmt, _)) => {
                        let bytes = oracle::image::texel_bytes(fmt).unwrap_or(4).max(1);
                        vsharp(addr, bytes, size / bytes, fmt, 1)
                    }
                    None => {
                        made.problems.push(format!("a typed buffer view of format {f:?}"));
                        [0; 8]
                    }
                },
                // A structured view's element size; raw (stride word 4 with no structure) as bytes.
                None if stride > 4 => vsharp(addr, stride, size / stride, 22, 0),
                None => vsharp(addr, 0, size, 22, 3),
            }
        }
        Bound::Image { resource, tex, format, mips, slices, unordered, .. } => {
            image(t, resource, tex, format, mips, slices, unordered, mem, made, next)
        }
        Bound::Sampler => {
            made.problems.push("a sampler view in a resource table".into());
            [0; 8]
        }
    }
}

/// A texture view's T#, over a linear copy of what the host binds, read back now.
#[allow(clippy::too_many_arguments)]
fn image(
    t: &mut MetalTitle,
    key: usize,
    tex: Arc<<victory_metal::metal::Metal as ResourceBackend>::Texture>,
    format: Option<Format>,
    mips: Option<(u32, u32)>,
    slices: Option<(u32, u32)>,
    writable: bool,
    mem: &mut TitleMemory,
    made: &mut Made,
    next: &mut u64,
) -> [u32; 8] {
    let first = mips.map_or(0, |m| m.0 as usize);
    let viewed = mips.is_some() && format.is_some();
    if let Some(i) = made.images.iter().position(|i| Arc::ptr_eq(&i.tex, &tex)) {
        made.images[i].writable |= writable;
        return encode(&made.images[i]);
    }
    let Some(desc) = t.textures.get(&key).and_then(|x| x.info().desc()) else {
        made.problems.push(format!("texture {key:#x} without a description"));
        return [0; 8];
    };
    // A depth and stencil texture shows its depth plane (4 bytes a texel, as the replay reads it
    // back): a 32-bit float to the program.
    let fmt = match format.unwrap_or(desc.format) {
        Format::D32FloatS8 => Format::D32Float,
        f => f,
    };
    if image_format(fmt).is_none() {
        made.problems.push(format!("texture {key:#x} viewed as {fmt:?}"));
        return [0; 8];
    }
    // A view object's mip 0 is the view's first mip; the texture's own is its mip `first`
    // (GUESS: a view without mips given shows the texture from mip 0).
    let mip = if viewed { 0 } else { first };
    let w = (desc.width >> first).max(1);
    let h = (desc.height >> first).max(1);
    let (layers, depth) = match desc.dim {
        TexDim::D3 => (1, (desc.depth_or_layers >> first).max(1)),
        TexDim::D2Array => (slices.map_or(desc.depth_or_layers, |s| (s.1 as usize).min(desc.depth_or_layers)).max(1), 1),
        TexDim::D2 => (1, 1),
    };
    let row = fmt.row_bytes(w);
    let slice = row * h * depth;
    let base = *next;
    *next += ((slice * layers) as u64).next_multiple_of(1 << 16);
    let mut bytes = vec![0u8; slice * layers];
    for s in 0..layers {
        t.host.backend.read_texture(&tex, mip, s, &mut bytes[s * slice..(s + 1) * slice], row, row * h);
    }
    mem.own.put(base, &bytes);
    let mut d2 = desc;
    d2.format = fmt;
    d2.width = w;
    d2.height = h;
    let img = Image { key, tex, desc: d2, mip, base, slice, slices: layers, depth, row, rows: h, writable };
    let words = encode(&img);
    made.images.push(img);
    words
}

fn encode(i: &Image) -> [u32; 8] {
    let (fmt, sel) = image_format(i.desc.format).expect("checked");
    let kind = match i.desc.dim {
        TexDim::D3 => oracle::image::IMG_3D,
        TexDim::D2Array => oracle::image::IMG_2D_ARRAY,
        TexDim::D2 => oracle::image::IMG_2D,
    };
    let w = i.desc.width as u32;
    let mut words = oracle::Tsharp::encode(kind, i.base, fmt, w, i.rows as u32, (i.slices * i.depth) as u32);
    words[3] = words[3] & !0xFFF | sel;
    words
}

/// The interpreter's user SGPRs for the dispatch, its descriptor tables made in `mem.own`.
fn user_sgprs(t: &mut MetalTitle, p: &NativeProgram, roots: &[Option<RootRec>], heap_alias: &HashMap<u64, u64>, mem: &mut TitleMemory, made: &mut Made) -> Vec<u32> {
    let mut user = vec![0u32; 32];
    let mut next = OWN_BASE;
    let mut tables: BTreeMap<u8, u64> = BTreeMap::new();
    for l in &p.layout {
        let r = roots.get(usize::from(l.slot)).cloned().flatten();
        let ud = usize::from(l.user_data);
        match (l.root, r) {
            (RootType::Constants, Some(RootRec::Constants(c))) => {
                for k in 0..l.sgprs as usize {
                    if ud + k < user.len() {
                        user[ud + k] = c.get(l.table_offset_dwords as usize + k).copied().unwrap_or(0);
                    }
                }
            }
            (RootType::Descriptor, Some(RootRec::View(a))) => {
                user[ud] = a as u32;
                if ud + 1 < user.len() {
                    user[ud + 1] = (a >> 32) as u32;
                }
            }
            (RootType::Table, Some(RootRec::Table(heap, index))) => {
                let start = heap_alias.get(&heap).copied().unwrap_or(heap);
                let sampler = t.host.heap_at(start).is_some_and(|(h, _)| h.kind == victory_backend::resources::HeapKind::Sampler);
                let step = if sampler { 16 } else { 32 };
                let table = *tables.entry(l.slot).or_insert_with(|| TABLE_BASE + 0x10_0000 * u64::from(l.slot));
                // The entries the program reads (the used table), each from the host's view.
                let mut entries: Vec<u32> = p
                    .used
                    .iter()
                    .filter(|u| u.root == RootType::Table && u.slot == l.slot)
                    .map(|u| u.table_offset_dwords / 8)
                    .collect();
                entries.sort_unstable();
                entries.dedup();
                mem.own.map(table, 32 * 512);
                for e in entries {
                    let handle = start + step * (index + u64::from(e));
                    let words = descriptor(t, handle, mem, made, &mut next, sampler);
                    mem.own.put_u32s(table + 32 * u64::from(e), &words);
                }
                user[ud] = table as u32;
            }
            (RootType::ImmediateSampler, _) => {}
            (RootType::ResourceHeap | RootType::SamplerHeap, _) => {
                made.problems.push("a resource-heap root (the oracle makes only the descriptors of tables)".into());
            }
            (root, r) => made.problems.push(format!("root parameter {} of type {root:?} given {r:?}", l.slot)),
        }
    }
    user
}

/// The bytes the program may write: its writable buffers (title memory) and textures (read back).
fn outputs(t: &mut MetalTitle, table: &PoolTable, made: &Made) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for &(at, len) in &made.buffers {
        let mut b = vec![0u8; len as usize];
        let _ = table.read(at as usize, &mut b);
        out.push((format!("buffer {at:#x}+{len:#x}"), b));
    }
    for i in made.images.iter().filter(|i| i.writable) {
        let mut b = vec![0u8; i.slice * i.slices];
        let per = i.slice;
        for s in 0..i.slices {
            t.host.backend.read_texture(&i.tex, i.mip, s, &mut b[s * per..(s + 1) * per], i.row, i.row * i.rows);
        }
        out.push((format!("texture {:#x} mip {}", i.key, i.mip), b));
    }
    out
}

/// Puts back what [`outputs`] read.
fn restore(t: &mut MetalTitle, table: &PoolTable, made: &Made, saved: &[(String, Vec<u8>)]) {
    let mut k = 0;
    for &(at, len) in &made.buffers {
        if let Some((_, ptr)) = table.resolve(at, len) {
            // SAFETY: inside a pool's own mapping (resolve checked the range); the GPU is idle.
            unsafe { std::ptr::copy_nonoverlapping(saved[k].1.as_ptr(), ptr as *mut u8, len as usize) };
        }
        k += 1;
    }
    for i in made.images.iter().filter(|i| i.writable) {
        let per = i.slice;
        for s in 0..i.slices {
            t.host.backend.upload_texture(&i.tex, i.mip, s, &saved[k].1[s * per..(s + 1) * per], i.row, i.row * i.rows);
        }
        k += 1;
    }
}

/// The interpreter's result over the same outputs.
fn console_outputs(made: &Made, mem: &mut TitleMemory) -> Vec<Vec<u8>> {
    use oracle::Memory;
    let mut out = Vec::new();
    for &(at, len) in &made.buffers {
        let mut b = vec![0u8; len as usize];
        let _ = mem.read(at, &mut b);
        out.push(b);
    }
    for i in made.images.iter().filter(|i| i.writable) {
        let mut b = vec![0u8; i.slice * i.slices];
        let _ = mem.own.read(i.base, &mut b);
        out.push(b);
    }
    out
}

/// Compares the console's outputs with the GPU's, dword by dword: the verdict and its detail.
fn verdict(names: &[String], want: &[Vec<u8>], got: &[Vec<u8>], o: &oracle::Outcome, made: &Made) -> (String, String) {
    let mut values: HashMap<u64, HashSet<u32>> = HashMap::new();
    for st in &o.log.stores {
        for (k, c) in st.bytes.chunks(4).enumerate() {
            if c.len() == 4 {
                values.entry((st.addr + 4 * k as u64) / 4).or_default().insert(u32::from_le_bytes(c.try_into().unwrap()));
            }
        }
    }
    // Console address of each output's first byte, for its taint and its stores.
    let bases: Vec<u64> = made.buffers.iter().map(|b| b.0).chain(made.images.iter().filter(|i| i.writable).map(|i| i.base)).collect();
    let (mut contended, mut denormal, mut approx) = (true, true, true);
    let mut parts = Vec::new();
    for (k, (w, g)) in want.iter().zip(got).enumerate() {
        let (mut n, mut tol, mut first) = (0usize, 0usize, None);
        for (i, (a, b)) in w.chunks(4).zip(g.chunks(4)).enumerate() {
            let (a, b) = (u32::from_le_bytes(a.try_into().unwrap_or([0; 4])), u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
            if a == b {
                continue;
            }
            let at = bases[k] + 4 * i as u64;
            let tainted = o.taint.contains(&(at / 4));
            if tainted && oracle::compare::close(a, b) {
                tol += 1;
                continue;
            }
            n += 1;
            contended &= values.get(&(at / 4)).is_some_and(|v| v.len() > 1);
            denormal &= oracle::compare::denormal_only(a, b);
            approx &= tainted;
            first.get_or_insert((i, a, b, at));
        }
        if let Some((i, a, b, at)) = first {
            let st = o.log.stores.iter().rev().find(|s| s.addr <= at && at < s.addr + s.bytes.len() as u64);
            parts.push(format!(
                "{}: {n} dwords differ{}, first dword {i}: console {a:#010x} GPU {b:#010x} ({})",
                names[k],
                if tol > 0 { format!(" ({tol} approximate within tolerance)") } else { String::new() },
                st.map_or("the console did not store there".into(), |s| format!("console store: group {:?} wave {} lane {} pc {:#x}{}", s.group, s.wave, s.lane, s.pc, if s.approximate { ", approximate" } else { "" }))
            ));
        }
    }
    if parts.is_empty() {
        return ("MATCH".into(), format!("{} stores", o.log.stores.len()));
    }
    let v = if contended {
        "MISMATCH-RACE"
    } else if denormal {
        "MISMATCH-DENORMAL"
    } else if approx {
        "MISMATCH-APPROX"
    } else {
        "MISMATCH"
    };
    (v.into(), parts.join("; "))
}

/// Judges `cmd` (a dispatch of `pipe`) as the replay holds the frame now; returns the lines of
/// `oracle.tsv`. The GPU is idle on entry and on return; the outputs are left as the default
/// mode's GPU run wrote them.
#[allow(clippy::too_many_arguments)]
pub fn judge(
    t: &mut MetalTitle,
    table: &Arc<PoolTable>,
    heap_alias: &HashMap<u64, u64>,
    pso: Option<Arc<crate::native::list::ComputePso<victory_metal::metal::Metal>>>,
    cmd: &CmdRec,
    pipe: &PipeRec,
    containers: &HashMap<[u8; 32], Vec<u8>>,
    target: &Target,
    run: &mut dyn FnMut(&mut MetalTitle, NativeList<victory_metal::metal::Metal>) -> Result<(), String>,
) -> Vec<String> {
    let h = &target.hash;
    let line = |mode: &str, v: &str, d: &str| format!("{h}\t{}\t{mode}\t{v}\t{}", target.nth, d.replace(['\t', '\n'], " "));
    // A refused dispatch (the host had no pipeline for it: the game drops it) is judged the same
    // way; its default mode is REFUSED.
    let (root, heaps, groups, threads, indirect) = match cmd {
        CmdRec::Dispatch { root, heaps, groups, threads, indirect, .. } => (root, heaps, *groups, *threads, indirect),
        CmdRec::Refused { root, heaps, groups, indirect, .. } => (root, heaps, groups.map(u64::from), [0; 3], indirect),
        _ => return vec![line("-", "HARNESS", "not a dispatch")],
    };
    let (groups, threads) = (&groups, &threads);
    let Some(stage) = pipe.stages.iter().find(|s| s.stage == "compute") else {
        return vec![line("-", "HARNESS", "no compute stage")];
    };
    let Some(container) = containers.get(&stage.blake3) else {
        return vec![line("-", "HARNESS", "the capture has no container for it")];
    };
    let p = match oracle::container_program(container) {
        Ok(p) => p,
        Err(e) => return vec![line("-", "HARNESS", &format!("no program: {e}"))],
    };
    let StageIo::Cs(cs) = p.io.clone() else { return vec![line("-", "HARNESS", "not compute")] };
    let program = match oracle::Program::new(&p.code, p.wave64) {
        Ok(x) => x,
        Err(e) => return vec![line("-", "HARNESS", &e.to_string())],
    };
    let mut mem = TitleMemory { table: table.clone(), pages: HashMap::new(), own: oracle::FlatMemory::new() };
    let mut made = Made::default();
    let user = user_sgprs(t, &p, root, heap_alias, &mut mem, &mut made);
    if !made.problems.is_empty() {
        let mut p2 = made.problems.clone();
        p2.dedup();
        return vec![line("-", "HARNESS", &p2.join("; "))];
    }
    // Groups: the command's, or its indirect arguments as title memory holds them now.
    let groups = match indirect {
        Some(at) => {
            let mut b = [0u8; 12];
            let _ = table.read(*at as usize, &mut b);
            let w = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
            [w(0), w(1), w(2)]
        }
        None => groups.map(|g| g as u32),
    };
    let thread_limit = (threads.iter().any(|&x| x != 0)).then(|| *threads);
    let d = oracle::Dispatch {
        program: program.clone(),
        user_sgprs: user,
        rsrc2: cs.rsrc2,
        threads: cs.threads,
        groups,
        thread_limit,
        vgprs: usize::from(p.vgprs).max(16),
        mode: oracle::container_mode(container).unwrap_or(oracle::Mode::CONSOLE),
        lds_bytes: None,
    };
    let steps: u64 = std::env::var("VICTORY_ORACLE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000_000);
    let started = std::time::Instant::now();
    let outcome = match oracle::run(&d, &mut mem, &mut oracle::LinearImages, oracle::Schedule::Lockstep, oracle::Limits { steps }, true) {
        Ok(o) => o,
        Err(oracle::Stop::Unsupported { pc, what }) => return vec![line("-", "UNSUPPORTED", &format!("{what} at {pc:#x}"))],
        Err(e) => return vec![line("-", "HARNESS", &e.to_string())],
    };
    let missed = outcome.log.missed.len();
    let covered = program.insts.iter().filter(|i| outcome.log.pcs.contains(&i.inst.offset)).count();
    // The instructions no wave ran, as offset ranges (first to last of each run of them).
    let mut skipped: Vec<(usize, usize)> = Vec::new();
    for i in program.insts.iter().filter(|i| !outcome.log.pcs.contains(&i.inst.offset)) {
        let at = i.inst.offset;
        match skipped.last_mut() {
            Some(r) if program.insts.iter().any(|j| j.inst.offset > r.1 && j.inst.offset < at && outcome.log.pcs.contains(&j.inst.offset)) => skipped.push((at, at)),
            Some(r) => r.1 = at,
            None => skipped.push((at, at)),
        }
    }
    let skipped_text = skipped.iter().map(|(a, b)| if a == b { format!("{a:#x}") } else { format!("{a:#x}-{b:#x}") }).collect::<Vec<_>>().join(" ");
    let coverage = format!(
        "groups {groups:?}, {} waves, covered {covered}/{} instructions, {} stores, {missed} reads outside memory, {:.1} s; skipped: {}",
        outcome.waves,
        program.insts.len(),
        outcome.log.stores.len(),
        started.elapsed().as_secs_f64(),
        if skipped_text.is_empty() { "none".into() } else { skipped_text }
    );
    let want = console_outputs(&made, &mut mem);
    let saved = outputs(t, table, &made);
    let names: Vec<String> = saved.iter().map(|s| s.0.clone()).collect();
    let mut lines = vec![line("console", "RAN", &coverage)];
    // The GPU in each mode, from the same inputs.
    let modes: Vec<(&str, Option<Arc<crate::native::list::ComputePso<victory_metal::metal::Metal>>>)> = vec![
        ("default", pso),
        ("unaware", {
            let o = crate::native::shaders::unaware_for(container, crate::native::shaders::options());
            match victory_shader::emit::translate_with(container, o) {
                Ok(s) => match t.compute_pipe(&s, &format!("oracle unaware {h}")) {
                    Pipe::Compute(p) => Some(p),
                    _ => None,
                },
                Err(_) => None,
            }
        }),
    ];
    for (k, (mode, pso)) in modes.into_iter().enumerate() {
        let Some(pso) = pso else {
            lines.push(line(mode, "REFUSED", "the translation refused it (or no pipeline)"));
            continue;
        };
        if k > 0 {
            restore(t, table, &made, &saved);
        }
        let host_root = root.iter().map(|r| match r {
            None => None,
            Some(RootRec::Constants(c)) => Some(Root::Constants(c.clone())),
            Some(RootRec::View(a)) => Some(Root::View(*a)),
            Some(RootRec::Table(hp, i)) => t.host.heap_at(heap_alias.get(hp).copied().unwrap_or(*hp)).map(|(heap, _)| Root::Table(heap, *i as usize)),
        }).collect();
        let at = |s: u64| t.host.heap_at(heap_alias.get(&s).copied().unwrap_or(s)).map(|x| x.0);
        let hp = (heaps.0.and_then(at), heaps.1.and_then(at));
        let mut l = NativeList::default();
        l.cmds.push(Cmd::Dispatch {
            pso: ComputeRef::Ready(pso),
            root: host_root,
            heaps: hp,
            groups: groups.map(|g| g as usize),
            threads: *threads,
            indirect: None,
            count: None,
            barrier: true,
        });
        if let Err(e) = run(t, l) {
            lines.push(line(mode, "HARNESS", &format!("the GPU run: {e}")));
            continue;
        }
        let got: Vec<Vec<u8>> = outputs(t, table, &made).into_iter().map(|x| x.1).collect();
        let (v, detail) = verdict(&names, &want, &got, &outcome, &made);
        lines.push(line(mode, &v, &detail));
    }
    // The replay stops after this: the outputs are left as the last mode's run wrote them.
    lines
}
