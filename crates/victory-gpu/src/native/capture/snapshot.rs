//! One dispatch's complete inputs, taken out of a replayed frame (`victory replay <capture>
//! --oracle-extract <list> `): what a judge needs to run it again anywhere, in the GFX10
//! reference interpreter and on Metal, without the frame.
//!
//! [`take`] runs in the replay at the dispatch: the program's container, its groups (an indirect
//! record resolved), its root arguments, every entry of its tables as the host binds it there
//! (`NativeHost::view_bound`: a buffer range with its element size and format, a texture's bytes
//! in the format it is viewed in, a sampler's console words), and the title memory it can reach:
//! each buffer entry's range (up to [`MAX_RANGE`]) and the pages a short run of the interpreter
//! (the first groups) touched through root views and pointers it loaded. [`judge`] rebuilds all
//! of that in a fresh host (title memory in pools at the same addresses, textures from the bytes,
//! views over them) and compares the interpreter with the translation in each mode; a read
//! outside what was taken is reported (HARNESS), never filled in.

use super::oracle::{OWN_BASE, TABLE_BASE, TitleMemory, image_format};
use super::rec::{CmdRec, PipeRec, RootRec};
use super::wire::{self, Bad, Bytes, Dec, Wire};
use crate::native::glue::MetalTitle;
use crate::native::list::{Cmd, ComputeRef, NativeList, Root};
use crate::native::memory::PoolTable;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc as Rc;
use std::sync::Arc;
use victory_backend::backend::ComputeBackend;
use victory_backend::resources::{Format, HeapKind, ResourceBackend, TexDim, TextureDesc};
use victory_gfx10_interp as oracle;
use victory_shader::native::{RootType, StageIo};

/// The largest buffer range taken whole: past it, only the pages the interpreter touched.
pub const MAX_RANGE: u64 = 64 << 20;
/// Groups the extraction's interpreter run covers in each dimension (to find the pages pointers
/// lead to).
const PROBE_GROUPS: u32 = 4096;

/// The table of a snapshot that holds the resource heap's entries (by heap index) a program
/// indexing the heap itself reads.
pub const HEAP_SLOT: u32 = 0xFFFF_FFF0;
/// Where the interpreter's copy of that heap is (a 32-bit address, as the heap is one SGPR).
const HEAP_BASE: u64 = 0x8000_0000;
/// As [`HEAP_SLOT`] for the sampler heap (16-byte entries).
pub const SAMPLER_HEAP_SLOT: u32 = 0xFFFF_FFF1;
const SAMPLER_HEAP_BASE: u64 = 0x7000_0000;

/// Title memory that notes which 32-byte entries of a heap region a run reads.
struct HeapWatch<'a> {
    inner: &'a mut TitleMemory,
    base: u64,
    len: u64,
    step: u64,
    read: BTreeSet<u32>,
}

impl oracle::Memory for HeapWatch<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        if addr >= self.base && addr < self.base + self.len {
            let (a, b) = ((addr - self.base) / self.step, (addr - self.base + out.len().max(1) as u64 - 1) / self.step);
            for i in a..=b {
                self.read.insert(i as u32);
            }
        }
        self.inner.read(addr, out)
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        self.inner.write(addr, data)
    }
}

/// What a table entry binds.
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    None,
    Buffer { addr: u64, size: u32, stride: u32, typed: Option<Format>, unordered: bool },
    /// dim 0 2D, 1 2D array, 2 3D; `bytes` all layers (and depth), rows packed. `levels` mips
    /// (extracted with `VICTORY_ORACLE_MIPS=1`; 1 otherwise): level k is `max(1, size >> k)` a
    /// side (a 3D image's depth too), the levels one after the other, each as level 0 is.
    Image { format: Format, dim: u8, width: u32, height: u32, layers: u32, depth: u32, unordered: bool, levels: u32, bytes: Bytes },
    Sampler([u32; 27]),
}

impl Wire for Entry {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Entry::None => out.push(0),
            Entry::Buffer { addr, size, stride, typed, unordered } => {
                out.push(1);
                (*addr, *size, *stride).put(out);
                typed.put(out);
                unordered.put(out);
            }
            Entry::Image { format, dim, width, height, layers, depth, unordered, levels, bytes } => {
                // Tag 2 is the one-level image of older snapshots; tag 4 adds the level count.
                out.push(if *levels > 1 { 4 } else { 2 });
                format.put(out);
                (*dim as u32, *width, *height).put(out);
                (*layers, *depth).put(out);
                unordered.put(out);
                if *levels > 1 {
                    levels.put(out);
                }
                bytes.put(out);
            }
            Entry::Sampler(w) => {
                out.push(3);
                w.put(out);
            }
        }
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, Bad> {
        Ok(match u8::get(d)? {
            0 => Entry::None,
            1 => {
                let (addr, size, stride) = <(u64, u32, u32)>::get(d)?;
                Entry::Buffer { addr, size, stride, typed: Wire::get(d)?, unordered: Wire::get(d)? }
            }
            tag @ (2 | 4) => {
                let format = Format::get(d)?;
                let (dim, width, height) = <(u32, u32, u32)>::get(d)?;
                let (layers, depth) = <(u32, u32)>::get(d)?;
                let unordered = Wire::get(d)?;
                let levels = if tag == 4 { u32::get(d)? } else { 1 };
                Entry::Image { format, dim: dim as u8, width, height, layers, depth, unordered, levels, bytes: Wire::get(d)? }
            }
            3 => Entry::Sampler(Wire::get(d)?),
            _ => return Err(Bad("an entry kind")),
        })
    }
}

/// A dispatch's inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub hash: String,
    pub nth: u32,
    pub container: Bytes,
    pub groups: [u32; 3],
    /// A dispatch of thread counts: the counts (0 otherwise).
    pub threads: [u32; 3],
    /// Root arguments by slot: constants and views as recorded; a table as its heap kind
    /// (sampler or not) and its entries by index from the table's start.
    pub constants: Vec<(u32, Vec<u32>)>,
    pub views: Vec<(u32, u64)>,
    pub tables: Vec<(u32, bool, Vec<(u32, Entry)>)>,
    /// Title memory: (address, bytes), page-aligned ranges, none overlapping.
    pub memory: Vec<(u64, Bytes)>,
    /// Whether the dispatch was refused in the replay (no host pipeline).
    pub refused: bool,
    /// A note from the extraction (what it could not take).
    pub note: String,
}

impl Wire for Snapshot {
    fn put(&self, out: &mut Vec<u8>) {
        self.hash.put(out);
        self.nth.put(out);
        self.container.put(out);
        self.groups.put(out);
        self.threads.put(out);
        self.constants.put(out);
        self.views.put(out);
        self.tables.put(out);
        self.memory.put(out);
        self.refused.put(out);
        self.note.put(out);
    }
    fn get(d: &mut Dec<'_>) -> Result<Self, Bad> {
        Ok(Snapshot {
            hash: Wire::get(d)?,
            nth: Wire::get(d)?,
            container: Wire::get(d)?,
            groups: Wire::get(d)?,
            threads: Wire::get(d)?,
            constants: Wire::get(d)?,
            views: Wire::get(d)?,
            tables: Wire::get(d)?,
            memory: Wire::get(d)?,
            refused: Wire::get(d)?,
            note: Wire::get(d)?,
        })
    }
}

/// The inputs of `cmd` (a dispatch or a refused one of `pipe`) as the replay holds the frame now.
#[allow(clippy::too_many_arguments)]
pub fn take(
    t: &mut MetalTitle,
    table: &Arc<PoolTable>,
    heap_alias: &HashMap<u64, u64>,
    cmd: &CmdRec,
    pipe: &PipeRec,
    containers: &HashMap<[u8; 32], Vec<u8>>,
    hash: &str,
    nth: u32,
) -> Result<Snapshot, String> {
    let (root, groups, threads, indirect, refused, heaps) = match cmd {
        CmdRec::Dispatch { root, groups, threads, indirect, heaps, .. } => (root, groups.map(|g| g as u32), *threads, *indirect, false, *heaps),
        CmdRec::Refused { root, groups, indirect, heaps, .. } => (root, *groups, [0; 3], *indirect, true, *heaps),
        CmdRec::Draw { root, heaps, .. } => (root, [0; 3], [0; 3], None, false, *heaps),
        _ => return Err("not a dispatch or a draw".into()),
    };
    let draw = matches!(cmd, CmdRec::Draw { .. });
    let stage = pipe.stages.iter().find(|s| s.stage == if draw { "pixel" } else { "compute" }).ok_or("no such stage")?;
    let container = containers.get(&stage.blake3).ok_or("no container")?.clone();
    let p = oracle::container_program(&container).map_err(|e| e.to_string())?;
    // A pixel stage has no dispatch to probe with: its heap indexing and pointers are not followed
    // (noted), its root views are taken as a window of pages.
    let cs = match p.io.clone() {
        StageIo::Cs(cs) => Some(cs),
        StageIo::Ps { .. } if draw => None,
        _ => return Err("not compute".into()),
    };
    let groups = match indirect {
        Some(at) => {
            let mut b = [0u8; 12];
            let _ = table.read(at as usize, &mut b);
            std::array::from_fn(|k| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
        }
        None => groups,
    };
    let mut snap = Snapshot {
        hash: hash.into(),
        nth,
        container: Bytes(container.clone()),
        groups,
        threads,
        constants: Vec::new(),
        views: Vec::new(),
        tables: Vec::new(),
        memory: Vec::new(),
        refused,
        note: String::new(),
    };
    let mut ranges: BTreeSet<u64> = BTreeSet::new();
    let page = |a: u64| a / 4096;
    for (slot, r) in root.iter().enumerate() {
        match r {
            None => {}
            Some(RootRec::Constants(c)) => snap.constants.push((slot as u32, c.clone())),
            Some(RootRec::View(a)) => snap.views.push((slot as u32, *a)),
            Some(RootRec::Table(heap, index)) => {
                let start = heap_alias.get(heap).copied().unwrap_or(*heap);
                let sampler = t.host.heap_at(start).is_some_and(|(h, _)| h.kind == HeapKind::Sampler);
                let step = if sampler { 16 } else { 32 };
                let mut entries: Vec<u32> = p.used.iter().filter(|u| u.root == RootType::Table && usize::from(u.slot) == slot).map(|u| u.table_offset_dwords / 8).collect();
                entries.sort_unstable();
                entries.dedup();
                let mut list = Vec::new();
                for e in entries {
                    let handle = start + step * (index + u64::from(e));
                    let entry = entry(t, handle, sampler, &mut snap.note);
                    if let Entry::Buffer { addr, size, .. } = entry {
                        let len = u64::from(size).min(MAX_RANGE);
                        if u64::from(size) > MAX_RANGE {
                            snap.note += &format!("buffer {addr:#x}+{size:#x} taken in part; ");
                        }
                        for pg in page(addr)..page(addr + len.max(1) - 1) + 1 {
                            ranges.insert(pg);
                        }
                    }
                    list.push((e, entry));
                }
                snap.tables.push((slot as u32, sampler, list));
            }
        }
    }
    // A program that takes descriptors from the resource heap at indices it computes: the
    // entries a short run of the interpreter reads there, found by running it again until it
    // reads no new one (an entry read as zeros may lead to others). Kept as the table
    // [`HEAP_SLOT`], with an empty entry at the heap's last index (its size).
    for (root_type, heap, slot_of, base, step) in [
        (RootType::ResourceHeap, heaps.0, HEAP_SLOT, HEAP_BASE, 32u64),
        (RootType::SamplerHeap, heaps.1, SAMPLER_HEAP_SLOT, SAMPLER_HEAP_BASE, 16u64),
    ] {
        let Some(h) = heap.filter(|_| p.layout.iter().any(|l| l.root == root_type)) else { continue };
        let sampler = root_type == RootType::SamplerHeap;
        let start = heap_alias.get(&h).copied().unwrap_or(h);
        let count = t.host.heap_at(start).map_or(0, |(h, _)| h.count);
        if count == 0 || base + (count as u64) * step > u64::from(u32::MAX) {
            snap.note += &format!("heap {start:#x} of {count} entries not taken; ");
            continue;
        }
        let Some(cs) = cs.as_ref() else {
            // A pixel shader: no probe run to find the entries it reads, so a small heap is taken
            // whole (a sampler heap of 128 entries), a large one (bindless) not at all.
            // A large (bindless) heap: only the entries a previous judge run found it reads
            // (`VICTORY_ORACLE_HEAP_NEED=<dir>`, file `<hash>.heap`/`.sheap`: one index per line;
            // the judge writes it from the reads outside the snapshot), plus the last index.
            let need: Option<Vec<u32>> = std::env::var("VICTORY_ORACLE_HEAP_NEED").ok().and_then(|d| {
                let f = format!("{d}/{hash}.{}", if sampler { "sheap" } else { "heap" });
                let txt = std::fs::read_to_string(f).ok()?;
                Some(txt.lines().filter_map(|l| l.trim().parse().ok()).filter(|&i: &u32| i < count as u32).collect())
            });
            if count > 4096 && need.is_none() {
                snap.note += &format!("heap {start:#x} of {count} entries indexed by the pixel shader not taken; ");
                continue;
            }
            let mut want: Vec<u32> = need.unwrap_or_else(|| (0..count as u32).collect());
            want.push(count as u32 - 1);
            want.sort_unstable();
            want.dedup();
            let mut list: Vec<(u32, Entry)> = Vec::new();
            for i in want {
                let e = entry(t, start + step * u64::from(i), sampler, &mut snap.note);
                if let Entry::Buffer { addr, size, .. } = e {
                    let len = u64::from(size).min(MAX_RANGE);
                    for pg in page(addr)..page(addr + len.max(1) - 1) + 1 {
                        ranges.insert(pg);
                    }
                }
                if !matches!(e, Entry::None) || i + 1 == count as u32 {
                    list.push((i, e));
                }
            }
            snap.tables.push((slot_of, sampler, list));
            continue;
        };
        let mut list: Vec<(u32, Entry)> = vec![((count - 1) as u32, Entry::None)];
        for _ in 0..8 {
            let mut probe = Snapshot { groups: groups.map(|g| g.min(PROBE_GROUPS)), memory: Vec::new(), ..snap.clone() };
            probe.tables.push((slot_of, sampler, list.clone()));
            let mut mem = TitleMemory { table: table.clone(), pages: HashMap::new(), own: oracle::FlatMemory::new() };
            let Ok(d) = interp_dispatch(&probe, &p, cs, &mut mem, &mut HashMap::new()) else { break };
            let mut watch = HeapWatch { inner: &mut mem, base, len: count as u64 * step, step, read: BTreeSet::new() };
            let _ = oracle::run(&d, &mut watch, &mut oracle::LinearImages, oracle::Schedule::Lockstep, oracle::Limits { steps: 50_000_000 }, false);
            let new: Vec<u32> = watch.read.iter().copied().filter(|i| !list.iter().any(|x| x.0 == *i && !matches!(x.1, Entry::None))).collect();
            if new.is_empty() {
                break;
            }
            for i in new {
                let e = entry(t, start + step * u64::from(i), sampler, &mut snap.note);
                if let Entry::Buffer { addr, size, .. } = e {
                    let len = u64::from(size).min(MAX_RANGE);
                    for pg in page(addr)..page(addr + len.max(1) - 1) + 1 {
                        ranges.insert(pg);
                    }
                }
                list.retain(|x| x.0 != i);
                list.push((i, e));
            }
        }
        list.sort_by_key(|x| x.0);
        snap.tables.push((slot_of, sampler, list));
    }
    // The pages a short run of the interpreter reads (root views, pointers loaded from memory),
    // over the live title memory.
    let probe = Snapshot { groups: groups.map(|g| g.min(PROBE_GROUPS)), memory: Vec::new(), ..snap.clone() };
    let mut mem = TitleMemory { table: table.clone(), pages: HashMap::new(), own: oracle::FlatMemory::new() };
    if let Some(cs) = cs.as_ref()
        && let Ok(d) = interp_dispatch(&probe, &p, cs, &mut mem, &mut HashMap::new())
    {
        let _ = oracle::run(&d, &mut mem, &mut oracle::LinearImages, oracle::Schedule::Lockstep, oracle::Limits { steps: 50_000_000 }, false);
    }
    if draw {
        for (_, a) in &snap.views {
            for pg in page(*a)..page(*a) + 16 {
                ranges.insert(pg);
            }
        }
    }
    for (&pg, v) in &mem.pages {
        if v.is_some() {
            ranges.insert(pg);
        }
    }
    // Pages to ranges, read now.
    let mut run: Option<(u64, u64)> = None;
    let mut flush = |r: (u64, u64), snap: &mut Snapshot| {
        let mut b = vec![0u8; ((r.1 - r.0 + 1) * 4096) as usize];
        let _ = table.read((r.0 * 4096) as usize, &mut b);
        snap.memory.push((r.0 * 4096, Bytes(b)));
    };
    for pg in ranges {
        run = match run {
            Some((a, b)) if b + 1 == pg => Some((a, pg)),
            Some(r) => {
                flush(r, &mut snap);
                Some((pg, pg))
            }
            None => Some((pg, pg)),
        };
    }
    if let Some(r) = run {
        flush(r, &mut snap);
    }
    Ok(snap)
}

fn entry(t: &mut MetalTitle, handle: u64, sampler: bool, note: &mut String) -> Entry {
    use crate::native::host::Bound;
    if sampler {
        return match crate::descriptor::view(handle) {
            Some(crate::descriptor::View::ConsoleSampler(w)) => Entry::Sampler(w),
            _ => Entry::None,
        };
    }
    match t.host.view_bound(handle) {
        None => Entry::None,
        Some(Bound::Buffer { addr, size, typed, stride, unordered }) => Entry::Buffer { addr, size, stride, typed: typed.map(|t| t.0), unordered },
        Some(Bound::Image { resource, tex, format, mips, slices, unordered, .. }) => {
            let Some(desc) = t.textures.get(&resource).and_then(|x| x.info().desc()) else {
                *note += &format!("texture {resource:#x} without a description; ");
                return Entry::None;
            };
            let first = mips.map_or(0, |m| m.0 as usize);
            // A stencil view (X32_Stencil8 over the texture): its entry reads the same two planes,
            // of the texture itself, and is marked `S8Plane` for the judge to view them as stencil.
            let stencil_view = format == Some(Format::S8Plane);
            let tex = if stencil_view { t.textures.get(&resource).map_or(tex.clone(), |x| x.texture.clone()) } else { tex };
            let viewed = mips.is_some() && format.is_some() && !stencil_view;
            let mip = if viewed { 0 } else { first };
            // A view of a depth and stencil texture with no colour format of its own reads both
            // planes (the console's G channel is the stencil): taken as D32FloatS8, 8 bytes a
            // texel (the depth's 4, the stencil byte, 3 zeros). A view in a format reads the depth.
            let both = (format.is_none() || stencil_view) && desc.format == Format::D32FloatS8;
            let fmt = match if stencil_view { desc.format } else { format.unwrap_or(desc.format) } {
                Format::D32FloatS8 if both => Format::D32FloatS8,
                Format::D32FloatS8 => Format::D32Float,
                f => f,
            };
            let w = (desc.width >> first).max(1);
            let h = (desc.height >> first).max(1);
            let (dim, layers, depth) = match desc.dim {
                TexDim::D3 => (2u8, 1, (desc.depth_or_layers >> first).max(1)),
                TexDim::D2Array => (1, slices.map_or(desc.depth_or_layers, |s| (s.1 as usize).min(desc.depth_or_layers)).max(1), 1),
                TexDim::D2 => (0, 1, 1),
            };
            // Every level of the view when asked (`VICTORY_ORACLE_MIPS=1`), for the judge's
            // levels of detail; the planes of a depth and stencil view stay one level.
            let levels = match mips {
                Some(m) if !both && std::env::var_os("VICTORY_ORACLE_MIPS").is_some() => {
                    (m.1 as usize).min((desc.mips).saturating_sub(first)).max(1)
                }
                _ => 1,
            };
            let mut all = Vec::new();
            for k in 0..levels {
            let mip = mip + k;
            let (w, h) = ((w >> k).max(1), (h >> k).max(1));
            let depth = if dim == 2 { (depth >> k).max(1) } else { depth };
            let row = fmt.row_bytes(w);
            let slice = row * h.div_ceil(fmt.block().0) * depth;
            let mut bytes = vec![0u8; slice * layers];
            if both {
                let stencil = t.host.backend.stencil_plane(&tex);
                let n = w * h * depth;
                for s in 0..layers {
                    let (mut d, mut st) = (vec![0u8; 4 * n], vec![0u8; n]);
                    t.host.backend.read_texture(&tex, mip, s, &mut d, 4 * w, 4 * w * h);
                    if let Some(sp) = &stencil {
                        t.host.backend.read_texture(sp, mip, s, &mut st, w, w * h);
                    }
                    for i in 0..n {
                        bytes[s * slice + 8 * i..][..4].copy_from_slice(&d[4 * i..4 * i + 4]);
                        bytes[s * slice + 8 * i + 4] = st[i];
                    }
                }
            } else {
                for s in 0..layers {
                    t.host.backend.read_texture(&tex, mip, s, &mut bytes[s * slice..(s + 1) * slice], row, slice / depth);
                }
            }
            all.extend(bytes);
            }
            let fmt = if stencil_view && both { Format::S8Plane } else { fmt };
            Entry::Image { format: fmt, dim, width: w as u32, height: h as u32, layers: layers as u32, depth: depth as u32, unordered, levels: levels as u32, bytes: Bytes(all) }
        }
        Some(Bound::Sampler) => Entry::None,
    }
}

/// The console descriptors of `snap`'s tables in `mem.own` and the interpreter's dispatch.
/// `bases`: where each table entry's image was copied, by (slot, entry).
pub(crate) fn interp_dispatch(snap: &Snapshot, p: &victory_shader::NativeProgram, cs: &victory_shader::native::ComputeIo, mem: &mut TitleMemory, bases: &mut HashMap<(u32, u32), u64>) -> Result<oracle::Dispatch, String> {
    let mut user = vec![0u32; 32];
    let mut next = OWN_BASE;
    let mut made = BTreeSet::new();
    for l in &p.layout {
        let ud = usize::from(l.user_data);
        let slot = u32::from(l.slot);
        // Past the 32 user-data SGPRs (spilled to memory): the interpreter cannot be given it.
        if ud >= 32 && !matches!(l.root, RootType::ImmediateSampler) {
            return Err(format!("root parameter {slot} at user data {ud} (spilled)"));
        }
        match l.root {
            RootType::Constants => {
                if let Some((_, c)) = snap.constants.iter().find(|c| c.0 == slot) {
                    for k in 0..l.sgprs as usize {
                        if ud + k < 32 {
                            user[ud + k] = c.get(l.table_offset_dwords as usize + k).copied().unwrap_or(0);
                        }
                    }
                }
            }
            RootType::Descriptor => {
                if let Some(&(_, a)) = snap.views.iter().find(|v| v.0 == slot) {
                    user[ud] = a as u32;
                    if ud + 1 < 32 {
                        user[ud + 1] = (a >> 32) as u32;
                    }
                }
            }
            RootType::Table => {
                let at = TABLE_BASE + 0x10_0000 * u64::from(l.slot);
                // The layout names a table once a range it reads: its entries are made once.
                let fresh = !made.contains(&slot);
                made.insert(slot);
                if fresh {
                    mem.own.map(at, 32 * 1024);
                }
                if fresh && let Some((_, _, entries)) = snap.tables.iter().find(|x| x.0 == slot) {
                    for (e, entry) in entries {
                        if matches!(entry, Entry::Image { .. }) {
                            bases.insert((slot, *e), next);
                        }
                        let words = descriptor(entry, mem, &mut next)?;
                        mem.own.put_u32s(at + 32 * u64::from(*e), &words);
                    }
                }
                user[ud] = at as u32;
            }
            RootType::ImmediateSampler => {}
            RootType::ResourceHeap | RootType::SamplerHeap => {
                let (hs, base, step) = if l.root == RootType::ResourceHeap { (HEAP_SLOT, HEAP_BASE, 32) } else { (SAMPLER_HEAP_SLOT, SAMPLER_HEAP_BASE, 16) };
                let Some((_, _, entries)) = snap.tables.iter().find(|x| x.0 == hs) else {
                    // A pixel shader's heap not taken (bindless, too large): an empty one, so a
                    // shader that has the root but does not index it runs; one that does reads zeros
                    // (the note says so in the verdict's detail).
                    if l.root == RootType::SamplerHeap || snap.note.contains("indexed by the pixel shader not taken") {
                        // The dispatch bound no sampler heap (the recording has none): an empty
                        // one, as the corpus harness maps (a sample through it reads zeros).
                        if made.insert(hs) {
                            mem.own.map(base, 0x1_0000);
                        }
                        user[ud] = base as u32;
                        continue;
                    }
                    return Err(format!("root parameter {slot} of type {:?} (the heap was not taken)", l.root));
                };
                if !made.contains(&hs) {
                    made.insert(hs);
                    let n = entries.iter().map(|e| e.0 + 1).max().unwrap_or(1);
                    // A pixel shader's bindless heap holds only the entries a judge run found it
                    // reads: the rest stays unmapped, so a read of another entry is a miss (the
                    // judge writes it to the need list), not silent zeros.
                    if !matches!(p.io, StageIo::Ps { .. }) {
                        mem.own.map(base, step * u64::from(n));
                    }
                    for (e, entry) in entries {
                        if matches!(entry, Entry::Image { .. }) {
                            bases.insert((hs, *e), next);
                        }
                        let words = descriptor(entry, mem, &mut next)?;
                        let words = if step == 16 { &words[..4] } else { &words[..] };
                        mem.own.put_u32s(base + step * u64::from(*e), words);
                    }
                }
                user[ud] = base as u32;
            }
            r => return Err(format!("root parameter {slot} of type {r:?}")),
        }
    }
    let program = oracle::Program::new(&p.code, p.wave64).map_err(|e| e.to_string())?;
    Ok(oracle::Dispatch {
        program,
        user_sgprs: user,
        rsrc2: cs.rsrc2,
        threads: cs.threads,
        groups: snap.groups,
        thread_limit: snap.threads.iter().any(|&x| x != 0).then_some(snap.threads),
        vgprs: usize::from(p.vgprs).max(16),
        mode: oracle::container_mode(&snap.container.0).unwrap_or(oracle::Mode::CONSOLE),
        lds_bytes: None,
    })
}

/// An image entry's bytes with its layers packed (rows of blocks for block-compressed
/// formats). Snapshots made before block rows were counted hold each layer at `rows * row`
/// texel rows apart: the valid part of each is taken.
fn packed(format: Format, width: u32, height: u32, layers: u32, depth: u32, bytes: &[u8]) -> Vec<u8> {
    let row = format.row_bytes(width as usize);
    let rows = (height as usize).div_ceil(format.block().0) * depth as usize;
    let want = row * rows;
    let stride = bytes.len() / (layers.max(1) as usize);
    if stride == want {
        return bytes.to_vec();
    }
    (0..layers as usize).flat_map(|s| bytes[s * stride..s * stride + want.min(stride)].iter().copied()).collect()
}

/// Whether the program samples a cube. A snapshot entry does not say cube (dim 1 is an array of
/// layers), so a six-layer array of such a program is bound as the cube the console had.
pub(crate) fn uses_cube(p: &victory_shader::NativeProgram) -> bool {
    oracle::Program::new(&p.code, p.wave64)
        .is_ok_and(|pr| pr.insts.iter().any(|i| i.inst.text(p.wave64).contains("IMG_CUBE")))
}
/// An entry's console descriptor; images copied into `mem.own` at `next`.
fn descriptor(e: &Entry, mem: &mut TitleMemory, next: &mut u64) -> Result<[u32; 8], String> {
    let vsharp = |base: u64, stride: u32, records: u32, format: u32, oob: u32| -> [u32; 8] {
        let sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        [base as u32, (base >> 32) as u32 & 0xFFFF | stride << 16, records, sel | format << 12 | oob << 28, 0, 0, 0, 0]
    };
    Ok(match e {
        Entry::None => [0; 8],
        Entry::Sampler(w) => {
            let mut out = [0u32; 8];
            out[..4].copy_from_slice(&w[..4]);
            out
        }
        Entry::Buffer { addr, size, stride, typed, unordered } => match typed {
            Some(f) => {
                let (fmt, _) = image_format(*f).ok_or_else(|| format!("a typed buffer of {f:?}"))?;
                let bytes = oracle::image::texel_bytes(fmt).unwrap_or(4).max(1);
                vsharp(*addr, bytes, size / bytes, fmt, 1)
            }
            None if *stride > 4 => vsharp(*addr, *stride, size / stride, 22, 0),
            // A read-only raw view may be a constant buffer, whose rows code indexes with idxen
            // loads of 16 bytes (as the translator reads them; fx/shaders-gen-judge a793b553 for
            // the corpus harness). Raw loads use offsets only: the stride does not change them.
            None if !*unordered => vsharp(*addr, 16, *size, 22, 3),
            None => vsharp(*addr, 0, *size, 22, 3),
        },
        Entry::Image { format, dim, width, height, layers, depth, levels, bytes, .. } => {
            // A stencil view's entry holds the two planes, as a D32FloatS8 one does.
            let format = &if *format == Format::S8Plane { Format::D32FloatS8 } else { *format };
            let (fmt, sel) = image_format(*format).ok_or_else(|| format!("a texture of {format:?}"))?;
            // Several levels: already packed, one after the other (see `Entry::Image`).
            let bytes = if *levels > 1 { bytes.0.clone() } else { packed(*format, *width, *height, *layers, *depth, &bytes.0) };
            let base = *next;
            *next += (bytes.len() as u64).next_multiple_of(1 << 16);
            mem.own.put(base, &bytes);
            let kind = match dim {
                2 => oracle::image::IMG_3D,
                1 => oracle::image::IMG_2D_ARRAY,
                _ => oracle::image::IMG_2D,
            };
            let mut w = oracle::Tsharp::encode_mips(kind, base, fmt, *width, *height, layers * depth, *levels);
            w[3] = w[3] & !0xFFF | sel;
            w
        }
    })
}

/// DXGI formats of host formats, for the views the judge makes.
fn dxgi(f: Format) -> Option<u32> {
    Some(match f {
        Format::Rgba32Float => 2,
        Format::Rgba32Uint => 3,
        Format::Rgba16Float => 10,
        Format::Rgba16Unorm => 11,
        Format::Rgba16Uint => 12,
        Format::Rgba16Snorm => 13,
        Format::Rg32Float => 16,
        Format::Rg32Uint => 17,
        Format::Rgb10a2Unorm => 24,
        Format::Rgb10a2Uint => 25,
        Format::Rg11b10Float => 26,
        Format::Rgba8Unorm => 28,
        Format::Rgba8Uint => 30,
        Format::Rgba8Snorm => 31,
        Format::Rg16Float => 34,
        Format::Rg16Unorm => 35,
        Format::Rg16Uint => 36,
        Format::Rg16Snorm => 37,
        Format::R32Float | Format::D32Float => 41,
        Format::R32Uint => 42,
        Format::Rg8Unorm => 49,
        Format::Rg8Uint => 50,
        Format::R16Float => 54,
        Format::R16Unorm => 56,
        Format::R16Uint => 57,
        Format::R16Snorm => 58,
        Format::R8Unorm => 61,
        Format::R8Uint => 62,
        Format::Bgra8Unorm => 87,
        Format::Rgb9e5Float => 67,
        // A view with no colour format of the depth and stencil texture (the host decodes no
        // format for D32_FLOAT_S8X24_UINT, as for the title's view).
        Format::D32FloatS8 => 20,
        Format::Bgr5a1Unorm => 86,
        Format::Rgba8UnormSrgb => 29,
        Format::Bgra8UnormSrgb => 91,
        Format::Bc1 => 71,
        Format::Bc1Srgb => 72,
        Format::Bc2 => 74,
        Format::Bc3 => 77,
        Format::Bc3Srgb => 78,
        Format::Bc4 => 80,
        Format::Bc5 => 83,
        Format::Bc6h => 95,
        Format::Bc6hSigned => 96,
        Format::Bc7 => 98,
        Format::Bc7Srgb => 99,
        _ => return None,
    })
}

/// Judges a snapshot: the lines of `oracle.tsv`.
pub fn judge(snap: &Snapshot, t: &mut MetalTitle) -> Vec<String> {
    let h = snap.hash.clone();
    let nth = snap.nth;
    let line = |mode: &str, v: &str, d: &str| format!("{h}\t{nth}\t{mode}\t{v}\t{}", d.replace(['\t', '\n'], " "));
    let p = match oracle::container_program(&snap.container.0) {
        Ok(p) => p,
        Err(e) => return vec![line("-", "HARNESS", &format!("no program: {e}"))],
    };
    let StageIo::Cs(cs) = p.io.clone() else { return vec![line("-", "HARNESS", "not compute")] };
    // A list of the snapshots with a depth and stencil texture bound, nothing run.
    if std::env::var_os("VICTORY_ORACLE_LIST_DS").is_some() {
        let n = snap.tables.iter().flat_map(|x| &x.2).filter(|(_, e)| matches!(e, Entry::Image { format: Format::D32FloatS8 | Format::S8Plane, .. })).count();
        return vec![line("-", if n > 0 { "DS" } else { "NODS" }, &n.to_string())];
    }
    // Title memory in pools at its addresses: one pool a span of the memory taken and the
    // buffer views' ranges merged (a view must lie in one pool; ranges over MAX_RANGE were taken
    // in part, the rest is zeros, and the interpreter reports its reads there as outside what
    // was taken).
    let mut pools = Vec::new();
    let table = t.host.memory();
    let mut spans: Vec<(u64, u64)> = snap.memory.iter().map(|(a, b)| (*a, *a + b.0.len() as u64)).collect();
    for (_, _, entries) in &snap.tables {
        for (_, e) in entries {
            if let Entry::Buffer { addr, size, .. } = e {
                spans.push((addr / 4096 * 4096, (addr + u64::from(*size).max(1)).div_ceil(4096) * 4096));
            }
        }
    }
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (x, y) in spans {
        match merged.last_mut() {
            Some(m) if x <= m.1 => m.1 = m.1.max(y),
            _ => merged.push((x, y)),
        }
    }
    for (i, (at, end)) in merged.iter().enumerate() {
        let len = (end - at) as usize;
        let Ok(alias) = victory_metal::mem::Alias::new(len) else { return vec![line("-", "HARNESS", "no memory for a pool")] };
        // SAFETY: inside the new pool; the GPU is idle.
        unsafe { std::ptr::write_bytes(alias.primary, 0, len) };
        for (a, b) in snap.memory.iter().filter(|(a, _)| *a >= *at && *a < *end) {
            // SAFETY: the range lies in the span (merged from it).
            unsafe { std::ptr::copy_nonoverlapping(b.0.as_ptr(), alias.primary.add((a - at) as usize), b.0.len()) };
        }
        let info = crate::native::memory::PoolInfo { id: 0x5A00 + i, base: alias.primary as usize, len, memory_entry: None };
        use crate::native::memory::PoolObserver;
        table.pool_created(&info);
        table.mapped(*at as usize, len, &info, 0);
        pools.push((alias, info));
    }
    // The interpreter.
    let mut mem = TitleMemory { table: Arc::new(PoolTable::default()), pages: HashMap::new(), own: oracle::FlatMemory::new() };
    for (at, b) in &snap.memory {
        mem.own.put(*at, &b.0);
    }
    if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
        eprintln!("  inputs: {}", inputs(snap));
        for l in &p.layout {
            eprintln!("  layout: root {:?} slot {} user_data {} sgprs {} table_offset_dwords {}", l.root, l.slot, l.user_data, l.sgprs, l.table_offset_dwords);
        }
    }
    let mut bases = HashMap::new();
    let d = match interp_dispatch(snap, &p, &cs, &mut mem, &mut bases) {
        Ok(d) => d,
        Err(e) => return vec![line("-", "HARNESS", &e)],
    };
    let program = d.program.clone();
    let cube = uses_cube(&p);
    let appends = program.insts.iter().any(|i| {
        let t = i.inst.text(p.wave64);
        (t.contains("atomic") && t.contains("glc"))
            || t.contains("_rtn")
            || t.starts_with("ds_append")
            || t.starts_with("ds_consume")
            || ["ds_add", "ds_sub", "ds_inc", "ds_dec", "ds_min", "ds_max", "ds_and", "ds_or", "ds_xor"].iter().any(|n| t.starts_with(n))
            || t.starts_with("buffer_atomic")
    });
    let started = std::time::Instant::now();
    let steps: u64 = std::env::var("VICTORY_ORACLE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(400_000_000);
    // Interval mode reruns from the memory the console started with.
    let pristine = oracle::interval::enabled().then(|| mem.clone());
    let o = match oracle::run(&d, &mut mem, &mut oracle::LinearImages, oracle::Schedule::Lockstep, oracle::Limits { steps }, true) {
        Ok(o) => o,
        Err(oracle::Stop::Unsupported { pc, what }) => return vec![line("-", "UNSUPPORTED", &format!("{what} at {pc:#x}"))],
        Err(e) => return vec![line("-", "HARNESS", &e.to_string())],
    };
    if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
        eprintln!("  stage: console ran ({} stores)", o.log.stores.len());
    }
    let mut skipped: Vec<(usize, usize)> = Vec::new();
    let ran = |at: usize| o.log.pcs.contains(&at);
    for (k, i) in program.insts.iter().enumerate() {
        if ran(i.inst.offset) {
            continue;
        }
        match skipped.last_mut() {
            Some(r) if k > 0 && program.insts[k - 1].inst.offset == r.1 => r.1 = i.inst.offset,
            _ => skipped.push((i.inst.offset, i.inst.offset)),
        }
    }
    let covered = program.insts.iter().filter(|i| ran(i.inst.offset)).count();
    let skipped = skipped.iter().map(|(a, b)| if a == b { format!("{a:#x}") } else { format!("{a:#x}-{b:#x}") }).collect::<Vec<_>>().join(" ");
    let mut lines = vec![line(
        "console",
        "RAN",
        &format!(
            "groups {:?}, {} waves, covered {covered}/{} instructions, {} stores, {} reads outside what was taken{}, {:.1} s; skipped: {}{}",
            snap.groups,
            o.waves,
            program.insts.len(),
            o.log.stores.len(),
            o.log.missed.len(),
            o.log.missed.first().map_or(String::new(), |(pc, a)| format!(" (first at pc {pc:#x}, address {a:#x})")),
            started.elapsed().as_secs_f64(),
            if skipped.is_empty() { "none".into() } else { skipped },
            if snap.note.is_empty() { String::new() } else { format!("; extraction: {}", snap.note) }
        ),
    )];
    lines.push(line("inputs", "READ", &inputs(snap)));
    if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
        eprintln!("  stage: making the host's views");
    }
    // The host: views over the pools and textures from the bytes, in ONE heap of each kind (as
    // the title binds them: the translation indexes the dispatch's heap with each table's offset
    // in it), every root table at its own place in it.
    type Heap = Rc<crate::native::list::NativeHeap<victory_metal::metal::Metal>>;
    let mut kinds: [Option<(Heap, Vec<u32>)>; 2] = [None, None];
    let mut place: BTreeMap<u32, u32> = BTreeMap::new();
    for sampler in [false, true] {
        let mut n = 0u32;
        // The resource heap's own entries at their indices (the program computes them), first.
        let hs = if sampler { SAMPLER_HEAP_SLOT } else { HEAP_SLOT };
        if let Some((_, _, entries)) = snap.tables.iter().find(|x| x.0 == hs) {
            place.insert(hs, 0);
            n = entries.iter().filter(|e| !matches!(e.1, Entry::None)).map(|e| e.0 + 1).max().unwrap_or(1) + 8;
        }
        for (slot, _, entries) in snap.tables.iter().filter(|x| x.1 == sampler && x.0 != hs) {
            place.insert(*slot, n);
            n += entries.iter().map(|e| e.0 + 1).max().unwrap_or(1) + 8;
        }
        if n == 0 {
            continue;
        }
        let step = if sampler { 4 } else { 8 };
        let records = vec![0u32; step * n as usize];
        let start = records.as_ptr() as u64;
        let heap = match t.host.heap(if sampler { HeapKind::Sampler } else { HeapKind::Resource }, start, n as usize) {
            Ok(h) => h,
            Err(e) => return vec![line("-", "HARNESS", &format!("heap: {e}"))],
        };
        kinds[usize::from(sampler)] = Some((heap, records));
    }
    let mut heaps: BTreeMap<u32, (Heap, u32)> = BTreeMap::new();
    let mut outputs: Vec<(String, Output)> = Vec::new();
    // Each output's format (packed texels are compared channel by channel).
    let mut formats: Vec<Option<Format>> = Vec::new();
    // The judge's view keys are not title objects: no description of them is read from memory
    // (the host's view-address table reads one: SIGSEGV), as in a replay with no described texture.
    crate::native::capture::replaying();
    let mut key = 0x0C1E_5000usize;
    for (slot, sampler, entries) in &snap.tables {
        let step = if *sampler { 4 } else { 8 };
        let (heap, records) = kinds[usize::from(*sampler)].as_ref().expect("made above");
        let start = records.as_ptr() as u64;
        let at = place[slot];
        for (e, entry) in entries {
            let handle = start + 4 * step as u64 * u64::from(at + *e);
            if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
                match entry {
                    Entry::Image { format, dim, width, height, layers, depth, unordered, bytes, .. } => eprintln!("  view t{slot}[{e}]: image {format:?} dim {dim} {width}x{height} layers {layers} depth {depth} rw {unordered}, {} bytes", bytes.0.len()),
                    Entry::Buffer { addr, size, stride, typed, unordered } => eprintln!("  view t{slot}[{e}]: buffer {addr:#x}+{size:#x} stride {stride} {typed:?} rw {unordered}"),
                    Entry::Sampler(_) => eprintln!("  view t{slot}[{e}]: sampler"),
                    Entry::None => {}
                }
            }
            let mut v = [0u32; 10];
            key += 1;
            match entry {
                Entry::None => {}
                Entry::Sampler(w) => crate::descriptor::create_sampler_x(std::ptr::null(), w, handle),
                Entry::Buffer { addr, size, stride, typed, unordered } => {
                    t.host.register_buffer(key, *addr, u64::from(*size));
                    let (fmt, st, count, flags) = match typed {
                        Some(f) => {
                            let Some(dx) = dxgi(*f) else { return vec![line("-", "HARNESS", &format!("a typed buffer of {f:?}"))] };
                            let bytes = image_format(*f).and_then(|x| oracle::image::texel_bytes(x.0)).unwrap_or(4);
                            (dx, 0, size / bytes, 0)
                        }
                        None if *stride > 4 => (0, *stride, size / stride, 0),
                        None => (39, 0, size / 4, 1),
                    };
                    if *unordered {
                        (v[0], v[1], v[4], v[5], v[8]) = (fmt, 1, count, st, flags);
                        crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
                        outputs.push((format!("buffer {addr:#x}+{size:#x}"), Output::Buffer(*addr, u64::from(*size))));
                        formats.push(*typed);
                    } else {
                        (v[0], v[1], v[6], v[7], v[8]) = (fmt, 1, count, st, flags);
                        crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
                    }
                }
                Entry::Image { format, dim, width, height, layers, depth, unordered, bytes, .. } => {
                    // The stencil view of a depth and stencil texture (`S8Plane`): its entry holds
                    // both planes; the view is the host's stencil one (DXGI 22). A both-planes entry
                    // of an older snapshot (`D32FloatS8`) is a stencil view too, unless
                    // `VICTORY_ORACLE_DEPTH_VIEW` says it is the depth's.
                    // The interpreter's log says which plane the program took of one of the older
                    // kind (stencil when it takes that and not the depth).
                    let base = bases.get(&(*slot, *e)).copied().unwrap_or(0);
                    let stencil_view = *format == Format::S8Plane
                        || (*format == Format::D32FloatS8
                            && o.log.uses.contains(&(base, "plane-stencil"))
                            && !o.log.uses.contains(&(base, "plane-depth")));
                    if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
                        eprintln!("  stencil view of t{slot}[{e}]: {stencil_view}");
                    }
                    let format = &if *format == Format::S8Plane { Format::D32FloatS8 } else { *format };
                    let Some(dx) = dxgi(*format) else { return vec![line("-", "HARNESS", &format!("a texture of {format:?}"))] };
                    let mut desc = TextureDesc::d2(*format, *width as usize, *height as usize);
                    desc.dim = match dim {
                        2 => TexDim::D3,
                        1 => TexDim::D2Array,
                        _ => TexDim::D2,
                    };
                    desc.depth_or_layers = (layers * depth) as usize;
                    desc.unordered_access = *unordered;
                    let tex = match t.host.texture(&desc) {
                        Ok(x) => x,
                        Err(e) => return vec![line("-", "HARNESS", &format!("texture: {e}"))],
                    };
                    let row = format.row_bytes(*width as usize);
                    let rows = (*height as usize).div_ceil(format.block().0);
                    let slice = row * rows * *depth as usize;
                    let bytes = packed(*format, *width, *height, *layers, *depth, &bytes.0);
                    if *format == Format::D32FloatS8 {
                        // The two planes apart: the depth's 4 bytes, the stencil's 1.
                        let (w, n) = (*width as usize, (*width * *height * *depth) as usize);
                        let stencil = t.host.backend.stencil_plane(&tex);
                        for s in 0..*layers as usize {
                            let texels = &bytes[s * slice..(s + 1) * slice];
                            let d: Vec<u8> = (0..n).flat_map(|i| texels[8 * i..8 * i + 4].to_vec()).collect();
                            let st: Vec<u8> = (0..n).map(|i| texels[8 * i + 4]).collect();
                            t.host.backend.upload_texture(&tex, 0, s, &d, 4 * w, 4 * w * *height as usize);
                            if let Some(sp) = &stencil {
                                t.host.backend.upload_texture(sp, 0, s, &st, w, w * *height as usize);
                            }
                        }
                    } else {
                        for s in 0..*layers as usize {
                            t.host.backend.upload_texture(&tex, 0, s, &bytes[s * slice..(s + 1) * slice], row, row * rows);
                        }
                    }
                    t.host.register_texture(key, &tex);
                    let dx = if stencil_view && !*unordered { 22 } else { dx };
                    let vdim = match dim {
                        2 => 8,
                        1 if cube && *layers == 6 && !*unordered => 9,
                        1 => 5,
                        _ => 4,
                    };
                    if vdim == 9 && std::env::var_os("VICTORY_ORACLE_CUBE_LOG").is_some() {
                        eprintln!("cube-binding hash {} entry {e} of table {slot}: {width}x{height} layers {layers} format {format:?} dxgi {dx}", snap.hash);
                    }
                    if *unordered {
                        (v[0], v[1], v[2], v[4]) = (dx, vdim, 0, if vdim == 4 { 0 } else { layers * depth });
                        crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
                    } else {
                        (v[0], v[1], v[5], v[7]) = (dx, vdim, 1, if vdim == 5 { *layers } else { 0 });
                        crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
                    }
                    if *unordered {
                        outputs.push((format!("texture of entry {e} of table {slot}"), Output::Image(tex.clone(), row, rows, slice, *layers as usize, bases.get(&(*slot, *e)).copied().unwrap_or(0))));
                        formats.push(Some(*format));
                    }
                }
            }
            if !matches!(entry, Entry::None)
                && let Err(e) = t.host.mirror(handle)
            {
                return vec![line("-", "HARNESS", &format!("view of entry {e}: {e}"))];
            }
        }
        heaps.insert(*slot, (heap.clone(), at));
    }
    // The console's outputs.
    let want: Vec<Vec<u8>> = outputs.iter().map(|(_, o)| read_console(o, &mut mem)).collect();
    // The console's outputs with every approximate result moved by -2 and +2 ULP (computed when
    // a verdict needs them: only an APPROX difference does).
    let mut interval: Option<Option<IntervalRuns>> = None;
    let saved: Vec<Vec<u8>> = outputs.iter().map(|(_, o)| read_gpu(t, o)).collect();
    let names: Vec<String> = outputs.iter().map(|(n, _)| n.clone()).collect();
    'mode: for (k, mode) in ["default", "unaware"].into_iter().enumerate() {
        let options = match mode {
            "default" => crate::native::shaders::options(),
            _ => crate::native::shaders::unaware_for(&snap.container.0, crate::native::shaders::options()),
        };
        if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
            eprintln!("  stage: {mode}: translating");
        }
        let shader = match victory_shader::emit::translate_with(&snap.container.0, options) {
            Ok(s) => s,
            Err(e) => {
                lines.push(line(mode, "REFUSED", &e.to_string()));
                continue;
            }
        };
        if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
            eprintln!(
                "  {mode}: memory {} writes {} view_addresses {} heap {} heap_writes {} view_marks {} root_srvs {:?} root_uavs {:?} root_cbvs {:?} tables {:?}",
                shader.memory, shader.memory_writes, shader.view_addresses, shader.heap, shader.heap_writes, shader.view_marks, shader.root_srvs, shader.root_uavs, shader.root_cbvs, shader.table_entries
            );
        }
        let crate::native::title::Pipe::Compute(pso) = t.compute_pipe(&shader, &format!("oracle {h}")) else {
            lines.push(line(mode, "HARNESS", "no pipeline"));
            continue;
        };
        // The dispatch runs `VICTORY_ORACLE_PASSES` times (default 16) from the same inputs: bytes
        // that differ between passes are a RACE (group or atomic order the program does not fix),
        // not a verdict about the translation.
        let passes: usize = std::env::var("VICTORY_ORACLE_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(16).max(1);
        let mut results: Vec<Vec<Vec<u8>>> = Vec::new();
        for pass in 0..passes {
            if k > 0 || pass > 0 {
                for (o, b) in outputs.iter().zip(&saved) {
                    write_gpu(t, &o.1, b);
                }
            }
            let mut l = NativeList::default();
            let mut root: Vec<Option<Root<victory_metal::metal::Metal>>> = Vec::new();
            let slots = p.layout.iter().map(|l| usize::from(l.slot) + 1).max().unwrap_or(0);
            root.resize_with(slots, || None);
            for (s, c) in &snap.constants {
                if (*s as usize) < root.len() {
                    root[*s as usize] = Some(Root::Constants(c.clone()));
                }
            }
            for (s, a) in &snap.views {
                if (*s as usize) < root.len() {
                    root[*s as usize] = Some(Root::View(*a));
                }
            }
            for (s, (heap, at)) in &heaps {
                if (*s as usize) < root.len() {
                    root[*s as usize] = Some(Root::Table(heap.clone(), *at as usize));
                }
            }
            let resource = kinds[0].as_ref().map(|x| x.0.clone());
            let sampler = kinds[1].as_ref().map(|x| x.0.clone());
            l.cmds.push(Cmd::Dispatch {
                pso: ComputeRef::Ready(pso.clone()),
                root,
                heaps: (resource, sampler),
                groups: snap.groups.map(|g| g as usize),
                threads: snap.threads,
                indirect: None,
                count: None,
                barrier: true,
            });
            let q = match t.host.backend.create_queue() {
                Ok(q) => q,
                Err(e) => return vec![line(mode, "HARNESS", &e)],
            };
            let f = match t.host.backend.create_fence(0) {
                Ok(f) => f,
                Err(e) => return vec![line(mode, "HARNESS", &e)],
            };
            if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() {
                eprintln!("  stage: {mode}: executing");
            }
            if let Err(e) = t.host.execute(&q, &[&l], &[], &[(&f, 1)]) {
                lines.push(line(mode, "HARNESS", &format!("execute: {e}")));
                continue 'mode;
            }
            if !t.host.backend.wait(&f, 1, 120_000) {
                lines.push(line(mode, "HARNESS", "the GPU did not finish in 120 s"));
                continue 'mode;
            }
            if t.shaders.refusals() != 0 {
                lines.push(line(mode, "HARNESS", &format!("host refused: {:?}", t.shaders.refused)));
                continue 'mode;
            }
            results.push(outputs.iter().map(|(_, o)| read_gpu(t, o)).collect());
        }
        let bases: Vec<u64> = outputs.iter().map(|(_, o)| match o {
            Output::Buffer(a, _) => *a,
            Output::Image(.., base) => *base,
        }).collect();
        if results.iter().any(|r| *r != results[0]) {
            // Slots taken in another order by atomics: every pass equal to the console as a
            // multiset of the dwords that differ is MATCH-UNORDERED; any other difference is a RACE.
            if appends && results.iter().all(|r| matches!(compare(&names, &bases, &formats, &want, r, &Cmp::of(&o)).0.as_str(), "MATCH" | "MISMATCH-ORDER")) {
                lines.push(line(mode, "MATCH-UNORDERED", &format!("the GPU's order differs between {passes} passes (atomic slot order); every pass holds the console's values as a multiset")));
                continue;
            }
            lines.push(line(mode, "RACE", &format!("the GPU left different results in {passes} passes of the same inputs: group or atomic order, not fixed by the program")));
            continue;
        }
        let got = results.swap_remove(0);
        let (mut v, detail) = compare(&names, &bases, &formats, &want, &got, &Cmp::of(&o));
        let detail = if v == "MISMATCH-APPROX" && pristine.is_some() {
            let iv = interval.get_or_insert_with(|| {
                let runs = oracle::interval::biased_runs(&d, pristine.as_ref().unwrap(), &mut oracle::LinearImages, oracle::Limits { steps }).ok()?;
                let mut near = o.near_dw.clone();
                for r in &runs {
                    near.extend(r.near_dw.iter().copied());
                }
                let [lo, hi] = runs.map(|r| {
                    let mut m = r.mem;
                    outputs.iter().map(|(_, o)| read_console(o, &mut m)).collect::<Vec<_>>()
                });
                Some(IntervalRuns { lo, hi, near, more: Vec::new() })
            });
            match iv {
                Some(iv) if interval_passes(&bases, &formats, &want, &got, &Cmp::of(&o), iv) => format!("{detail}; interval PASS"),
                _ => format!("{detail}; interval FAIL"),
            }
        } else {
            detail
        };
        // Slots taken in another order need an atomic that returns (an append); without one a
        // permutation is a real difference.
        if v == "MISMATCH-ORDER" {
            v = if appends { "MATCH-UNORDERED" } else { "MISMATCH-PERMUTED" }.into();
        }
        lines.push(line(mode, &v, &detail));
    }
    for (_, info) in &pools {
        use crate::native::memory::PoolObserver;
        table.pool_released(info);
    }
    drop(heaps);
    drop(kinds);
    lines
}

/// Each table entry, its kind and how much of it is not zero (what a program that computes
/// "nothing" read), and the root constants.
fn inputs(snap: &Snapshot) -> String {
    let nonzero = |b: &[u8]| if b.is_empty() { 0.0 } else { b.iter().filter(|&&x| x != 0).count() as f64 / b.len() as f64 };
    let memory = |addr: u64, size: u64| -> Option<f64> {
        let (at, b) = snap.memory.iter().find(|(a, b)| *a <= addr && addr + size <= a + b.0.len() as u64)?;
        let o = (addr - at) as usize;
        Some(nonzero(&b.0[o..o + size as usize]))
    };
    let mut parts = Vec::new();
    for (slot, _, entries) in &snap.tables {
        for (e, entry) in entries {
            parts.push(match entry {
                Entry::None => format!("t{slot}[{e}] none"),
                Entry::Sampler(_) => format!("t{slot}[{e}] sampler"),
                Entry::Buffer { addr, size, stride, typed, unordered } => {
                    let nz = memory(*addr, u64::from(*size).min(super::snapshot::MAX_RANGE)).map_or("not taken".into(), |f| format!("{:.1}% non-zero", 100.0 * f));
                    format!("t{slot}[{e}] {} buffer {size:#x} B{}{} {nz}", if *unordered { "rw" } else { "ro" }, typed.map_or(String::new(), |f| format!(" {f:?}")), if *stride > 4 { format!(" stride {stride}") } else { String::new() })
                }
                Entry::Image { format, width, height, layers, depth, unordered, bytes, .. } => {
                    format!("t{slot}[{e}] {} {format:?} {width}x{height}x{} {:.1}% non-zero", if *unordered { "rw" } else { "ro" }, layers * depth, 100.0 * nonzero(&bytes.0))
                }
            });
        }
    }
    for (slot, c) in &snap.constants {
        parts.push(format!("c{slot} {:?}", &c[..c.len().min(16)]));
    }
    for (slot, a) in &snap.views {
        parts.push(format!("v{slot} {a:#x}"));
    }
    parts.join("; ")
}

enum Output {
    Buffer(u64, u64),
    /// Texture, row bytes, rows, layer bytes, layers, the interpreter's copy.
    Image(Rc<<victory_metal::metal::Metal as ResourceBackend>::Texture>, usize, usize, usize, usize, u64),
}

fn read_console(o: &Output, mem: &mut TitleMemory) -> Vec<u8> {
    use oracle::Memory;
    match o {
        Output::Buffer(a, n) => {
            // Page by page: a part outside what was taken reads as the zeros the GPU's pool has.
            let mut b = vec![0u8; *n as usize];
            let mut done = 0usize;
            while done < b.len() {
                let at = a + done as u64;
                let k = ((4096 - at % 4096) as usize).min(b.len() - done);
                let _ = mem.read(at, &mut b[done..done + k]);
                done += k;
            }
            b
        }
        Output::Image(_, _, _, slice, layers, base) => {
            let mut b = vec![0u8; slice * layers];
            let _ = mem.own.read(*base, &mut b);
            b
        }
    }
}

fn read_gpu(t: &mut MetalTitle, o: &Output) -> Vec<u8> {
    match o {
        Output::Buffer(a, n) => {
            let mut b = vec![0u8; *n as usize];
            let _ = t.host.memory().read(*a as usize, &mut b);
            b
        }
        Output::Image(tex, row, rows, slice, layers, _) => {
            let mut b = vec![0u8; slice * layers];
            for s in 0..*layers {
                t.host.backend.read_texture(tex, 0, s, &mut b[s * slice..(s + 1) * slice], *row, row * rows);
            }
            b
        }
    }
}

fn write_gpu(t: &mut MetalTitle, o: &Output, b: &[u8]) {
    match o {
        Output::Buffer(a, n) => {
            if let Some((_, ptr)) = t.host.memory().resolve(*a, *n) {
                // SAFETY: inside a pool (resolve checked the range); the GPU is idle.
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), ptr as *mut u8, *n as usize) };
            }
        }
        Output::Image(tex, row, rows, slice, layers, _) => {
            for s in 0..*layers {
                t.host.backend.upload_texture(tex, 0, s, &b[s * slice..(s + 1) * slice], *row, row * rows);
            }
        }
    }
}

/// The ordered-integer key of a half: equal distance in keys is equal distance in ULPs.
fn key16(h: u32) -> u32 {
    if h >> 15 != 0 { 0x8000 - (h & 0x7FFF) } else { h | 0x8000 }
}
fn key32(w: u32) -> u32 {
    if w >> 31 != 0 { 0x8000_0000 - (w & 0x7FFF_FFFF) } else { w | 0x8000_0000 }
}
/// The distance of the halves `k` of two dwords, the largest over the first `n`, in f16 ULPs. A
/// pair that are both zero-exponent (zero or denormal: the GPU flushes them) are equal.
fn half_ulps(a: u32, b: u32, n: u32) -> u32 {
    (0..n)
        .map(|k| {
            let (x, y) = (a >> (16 * k) & 0xFFFF, b >> (16 * k) & 0xFFFF);
            if x == y || x & 0x7C00 == 0 && y & 0x7C00 == 0 { 0 } else { key16(x).abs_diff(key16(y)) }
        })
        .max()
        .unwrap_or(0)
}
/// The channel widths of a view format whose dword packs several channels of integer encodings
/// (8-bit, 10-bit, 11-bit, 16-bit unorm/snorm/uint), with the tolerance of a channel in units of
/// its own encoding; `None` for the formats compared as one float or as halves.
fn channel_bits(format: Option<Format>) -> Option<(&'static [u32], u32)> {
    Some(match format? {
        Format::Rgba8Unorm | Format::Rgba8UnormSrgb | Format::Bgra8Unorm | Format::Bgra8UnormSrgb | Format::Rgba8Snorm | Format::Rgba8Uint => {
            (&[8, 8, 8, 8], 1)
        }
        // Texel rows are read back as bytes: a dword holds 4 texels of R8 (or 2 of Rg8), each byte a channel.
        Format::Rg8Unorm | Format::Rg8Snorm | Format::Rg8Uint | Format::R8Unorm | Format::R8Uint | Format::A8Unorm => (&[8, 8, 8, 8], 1),
        Format::Rgb10a2Unorm => (&[10, 10, 10, 2], 1),
        Format::Rg11b10Float => (&[11, 11, 10], 2),
        Format::Rg16Unorm | Format::R16Unorm | Format::Rgba16Unorm | Format::Rg16Snorm | Format::R16Snorm | Format::Rgba16Snorm => (&[16, 16], 1),
        _ => return None,
    })
}
/// A 16-bit float in the dword's low half, the high half or both: f16 formats, and the integer
/// views a shader stores halves through (R32Uint holds two, R16Uint one).
fn halves_in(format: Option<Format>) -> Option<u32> {
    match format? {
        Format::R16Float | Format::Rg16Float | Format::Rgba16Float | Format::R32Uint | Format::Rg32Uint | Format::Rgba32Uint => Some(2),
        Format::R16Uint | Format::Rg16Uint => Some(2),
        _ => None,
    }
}
/// [`oracle::compare::close`] for a dword, per channel of its view format: packed channels
/// (bytes, unorm, 10/11-bit) within 1 unit of their own encoding (2 for the small floats); halves
/// within 2 f16 ULPs each (so do the 32-bit integer views, where shaders store two halves); a
/// float dword otherwise.
fn close_in(format: Option<Format>, a: u32, b: u32) -> bool {
    if let Some((bits, tol)) = channel_bits(format) {
        return channels_ulp(bits, a, b) <= tol;
    }
    match (halves_in(format), format) {
        (Some(n), _) => half_ulps(a, b, n) <= 2,
        _ => oracle::compare::close(a, b),
    }
}
/// The largest distance over the channels of a dword packed as `bits`, in units of a channel.
fn channels_ulp(bits: &[u32], a: u32, b: u32) -> u32 {
    let mut at = 0;
    bits.iter()
        .map(|&n| {
            let m = if n == 32 { u32::MAX } else { (1 << n) - 1 };
            let (x, y) = (a >> at & m, b >> at & m);
            at += n;
            x.abs_diff(y)
        })
        .max()
        .unwrap_or(0)
}
/// Distance between two dwords of a format in its own units, the largest over its channels: ULPs
/// for f32 and f16 (ordered-integer distance), one unit of the channel for unorm/snorm and the
/// packed floats. The
/// publish gate passes an approximate difference up to 2.
fn ulp_in(format: Option<Format>, a: u32, b: u32) -> u32 {
    if let Some((bits, _)) = channel_bits(format) {
        return channels_ulp(bits, a, b);
    }
    match (halves_in(format), format) {
        (Some(n), _) => half_ulps(a, b, n),
        _ => key32(a).abs_diff(key32(b)),
    }
}
/// Whether two dwords differ only in NaNs (sign or payload): as f32s, or as two f16s each of
/// whose differing halves are both NaN. Which NaN a GPU makes is its own (Metal's are positive).
fn nan_only(a: u32, b: u32) -> bool {
    if f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan() {
        return true;
    }
    let nan = |h: u32| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
    (0..2).all(|k| {
        let (x, y) = (a >> (16 * k) & 0xFFFF, b >> (16 * k) & 0xFFFF);
        x == y || nan(x) && nan(y)
    })
}

/// The outputs of the two biased reruns (every transcendental -2 and +2 ULP) and whether any
/// run compared two approximate values within 2 ULP.
struct IntervalRuns {
    lo: Vec<Vec<u8>>,
    hi: Vec<Vec<u8>>,
    near: std::collections::HashSet<u64>,
    /// Further runs whose values widen the interval (the pixel judge's f16-sample runs).
    more: Vec<Vec<Vec<u8>>>,
}
/// The parts of a dword the interval is taken over: channels as integers, halves and whole
/// dwords as floats.
fn interval_units(format: Option<Format>) -> Vec<oracle::interval::Unit> {
    use oracle::interval::Unit;
    if let Some((bits, _)) = channel_bits(format) {
        let mut shift = 0;
        return bits
            .iter()
            .map(|&width| {
                shift += width;
                Unit { shift: shift - width, width, float: false }
            })
            .collect();
    }
    match halves_in(format) {
        Some(n) => (0..n).map(|k| Unit { shift: 16 * k, width: 16, float: true }).collect(),
        None => oracle::interval::F32.to_vec(),
    }
}
/// A near compare flips a branch at a few pixels; when it is what excuses more than 1% of the
/// differing dwords (16 always allowed) it is a tie that holds everywhere (06bb6e72: 815k dwords,
/// GPU values 1.3x the console's, passed on a near compare), not a flip.
fn near_share_ok(by_near: usize, differing: usize) -> bool {
    by_near <= 16 || by_near * 100 <= differing
}
/// Whether every dword that still differs after the strict tolerance is excused by interval
/// mode: derived from an approximate operation, and inside the range of the three runs or
/// excused by a near compare (the strict verdict was MISMATCH-APPROX: all differing dwords are
/// approximate).
fn interval_passes(bases: &[u64], formats: &[Option<Format>], want: &[Vec<u8>], got: &[Vec<u8>], o: &Cmp, iv: &IntervalRuns) -> bool {
    let dw = |b: &[u8], i: usize| b.get(4 * i..4 * i + 4).map_or(0, |c| u32::from_le_bytes(c.try_into().unwrap()));
    let (mut differing, mut by_near) = (0usize, 0usize);
    for (k, (w, g)) in want.iter().zip(got).enumerate() {
        let units = interval_units(formats[k]);
        for i in 0..w.len().min(g.len()) / 4 {
            let (a, b) = (dw(w, i), dw(g, i));
            let tainted = o.taint.contains(&((bases[k] + 4 * i as u64) / 4));
            if a == b || tainted && close_in(formats[k], a, b) {
                continue;
            }
            let mut runs = vec![a, dw(&iv.lo[k], i), dw(&iv.hi[k], i)];
            runs.extend(iv.more.iter().map(|m| dw(&m[k], i)));
            let near = iv.near.contains(&((bases[k] + 4 * i as u64) / 4));
            differing += 1;
            if !oracle::interval::passes(tainted, &units, &runs, false, b) {
                if !oracle::interval::passes(tainted, &units, &runs, near, b) {
                    return false;
                }
                by_near += 1;
            }
        }
    }
    near_share_ok(by_near, differing)
}
/// What the comparison reads of the console's run: its store log and the approximate dwords.
pub(crate) struct Cmp<'a> {
    log: &'a oracle::StoreLog,
    taint: &'a std::collections::HashSet<u64>,
}
impl<'a> Cmp<'a> {
    fn of(o: &'a oracle::Outcome) -> Self {
        Cmp { log: &o.log, taint: &o.taint }
    }
}
/// The verdict over the outputs, as the corpus harness gives it.
fn compare(names: &[String], bases: &[u64], formats: &[Option<Format>], want: &[Vec<u8>], got: &[Vec<u8>], o: &Cmp) -> (String, String) {
    let mut values: HashMap<u64, BTreeSet<u32>> = HashMap::new();
    for st in &o.log.stores {
        for (k, c) in st.bytes.chunks(4).enumerate() {
            if c.len() == 4 {
                values.entry((st.addr + 4 * k as u64) / 4).or_default().insert(u32::from_le_bytes(c.try_into().unwrap()));
            }
        }
    }
    // `VICTORY_ORACLE_DUMPDIR`: each output's bytes on both sides, for a closer look.
    if let Ok(dir) = std::env::var("VICTORY_ORACLE_DUMPDIR") {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let run = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (k, (w, g)) in want.iter().zip(got).enumerate() {
            let _ = std::fs::write(format!("{dir}/run{run}-out{k}-{:x}-console.bin", bases[k]), w);
            let _ = std::fs::write(format!("{dir}/run{run}-out{k}-{:x}-gpu.bin", bases[k]), g);
        }
    }
    let (mut contended, mut denormal, mut approx, mut order, mut nans) = (true, true, true, true, true);
    let mut maxulp = 0u32;
    let mut parts = Vec::new();
    for (k, (w, g)) in want.iter().zip(got).enumerate() {
        let (mut n, mut tol, mut first) = (0usize, 0usize, None);
        // The differing dwords' values on each side: the same multiset is an order (atomic
        // appends: which lane got which slot), not a value, difference.
        let (mut wv, mut gv) = (Vec::new(), Vec::new());
        for (i, (a, b)) in w.chunks(4).zip(g.chunks(4)).enumerate() {
            let (a, b) = (u32::from_le_bytes(a.try_into().unwrap_or([0; 4])), u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
            if a == b {
                continue;
            }
            wv.push(a);
            gv.push(b);
            let at = bases[k] + 4 * i as u64;
            let tainted = o.taint.contains(&(at / 4));
            // Only the console's approximate dwords can make a difference approximate.
            if tainted {
                maxulp = maxulp.max(ulp_in(formats[k], a, b));
            }
            if tainted && close_in(formats[k], a, b) {
                tol += 1;
                continue;
            }
            n += 1;
            if std::env::var_os("VICTORY_ORACLE_VERBOSE").is_some() && n <= 24 {
                eprintln!("  {} dword {i}: console {a:#010x} GPU {b:#010x}{}", names[k], if tainted { " (approximate)" } else { "" });
            }
            nans &= nan_only(a, b);
            contended &= values.get(&(at / 4)).is_some_and(|v| v.len() > 1);
            denormal &= oracle::compare::denormal_only(a, b);
            approx &= tainted;
            first.get_or_insert((i, a, b, at));
        }
        wv.sort_unstable();
        gv.sort_unstable();
        if first.is_some() {
            order &= wv == gv;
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
    let v = if nans {
        "MISMATCH-NAN"
    } else if order {
        "MISMATCH-ORDER"
    } else if contended {
        "MISMATCH-RACE"
    } else if denormal {
        "MISMATCH-DENORMAL"
    } else if approx {
        "MISMATCH-APPROX"
    } else {
        "MISMATCH"
    };
    if v == "MISMATCH" {
        if let Some(&(pc, at)) = o.log.filled.first() {
            return ("UNCAPTURED".into(), format!("the console loaded the scrub fill at pc {pc:#x} ({at:#x}); {}", parts.join("; ")));
        }
    }
    let tail = if v == "MISMATCH-APPROX" { format!("; maxulp {maxulp}") } else { String::new() };
    (v.into(), format!("{}{tail}", parts.join("; ")))
}

/// The console side of a draw's snapshot for the pixel judge: the memory it reached (the
/// snapshot's pages, the descriptors and texture copies of the tables) and the user SGPRs of the
/// pixel stage, built as the compute judge builds a dispatch's (`interp_dispatch`). The count is
/// how many image entries were copied.
pub fn pixel_console(snap: &Snapshot, p: &victory_shader::NativeProgram) -> Result<(Box<dyn oracle::Memory>, Vec<u32>), String> {
    pixel_console_bases(snap, p, &mut HashMap::new())
}
/// [`pixel_console`], also telling where each table image was copied (by (slot, entry)).
pub fn pixel_console_bases(
    snap: &Snapshot,
    p: &victory_shader::NativeProgram,
    bases: &mut HashMap<(u32, u32), u64>,
) -> Result<(Box<dyn oracle::Memory>, Vec<u32>), String> {
    let mut mem = TitleMemory { table: Arc::new(PoolTable::default()), pages: HashMap::new(), own: oracle::FlatMemory::new() };
    for (at, b) in &snap.memory {
        mem.own.put(*at, &b.0);
    }
    // Only `rsrc2` and `threads` of a compute stage are read, and only to fill the dispatch.
    let cs = victory_shader::native::ComputeIo { rsrc2: 0, threads: [1, 1, 1] };
    let d = interp_dispatch(snap, p, &cs, &mut mem, bases)?;
    Ok((Box::new(mem), d.user_sgprs))
}

type NativeHeapOf = Rc<crate::native::list::NativeHeap<victory_metal::metal::Metal>>;
/// The GPU side of a draw's snapshot: title memory in pools at its addresses, one heap of each kind
/// with every table at its place in it, the views over textures made from the bytes.
pub struct PixelGpu {
    pub resource: Option<NativeHeapOf>,
    pub sampler: Option<NativeHeapOf>,
    /// (root slot, its heap, the table's first entry in it).
    pub tables: Vec<(u32, NativeHeapOf, u32)>,
    /// Where the extra bytes asked for (the judge's vertex buffer) were mapped.
    pub extra_va: u64,
    _pools: Vec<(victory_metal::mem::Alias, crate::native::memory::PoolInfo)>,
    _records: Vec<Vec<u32>>,
    /// The writable (UAV) buffers and images of the tables, as the compute judge's outputs.
    uav: Vec<(String, Output)>,
    uav_formats: Vec<Option<Format>>,
}

/// Builds the GPU side of `snap`; `extra` is mapped in a pool of its own past the snapshot's
/// memory. `cube`: the shader samples cubes (a 6-layer array SRV is a cube view).
pub fn pixel_gpu(
    snap: &Snapshot,
    t: &mut MetalTitle,
    cube: bool,
    extra: &[u8],
    bases: &HashMap<(u32, u32), u64>,
) -> Result<PixelGpu, String> {
    let mut uav: Vec<(String, Output)> = Vec::new();
    let mut uav_formats: Vec<Option<Format>> = Vec::new();
    use crate::native::memory::PoolObserver;
    let table = t.host.memory();
    let mut spans: Vec<(u64, u64)> = snap.memory.iter().map(|(a, b)| (*a, *a + b.0.len() as u64)).collect();
    for (_, _, entries) in &snap.tables {
        for (_, e) in entries {
            if let Entry::Buffer { addr, size, .. } = e {
                spans.push((addr / 4096 * 4096, (addr + u64::from(*size).max(1)).div_ceil(4096) * 4096));
            }
        }
    }
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (x, y) in spans {
        match merged.last_mut() {
            Some(m) if x <= m.1 => m.1 = m.1.max(y),
            _ => merged.push((x, y)),
        }
    }
    let extra_va = merged.last().map_or(0x10_0000_0000, |m| (m.1 + (1 << 32)) & !0xFFFF);
    let mut pools = Vec::new();
    let mut ranges = merged.clone();
    ranges.push((extra_va, extra_va + (extra.len() as u64).div_ceil(4096) * 4096));
    for (i, (at, end)) in ranges.iter().enumerate() {
        let len = (end - at) as usize;
        let alias = victory_metal::mem::Alias::new(len.max(4096)).map_err(|_| "no memory for a pool".to_string())?;
        // SAFETY: inside the new pool; the GPU is idle.
        unsafe { std::ptr::write_bytes(alias.primary, 0, len) };
        if i + 1 == ranges.len() {
            // SAFETY: the pool is as long as `extra`.
            unsafe { std::ptr::copy_nonoverlapping(extra.as_ptr(), alias.primary, extra.len()) };
        }
        for (a, b) in snap.memory.iter().filter(|(a, _)| i + 1 < ranges.len() && *a >= *at && *a < *end) {
            // SAFETY: the range lies in the span (merged from it).
            unsafe { std::ptr::copy_nonoverlapping(b.0.as_ptr(), alias.primary.add((a - at) as usize), b.0.len()) };
        }
        let info = crate::native::memory::PoolInfo { id: 0x5A00 + i, base: alias.primary as usize, len, memory_entry: None };
        table.pool_created(&info);
        table.mapped(*at as usize, len, &info, 0);
        pools.push((alias, info));
    }
    // One heap of each kind, every table at its own place in it.
    let mut kinds: [Option<(NativeHeapOf, Vec<u32>)>; 2] = [None, None];
    let mut place: BTreeMap<u32, u32> = BTreeMap::new();
    for sampler in [false, true] {
        let mut n = 0u32;
        let hs = if sampler { SAMPLER_HEAP_SLOT } else { HEAP_SLOT };
        if let Some((_, _, entries)) = snap.tables.iter().find(|x| x.0 == hs) {
            place.insert(hs, 0);
            n = entries.iter().filter(|e| !matches!(e.1, Entry::None)).map(|e| e.0 + 1).max().unwrap_or(1) + 8;
        }
        for (slot, _, entries) in snap.tables.iter().filter(|x| x.1 == sampler && x.0 != hs) {
            place.insert(*slot, n);
            n += entries.iter().map(|e| e.0 + 1).max().unwrap_or(1) + 8;
        }
        if n == 0 {
            continue;
        }
        let step = if sampler { 4 } else { 8 };
        let records = vec![0u32; step * n as usize];
        let start = records.as_ptr() as u64;
        let heap = t.host.heap(if sampler { HeapKind::Sampler } else { HeapKind::Resource }, start, n as usize).map_err(|e| format!("heap: {e}"))?;
        kinds[usize::from(sampler)] = Some((heap, records));
    }
    crate::native::capture::replaying();
    let mut key = 0x0C1E_5000usize;
    let mut tables = Vec::new();
    for (slot, sampler, entries) in &snap.tables {
        let step = if *sampler { 4 } else { 8 };
        let (heap, records) = kinds[usize::from(*sampler)].as_ref().expect("made above");
        let start = records.as_ptr() as u64;
        let at = place[slot];
        for (e, entry) in entries {
            let handle = start + 4 * step as u64 * u64::from(at + *e);
            let mut v = [0u32; 10];
            key += 1;
            match entry {
                Entry::None => {}
                Entry::Sampler(w) => crate::descriptor::create_sampler_x(std::ptr::null(), w, handle),
                Entry::Buffer { addr, size, stride, typed, unordered } => {
                    t.host.register_buffer(key, *addr, u64::from(*size));
                    let (fmt, st, count, flags) = match typed {
                        Some(f) => {
                            let dx = dxgi(*f).ok_or_else(|| format!("a typed buffer of {f:?}"))?;
                            let bytes = image_format(*f).and_then(|x| oracle::image::texel_bytes(x.0)).unwrap_or(4);
                            (dx, 0, size / bytes, 0)
                        }
                        None if *stride > 4 => (0, *stride, size / stride, 0),
                        None => (39, 0, size / 4, 1),
                    };
                    if *unordered {
                        (v[0], v[1], v[4], v[5], v[8]) = (fmt, 1, count, st, flags);
                        crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
                        uav.push((format!("buffer {addr:#x}+{size:#x}"), Output::Buffer(*addr, u64::from(*size))));
                        uav_formats.push(*typed);
                    } else {
                        (v[0], v[1], v[6], v[7], v[8]) = (fmt, 1, count, st, flags);
                        crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
                    }
                }
                Entry::Image { format, dim, width, height, layers, depth, unordered, levels, bytes } => {
                    let stencil_view = *format == Format::S8Plane;
                    let format = &if stencil_view { Format::D32FloatS8 } else { *format };
                    let dx = dxgi(*format).ok_or_else(|| format!("a texture of {format:?}"))?;
                    let mut desc = TextureDesc::d2(*format, *width as usize, *height as usize);
                    desc.dim = match dim {
                        2 => TexDim::D3,
                        1 => TexDim::D2Array,
                        _ => TexDim::D2,
                    };
                    desc.depth_or_layers = (layers * depth) as usize;
                    desc.unordered_access = *unordered;
                    desc.mips = *levels as usize;
                    let tex = t.host.texture(&desc).map_err(|e| format!("texture: {e}"))?;
                    let row = format.row_bytes(*width as usize);
                    let rows = (*height as usize).div_ceil(format.block().0);
                    let slice = row * rows * *depth as usize;
                    let bytes = if *levels > 1 { bytes.0.clone() } else { packed(*format, *width, *height, *layers, *depth, &bytes.0) };
                    if *format == Format::D32FloatS8 {
                        let (w, n) = (*width as usize, (*width * *height * *depth) as usize);
                        let stencil = t.host.backend.stencil_plane(&tex);
                        for s in 0..*layers as usize {
                            let texels = &bytes[s * slice..(s + 1) * slice];
                            let d: Vec<u8> = (0..n).flat_map(|i| texels[8 * i..8 * i + 4].to_vec()).collect();
                            let st: Vec<u8> = (0..n).map(|i| texels[8 * i + 4]).collect();
                            t.host.backend.upload_texture(&tex, 0, s, &d, 4 * w, 4 * w * *height as usize);
                            if let Some(sp) = &stencil {
                                t.host.backend.upload_texture(sp, 0, s, &st, w, w * *height as usize);
                            }
                        }
                    } else {
                        // Level k: sizes halved k times (a 3D image's depth too), after level k - 1.
                        let mut at = 0usize;
                        for k in 0..*levels as usize {
                            let (w, h) = ((*width as usize >> k).max(1), (*height as usize >> k).max(1));
                            let d = if *dim == 2 { (*depth as usize >> k).max(1) } else { *depth as usize };
                            let (row, rows) = (format.row_bytes(w), h.div_ceil(format.block().0));
                            let slice = row * rows * d;
                            for s in 0..*layers as usize {
                                t.host.backend.upload_texture(&tex, k, s, &bytes[at + s * slice..at + (s + 1) * slice], row, row * rows);
                            }
                            at += slice * *layers as usize;
                        }
                    }
                    t.host.register_texture(key, &tex);
                    let dx = if stencil_view && !*unordered { 22 } else { dx };
                    let vdim = match dim {
                        2 => 8,
                        1 if cube && *layers == 6 && !*unordered => 9,
                        1 => 5,
                        _ => 4,
                    };
                    if *unordered {
                        (v[0], v[1], v[2], v[4]) = (dx, vdim, 0, if vdim == 4 { 0 } else { layers * depth });
                        crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
                        let base = bases.get(&(*slot, *e)).copied().unwrap_or(0);
                        uav.push((format!("texture of entry {e} of table {slot}"), Output::Image(tex.clone(), row, rows, slice, *layers as usize, base)));
                        uav_formats.push(Some(*format));
                    } else {
                        (v[0], v[1], v[5], v[7]) = (dx, vdim, *levels, if vdim == 5 { *layers } else { 0 });
                        crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
                    }
                }
            }
            if !matches!(entry, Entry::None) {
                t.host.mirror(handle).map_err(|e| format!("view of entry {e}"))?;
            }
        }
        if *slot < HEAP_SLOT {
            tables.push((*slot, heap.clone(), at));
        }
    }
    let [resource, sampler] = kinds;
    let (resource, mut records) = match resource {
        Some((h, r)) => (Some(h), vec![r]),
        None => (None, vec![]),
    };
    let sampler = sampler.map(|(h, r)| {
        records.push(r);
        h
    });
    Ok(PixelGpu { resource, sampler, tables, extra_va, _pools: pools, _records: records, uav, uav_formats })
}
/// Writes a snapshot (game data: outside any repo).
pub fn save(snap: &Snapshot, path: &std::path::Path) -> Result<(), String> {
    std::fs::write(path, wire::to_bytes(snap)).map_err(|e| e.to_string())
}

pub fn load(path: &std::path::Path) -> Result<Snapshot, String> {
    wire::from_bytes(&std::fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod per_texel_tests {
    use super::*;
    fn pack4(c: [u32; 4]) -> u32 {
        c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24
    }
    #[test]
    fn packed_bytes_compare_per_channel() {
        for f in [Format::Rgba8Unorm, Format::Rgba8UnormSrgb, Format::Rgba8Uint, Format::Bgra8Unorm] {
            let a = pack4([0x10, 0xFF, 0x00, 0x7F]);
            // Every channel off by one, in both directions, across a byte carry (0xFF/0x00 apart).
            let b = pack4([0x11, 0xFE, 0x01, 0x7E]);
            assert!(close_in(Some(f), a, b));
            assert_eq!(ulp_in(Some(f), a, b), 1);
            // One channel off by 2: fails, whatever the others are.
            let c = pack4([0x10, 0xFF, 0x02, 0x7F]);
            assert!(!close_in(Some(f), a, c));
            assert_eq!(ulp_in(Some(f), a, c), 2);
            // A dword compare would see 0x...FF00 vs 0x...00: here a carry is not a 1-unit step.
            assert!(!close_in(Some(f), pack4([0x00, 0x01, 0, 0]), pack4([0xFF, 0x00, 0, 0])));
        }
        // A dword of an R8 image is 4 texels: +1 in each of three is within tolerance (68029c67: 0x10101).
        assert!(close_in(Some(Format::R8Unorm), 0x3a39_3d39, 0x3b3a_3e39));
        assert_eq!(ulp_in(Some(Format::R8Unorm), 0x3a39_3d39, 0x3b3a_3e39), 1);
        assert!(!close_in(Some(Format::R8Unorm), 0x4040_4040, 0x4043_4040));
        assert!(close_in(Some(Format::Rg8Unorm), 0x0102_0304, 0x0201_0403));
    }
    fn two_halves(lo: u32, hi: u32) -> u32 {
        lo | hi << 16
    }
    #[test]
    fn f16_pairs_compare_as_halves() {
        // 1.0 and 3.0 as halves, then each one ULP away.
        let (one, three) = (0x3C00, 0x4200);
        let a = two_halves(one, three);
        let b = two_halves(one + 1, three - 1);
        let c = two_halves(one + 3, three);
        for f in [Format::R32Uint, Format::Rg32Uint, Format::Rg16Float, Format::Rgba16Float] {
            assert!(close_in(Some(f), a, b), "{f:?}");
            assert_eq!(ulp_in(Some(f), a, b), 1);
            assert!(!close_in(Some(f), a, c), "{f:?}");
            assert_eq!(ulp_in(Some(f), a, c), 3);
        }
        // The high half alone decides: 3 ULPs there fail even when the low half is equal.
        assert!(!close_in(Some(Format::R32Uint), a, two_halves(one, three + 3)));
        // As one f32 this pair is a huge distance, the f16 view is what makes it close.
        assert!(key32(a).abs_diff(key32(b)) > 2);
        // A one-half view reads only the low half.
        assert!(close_in(Some(Format::R16Uint), one, one + 2));
        assert!(!close_in(Some(Format::R16Uint), one, one + 3));
    }
}

#[cfg(test)]
mod near_share_tests {
    use super::near_share_ok;
    #[test]
    fn a_near_compare_excusing_most_of_the_output_fails() {
        assert!(near_share_ok(10, 800_000));
        assert!(near_share_ok(8_000, 800_000));
        assert!(!near_share_ok(812_055, 815_437));
        assert!(!near_share_ok(100, 1_000));
    }
}

/// How a pixel shader's UAV writes were judged: the compute judge's verdict over the writable
/// buffers and images of the draw (per channel rules of `close_in`), then the interval gates.
pub struct UavVerdict {
    pub verdict: String,
    pub detail: String,
    /// Every differing dword within the strict tolerance.
    pub strict: bool,
    /// Strict, or every other differing dword inside the interval of the +-2 ULP runs.
    pub interval: bool,
    /// The same with the filtered-sample (unrounded f16) runs added.
    pub interval16: bool,
    /// Strict, or every differing dword approximate and within 2^-8 of the magnitude (f32 views).
    pub legacy: bool,
    pub dwords: usize,
}
impl PixelGpu {
    /// Whether the draw has writable resources to compare.
    pub fn has_uav(&self) -> bool {
        !self.uav.is_empty()
    }
    /// The writable resources as the GPU holds them.
    pub fn uav_gpu(&self, t: &mut MetalTitle) -> Vec<Vec<u8>> {
        self.uav.iter().map(|(_, o)| read_gpu(t, o)).collect()
    }
    /// The writable resources as the console's memory holds them.
    pub fn uav_console(&self, mem: &mut dyn oracle::Memory) -> Vec<Vec<u8>> {
        self.uav
            .iter()
            .map(|(_, o)| {
                let (at, len) = match o {
                    Output::Buffer(a, n) => (*a, *n as usize),
                    Output::Image(_, _, _, slice, layers, base) => (*base, slice * layers),
                };
                let mut b = vec![0u8; len];
                let mut done = 0usize;
                while done < len {
                    let a = at + done as u64;
                    let k = ((4096 - a % 4096) as usize).min(len - done);
                    let _ = mem.read(a, &mut b[done..done + k]);
                    done += k;
                }
                b
            })
            .collect()
    }
    fn bases(&self) -> Vec<u64> {
        self.uav
            .iter()
            .map(|(_, o)| match o {
                Output::Buffer(a, _) => *a,
                Output::Image(.., base) => *base,
            })
            .collect()
    }
    /// Compares the console's writable resources with the GPU's ([`uav_compare`]).
    pub fn uav_judge(
        &self,
        want: &[Vec<u8>],
        got: &[Vec<u8>],
        log: &oracle::StoreLog,
        taint: &std::collections::HashSet<u64>,
        runs: &[Vec<Vec<u8>>],
    ) -> UavVerdict {
        let names: Vec<String> = self.uav.iter().map(|(n, _)| n.clone()).collect();
        uav_compare(&names, &self.bases(), &self.uav_formats, want, got, log, taint, runs)
    }
}

/// The verdict over a pixel shader's writable resources: `compare` (per channel rules), the strict
/// 2-ULP rule, and the interval of the biased reruns `runs` (-2 ULP, +2 ULP, then the f16-sample
/// runs; may be empty).
#[allow(clippy::too_many_arguments)]
pub fn uav_compare(
    names: &[String],
    bases: &[u64],
    formats: &[Option<Format>],
    want: &[Vec<u8>],
    got: &[Vec<u8>],
    log: &oracle::StoreLog,
    taint: &std::collections::HashSet<u64>,
    runs: &[Vec<Vec<u8>>],
) -> UavVerdict {
    let c = Cmp { log, taint };
    let (verdict, detail) = compare(names, bases, formats, want, got, &c);
    let strict = verdict == "MATCH" && {
        // `compare` excuses an approximate dword by `close_in`; strict: 2 ULP only.
        want.iter().zip(got).enumerate().all(|(k, (w, g))| {
            w.chunks(4).zip(g.chunks(4)).enumerate().all(|(i, (a, b))| {
                let (a, b) = (u32::from_le_bytes(a.try_into().unwrap_or([0; 4])), u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                a == b || taint.contains(&((bases[k] + 4 * i as u64) / 4)) && ulp_in(formats[k], a, b) <= oracle::compare::ULPS
            })
        })
    };
    let mut dwords = 0usize;
    for (w, g) in want.iter().zip(got) {
        dwords += w.chunks(4).zip(g.chunks(4)).filter(|(a, b)| a != b).count();
    }
    let judge = |iv: &IntervalRuns| strict || interval_passes(bases, formats, want, got, &c, iv);
    let interval = if runs.len() >= 2 {
        judge(&IntervalRuns { lo: runs[0].clone(), hi: runs[1].clone(), near: Default::default(), more: Vec::new() })
    } else {
        strict
    };
    let interval16 = if runs.len() >= 5 {
        judge(&IntervalRuns { lo: runs[0].clone(), hi: runs[1].clone(), near: Default::default(), more: runs[2..].to_vec() })
    } else {
        interval
    };
    // 2^-8 of the magnitude for an f32 dword derived from filtered texels (the pixel judge's legacy rule).
    let legacy = strict
        || (verdict == "MATCH" || verdict == "MISMATCH-APPROX")
            && want.iter().zip(got).enumerate().all(|(k, (w, g))| {
                w.chunks(4).zip(g.chunks(4)).enumerate().all(|(i, (a, b))| {
                    let (a, b) = (u32::from_le_bytes(a.try_into().unwrap_or([0; 4])), u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                    a == b
                        || taint.contains(&((bases[k] + 4 * i as u64) / 4))
                            && (close_in(formats[k], a, b)
                                || formats[k].is_none() && oracle::compare::close(a, b))
                })
            });
    UavVerdict { verdict, detail, strict, interval, interval16, legacy, dwords }
}

#[cfg(test)]
mod uav_tests {
    use super::*;
    fn f(bits: &[u32]) -> Vec<u8> {
        bits.iter().flat_map(|b| b.to_le_bytes()).collect()
    }
    fn judge(want: &[u32], got: &[u32], tainted: bool, runs: &[&[u32]]) -> UavVerdict {
        let log = oracle::StoreLog::default();
        let taint: std::collections::HashSet<u64> = if tainted { (0..want.len() as u64).collect() } else { Default::default() };
        let runs: Vec<Vec<Vec<u8>>> = runs.iter().map(|r| vec![f(r)]).collect();
        uav_compare(&["buffer".into()], &[0], &[None], &[f(want)], &[f(got)], &log, &taint, &runs)
    }
    #[test]
    fn equal_resources_match_and_one_ulp_of_an_approximate_value_is_strict() {
        let one = 1.0f32.to_bits();
        let v = judge(&[one, 7], &[one, 7], false, &[]);
        assert!(v.strict && v.interval && v.legacy && v.verdict == "MATCH");
        let v = judge(&[one], &[one + 1], true, &[]);
        assert!(v.strict && v.verdict == "MATCH");
    }
    #[test]
    fn an_exact_dword_that_differs_fails_every_gate() {
        let one = 1.0f32.to_bits();
        let v = judge(&[one], &[one + 1], false, &[&[one + 1], &[one]]);
        assert!(!v.strict && !v.interval && !v.legacy && v.verdict != "MATCH");
    }
    #[test]
    fn an_approximate_dword_off_by_2_to_the_minus_6_passes_only_inside_the_interval_of_the_reruns() {
        let one = 1.0f32.to_bits();
        let (lo, hi) = (one - (1 << 18), one + (1 << 18));
        let v = judge(&[one], &[one + (1 << 17)], true, &[&[lo], &[hi]]);
        assert!(!v.strict && v.interval && v.verdict == "MISMATCH-APPROX", "{} {} {} {}", v.strict, v.interval, v.verdict, v.detail);
        // Outside the reruns' range (and off by more than 2^-8 of the value).
        let far = 1.1f32.to_bits();
        let v = judge(&[one], &[far], true, &[&[lo], &[hi]]);
        assert!(!v.strict && !v.interval && !v.legacy);
    }
}
