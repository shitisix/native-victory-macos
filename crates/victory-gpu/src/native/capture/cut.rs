//! Pass snapshots: a range of a captured frame's commands cut out with only the state it reads
//! (`victory replay <capture> --cut <from>..<to> --out <snapshot>`), and played again by itself
//! (`victory replay <snapshot> --play`).
//!
//! The cut runs the frame up to the range's first command, then takes what the range's commands
//! can read: the textures their commands name and their tables' entries name (every entry of the
//! resource heap for a program that indexes the heap itself), the title memory of the buffer
//! entries, root views, vertex and index buffers, indirect records, copies, and pointers passed
//! in root constants (each a registered buffer's extent from that address, capped), the pages the
//! capture's GPU wrote during the range, and every descriptor heap. It then runs the range in the
//! full replay and keeps what the range wrote (textures whose contents changed, pages that
//! changed) as the reference the play is judged against.
//!
//! A snapshot is a capture folder of its own: `frame.bin` holds the frame's events up to the
//! range (the mappings as they stand at its start), the range's executions trimmed to it, and
//! only the selected textures; `bulk.bin` the selected pages (base), the textures as the range
//! found them (phase 0), the CPU's writes before each later execution of the range, the heaps,
//! the containers of the pipelines the range uses, and the reference (pages of phase `End`,
//! textures of phase 1); `reference.tsv` the reference's `target` rows, compared with the
//! play's by `replay::compare`.

use super::pages::{PAGE, Phase};
use super::rec::*;
use super::wire::{self, Wire};
use super::{REC_CONTAINER, REC_HEAP, REC_TEXTURE, REC_TWIN, bulk_record};
use crate::native::glue::MetalTitle;
use crate::native::title::Pipe;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use victory_backend::resources::{Format, HeapKind, ResourceBackend, TextureDesc};
use victory_metal::metal::Metal;

/// A buffer range taken whole is cut to this many bytes from its start.
pub const MAX_RANGE: u64 = 64 << 20;
/// What a pointer in root constants reaches: its registered buffer, at most this far.
pub const POINTER_RANGE: u64 = 1 << 20;

/// A command of a frame: execution, list, command in the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct At {
    pub exec: u32,
    pub list: usize,
    pub cmd: usize,
}

impl std::fmt::Display for At {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}:{}", self.exec, self.list, self.cmd)
    }
}

/// The commands from `from` to `to`, both included.
#[derive(Clone, Debug, PartialEq)]
pub struct Range {
    pub from: At,
    pub to: At,
    /// `to` is its execution's last command (the capture's digests after it then hold).
    pub to_is_end: bool,
}

fn lists_of(frame: &FrameFile, exec: u32) -> Option<&Vec<Vec<CmdRec>>> {
    frame.events.iter().find_map(|e| match e {
        Event::Execute { index, lists, .. } if *index == exec => Some(lists),
        _ => None,
    })
}

impl Range {
    /// `<from>..<to>`, each `exec:list:cmd` or `exec:cmd` (the command's place among all the
    /// execution's lists' commands, as `--list` counts them).
    pub fn parse(s: &str, frame: &FrameFile) -> Result<Range, String> {
        let (a, b) = s.split_once("..").ok_or("a range is <from>..<to>, each exec:list:cmd or exec:cmd")?;
        let at = |p: &str| -> Result<At, String> {
            let n: Vec<usize> = p.split(':').map(|x| x.trim().parse::<usize>().map_err(|_| format!("{p}: not exec:list:cmd or exec:cmd"))).collect::<Result<_, _>>()?;
            let lists = lists_of(frame, n[0] as u32).ok_or_else(|| format!("{p}: the frame has no execution {}", n[0]))?;
            let (list, cmd) = match n[..] {
                [_, l, c] => (l, c),
                [_, mut c] => {
                    let mut l = 0;
                    while l < lists.len() && c >= lists[l].len() {
                        c -= lists[l].len();
                        l += 1;
                    }
                    (l, c)
                }
                _ => return Err(format!("{p}: not exec:list:cmd or exec:cmd")),
            };
            if lists.get(list).is_none_or(|l| cmd >= l.len()) {
                return Err(format!("{p}: execution {} has no list {list} command {cmd}", n[0]));
            }
            Ok(At { exec: n[0] as u32, list, cmd })
        };
        let (from, to) = (at(a)?, at(b)?);
        if to < from {
            return Err(format!("{s}: the range ends before it starts"));
        }
        let last = lists_of(frame, to.exec).expect("checked");
        let to_is_end = to.list + 1 == last.len() || last[to.list + 1..].iter().all(Vec::is_empty);
        Ok(Range { from, to, to_is_end: to_is_end && to.cmd + 1 == last[to.list].len() })
    }

    pub fn text(&self) -> String {
        format!("{}..{}", self.from, self.to)
    }

    /// The commands of execution `exec`'s lists inside the range (every list kept, emptied where
    /// it lies outside, so list indices stay the capture's).
    pub fn trim(&self, exec: u32, lists: &[Vec<CmdRec>]) -> Vec<Vec<CmdRec>> {
        lists
            .iter()
            .enumerate()
            .map(|(li, l)| {
                l.iter()
                    .enumerate()
                    .filter(|(ci, _)| {
                        let at = At { exec, list: li, cmd: *ci };
                        self.from <= at && at <= self.to
                    })
                    .map(|(_, c)| c.clone())
                    .collect()
            })
            .collect()
    }

    /// The commands of the range's first execution before it.
    pub fn before(&self, lists: &[Vec<CmdRec>]) -> Vec<Vec<CmdRec>> {
        lists
            .iter()
            .enumerate()
            .map(|(li, l)| l.iter().enumerate().filter(|(ci, _)| (li, *ci) < (self.from.list, self.from.cmd)).map(|(_, c)| c.clone()).collect())
            .collect()
    }

    /// Every command of the range, with its place.
    pub fn commands<'a>(&self, frame: &'a FrameFile) -> Vec<(At, &'a CmdRec)> {
        let mut out = Vec::new();
        for e in &frame.events {
            let Event::Execute { index, lists, .. } = e else { continue };
            if *index < self.from.exec || *index > self.to.exec {
                continue;
            }
            for (li, l) in lists.iter().enumerate() {
                for (ci, c) in l.iter().enumerate() {
                    let at = At { exec: *index, list: li, cmd: ci };
                    if self.from <= at && at <= self.to {
                        out.push((at, c));
                    }
                }
            }
        }
        out
    }
}

/// Everything of the replay a cut reads.
pub struct Frame<'a> {
    pub dir: &'a Path,
    pub frame: &'a FrameFile,
    pub manifest: &'a HashMap<String, String>,
    pub containers: &'a HashMap<[u8; 32], Vec<u8>>,
    pub pipes: &'a [Pipe<Metal>],
    pub heap_alias: &'a HashMap<u64, u64>,
    pub unplaced_heaps: &'a std::collections::HashSet<u64>,
    pub aliases: &'a HashMap<u64, u64>,
    pub pre: &'a super::replay::Deltas,
    pub post: &'a super::replay::Deltas,
    pub heap_bytes: &'a HashMap<u32, Vec<(u64, Vec<u8>)>>,
    /// Pool id to (host base, length).
    pub bases: &'a HashMap<u64, (usize, usize)>,
}

/// A cut in progress.
pub struct Cut {
    pub range: Range,
    pub dir: PathBuf,
    started: Option<Started>,
}

struct Started {
    /// The full replay's digests of the snapshot's textures after each execution of the range.
    digests: Vec<(u32, Vec<(u64, u8, u128)>)>,
    bulk: std::io::BufWriter<std::fs::File>,
    pages: HashMap<(u64, u64), u128>,
    textures: BTreeMap<u64, u128>,
    rows: Vec<String>,
    frame: FrameFile,
    manifest: Vec<String>,
    began: std::time::Instant,
    bytes: u64,
}

/// A pool page of title memory, read in this process.
fn page_at(bases: &HashMap<u64, (usize, usize)>, pool: u64, off: u64) -> Option<&'static [u8]> {
    let &(base, len) = bases.get(&pool)?;
    if off as usize + PAGE > len {
        return None;
    }
    // SAFETY: inside the pool's own mapping, which lives as long as the replay.
    Some(unsafe { std::slice::from_raw_parts((base + off as usize) as *const u8, PAGE) })
}

fn digest(b: &[u8]) -> u128 {
    crate::native::digest::digest(b).0
}

/// A texture's records as the capture writes them (every mip and slice, a depth texture's
/// stencil plane as `S8Plane`): (header, bytes).
pub(super) fn texture_records(t: &mut MetalTitle, key: u64, phase: u8) -> Vec<(Vec<u8>, Vec<u8>)> {
    let Some(tex) = t.texture_of(key as usize) else { return Vec::new() };
    let Some(desc) = t.textures.get(&(key as usize)).and_then(|x| x.info().desc()) else { return Vec::new() };
    let mut planes: Vec<(Format, (u32, u32, [u32; 3], u64, Vec<u8>))> = super::read_back(&t.host.backend, &tex, &desc).into_iter().map(|r| (desc.format, r)).collect();
    if desc.format == Format::D32FloatS8
        && let Some(plane) = t.host.backend.stencil_plane(&tex)
    {
        planes.extend(super::read_back(&t.host.backend, &plane, &TextureDesc { format: Format::S8Plane, ..desc }).into_iter().map(|r| (Format::S8Plane, r)));
    }
    planes
        .into_iter()
        .map(|(format, (mip, slice, dims, row, bytes))| {
            let mut head = Vec::new();
            phase.put(&mut head);
            key.put(&mut head);
            [mip, slice].put(&mut head);
            dims.put(&mut head);
            format.put(&mut head);
            row.put(&mut head);
            (head, bytes)
        })
        .collect()
}

/// The first mip of a texture's records, every slice (a 3D texture's depth, an array's layers)
/// one under the other: (format, width, rows, row bytes, bytes, size as text).
pub(super) fn first_mip(records: &[(super::replay::TexHead, Vec<u8>)]) -> Option<(Format, u32, u32, u64, Vec<u8>, String)> {
    let mut first: Vec<&(super::replay::TexHead, Vec<u8>)> = records.iter().filter(|(h, _)| h.mip == 0 && h.format != Format::S8Plane).collect();
    first.sort_by_key(|(h, _)| h.slice);
    let (h0, _) = first.first()?;
    let bytes: Vec<u8> = first.iter().flat_map(|(_, b)| b.iter().copied()).collect();
    let rows = (bytes.len() as u64 / h0.row.max(1)) as u32;
    let size = match (h0.dims[2], first.len()) {
        (d, 1) if d > 1 => format!("{}x{}x{d}", h0.dims[0], h0.dims[1]),
        (_, n) if n > 1 => format!("{}x{}x{n}", h0.dims[0], h0.dims[1]),
        _ => format!("{}x{}", h0.dims[0], h0.dims[1]),
    };
    Some((h0.format, h0.dims[0], rows, h0.row, bytes, size))
}

/// A `target` row of `result.tsv` (the columns `compare`, `noise` and `watch` read) for a
/// texture's first mip, with whether it equals `reference` and the share of texels apart, and
/// its picture.
pub(super) fn target_row(key: u64, records: &[(super::replay::TexHead, Vec<u8>)], reference: Option<&[u8]>, presented: u64) -> Option<(String, Option<(u32, u32, Vec<u8>)>)> {
    let (format, w, rows, row, bytes, size) = first_mip(records)?;
    let s = super::replay::stats(format, &bytes);
    let (equal, diff) = match reference {
        Some(r) if r.len() == bytes.len() => ((r == bytes.as_slice()).to_string(), format!("{:.6}", super::replay::differing(format, r, &bytes))),
        Some(_) => ("size_differs".to_owned(), String::new()),
        None => ("reference".to_owned(), String::new()),
    };
    let sig = super::replay::signature(format, &bytes, w as usize, rows as usize, row as usize);
    let png = super::replay::to_rgba8(format, &bytes, w as usize, rows as usize, row as usize).map(|p| (w, rows, p));
    let line = [
        "target".to_owned(),
        format!("{key:#x}"),
        format!("{format:?}"),
        size,
        blake3::hash(&bytes).to_hex()[..16].to_owned(),
        format!("{:.4}", s.0),
        format!("{:.4}", s.1),
        equal,
        diff,
        if key == presented { "presented".into() } else { String::new() },
        sig,
    ]
    .join("\t");
    Some((line, png))
}

impl Cut {
    pub fn new(range: Range, dir: PathBuf) -> Cut {
        Cut { range, dir, started: None }
    }

    /// At the range's first command (the commands before it ran): takes the state the range
    /// reads into the snapshot.
    pub fn begin(&mut self, t: &mut MetalTitle, f: &Frame) -> Result<(), String> {
        let began = std::time::Instant::now();
        let range = self.range.clone();
        let cmds = range.commands(f.frame);
        let table = t.host.memory().clone();
        let mut rows: Vec<String> = Vec::new();

        // Registered buffers by start: what a root view or a pointer reaches.
        let mut buffers: BTreeMap<u64, u64> = BTreeMap::new();
        for (_, r) in t.host.registered().1 {
            if let Some((a, l)) = r {
                let e = buffers.entry(a).or_insert(0);
                *e = (*e).max(l);
            }
        }
        // The mappings by title address: an address in no registered buffer (a placed buffer, an
        // upload ring) reaches as far as title memory runs on from it, capped.
        let maps = table.mappings().1;
        let mapped_run = |a: u64, cap: u64| -> u64 {
            let mut i = maps.partition_point(|m| (m.0 + m.1) as u64 <= a);
            let mut end = a;
            while i < maps.len() && maps[i].0 as u64 <= end && end - a < cap {
                end = end.max((maps[i].0 + maps[i].1) as u64);
                i += 1;
            }
            (end - a).min(cap)
        };
        let extent = |a: u64, cap: u64| -> (u64, bool) {
            match buffers.range(..=a).next_back() {
                Some((&s, &l)) if a < s + l => ((s + l - a).min(cap), true),
                _ => (mapped_run(a, cap), false),
            }
        };

        // Programs of each pipeline used: whether one indexes the resource heap, and the
        // entries each table slot reads.
        struct Reads {
            heap: bool,
            tables: HashMap<usize, u64>,
        }
        let program_reads = |pipe: u32| -> Reads {
            let mut r = Reads { heap: false, tables: HashMap::new() };
            let Some(p) = f.frame.pipes.get(pipe as usize) else {
                r.heap = true;
                return r;
            };
            for s in &p.stages {
                let Some(c) = f.containers.get(&s.blake3) else {
                    r.heap = true;
                    continue;
                };
                let Ok(prog) = victory_gfx10_interp::container_program(c) else {
                    r.heap = true;
                    continue;
                };
                // A program that indexes the heap itself says so in its root layout.
                if prog.layout.iter().any(|l| l.root == victory_shader::native::RootType::ResourceHeap) {
                    r.heap = true;
                }
                for u in &prog.used {
                    use victory_shader::native::RootType;
                    match u.root {
                        RootType::ResourceHeap => r.heap = true,
                        RootType::Table => {
                            let e = r.tables.entry(usize::from(u.slot)).or_insert(0);
                            *e = (*e).max(u64::from(u.table_offset_dwords / 8) + 1);
                        }
                        _ => {}
                    }
                }
            }
            r
        };
        let mut reads: HashMap<u32, Reads> = HashMap::new();
        for (_, c) in &cmds {
            if let CmdRec::Dispatch { pipe, .. } | CmdRec::Draw { pipe, .. } = c {
                reads.entry(*pipe).or_insert_with(|| program_reads(*pipe));
            }
        }

        let alias = |h: u64| f.heap_alias.get(&h).copied().unwrap_or(h);
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut keys: BTreeSet<u64> = BTreeSet::new();
        let mut spans: BTreeSet<(u64, u64, u64)> = BTreeSet::new();
        let mut whole: BTreeSet<u64> = BTreeSet::new();
        let mut used_pipes: BTreeSet<u32> = BTreeSet::new();
        let mut memory_spans: BTreeSet<(u64, u64, u64)> = BTreeSet::new();
        // `VICTORY_CUT_HEAP=whole`: every entry of the heap for a program that indexes it (exact,
        // GBs); by default only the entries whose index appears in what the command binds.
        let whole_heaps = std::env::var("VICTORY_CUT_HEAP").is_ok_and(|v| v == "whole");
        let mut indexed: Vec<(u64, Vec<Option<RootRec>>)> = Vec::new();
        let (mut root_views, mut root_unknown, mut pointers) = (0u64, 0u64, 0u64);
        // Buffers of the pipelines that find title memory through the page table: the
        // addresses such a shader loads are in them (scanned below).
        let mut scan: BTreeSet<u64> = BTreeSet::new();
        let mut memory_pipes = 0u64;
        let tex = |r: &TexRef, keys: &mut BTreeSet<u64>| {
            if r.key != 0 {
                keys.insert(r.key);
            }
        };
        for (_, c) in &cmds {
            let (pipe, root, heaps) = match c {
                CmdRec::Dispatch { pipe, root, heaps, indirect, count, .. } => {
                    if let Some(a) = indirect {
                        ranges.push((*a, 64));
                    }
                    if let Some((a, _)) = count {
                        ranges.push((*a, 4));
                    }
                    (*pipe, root, heaps)
                }
                CmdRec::Draw { pipe, root, heaps, color, depth, vertex, index, indirect, count, .. } => {
                    color.iter().for_each(|r| tex(r, &mut keys));
                    if let Some(d) = depth {
                        tex(d, &mut keys);
                    }
                    for (_, a) in vertex {
                        if *a != 0 {
                            ranges.push((*a, extent(*a, MAX_RANGE).0));
                        }
                    }
                    if let Some((a, _)) = index
                        && *a != 0
                    {
                        ranges.push((*a, extent(*a, MAX_RANGE).0));
                    }
                    if let Some(a) = indirect {
                        ranges.push((*a, 4096));
                    }
                    if let Some((a, _)) = count {
                        ranges.push((*a, 4));
                    }
                    (*pipe, root, heaps)
                }
                CmdRec::Copy { dst, src, len } => {
                    ranges.push((*dst, *len));
                    ranges.push((*src, *len));
                    continue;
                }
                CmdRec::Fill { dst, len, .. } | CmdRec::ClearBuffer { dst, len, .. } => {
                    ranges.push((*dst, *len));
                    continue;
                }
                CmdRec::CopyTexture { src, dst, .. } => {
                    tex(src, &mut keys);
                    tex(dst, &mut keys);
                    continue;
                }
                CmdRec::CopyBufferToTexture { src, len, dst, .. } => {
                    ranges.push((*src, *len));
                    tex(dst, &mut keys);
                    continue;
                }
                CmdRec::CopyTextureToBuffer { src, dst, len, .. } => {
                    tex(src, &mut keys);
                    ranges.push((*dst, *len));
                    continue;
                }
                CmdRec::Clear { color, depth, .. } => {
                    if let Some((r, _)) = color {
                        tex(r, &mut keys);
                    }
                    if let Some((r, ..)) = depth {
                        tex(r, &mut keys);
                    }
                    continue;
                }
                CmdRec::ClearTexture { texture, .. } => {
                    tex(texture, &mut keys);
                    continue;
                }
                CmdRec::Refused { .. } => continue,
            };
            used_pipes.insert(pipe);
            memory_pipes += u64::from(f.frame.pipes.get(pipe as usize).is_none_or(|p| p.memory));
            let memory = f.frame.pipes.get(pipe as usize).is_none_or(|p| p.memory);
            let r = &reads[&pipe];
            if r.heap
                && let Some(h) = heaps.0
            {
                if whole_heaps {
                    whole.insert(alias(h));
                } else {
                    indexed.push((alias(h), root.clone()));
                }
            }
            let tables = r.tables.clone();
            for (slot, rr) in root.iter().enumerate() {
                match rr {
                    None => {}
                    Some(RootRec::Table(h, i)) => {
                        // A slot no program reads by table is still taken 64 entries deep.
                        let n = tables.get(&slot).copied().unwrap_or(64);
                        spans.insert((alias(*h), *i, n));
                        if memory {
                            memory_spans.insert((alias(*h), *i, n));
                        }
                    }
                    Some(RootRec::View(a)) => {
                        if memory {
                            scan.insert(*a);
                        }
                        let (n, known) = extent(*a, MAX_RANGE);
                        root_views += 1;
                        root_unknown += u64::from(!known);
                        ranges.push((*a, n));
                    }
                    Some(RootRec::Constants(c)) => {
                        for w in c.windows(2) {
                            let a = u64::from(w[0]) | u64::from(w[1]) << 32;
                            if a < 1 << 16 || a & 3 != 0 {
                                continue;
                            }
                            let (n, _) = extent(a, POINTER_RANGE);
                            if n > 0 {
                                pointers += 1;
                                ranges.push((a, n));
                            }
                        }
                    }
                }
            }
        }

        // The heap entries the range can reach: its tables' spans, and whole heaps for the
        // programs that index the heap.
        let heaps = t.host.heap_list();
        let mut entries = 0u64;
        let mut entry_buffers = 0u64;
        let mut visit = |start: u64, from: u64, n: u64, ranges: &mut Vec<(u64, u64)>, keys: &mut BTreeSet<u64>| {
            let Some(h) = heaps.iter().find(|h| h.start == start) else { return };
            if h.kind != HeapKind::Resource {
                return;
            }
            let step = crate::native::host::NativeHost::<Metal>::step(HeapKind::Resource);
            for i in from..(from + n).min(h.count as u64) {
                let Some(view) = crate::descriptor::view(h.start + i * step) else { continue };
                entries += 1;
                match t.host.decode_view(&view) {
                    Some(crate::native::descriptors::Decoded::Buffer { addr, size, .. }) if addr != 0 && size > 0 => {
                        entry_buffers += 1;
                        ranges.push((addr, u64::from(size).min(MAX_RANGE)));
                    }
                    Some(crate::native::descriptors::Decoded::Image { resource, .. }) => {
                        keys.insert(resource as u64);
                    }
                    _ => {}
                }
            }
        };
        for &h in &whole {
            let count = heaps.iter().find(|x| x.start == h).map_or(0, |x| x.count as u64);
            visit(h, 0, count, &mut ranges, &mut keys);
        }
        for &(h, i, n) in &spans {
            if !whole.contains(&h) {
                visit(h, i, n, &mut ranges, &mut keys);
            }
        }
        // Views the title writes during the range.
        let mut in_range = false;
        for e in &f.frame.events {
            match e {
                Event::Execute { index, .. } => {
                    in_range = *index >= range.from.exec && *index <= range.to.exec;
                    if *index > range.to.exec {
                        break;
                    }
                }
                Event::Views { added } if in_range => {
                    for (_, _, v) in added {
                        match v {
                            ViewRec::Shader(r, _) => {
                                keys.insert(*r);
                            }
                            ViewRec::Unordered(r, c, _) => {
                                keys.insert(*r);
                                keys.insert(*c);
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        // Heap indices: the 32-bit words of a heap-indexing command's root constants and of the
        // first 4 KiB of the buffers it binds (root views, its tables' buffer entries) that are
        // below the heap's entry count; each such entry is taken.
        let mut index_words = 0u64;
        {
            let step = crate::native::host::NativeHost::<Metal>::step(HeapKind::Resource);
            let mut wanted: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
            let mut read_words = |a: u64, out: &mut Vec<u32>| {
                let mut b = vec![0u8; 4096];
                if table.read(a as usize, &mut b).holes.is_empty() {
                    out.extend(b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("4"))));
                }
            };
            for (heap, root) in &indexed {
                let Some(h) = heaps.iter().find(|x| x.start == *heap) else { continue };
                let mut words: Vec<u32> = Vec::new();
                for r in root.iter().flatten() {
                    match r {
                        RootRec::Constants(c) => words.extend_from_slice(c),
                        RootRec::View(a) => read_words(*a, &mut words),
                        RootRec::Table(th, i) => {
                            let Some(tt) = heaps.iter().find(|x| x.start == alias(*th)) else { continue };
                            for k in *i..(*i + 64).min(tt.count as u64) {
                                if let Some(v) = crate::descriptor::view(tt.start + k * step)
                                    && let Some(crate::native::descriptors::Decoded::Buffer { addr, .. }) = t.host.decode_view(&v)
                                    && addr != 0
                                {
                                    read_words(addr, &mut words);
                                }
                            }
                        }
                    }
                }
                let e = wanted.entry(*heap).or_default();
                for w in words {
                    if u64::from(w) < h.count as u64 {
                        e.insert(u64::from(w));
                    }
                }
            }
            for (heap, list) in wanted {
                index_words += list.len() as u64;
                for i in list {
                    visit(heap, i, 1, &mut ranges, &mut keys);
                }
            }
        }
        // Pointers one level down: 64-bit values in the first 4 KiB of the buffers the
        // page-table shaders bind that land in mapped title memory.
        for &(start, from, n) in &memory_spans {
            let Some(h) = heaps.iter().find(|h| h.start == start && h.kind == HeapKind::Resource) else { continue };
            let step = crate::native::host::NativeHost::<Metal>::step(HeapKind::Resource);
            for i in from..(from + n).min(h.count as u64) {
                if let Some(v) = crate::descriptor::view(h.start + i * step)
                    && let Some(crate::native::descriptors::Decoded::Buffer { addr, .. }) = t.host.decode_view(&v)
                    && addr != 0
                {
                    scan.insert(addr);
                }
            }
        }
        let mut loaded = 0u64;
        for &a in &scan {
            let mut b = vec![0u8; 4096];
            if !table.read(a as usize, &mut b).holes.is_empty() {
                continue;
            }
            for w in b.chunks_exact(8) {
                let v = u64::from_le_bytes(w.try_into().expect("8"));
                if v < 1 << 20 || v & 3 != 0 || v >> 48 != 0 {
                    continue;
                }
                let n = mapped_run(v, POINTER_RANGE);
                if n > 0 {
                    loaded += 1;
                    ranges.push((v, n));
                }
            }
        }
        // The records the CPU writes into the heaps before each later execution of the range
        // (ring slots the later draws' tables point at, still holding older records now).
        let mut later_records = 0u64;
        {
            let step = crate::native::host::NativeHost::<Metal>::step(HeapKind::Resource);
            let mut records: Vec<[u32; 3]> = Vec::new();
            // Pool ranges of each resource heap: (pool, pool offset, title start, bytes).
            let mut heap_pool: Vec<(u64, u64, u64, u64, u64)> = Vec::new();
            for h in heaps.iter().filter(|h| h.kind == HeapKind::Resource) {
                let (start, end) = (h.start, h.start + h.count as u64 * step);
                let mut i = maps.partition_point(|m| (m.0 + m.1) as u64 <= start);
                while i < maps.len() && (maps[i].0 as u64) < end {
                    let (at, len) = (maps[i].0 as u64, maps[i].1 as u64);
                    let (s0, s1) = (start.max(at), end.min(at + len));
                    if s0 < s1 {
                        heap_pool.push((maps[i].2.id as u64, maps[i].3 as u64 + (s0 - at), s0, s1 - s0, start));
                    }
                    i += 1;
                }
            }
            let back: HashMap<u64, u64> = f.heap_alias.iter().map(|(c, l)| (*c, *l)).collect();
            for exec in range.from.exec + 1..=range.to.exec {
                for (pool, o, b) in f.pre.get(&exec).into_iter().flatten() {
                    let Some(b) = b else { continue };
                    for &(hp, ho, hs, hn, h0) in &heap_pool {
                        if hp != *pool || ho + hn <= *o || *o + PAGE as u64 <= ho {
                            continue;
                        }
                        // The page's bytes over the heap: title address of each, records aligned
                        // on the heap's start.
                        let (p0, p1) = ((*o).max(ho), (*o + PAGE as u64).min(ho + hn));
                        let t0 = hs + (p0 - ho);
                        let mut r = t0 + (step - (t0 - h0) % step) % step;
                        while r + 12 <= hs + (p1 - ho) {
                            let at = (p0 - *o + (r - t0)) as usize;
                            let w = |k: usize| u32::from_le_bytes(b[at + 4 * k..at + 4 * k + 4].try_into().expect("4"));
                            records.push([w(0), w(1), w(2)]);
                            r += step;
                        }
                    }
                }
                for (start, b) in f.heap_bytes.get(&exec).into_iter().flatten() {
                    let _ = back.get(start);
                    for rec in b.chunks_exact(step as usize) {
                        let w = |k: usize| u32::from_le_bytes(rec[4 * k..4 * k + 4].try_into().expect("4"));
                        records.push([w(0), w(1), w(2)]);
                    }
                }
            }
            records.sort_unstable();
            records.dedup();
            for v in crate::descriptor::views_of(&records).into_iter().flatten() {
                later_records += 1;
                match t.host.decode_view(&v) {
                    Some(crate::native::descriptors::Decoded::Buffer { addr, size, .. }) if addr != 0 && size > 0 => ranges.push((addr, u64::from(size).min(MAX_RANGE))),
                    Some(crate::native::descriptors::Decoded::Image { resource, .. }) => {
                        keys.insert(resource as u64);
                    }
                    _ => {}
                }
            }
        }
        // A view of another's texture needs its writer.
        let mut more: Vec<u64> = keys.iter().filter_map(|k| f.aliases.get(k).copied()).collect();
        while let Some(w) = more.pop() {
            if keys.insert(w)
                && let Some(x) = f.aliases.get(&w)
            {
                more.push(*x);
            }
        }
        keys.retain(|k| t.textures.contains_key(&(*k as usize)));

        // Title ranges to pool pages; and the pages the capture's GPU changed in the range (what
        // it writes, whose start the play needs as well).
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, n) in ranges {
            let e = a.saturating_add(n.max(1));
            match merged.last_mut() {
                Some(l) if l.1 >= a => l.1 = l.1.max(e),
                _ => merged.push((a, e)),
            }
        }
        let mut pages: BTreeSet<(u64, u64)> = BTreeSet::new();
        let (mut title_bytes, mut covered) = (0u64, 0u64);
        // The ranges against the mappings (both sorted by title address), walked once.
        let mut m = 0;
        for (a, e) in &merged {
            title_bytes += e - a;
            while m < maps.len() && (maps[m].0 + maps[m].1) as u64 <= *a {
                m += 1;
            }
            let mut k = m;
            while k < maps.len() && (maps[k].0 as u64) < *e {
                let (at, len, pool, offset) = (maps[k].0 as u64, maps[k].1 as u64, &maps[k].2, maps[k].3 as u64);
                let (s0, s1) = ((*a).max(at), (*e).min(at + len));
                if s0 < s1 {
                    covered += s1 - s0;
                    let (p0, p1) = (offset + (s0 - at), offset + (s1 - at));
                    let mut p = p0 & !(PAGE as u64 - 1);
                    while p < p1 {
                        pages.insert((pool.id as u64, p));
                        p += PAGE as u64;
                    }
                }
                k += 1;
            }
        }
        let unresolved = title_bytes - covered;
        let read_pages = pages.len();
        let mut written = 0usize;
        for exec in range.from.exec..=range.to.exec {
            for (pool, o, _) in f.post.get(&exec).into_iter().flatten() {
                written += usize::from(pages.insert((*pool, *o)));
            }
        }

        // The snapshot: its folder, the bulk file, and its records.
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let file = std::fs::File::create(self.dir.join("bulk.bin")).map_err(|e| e.to_string())?;
        let mut bulk = std::io::BufWriter::with_capacity(16 << 20, file);
        bulk.write_all(&wire::BULK_MAGIC).map_err(|e| e.to_string())?;
        bulk.write_all(&wire::VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        let mut bytes = 12u64;
        let mut put = |bulk: &mut std::io::BufWriter<std::fs::File>, r: Vec<u8>| -> Result<(), String> {
            bytes += r.len() as u64;
            bulk.write_all(&r).map_err(|e| e.to_string())
        };
        // Pages packed on every core, written in order.
        let list: Vec<(u64, u64)> = pages.iter().copied().collect();
        let mut page_digests: HashMap<(u64, u64), u128> = HashMap::with_capacity(list.len());
        let (mut stored_pages, mut zero_pages) = (0u64, 0u64);
        let bases = f.bases;
        for chunk in list.chunks(4096) {
            let packed: Vec<Option<(u128, Option<Vec<u8>>)>> = std::thread::scope(|s| {
                let parts: Vec<_> = chunk
                    .chunks(chunk.len().div_ceil(super::pages::threads()).max(1))
                    .map(|part| {
                        s.spawn(move || {
                            part.iter()
                                .map(|&(pool, o)| {
                                    let b = page_at(bases, pool, o)?;
                                    let d = digest(b);
                                    let rec = (!b.iter().all(|&x| x == 0)).then(|| super::pages::page_record(Phase::Base, pool, o, 1, 1, 0, b));
                                    Some((d, rec))
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                parts.into_iter().flat_map(|p| p.join().unwrap_or_default()).collect()
            });
            for (&(pool, o), p) in chunk.iter().zip(packed) {
                let Some((d, rec)) = p else { continue };
                page_digests.insert((pool, o), d);
                match rec {
                    Some(r) => {
                        stored_pages += 1;
                        put(&mut bulk, r)?;
                    }
                    None => zero_pages += 1,
                }
            }
        }
        // The textures as the range finds them.
        let mut tex_digests: BTreeMap<u64, u128> = BTreeMap::new();
        let mut tex_bytes = 0u64;
        for &k in &keys {
            let recs = texture_records(t, k, 0);
            let mut all = Vec::new();
            for (head, b) in recs {
                all.extend_from_slice(&b);
                tex_bytes += b.len() as u64;
                put(&mut bulk, bulk_record(REC_TEXTURE, &head, &b))?;
            }
            tex_digests.insert(k, digest(&all));
        }
        // Their depth twins.
        for (depth, twin, desc, stencil, newer) in t.host.twin_list() {
            let Some(key) = t.textures.iter().find(|(_, x)| Arc::ptr_eq(&x.texture, &depth)).map(|(k, _)| *k as u64) else { continue };
            if !keys.contains(&key) {
                continue;
            }
            let s = TextureDesc { format: Format::R8Uint, ..desc };
            for (which, tex, d) in [(0u8, Some(twin), desc), (1u8, stencil, s)] {
                let Some(tex) = tex else { continue };
                for (_, _, dims, row, b) in super::read_back(&t.host.backend, &tex, &d) {
                    let mut head = Vec::new();
                    0u8.put(&mut head);
                    key.put(&mut head);
                    which.put(&mut head);
                    newer.put(&mut head);
                    dims.put(&mut head);
                    d.format.put(&mut head);
                    row.put(&mut head);
                    put(&mut bulk, bulk_record(REC_TWIN, &head, &b))?;
                }
            }
        }
        // Every heap's records as they stand, under the capture's address.
        let back: HashMap<u64, u64> = f.heap_alias.iter().map(|(c, l)| (*l, *c)).collect();
        let mut heap_bytes = 0u64;
        for h in &heaps {
            let step = crate::native::host::NativeHost::<Metal>::step(h.kind);
            let len = h.count * step as usize;
            let captured = back.get(&h.start).copied().unwrap_or(h.start);
            if f.unplaced_heaps.contains(&h.start) {
                continue;
            }
            // SAFETY: the heap's own memory in this process (owned or made by the replay).
            let b = unsafe { std::slice::from_raw_parts(h.start as *const u8, len) };
            let mut head = Vec::new();
            captured.put(&mut head);
            range.from.exec.put(&mut head);
            heap_bytes += len as u64;
            put(&mut bulk, bulk_record(REC_HEAP, &head, b))?;
        }
        // The CPU's writes before each later execution of the range, and the heaps' records
        // in no pool it gives them.
        let mut later = 0u64;
        for exec in range.from.exec + 1..=range.to.exec {
            for (pool, o, b) in f.pre.get(&exec).into_iter().flatten() {
                later += 1;
                let rec = match b {
                    Some(b) => super::pages::page_record(Phase::Pre(exec), *pool, *o, 1, 1, 0, b),
                    None => super::pages::page_record(Phase::Pre(exec), *pool, *o, 1, 1, 1, &[]),
                };
                put(&mut bulk, rec)?;
            }
            for (start, b) in f.heap_bytes.get(&exec).into_iter().flatten() {
                let mut head = Vec::new();
                start.put(&mut head);
                exec.put(&mut head);
                put(&mut bulk, bulk_record(REC_HEAP, &head, b))?;
            }
        }
        // The containers of the pipelines the range uses.
        let mut sent: BTreeSet<[u8; 32]> = BTreeSet::new();
        for &p in &used_pipes {
            for s in f.frame.pipes.get(p as usize).map(|p| p.stages.as_slice()).unwrap_or_default() {
                let Some(c) = f.containers.get(&s.blake3) else { continue };
                if sent.insert(s.blake3) {
                    let mut head = Vec::new();
                    s.blake3.put(&mut head);
                    s.stage.put(&mut head);
                    s.hash.put(&mut head);
                    put(&mut bulk, bulk_record(REC_CONTAINER, &head, c))?;
                }
            }
        }

        // The frame as the snapshot plays it.
        let mut events: Vec<Event> = Vec::new();
        let mut maps: BTreeSet<MapRec> = BTreeSet::new();
        let mut started = false;
        let mut range_added: BTreeSet<u64> = BTreeSet::new();
        for e in &f.frame.events {
            if !started {
                match e {
                    Event::Execute { index, .. } if *index >= range.from.exec => {
                        started = true;
                        // The mappings as they stand at the range's start, in one event before it: only
                        // those that hold a page the snapshot has (the rest is memory it does not
                        // take; making 115,000 mappings again took most of a play's minute).
                        let all = maps.len();
                        let kept: Vec<MapRec> = maps
                            .iter()
                            .copied()
                            .filter(|m| {
                                let lo = m.offset & !(PAGE as u64 - 1);
                                pages.range((m.pool, lo)..(m.pool, m.offset + m.len)).next().is_some()
                            })
                            .collect();
                        rows.push(format!("snapshot\tmappings\tkept {} of {all}", kept.len()));
                        events.insert(0, Event::Mappings { added: kept, removed: Vec::new() });
                    }
                    Event::Execute { .. } | Event::Digests { .. } => continue,
                    Event::Mappings { added, removed } => {
                        for m in removed {
                            maps.remove(m);
                        }
                        maps.extend(added.iter().copied());
                        continue;
                    }
                    Event::Textures { added, removed } => {
                        let added: Vec<TexRec> = added.iter().filter(|r| keys.contains(&r.key)).cloned().collect();
                        let removed: Vec<u64> = removed.iter().copied().filter(|k| keys.contains(k)).collect();
                        if !added.is_empty() || !removed.is_empty() {
                            events.push(Event::Textures { added, removed });
                        }
                        continue;
                    }
                    Event::Aliases { pairs } => {
                        events.push(Event::Aliases { pairs: pairs.iter().copied().filter(|(v, _)| keys.contains(v)).collect() });
                        continue;
                    }
                    other => {
                        events.push(other.clone());
                        continue;
                    }
                }
            }
            match e {
                Event::Execute { index, .. } if *index > range.to.exec => break,
                Event::Execute { index, queue, lists, signals, completed, gpu_ms } => events.push(Event::Execute { index: *index, queue: *queue, lists: range.trim(*index, lists), signals: signals.clone(), completed: *completed, gpu_ms: *gpu_ms }),
                Event::Digests { index, .. } if *index == range.to.exec && !range.to_is_end => {}
                Event::Textures { added, .. } => {
                    range_added.extend(added.iter().map(|r| r.key));
                    events.push(e.clone());
                }
                other => events.push(other.clone()),
            }
        }
        let pipes: Vec<PipeRec> = f
            .frame
            .pipes
            .iter()
            .enumerate()
            .map(|(i, p)| if used_pipes.contains(&(i as u32)) { p.clone() } else { PipeRec { title: 0, stages: Vec::new(), graphics: None, kind: "unused".into(), ..p.clone() } })
            .collect();
        let frame = FrameFile { events, pipes, records: Vec::new(), ..f.frame.clone() };
        let _ = range_added;

        rows.push(format!("snapshot\trange\t{}", range.text()));
        rows.push(format!("snapshot\tcommands\t{}\tpipelines {}", cmds.len(), used_pipes.len()));
        rows.push(format!("snapshot\theap_entries\t{entries}\tbuffers {entry_buffers}\twhole heaps {}\ttable spans {}", whole.len(), spans.len()));
        rows.push(format!("snapshot\theap_indexed\tcommands {}\tentries by index {index_words}\twhole {whole_heaps}", indexed.len()));
        rows.push(format!("snapshot\tpage_table\tcommands {memory_pipes}\tbuffers scanned {}\tpointers loaded {loaded}", scan.len()));
        rows.push(format!("snapshot\tlater_records\t{later_records}\tviews the CPU writes into the heaps before later executions of the range"));
        rows.push(format!("snapshot\troot_views\t{root_views}\tno registered buffer {root_unknown}\tpointers in constants {pointers}"));
        rows.push(format!("snapshot\ttitle_ranges\t{}\t{} MiB\tunresolved {} MiB", merged.len(), title_bytes >> 20, unresolved >> 20));
        rows.push(format!("snapshot\tpages\t{}\tread {read_pages}\twritten in the capture only {written}\tstored {stored_pages}\tzero {zero_pages}\t{} MiB", pages.len(), (pages.len() * PAGE) >> 20));
        rows.push(format!("snapshot\ttextures\t{}\t{} MiB", keys.len(), tex_bytes >> 20));
        rows.push(format!("snapshot\theaps\t{}\t{} MiB\tlater pre pages {later}", heaps.len(), heap_bytes >> 20));
        let mut manifest: Vec<String> = Vec::new();
        for k in ["format", "version", "commit", "translator", "console", "switches", "present", "world_frame"] {
            if let Some(v) = f.manifest.get(k) {
                manifest.push(format!("{k} = {v}"));
            }
        }
        manifest.push(format!("capture = {}", f.dir.display()));
        manifest.push(format!("snapshot = {}", range.text()));
        for r in &rows {
            eprintln!("cut: {}", r.replace('\t', " "));
        }
        self.started = Some(Started { digests: Vec::new(), bulk, pages: page_digests, textures: tex_digests, rows, frame, manifest, began, bytes });
        Ok(())
    }

    /// After each execution of the range ran in the full replay: the digests of the snapshot's
    /// textures (as `Event::Digests` holds them), which replace the capture's in the snapshot,
    /// so a play's `--per-execution` names the first execution that leaves the full replay.
    pub fn after(&mut self, t: &mut MetalTitle, exec: u32) {
        let Some(s) = self.started.as_mut() else { return };
        let keys: BTreeSet<u64> = s.frame.events.iter().filter_map(|e| if let Event::Textures { added, .. } = e { Some(added.iter().map(|r| r.key).collect::<Vec<_>>()) } else { None }).flatten().collect();
        let mut out = Vec::new();
        for k in keys {
            if !t.textures.contains_key(&(k as usize)) {
                continue;
            }
            let all: Vec<u8> = texture_records(t, k, 1).into_iter().flat_map(|(_, b)| b).collect();
            out.push((k, 0u8, digest(&all)));
        }
        s.digests.push((exec, out));
    }

    /// After the range's last command ran in the full replay: what it wrote, as the reference,
    /// and the snapshot written out. Returns the summary.
    pub fn end(&mut self, t: &mut MetalTitle, f: &Frame) -> Result<String, String> {
        let s = self.started.as_mut().ok_or("the cut never began")?;
        let ran = s.began.elapsed().as_secs_f64();
        let mut bytes = s.bytes;
        let mut put = |bulk: &mut std::io::BufWriter<std::fs::File>, r: Vec<u8>| -> Result<(), String> {
            bytes += r.len() as u64;
            bulk.write_all(&r).map_err(|e| e.to_string())
        };
        // Textures: the selected ones whose contents changed, and those the range made.
        let mut reference: Vec<String> = Vec::new();
        let mut pngs: Vec<(PathBuf, u32, u32, Vec<u8>)> = Vec::new();
        let made: BTreeSet<u64> = s.frame.events.iter().filter_map(|e| if let Event::Textures { added, .. } = e { Some(added.iter().map(|r| r.key).collect::<Vec<_>>()) } else { None }).flatten().collect();
        let mut written_tex = 0;
        for k in made {
            if !t.textures.contains_key(&(k as usize)) {
                continue;
            }
            let recs = texture_records(t, k, 1);
            let all: Vec<u8> = recs.iter().flat_map(|(_, b)| b.iter().copied()).collect();
            if s.textures.get(&k) == Some(&digest(&all)) {
                continue;
            }
            written_tex += 1;
            let heads: Vec<(super::replay::TexHead, Vec<u8>)> = recs.iter().filter_map(|(h, b)| super::replay::tex_head(h).ok().map(|h| (h, b.clone()))).collect();
            if let Some((row, png)) = target_row(k, &heads, None, f.frame.presented) {
                if let Some((w, h, p)) = png {
                    let name = row.split('\t').nth(2).unwrap_or("").to_owned();
                    pngs.push((self.dir.join(format!("t{k:x}_{name}.reference.png")), w, h, p));
                }
                reference.push(row);
            }
            for (head, b) in recs {
                put(&mut s.bulk, bulk_record(REC_TEXTURE, &head, &b))?;
            }
        }
        // Pages that changed.
        let mut changed: Vec<(u64, u64)> = s.pages.iter().filter(|((pool, o), d)| page_at(f.bases, *pool, *o).is_some_and(|b| digest(b) != **d)).map(|(k, _)| *k).collect();
        changed.sort_unstable();
        for &(pool, o) in &changed {
            let b = page_at(f.bases, pool, o).expect("read above");
            let rec = if b.iter().all(|&x| x == 0) { super::pages::page_record(Phase::End, pool, o, 1, 1, 1, &[]) } else { super::pages::page_record(Phase::End, pool, o, 1, 1, 0, b) };
            put(&mut s.bulk, rec)?;
        }
        for r in buffer_rows(&changed, |p, o| page_at(f.bases, p, o).map(<[u8]>::to_vec), None) {
            reference.push(r);
        }
        s.bulk.flush().map_err(|e| e.to_string())?;
        // The capture's digests give way to the full replay's (its executions inside the range).
        let ours = std::mem::take(&mut s.digests);
        s.frame.events.retain(|e| !matches!(e, Event::Digests { .. }));
        for (exec, textures) in ours {
            let at = s.frame.events.iter().position(|e| matches!(e, Event::Execute { index, .. } if *index == exec)).map_or(s.frame.events.len(), |i| i + 1);
            s.frame.events.insert(at, Event::Digests { index: exec, textures });
        }
        super::replay::write_pngs(&mut pngs);
        std::fs::write(self.dir.join("frame.bin"), frame_bytes(&s.frame)).map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join("reference.tsv"), reference.join("\n") + "\n").map_err(|e| e.to_string())?;
        let mut manifest = s.manifest.clone();
        manifest.push(format!("reference_textures = {written_tex}"));
        manifest.push(format!("reference_pages = {}", changed.len()));
        manifest.push(format!("snapshot_mib = {}", bytes >> 20));
        manifest.push("complete = true".into());
        std::fs::write(self.dir.join("manifest.txt"), manifest.join("\n") + "\n").map_err(|e| e.to_string())?;
        let mut rows = s.rows.clone();
        rows.push(format!("snapshot\twritten\ttextures {written_tex}\tpages {}", changed.len()));
        rows.push(format!("snapshot\tsize_mib\t{}", bytes >> 20));
        rows.push(format!("snapshot\trange_seconds\t{ran:.2}"));
        std::fs::write(self.dir.join("cut.tsv"), rows.join("\n") + "\n").map_err(|e| e.to_string())?;
        Ok(format!("snapshot {} of {}: {} MiB, {written_tex} textures and {} pages written by the range", self.dir.display(), self.range.text(), bytes >> 20, changed.len()))
    }
}

/// `buffer` rows: each run of consecutive changed pages of one pool, with its digest, and (with
/// `against`, the reference's pages) how many of its pages equal the reference's.
pub(super) fn buffer_rows(pages: &[(u64, u64)], read: impl Fn(u64, u64) -> Option<Vec<u8>>, against: Option<&HashMap<(u64, u64), Option<Vec<u8>>>>) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let (pool, start) = pages[i];
        let mut j = i + 1;
        while j < pages.len() && pages[j].0 == pool && pages[j].1 == pages[j - 1].1 + PAGE as u64 {
            j += 1;
        }
        let mut h = blake3::Hasher::new();
        let (mut same, mut differ) = (0, 0);
        for &(p, o) in &pages[i..j] {
            let b = read(p, o).unwrap_or_default();
            h.update(&b);
            if let Some(r) = against.and_then(|a| a.get(&(p, o))) {
                let want = r.as_deref().unwrap_or(&[0u8; PAGE][..]);
                if b == want {
                    same += 1;
                } else {
                    differ += 1;
                }
            }
        }
        let cmp = if against.is_some() { format!("equal_pages {same}\tdiffer_pages {differ}") } else { "reference".into() };
        out.push(format!("buffer\tp{pool}:{start:#x}\t{}\t{}\t{cmp}", j - i, &h.finalize().to_hex()[..16]));
        i = j;
    }
    out
}
