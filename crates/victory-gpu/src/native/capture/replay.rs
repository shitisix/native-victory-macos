//! A captured frame run again without the title (`victory replay`), with this build's translator
//! and host: title memory made again at the title's addresses from `bulk.bin`, the views,
//! resources, textures and heaps from `frame.bin`'s events, pipelines made from the captured
//! containers through the host's own `glue::make_pipe`, and every execution of the frame run in
//! order, each waited for. What the CPU wrote while the GPU was idle before an execution is put
//! back before it; what the GPU wrote is the replay's own. The frame's GPU textures are then
//! read back, compared with the capture's baseline and written as PNG, with `result.tsv`.

use super::pages::{PAGE, PagesRead, Phase};
use super::rec::*;
use super::wire::{self, Wire};
use super::{REC_CONTAINER, REC_HEAP, REC_PAGES, REC_TEXTURE, REC_TEXTURE_MEMORY};
use crate::native::glue::{self, MetalTitle};
use crate::native::list::{Cmd, ComputePso, NativeList, Root, Targets};
use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
use crate::native::title::{Pipe, TargetFormats, Title, TitleList};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use victory_backend::backend::ComputeBackend;
use victory_backend::resources::{HeapKind, ResourceBackend, TextureDesc, ViewDesc};
use victory_metal::metal::Metal;
use victory_platform::mem::{PagePool, Protect};

type Tex = <Metal as ResourceBackend>::Texture;

/// `bulk.bin` read one record at a time.
pub struct BulkStream {
    file: std::io::BufReader<std::fs::File>,
}

impl BulkStream {
    pub fn open(path: &Path) -> Result<BulkStream, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut file = std::io::BufReader::with_capacity(16 << 20, f);
        let mut head = [0u8; 12];
        file.read_exact(&mut head).map_err(|e| e.to_string())?;
        if head[..8] != wire::BULK_MAGIC || u32::from_le_bytes(head[8..].try_into().expect("4")) != wire::VERSION {
            return Err("not a bulk file of this layout version".into());
        }
        Ok(BulkStream { file })
    }

    fn exact(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; n];
        self.file.read_exact(&mut v).map_err(|e| e.to_string())?;
        Ok(v)
    }

    /// The next record, `None` at the end.
    pub fn next_record(&mut self) -> Result<Option<super::BulkRecord>, String> {
        let Some((kind, head, packed)) = self.next_packed()? else { return Ok(None) };
        Ok(Some(super::BulkRecord { kind, head, raw: packed.unpack()? }))
    }

    /// The next record with its payload still packed (kept so until it is needed).
    pub fn next_packed(&mut self) -> Result<Option<(u8, Vec<u8>, Packed)>, String> {
        let mut kind = [0u8; 1];
        match self.file.read(&mut kind) {
            Ok(0) => return Ok(None),
            Ok(_) => {}
            Err(e) => return Err(e.to_string()),
        }
        let n = u32::from_le_bytes(self.exact(4)?.try_into().expect("4")) as usize;
        let head = self.exact(n)?;
        let method = self.exact(1)?[0];
        let raw_len = u64::from_le_bytes(self.exact(8)?.try_into().expect("8")) as usize;
        let stored_len = u64::from_le_bytes(self.exact(8)?.try_into().expect("8")) as usize;
        let stored = self.exact(stored_len)?;
        Ok(Some((kind[0], head, Packed { method, stored, raw_len })))
    }
}

/// A payload as `bulk.bin` stores it.
pub struct Packed {
    method: u8,
    pub stored: Vec<u8>,
    raw_len: usize,
}

impl Packed {
    pub fn unpack(&self) -> Result<Vec<u8>, String> {
        wire::unpack(self.method, &self.stored, self.raw_len).map_err(|e| e.to_string())
    }
}

/// Page delta lists by execution: `(pool, offset, bytes)`.
pub(super) type Deltas = HashMap<u32, Vec<(u64, u64, Option<Vec<u8>>)>>;

/// Unpacks a batch of page records on every core: the base written into the pools (by their
/// own mappings, `bases`), the deltas kept. Returns the base pages written.
fn flush_pages(batch: &mut Vec<(Vec<u8>, Packed)>, bases: &HashMap<u64, (usize, usize)>, pre: &mut Deltas, post: &mut Deltas, end: &mut Deltas) -> Result<u64, String> {
    let work = std::sync::Mutex::new(std::mem::take(batch).into_iter());
    let kept = std::sync::Mutex::new((Vec::new(), 0u64, None::<String>));
    let threads = victory_platform::cpu::parallelism().unwrap_or(8);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let Some((head, packed)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else { break };
                    let parsed = packed.unpack().and_then(|raw| PagesRead::parse(&head, &raw).map_err(|e| e.to_string()));
                    let p = match parsed {
                        Ok(p) => p,
                        Err(e) => {
                            kept.lock().unwrap_or_else(|e| e.into_inner()).2.get_or_insert(e);
                            continue;
                        }
                    };
                    if p.phase == Phase::Base {
                        let Some(&(base, len)) = bases.get(&p.pool) else { continue };
                        let mut n = 0;
                        for (o, b) in &p.pages {
                            if *o as usize + PAGE > len {
                                continue;
                            }
                            let at = (base + *o as usize) as *mut u8;
                            // SAFETY: inside the pool's own mapping; each base page is written once.
                            unsafe {
                                match b {
                                    Some(b) => std::ptr::copy_nonoverlapping(b.as_ptr(), at, PAGE),
                                    None => std::ptr::write_bytes(at, 0, PAGE),
                                }
                            }
                            n += 1;
                        }
                        kept.lock().unwrap_or_else(|e| e.into_inner()).1 += n;
                    } else {
                        kept.lock().unwrap_or_else(|e| e.into_inner()).0.push(p);
                    }
                }
            });
        }
    });
    let (deltas, n, error) = kept.into_inner().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = error {
        return Err(e);
    }
    for p in deltas {
        let into = match p.phase {
            Phase::Pre(n) => pre.entry(n).or_default(),
            Phase::Post(n) => post.entry(n).or_default(),
            // A snapshot's reference: what the range wrote in the full replay.
            Phase::End => end.entry(0).or_default(),
            _ => continue,
        };
        into.extend(p.pages.into_iter().map(|(o, b)| (p.pool, o, b)));
    }
    Ok(n)
}

/// A texture record's header: phase, key, mip, slice, size, format, row bytes.
pub(super) struct TexHead {
    pub phase: u8,
    pub key: u64,
    pub mip: u32,
    pub slice: u32,
    pub dims: [u32; 3],
    pub format: victory_backend::resources::Format,
    pub row: u64,
}

pub(super) fn tex_head(h: &[u8]) -> Result<TexHead, wire::Bad> {
    let mut d = wire::Dec::new(h);
    let phase = u8::get(&mut d)?;
    let key = u64::get(&mut d)?;
    let [mip, slice] = <[u32; 2]>::get(&mut d)?;
    let dims = <[u32; 3]>::get(&mut d)?;
    let format = victory_backend::resources::Format::get(&mut d)?;
    Ok(TexHead { phase, key, mip, slice, dims, format, row: u64::get(&mut d)? })
}

/// What to do.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub out: Option<PathBuf>,
    /// Also apply what changed while each execution ran (the capture's GPU writes and other
    /// threads' writes): the frame's inputs exactly as captured, masking the replay's own results.
    pub apply_post: bool,
    /// Compare every GPU texture with the capture after each execution (finds the first one
    /// that leaves the frame; about 40 s more on a world frame).
    pub per_execution: bool,
    /// Before the frame runs, set every GPU texture (and depth twin) the frame writes to 0xab
    /// bytes, instead of what the previous frame left there: a pass whose writer a change drops
    /// then shows, instead of reading last frame's values. Needs a capture with per-execution
    /// digests (what tells which textures the frame writes).
    pub scrub_written: bool,
    /// Judge the `n`th dispatch of a compute program with the GFX10 reference interpreter, on the
    /// frame's real inputs at that point, and stop there ([`super::oracle`]; `oracle.tsv`).
    pub oracle: Option<super::oracle::Target>,
    /// Take the inputs of the first dispatch of each of these programs (16 hex digits) into this
    /// folder, one pass, and stop when all are taken ([`super::snapshot`]).
    pub extract: Option<(Vec<String>, PathBuf)>,
    /// Times the frame runs, each after the last (`passes` 2: what it reads from an earlier
    /// frame is the replay's own first pass). 0 or 1: once.
    pub passes: u32,
    /// `--cut <from>..<to>`: write a pass snapshot of that range into `out` and stop
    /// ([`super::cut`]).
    pub cut: Option<String>,
    /// `--bench N`: after the frame (or the snapshot's range) ran once, run its executions
    /// through the host N more times and time them ([`super::bench`]); no results then.
    pub bench: Option<super::bench::Bench>,
}

/// `--gputrace <file.gputrace> [--names <tsv>]`: the replay of the frame (or snapshot) runs inside
/// an Xcode GPU capture ([`victory_metal::gputrace`]). Set once by the command line, before
/// [`replay`]. Needs `MTL_CAPTURE_ENABLED=1` in the environment.
pub static GPUTRACE: std::sync::OnceLock<(PathBuf, Option<PathBuf>)> = std::sync::OnceLock::new();

/// What the frame map knows of the programs a list runs: their names (`--names`) where known,
/// else the first digits of their hashes; up to three, then how many more.
fn list_pass_names(frame: &FrameFile, recs: &[CmdRec]) -> String {
    let mut seen: Vec<u32> = Vec::new();
    for c in recs {
        if let CmdRec::Dispatch { pipe, .. } | CmdRec::Refused { pipe, .. } | CmdRec::Draw { pipe, .. } = c
            && !seen.contains(pipe)
        {
            seen.push(*pipe);
        }
    }
    let mut names: Vec<String> = Vec::new();
    for p in &seen {
        let Some(rec) = frame.pipes.get(*p as usize) else { continue };
        let hash = rec.stages.iter().find(|s| s.stage == "compute").or(rec.stages.first()).map(|s| s.hash.chars().take(16).collect::<String>());
        let label = match hash {
            Some(h) => victory_metal::gputrace::name_of(&h).unwrap_or(h),
            None => rec.name.clone(),
        };
        if !names.contains(&label) {
            names.push(label);
        }
    }
    let more = names.len().saturating_sub(3);
    names.truncate(3);
    let mut out = names.join(", ");
    if more > 0 {
        out.push_str(&format!(" +{more}"));
    }
    out
}

/// What a replay found.
pub struct Outcome {
    pub out: PathBuf,
    pub gpu_errors: u64,
    pub summary: String,
}

/// Title memory made again: pools, and our own reservations at the title's addresses.
struct Memory {
    table: Arc<PoolTable>,
    pools: HashMap<u64, (PagePool, PoolInfo)>,
    /// Address ranges we own, start to end (reserved, then mapped over).
    owned: BTreeMap<usize, usize>,
    /// Title ranges this process could not have (its own image, an arm64 process's 4 GiB
    /// `__PAGEZERO`): the pool table knows them, so the GPU and the host's pool reads find their
    /// bytes, but nothing reads them at their title address. Bytes and first such range.
    unplaced: (u64, Option<String>),
    /// Bytes mapped at `capture::SHADOW` above their title address instead.
    shadowed: u64,
}

const KPAGE: usize = 16 << 10;

impl Memory {
    fn owns(&self, at: usize, len: usize) -> bool {
        self.owned.range(..=at).next_back().is_some_and(|(&s, &e)| s <= at && at + len <= e)
    }

    /// Reserves `[at, at + len)` (16 KiB pages) where we do not own it yet; an error names an
    /// address this process already uses.
    fn claim(&mut self, at: usize, len: usize) -> Result<(), String> {
        let (start, end) = (at & !(KPAGE - 1), (at + len).next_multiple_of(KPAGE));
        let mut p = start;
        while p < end {
            if self.owns(p, KPAGE) {
                p += KPAGE;
                continue;
            }
            let mut q = p;
            while q < end && !self.owns(q, KPAGE) {
                q += KPAGE;
            }
            // SAFETY: fails rather than replaces what is mapped there.
            unsafe { victory_platform::mem::reserve(Some(p), q - p) }
                .map_err(|e| {
                    let what = (p..q).step_by(KPAGE).find_map(victory_platform::mem::query).map(|r| format!("{r:?}")).unwrap_or_default();
                    format!("title memory {p:#x}..{q:#x} is in use in this process ({e}; {what}); the replay cannot place it")
                })?;
            self.owned.insert(p, q);
            p = q;
        }
        // Merge neighbours so `owns` sees one range.
        let merged: Vec<(usize, usize)> = self.owned.iter().map(|(&s, &e)| (s, e)).collect();
        self.owned.clear();
        for (s, e) in merged {
            match self.owned.iter_mut().next_back() {
                Some((_, last)) if *last == s => *last = e,
                _ => {
                    self.owned.insert(s, e);
                }
            }
        }
        Ok(())
    }

    fn pool(&mut self, r: &PoolRec) -> Result<(), String> {
        if self.pools.contains_key(&r.id) {
            return Ok(());
        }
        let pool = PagePool::new(r.len as usize).map_err(|e| format!("pool {}: {e}", r.id))?;
        let info = PoolInfo { id: r.id as usize, base: pool.base().expect("a base") as usize, len: r.len as usize, memory_entry: Some(pool.memory_entry()) };
        self.table.pool_created(&info);
        self.pools.insert(r.id, (pool, info));
        Ok(())
    }

    fn map(&mut self, m: &MapRec) -> Result<(), String> {
        let Some((pool, info)) = self.pools.get(&m.pool) else { return Err(format!("a mapping of pool {} the capture does not have", m.pool)) };
        let info = info.clone();
        if m.offset + m.len > info.len as u64 {
            return Err("a mapping past its pool".into());
        }
        // SAFETY: `claim` below made the range ours.
        let at = m.at as usize;
        let len = m.len as usize;
        if !at.is_multiple_of(KPAGE) || !len.is_multiple_of(KPAGE) {
            // Rosetta's 4 KiB pages: a mapping we cannot place by itself is read through the pool.
            self.table.mapped(at, len, &info, m.offset as usize);
            return Ok(());
        }
        let _ = pool;
        if let Err(e) = self.claim(at, len) {
            // At a fixed distance instead, where the host's own reads of title addresses find it
            // (`capture::shadow`: buffer views over title pages not linear in one pool).
            let moved = at + super::SHADOW as usize;
            // SAFETY: claimed (ours) first; a failure leaves it known to the pool table only.
            let placed = self.claim(moved, len).and_then(|()| unsafe { self.pools[&m.pool].0.map(m.offset as usize, len, Some(moved), Protect::READ_WRITE) }.map(|_| ()).map_err(|e| e.to_string()));
            match placed {
                Ok(()) => {
                    super::shadowed(at as u64, len as u64);
                    self.shadowed += len as u64;
                }
                Err(shadow) => {
                    self.unplaced.0 += len as u64;
                    self.unplaced.1.get_or_insert(format!("{e}; and {shadow:#} above it"));
                }
            }
            self.table.mapped(at, len, &info, m.offset as usize);
            return Ok(());
        }
        let (pool, _) = &self.pools[&m.pool];
        // SAFETY: the range is ours (claimed above).
        unsafe { pool.map(m.offset as usize, len, Some(at), Protect::READ_WRITE) }.map_err(|e| format!("mapping {at:#x}: {e}"))?;
        self.table.mapped(at, len, &info, m.offset as usize);
        Ok(())
    }

    /// Plain memory at `[at, at + len)` (descriptor or texture memory in no pool), written.
    /// `[at, at + len)` committed and ours, if this process can have it there.
    fn place(&mut self, at: usize, len: usize) -> Result<(), String> {
        if self.owns(at, len) {
            return Ok(());
        }
        self.claim(at, len)?;
        let (s, e) = (at & !(KPAGE - 1), (at + len).next_multiple_of(KPAGE));
        // SAFETY: ours, reserved above.
        unsafe { victory_platform::mem::commit(s as *mut u8, e - s, Protect::READ_WRITE) }.map_err(|e| e.to_string())
    }

    fn plain(&mut self, at: u64, bytes: &[u8]) -> Result<(), String> {
        let len = bytes.len();
        let mut to = at as usize;
        if super::shadow(at) != 0 || self.place(to, len).is_err() {
            to = (at + super::SHADOW) as usize;
            if let Err(e) = self.place(to, len) {
                self.unplaced.0 += len as u64;
                self.unplaced.1.get_or_insert(format!("{at:#x}: {e}"));
                return Ok(());
            }
            if super::shadow(at) == 0 {
                let (s, e) = (at & !(KPAGE as u64 - 1), (at + len as u64).next_multiple_of(KPAGE as u64));
                super::shadowed(s, e - s);
                self.shadowed += e - s;
            }
        }
        // SAFETY: committed read-write above (or mapped from a pool).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, len) };
        Ok(())
    }

    fn read_page(&self, pool: u64, offset: u64) -> Option<Vec<u8>> {
        let (_, info) = self.pools.get(&pool)?;
        if offset as usize + PAGE > info.len {
            return None;
        }
        // SAFETY: inside the pool's own mapping.
        Some(unsafe { std::slice::from_raw_parts((info.base + offset as usize) as *const u8, PAGE) }.to_vec())
    }

    fn write_page(&self, pool: u64, offset: u64, bytes: Option<&[u8]>) {
        let Some((_, info)) = self.pools.get(&pool) else { return };
        if offset as usize + PAGE > info.len {
            return;
        }
        let at = (info.base + offset as usize) as *mut u8;
        // SAFETY: inside the pool's own mapping.
        unsafe {
            match bytes {
                Some(b) => std::ptr::copy_nonoverlapping(b.as_ptr(), at, PAGE),
                None => std::ptr::write_bytes(at, 0, PAGE),
            }
        }
    }
}

/// One row of `result.tsv`.
#[derive(Default)]
struct Rows(Vec<String>);

impl Rows {
    fn add(&mut self, cols: &[&str]) {
        self.0.push(cols.join("\t"));
    }
}

/// Mirrors the env switches the capture ran with (the manifest's `switches`), unless this
/// process sets them itself: the host reads them once, so this is first.
fn take_switches(dir: &Path) -> HashMap<String, String> {
    let text = std::fs::read_to_string(dir.join("manifest.txt")).unwrap_or_default();
    let m: HashMap<String, String> = text.lines().filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_owned(), v.to_owned()))).collect();
    for kv in m.get("switches").map(String::as_str).unwrap_or("").split(' ') {
        let Some((k, v)) = kv.split_once('=') else { continue };
        if matches!(k, "VICTORY_CAPTURE_FRAME" | "VICTORY_KEYS" | "VICTORY_NO_HANG_WATCHDOG") || std::env::var_os(k).is_some() {
            continue;
        }
        // SAFETY: before any thread of the host starts.
        unsafe { std::env::set_var(k, v) };
    }
    m
}

/// Runs the capture in `dir` again; see the module.
pub fn replay(dir: &Path, opts: &Options) -> Result<Outcome, String> {
    let started = Instant::now();
    super::replaying();
    let manifest = take_switches(dir);
    if manifest.get("complete").map(String::as_str) != Some("true") {
        return Err(format!("{}: the manifest does not say complete = true", dir.display()));
    }
    let out = opts.out.clone().unwrap_or_else(|| dir.join("replay"));
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let gputrace = GPUTRACE.get();
    if let Some((path, names)) = gputrace {
        if std::env::var_os("MTL_CAPTURE_ENABLED").is_none_or(|v| v != "1") {
            return Err("--gputrace needs MTL_CAPTURE_ENABLED=1 in the environment".into());
        }
        if path.extension().is_none_or(|e| e != "gputrace") {
            return Err(format!("{}: a GPU trace document must end in .gputrace", path.display()));
        }
        if path.exists() {
            return Err(format!("{}: exists already (Metal does not overwrite a trace)", path.display()));
        }
        if let Some(n) = names {
            let text = std::fs::read_to_string(n).map_err(|e| format!("{}: {e}", n.display()))?;
            eprintln!("replay: {} program names from {}", victory_metal::gputrace::load_names(&text), n.display());
        }
        victory_metal::gputrace::enable(true);
        victory_metal::gputrace::set_context("setup");
    }
    let frame = read_frame(&std::fs::read(dir.join("frame.bin")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut rows = Rows::default();
    let mut times: Vec<(&str, f64)> = Vec::new();
    let mut lap = Instant::now();
    let time = |what: &'static str, lap: &mut Instant, times: &mut Vec<(&str, f64)>| {
        eprintln!("replay: {what} {:.2} s", lap.elapsed().as_secs_f64());
        times.push((what, lap.elapsed().as_secs_f64()));
        *lap = Instant::now();
    };

    // Memory: every pool and the starting mappings first, so that title addresses are claimed
    // before anything of ours (pool bases, Metal) takes them.
    let table = Arc::new(PoolTable::default());
    let mut mem = Memory { table: table.clone(), pools: HashMap::new(), owned: BTreeMap::new(), unplaced: (0, None), shadowed: 0 };
    let first_execute = frame.events.iter().position(|e| matches!(e, Event::Execute { .. })).unwrap_or(frame.events.len());
    for e in &frame.events[..first_execute] {
        if let Event::Mappings { added, .. } = e {
            let mut ranges: Vec<(usize, usize)> = added.iter().filter(|m| (m.at as usize).is_multiple_of(KPAGE) && (m.len as usize).is_multiple_of(KPAGE)).map(|m| (m.at as usize, (m.at + m.len) as usize)).collect();
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (s, e) in ranges {
                match merged.last_mut() {
                    Some(l) if l.1 >= s => l.1 = l.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            for (s, e) in merged {
                // What cannot be claimed is left to `map`, which counts it.
                let _ = mem.claim(s, e - s);
            }
        }
    }
    for e in &frame.events {
        if let Event::Pools { added, .. } = e {
            for p in added {
                mem.pool(p)?;
            }
        }
    }
    for e in &frame.events[..first_execute] {
        if let Event::Mappings { added, .. } = e {
            for m in added {
                mem.map(m)?;
            }
        }
    }

    // The bytes: the base into the pools now, the rest kept for its moment.
    let mut bulk = BulkStream::open(&dir.join("bulk.bin"))?;
    let mut pre: HashMap<u32, Vec<(u64, u64, Option<Vec<u8>>)>> = HashMap::new();
    let mut post: HashMap<u32, Vec<(u64, u64, Option<Vec<u8>>)>> = HashMap::new();
    // A snapshot (`--cut`): its reference, the pages and textures its range wrote in the full
    // replay.
    let snapshot = manifest.get("snapshot").cloned();
    let mut end_pages: Deltas = HashMap::new();
    let mut ref_tex: Vec<(TexHead, Packed)> = Vec::new();
    let mut containers: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
    // Readbacks stay packed until they are used: a world frame's are 3.7 GB each way raw.
    let mut start_tex: Vec<(TexHead, Packed)> = Vec::new();
    let mut end_tex: HashMap<(u64, u32, u32), Packed> = HashMap::new();
    let mut heap_bytes: HashMap<u32, Vec<(u64, Vec<u8>)>> = HashMap::new();
    #[allow(clippy::type_complexity)]
    let mut start_twins: Vec<(u64, u8, bool, [u32; 3], u64, Packed)> = Vec::new();
    let mut twins_restored = false;
    let mut rows_out: Vec<String> = Vec::new();
    // This replay's own digests, for comparing two replays (is the frame's work deterministic?).
    let mut own_digests: Vec<String> = Vec::new();
    let digests: HashMap<u32, Vec<(u64, u8, u128)>> = frame.events.iter().filter_map(|e| if let Event::Digests { index, textures } = e { Some((*index, textures.clone())) } else { None }).collect();
    let mut first_divergence: Option<u32> = None;
    let mut texture_divergence: BTreeMap<(u64, u8), u32> = BTreeMap::new();
    let mut base_pages = 0u64;
    let bases: HashMap<u64, (usize, usize)> = mem.pools.iter().map(|(id, (_, i))| (*id, (i.base, i.len))).collect();
    let mut page_batch: Vec<(Vec<u8>, Packed)> = Vec::new();
    let mut page_bytes = 0usize;
    while let Some((kind, head, packed)) = bulk.next_packed()? {
        if kind == REC_TEXTURE {
            let h = tex_head(&head).map_err(|e| e.to_string())?;
            if h.phase == 0 {
                start_tex.push((h, packed));
            } else if snapshot.is_some() {
                ref_tex.push((h, packed));
            } else if h.mip == 0 && h.slice == 0 && h.format != victory_backend::resources::Format::S8Plane {
                end_tex.insert((h.key, h.mip, h.slice), packed);
            }
            continue;
        }
        if kind == super::REC_TWIN {
            let mut d = wire::Dec::new(&head);
            let (phase, key, which, newer) = (u8::get(&mut d).map_err(|e| e.to_string())?, u64::get(&mut d).map_err(|e| e.to_string())?, u8::get(&mut d).map_err(|e| e.to_string())?, bool::get(&mut d).map_err(|e| e.to_string())?);
            let dims = <[u32; 3]>::get(&mut d).map_err(|e| e.to_string())?;
            let _format = victory_backend::resources::Format::get(&mut d).map_err(|e| e.to_string())?;
            let row = u64::get(&mut d).map_err(|e| e.to_string())?;
            if phase == 0 {
                start_twins.push((key, which, newer, dims, row, packed));
            }
            continue;
        }
        if kind == REC_PAGES {
            // Unpacked and written on all cores, a batch at a time.
            page_bytes += packed.stored.len();
            page_batch.push((head, packed));
            if page_bytes > 512 << 20 {
                base_pages += flush_pages(&mut page_batch, &bases, &mut pre, &mut post, &mut end_pages)?;
                page_bytes = 0;
            }
            continue;
        }
        let r = super::BulkRecord { kind, head, raw: packed.unpack()? };
        match r.kind {
            REC_PAGES => {
                let p = PagesRead::parse(&r.head, &r.raw).map_err(|e| e.to_string())?;
                match p.phase {
                    Phase::Base => {
                        for (o, b) in &p.pages {
                            mem.write_page(p.pool, *o, b.as_deref());
                            base_pages += 1;
                        }
                    }
                    Phase::Pre(n) => pre.entry(n).or_default().extend(p.pages.into_iter().map(|(o, b)| (p.pool, o, b))),
                    Phase::Post(n) => post.entry(n).or_default().extend(p.pages.into_iter().map(|(o, b)| (p.pool, o, b))),
                    Phase::End => end_pages.entry(0).or_default().extend(p.pages.into_iter().map(|(o, b)| (p.pool, o, b))),
                }
            }
            REC_CONTAINER => {
                let mut d = wire::Dec::new(&r.head);
                let hash = <[u8; 32]>::get(&mut d).map_err(|e| e.to_string())?;
                containers.insert(hash, r.raw);
            }
            REC_HEAP => {
                let mut d = wire::Dec::new(&r.head);
                let start = u64::get(&mut d).map_err(|e| e.to_string())?;
                let exec = u32::get(&mut d).map_err(|e| e.to_string())?;
                heap_bytes.entry(exec).or_default().push((start, r.raw));
            }
            REC_TEXTURE_MEMORY => {
                let mut d = wire::Dec::new(&r.head);
                let _key = u64::get(&mut d).map_err(|e| e.to_string())?;
                let at = u64::get(&mut d).map_err(|e| e.to_string())?;
                mem.plain(at, &r.raw)?;
            }
            _ => {}
        }
    }
    base_pages += flush_pages(&mut page_batch, &bases, &mut pre, &mut post, &mut end_pages)?;
    time("load", &mut lap, &mut times);
    rows.add(&["memory", "shadowed_mib", &(mem.shadowed >> 20).to_string()]);
    rows.add(&["memory", "unplaced_mib", &(mem.unplaced.0 >> 20).to_string(), mem.unplaced.1.as_deref().unwrap_or("")]);

    // The host, over this memory.
    let metal = Metal::new()?;
    let mut t = Title::new(metal, table.clone());
    let mut st = State { pipes: Vec::new(), heaps_dirty: false, views: HashMap::new(), queues: HashMap::new(), fence: None, dropped: BTreeMap::new(), heap_copy: HashMap::new(), heap_alias: HashMap::new(), unplaced_heaps: Default::default(), tex_keys: HashMap::new(), unrealized: Vec::new(), summary: HashMap::new(), needed: needed_textures(&frame), not_made: 0, aliases: HashMap::new(), forced_aliases: frame.events.iter().any(|e| matches!(e, Event::Aliases { .. })) };
    let fence = Arc::new(t.host.backend.create_fence(0)?);
    st.fence = Some((fence, 0));

    // Pipelines from their containers, with this build's translator: the title objects first (their
    // shaders translate on the prewarm threads meanwhile), then every host pipeline asked for
    // without waiting (Metal compiles them side by side), then each waited for.
    let keys: Vec<Result<usize, String>> = frame.pipes.iter().map(|p| object(p, &containers)).collect();
    t.compile_wait = std::time::Duration::ZERO;
    for (p, k) in frame.pipes.iter().zip(&keys) {
        if p.kind == "unused" {
            continue;
        }
        if let Ok(k) = k {
            let _ = make(&mut t, p, *k, &containers);
        }
    }
    // Metal hands a compile it has started only to an ask that does not wait (`metal::within`):
    // ask again until none is put off.
    let mut made_all: Vec<Option<Result<Pipe<Metal>, String>>> = (0..frame.pipes.len()).map(|_| None).collect();
    let deadline = Instant::now() + std::time::Duration::from_secs(900);
    loop {
        let mut pending = 0;
        for (i, (p, k)) in frame.pipes.iter().zip(&keys).enumerate() {
            if made_all[i].is_some() {
                continue;
            }
            // A snapshot's pipelines its range does not use.
            if p.kind == "unused" {
                made_all[i] = Some(Err("unused".into()));
                continue;
            }
            let before = t.shaders.put_off;
            let made = k.clone().and_then(|k| make(&mut t, p, k, &containers));
            if t.shaders.put_off != before && Instant::now() < deadline {
                pending += 1;
            } else {
                made_all[i] = Some(made);
            }
        }
        if pending == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    for (id, (p, made)) in frame.pipes.iter().zip(made_all).enumerate() {
        let made = made.expect("every pipeline asked for");
        let name: String = p.stages.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect::<Vec<_>>().join(" ");
        let (status, why) = match &made {
            Ok(Pipe::Compute(_)) | Ok(Pipe::Render(..)) => ("made", String::new()),
            Ok(_) => ("refused", t.shaders.refused.iter().rev().find(|r| r.0.starts_with(&name)).map(|r| r.0[name.len()..].trim_start_matches(": ").to_owned()).unwrap_or_else(|| "refused (reason in the log)".into())),
            Err(e) => ("refused", e.clone()),
        };
        let stages: Vec<String> = p.stages.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
        if p.kind == "unused" {
            st.pipes.push(Pipe::Refused);
            continue;
        }
        rows.add(&["pipeline", &id.to_string(), &p.kind, &format!("{:?}", p.variant).replace('\t', " "), &stages.join(" "), status, &why]);
        st.pipes.push(made.unwrap_or(Pipe::Refused));
    }
    time("pipelines", &mut lap, &mut times);

    // The frame: its starting state, then its events in order.
    let mut errors = 0u64;
    let mut execs = 0u64;
    // The pipelines of the program `--oracle` names, and its dispatches met so far.
    let oracle_pipes: std::collections::HashSet<u32> = match &opts.oracle {
        Some(tg) => frame.pipes.iter().enumerate().filter(|(_, p)| p.stages.iter().any(|s| s.hash.starts_with(&tg.hash))).map(|(i, _)| i as u32).collect(),
        None => Default::default(),
    };
    let mut oracle_seen = 0usize;
    // `--oracle-extract`: each pipeline's program, and the programs still to take.
    let pipe_hash: Vec<Option<String>> = frame.pipes.iter().map(|p| p.stages.iter().find(|s| s.stage == "compute" || s.stage == "pixel").map(|s| s.hash.chars().take(16).collect())).collect();
    let mut to_take: std::collections::BTreeSet<String> = opts.extract.as_ref().map(|e| e.0.iter().cloned().collect()).unwrap_or_default();
    let mut taken_rows: Vec<String> = Vec::new();
    if let Some(tg) = &opts.oracle {
        rows.add(&["oracle", &tg.hash, &format!("pipelines {}", oracle_pipes.len())]);
        if oracle_pipes.is_empty() {
            let line = format!("{}\t{}\t-\tABSENT\tthe capture has no pipeline of it (refused pipelines are not recorded)", tg.hash, tg.nth);
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
            std::fs::write(out.join("oracle.tsv"), line.clone() + "\n").map_err(|e| e.to_string())?;
            println!("{line}");
            return Ok(Outcome { out, gpu_errors: 0, summary: "oracle: absent".into() });
        }
    }
    let mut first = true;
    let mut bench_execs: Vec<super::bench::Exec> = Vec::new();
    let mut cut = match &opts.cut {
        Some(r) => Some(super::cut::Cut::new(super::cut::Range::parse(r, &frame)?, out.clone())),
        None => None,
    };
    // `passes` > 1: the frame again after itself, as the next frame would run it: the GPU's
    // textures and buffers as the pass before left them, the CPU's writes before each execution
    // put back again. A pass that reads what an earlier frame wrote (history, a chosen depth read
    // the frame after) then reads this replay's own.
    if let Some((path, _)) = gputrace {
        victory_metal::gputrace::set_context("frame");
        t.host.backend.start_gpu_capture(path)?;
        eprintln!("replay: GPU capture started: {}", path.display());
    }
    for pass in 0..opts.passes.max(1) {
    for e in frame.events.iter().filter(|e| pass == 0 || matches!(e, Event::Execute { .. } | Event::Submit { .. })) {
        match e {
            Event::Pools { .. } => {}
            Event::Mappings { added, removed } => {
                if !first {
                    for m in removed {
                        table.unmapped(m.at as usize, m.len as usize);
                    }
                    for m in added {
                        mem.map(m)?;
                    }
                }
            }
            Event::Heaps { added, .. } => {
                for h in added {
                    let step = if h.kind == HeapKind::Sampler { 16 } else { 32 };
                    let len = h.count as usize * step;
                    // A heap this process cannot have at its title address (an arm64 process's
                    // low 4 GiB, its own image) is made over its pool's own mapping, or a copy:
                    // the host reads its records at its start, and tables name it by heap.
                    let start = if mem.owns(h.start as usize, len) {
                        h.start
                    } else if let Some((_, at)) = table.resolve(h.start, len as u64) {
                        at as u64
                    } else {
                        // SAFETY: fresh memory of our own, anywhere.
                        unsafe { victory_platform::mem::alloc(None, len.next_multiple_of(KPAGE), Protect::READ_WRITE) }.map_err(|e| e.to_string())? as u64
                    };
                    if start != h.start {
                        rows.add(&["heap_moved", &format!("{:#x}", h.start), &format!("{start:#x}"), &h.count.to_string()]);
                    }
                    st.heap_alias.insert(h.start, start);
                    t.host.heap(h.kind, start, h.count as usize)?;
                }
                st.heaps_dirty = true;
            }
            Event::Views { added } => {
                for (i, g, v) in added {
                    crate::descriptor::restore_view(*i, *g, v.view());
                    if let ViewRec::Placed(_, res, d) = v
                        && res[0] > 1
                    {
                        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                        let key = crate::native::textures::placed_key(address, res) as u64;
                        if let Some(mut r) = st.summary.remove(&key) {
                            r.origin = TexOrigin::Placed { address, desc: *res };
                            texture(&mut t, &r, &mut st);
                        }
                    }
                }
                st.heaps_dirty = true;
            }
            Event::Resources { added, removed } => {
                for (k, r) in added {
                    if let ResRec::Buffer(a, l) = r {
                        t.host.register_buffer(*k as usize, *a, *l);
                    }
                }
                for k in removed {
                    t.host.forget_resource(*k as usize);
                }
                st.heaps_dirty = true;
            }
            Event::Textures { added, removed } => {
                for r in added {
                    texture(&mut t, r, &mut st);
                }
                for k in removed {
                    t.texture_released(*k as usize);
                }
                st.heaps_dirty = true;
            }
            Event::Digests { .. } => {}
            Event::Aliases { pairs } => {
                st.aliases.extend(pairs.iter().copied());
            }
            Event::Submit { .. } => {
                realize_described(&mut t, &mut st);
                t.sync_dirty();
            }
            Event::Present { .. } => {}
            Event::Execute { index, queue, lists, .. } => {
                realize_described(&mut t, &mut st);
                if first {
                    first = false;
                    // Textures from title memory first (a texture a GPU copy wrote still takes
                    // a first upload from memory, which would replace what is put back below).
                    t.sync_dirty();
                    // The GPU's textures as the frame found them.
                    for (h, packed) in std::mem::take(&mut start_tex) {
                        let bytes = packed.unpack()?;
                        drop(packed);
                        if let Some(tex) = t.texture_of(h.key as usize) {
                            let rows = bytes.len() / (h.row as usize).max(1) / h.dims[2].max(1) as usize;
                            let plane = if h.format == victory_backend::resources::Format::S8Plane { t.host.backend.stencil_plane(&tex).map(Arc::new) } else { Some(tex.clone()) };
                            if let Some(x) = plane {
                                t.host.backend.upload_texture(&x, h.mip as usize, h.slice as usize, &bytes, h.row as usize, h.row as usize * rows);
                                // Read back at once: what does not come back as put is a restore
                                // the backend cannot make (a format, a plane). Not in a play (its
                                // reference judges it; a snapshot holds GBs of textures).
                                if snapshot.is_some() {
                                    t.gpu_written(h.key as usize);
                                    continue;
                                }
                                let mut back = vec![0u8; bytes.len()];
                                t.host.backend.read_texture(&x, h.mip as usize, h.slice as usize, &mut back, h.row as usize, h.row as usize * rows);
                                if back != bytes {
                                    rows_out.push(format!("start_restore_differs\t{:#x}\t{:?}\tmip {}\tslice {}\t{}x{}", h.key, h.format, h.mip, h.slice, h.dims[0], h.dims[1]));
                                }
                            }
                            t.gpu_written(h.key as usize);
                        }
                    }
                    t.sync_dirty();
                    for r in std::mem::take(&mut rows_out) {
                        rows.0.push(r);
                    }
                    time("state", &mut lap, &mut times);
                }
                for (start, bytes) in heap_bytes.get(index).cloned().unwrap_or_default() {
                    match st.heap_alias.get(&start) {
                        Some(&at) if at != start => {
                            // SAFETY: the heap's own memory of `bytes.len()` bytes (made above).
                            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) }
                        }
                        _ => mem.plain(start, &bytes)?,
                    }
                }
                let pre_pages = pre.get(index).cloned().unwrap_or_default();
                let pre_touched = !pre_pages.is_empty();
                for (pool, o, b) in pre_pages {
                    mem.write_page(pool, o, b.as_deref());
                }
                // Heap entries whose records are new or changed are mirrored again (the title's
                // device calls did that in the run); a heap whose records this process could not
                // place at their address is left as it is.
                if std::mem::take(&mut st.heaps_dirty) || pre_touched {
                    for h in t.host.heap_list() {
                        let step = if h.kind == HeapKind::Sampler { 16 } else { 32 };
                        let len = h.count * step;
                        if !mem.owns(h.start as usize, len) && !st.heap_alias.values().any(|&a| a == h.start) {
                            if st.unplaced_heaps.insert(h.start) {
                                rows.add(&["heap_unplaced", &format!("{:#x}", h.start), &h.count.to_string()]);
                            }
                            continue;
                        }
                        // SAFETY: ours, mapped (owned) at the title's address.
                        let now = unsafe { std::slice::from_raw_parts(h.start as *const u8, len) }.to_vec();
                        let old = st.heap_copy.get(&h.start);
                        for i in 0..h.count {
                            let r = &now[i * step..][..12];
                            if old.is_some_and(|o| &o[i * step..][..12] == r) || r == [0; 12] {
                                continue;
                            }
                            let _ = t.host.mirror(h.start + (i * step) as u64);
                        }
                        st.heap_copy.insert(h.start, now);
                    }
                }
                // The depth twins (made by the mirrors above, as views of them were met) as the frame
                // found them.
                if !twins_restored {
                    twins_restored = true;
                    let live = t.host.twin_list();
                    for (key, which, newer, dims, row, packed) in std::mem::take(&mut start_twins) {
                        let bytes = packed.unpack()?;
                        let found = t.texture_of(key as usize).and_then(|d| live.iter().find(|x| Arc::ptr_eq(&x.0, &d)).cloned());
                        let Some((depth, twin, _, stencil, _)) = found else {
                            drop_cmd(&mut st, "a depth twin the capture had and the replay did not make");
                            continue;
                        };
                        let target = if which == 0 { Some(twin) } else { stencil };
                        if let Some(x) = target {
                            let rows = bytes.len() / (row as usize).max(1);
                            let _ = dims;
                            t.host.backend.upload_texture(&x, 0, 0, &bytes, row as usize, row as usize * rows);
                        }
                        t.host.set_twin_newer(&depth, newer);
                    }
                    if opts.scrub_written {
                        let n = scrub_written(&mut t, &st, &frame);
                        rows.add(&["scrubbed", &n.to_string(), &format!("GPU textures and depth twins the frame writes, set to {:#04x} bytes before it runs", scrub_byte())]);
                        let changed: std::collections::HashSet<(u64, u64)> = post.values().flatten().map(|(p, o, _)| (*p, *o)).collect();
                        let (ranges, bytes, unmade) = scrub_buffers(&mut t, &mut st, &frame, &changed, &bases, &containers);
                        rows.add(&["scrubbed_unmade", &unmade.to_string(), "dispatches without a pipeline in this replay whose buffers were found from their program's own resource list"]);
                        rows.add(&["scrubbed_buffers", &ranges.to_string(), &format!("{} KiB", bytes >> 10), "UAV buffer ranges the frame's dispatches bind (tables and root views) whose pages its GPU work changed, set to 0xab bytes"]);
                    }
                }
                // `--cut`: the commands before the range, the state it reads taken, the range run,
                // and at its end what it wrote taken as the reference; then stop.
                if let Some(c) = cut.as_mut().filter(|_| pass == 0)
                    && *index >= c.range.from.exec
                {
                    let q = queue_of(&mut t, &mut st, *queue)?;
                    if *index == c.range.from.exec {
                        run(&mut t, &mut st, &q, &c.range.before(lists))?;
                        let f = super::cut::Frame { dir, frame: &frame, manifest: &manifest, containers: &containers, pipes: &st.pipes, heap_alias: &st.heap_alias, unplaced_heaps: &st.unplaced_heaps, aliases: &st.aliases, pre: &pre, post: &post, heap_bytes: &heap_bytes, bases: &bases };
                        c.begin(&mut t, &f)?;
                    }
                    run(&mut t, &mut st, &q, &c.range.trim(*index, lists))?;
                    c.after(&mut t, *index);
                    execs += 1;
                    if *index == c.range.to.exec {
                        let f = super::cut::Frame { dir, frame: &frame, manifest: &manifest, containers: &containers, pipes: &st.pipes, heap_alias: &st.heap_alias, unplaced_heaps: &st.unplaced_heaps, aliases: &st.aliases, pre: &pre, post: &post, heap_bytes: &heap_bytes, bases: &bases };
                        let summary = c.end(&mut t, &f)?;
                        println!("{summary}");
                        for (_, info) in mem.pools.values() {
                            table.pool_released(info);
                        }
                        return Ok(Outcome { out, gpu_errors: errors, summary });
                    }
                    continue;
                }
                // `--oracle-extract`: the dispatches of this execution to take, in order.
                if let Some((_, dir)) = &opts.extract {
                    let mut cuts: Vec<(usize, usize, String)> = Vec::new();
                    let mut here: std::collections::BTreeSet<String> = Default::default();
                    for (li, l) in lists.iter().enumerate() {
                        for (ci, c) in l.iter().enumerate() {
                            if let CmdRec::Dispatch { pipe, .. } | CmdRec::Refused { pipe, .. } | CmdRec::Draw { pipe, .. } = c
                                && let Some(Some(h)) = pipe_hash.get(*pipe as usize)
                                && to_take.contains(h)
                                && here.insert(h.clone())
                            {
                                cuts.push((li, ci, h.clone()));
                            }
                        }
                    }
                    if std::env::var_os("VICTORY_EXTRACT_DEBUG").is_some() {
                        let draws = lists.iter().flatten().filter(|c| matches!(c, CmdRec::Draw { .. })).count();
                        let disp = lists.iter().flatten().filter(|c| matches!(c, CmdRec::Dispatch { .. })).count();
                        eprintln!("extract: execution {index}: {} lists, {draws} draws, {disp} dispatches, {} to take, {} cuts", lists.len(), to_take.len(), cuts.len());
                    }
                    if !cuts.is_empty() {
                        let q = match st.queues.get(queue) {
                            Some(q) => q.clone(),
                            None => {
                                let q = Arc::new(t.host.backend.create_queue()?);
                                st.queues.insert(*queue, q.clone());
                                q
                            }
                        };
                        let (f, v0) = st.fence.clone().expect("a fence");
                        let mut v = v0;
                        // Runs the commands from `from` to `to` (list, command), the end excluded.
                        let mut segment = |t: &mut MetalTitle, st: &mut State, from: (usize, usize), to: (usize, usize)| -> Result<(), String> {
                            let mut built = Vec::new();
                            for li in from.0..=to.0.min(lists.len() - 1) {
                                let a = if li == from.0 { from.1 } else { 0 };
                                let b = if li == to.0 { to.1 } else { lists[li].len() };
                                if a < b {
                                    built.push(list(t, st, &lists[li][a..b]));
                                }
                            }
                            if built.iter().all(|l| l.cmds.is_empty()) {
                                return Ok(());
                            }
                            let refs: Vec<&NativeList<Metal>> = built.iter().collect();
                            v += 1;
                            t.host.execute(&q, &refs, &[], &[(&*f, v)])?;
                            if t.host.backend.wait(&f, v, 60_000) { Ok(()) } else { Err("the GPU did not finish".into()) }
                        };
                        let mut cursor = (0usize, 0usize);
                        for (li, ci, h) in &cuts {
                            segment(&mut t, &mut st, cursor, (*li, *ci))?;
                            let cmd = lists[*li][*ci].clone();
                            let (CmdRec::Dispatch { pipe, .. } | CmdRec::Refused { pipe, .. } | CmdRec::Draw { pipe, .. }) = &cmd else { unreachable!() };
                            let alias = st.heap_alias.clone();
                            let row = match super::snapshot::take(&mut t, &table, &alias, &cmd, &frame.pipes[*pipe as usize], &containers, h, 1) {
                                Ok(snap) => {
                                    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                                    let at = dir.join(format!("{h}-1.snap"));
                                    super::snapshot::save(&snap, &at)?;
                                    format!("{h}\texecution {index} list {li} command {ci}\t{}\t{} MiB\t{}", if snap.refused { "refused" } else { "ran" }, std::fs::metadata(&at).map_or(0, |m| m.len() >> 20), snap.note)
                                }
                                Err(e) => format!("{h}\texecution {index} list {li} command {ci}\tnot taken\t-\t{e}"),
                            };
                            println!("{row}");
                            taken_rows.push(row);
                            to_take.remove(h);
                            cursor = (*li, *ci);
                        }
                        segment(&mut t, &mut st, cursor, (lists.len() - 1, lists.last().map_or(0, Vec::len)))?;
                        st.fence.as_mut().expect("a fence").1 = v;
                        execs += 1;
                        if to_take.is_empty() {
                            std::fs::write(dir.join("extracted.tsv"), taken_rows.join("\n") + "\n").map_err(|e| e.to_string())?;
                            for (_, info) in mem.pools.values() {
                                table.pool_released(info);
                            }
                            return Ok(Outcome { out, gpu_errors: errors, summary: format!("extracted {} dispatches", taken_rows.len()) });
                        }
                        continue;
                    }
                }
                // `--oracle`: the dispatch to judge, if this execution has it.
                let hit = opts.oracle.as_ref().and_then(|tg| {
                    for (li, l) in lists.iter().enumerate() {
                        for (ci, c) in l.iter().enumerate() {
                            if let CmdRec::Dispatch { pipe, .. } | CmdRec::Refused { pipe, .. } = c
                                && oracle_pipes.contains(pipe)
                            {
                                oracle_seen += 1;
                                if oracle_seen == tg.nth {
                                    return Some((li, ci));
                                }
                            }
                        }
                    }
                    None
                });
                if let (Some((li, ci)), Some(tg)) = (hit, &opts.oracle) {
                    let q = match st.queues.get(queue) {
                        Some(q) => q.clone(),
                        None => {
                            let q = Arc::new(t.host.backend.create_queue()?);
                            st.queues.insert(*queue, q.clone());
                            q
                        }
                    };
                    let (f, v0) = st.fence.clone().expect("a fence");
                    let mut v = v0;
                    // What runs before it in its execution.
                    let mut pre: Vec<NativeList<Metal>> = lists[..li].iter().map(|l| list(&mut t, &mut st, l)).collect();
                    pre.push(list(&mut t, &mut st, &lists[li][..ci]));
                    let refs: Vec<&NativeList<Metal>> = pre.iter().collect();
                    v += 1;
                    t.host.execute(&q, &refs, &[], &[(&*f, v)])?;
                    if !t.host.backend.wait(&f, v, 60_000) {
                        return Err("the GPU did not finish the commands before the dispatch to judge".into());
                    }
                    let cmd = lists[li][ci].clone();
                    let (CmdRec::Dispatch { pipe, .. } | CmdRec::Refused { pipe, .. }) = &cmd else { unreachable!() };
                    let pso = match st.pipes.get(*pipe as usize) {
                        Some(Pipe::Compute(p)) => Some(p.clone()),
                        _ => None,
                    };
                    let alias = st.heap_alias.clone();
                    let mut runner = |t: &mut MetalTitle, l: NativeList<Metal>| -> Result<(), String> {
                        v += 1;
                        t.host.execute(&q, &[&l], &[], &[(&*f, v)])?;
                        if t.host.backend.wait(&f, v, 120_000) { Ok(()) } else { Err("the GPU did not finish in 120 s".into()) }
                    };
                    let lines = super::oracle::judge(&mut t, &table, &alias, pso, &cmd, &frame.pipes[*pipe as usize], &containers, tg, &mut runner);
                    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                    std::fs::write(out.join("oracle.tsv"), lines.join("\n") + "\n").map_err(|e| e.to_string())?;
                    for l in &lines {
                        println!("{l}");
                    }
                    for (_, info) in mem.pools.values() {
                        table.pool_released(info);
                    }
                    return Ok(Outcome { out, gpu_errors: errors, summary: format!("oracle: execution {index}, list {li}, command {ci}") });
                }
                if opts.bench.is_some() && pass == 0 {
                    bench_execs.push((*queue, lists.clone()));
                }
                let built: Vec<NativeList<Metal>> = lists.iter().map(|l| list(&mut t, &mut st, l)).collect();
                if built.iter().all(|l| l.cmds.is_empty()) {
                    continue;
                }
                let refs: Vec<&NativeList<Metal>> = built.iter().collect();
                let q = match st.queues.get(queue) {
                    Some(q) => q.clone(),
                    None => {
                        let q = Arc::new(t.host.backend.create_queue()?);
                        st.queues.insert(*queue, q.clone());
                        q
                    }
                };
                let (f, v) = st.fence.as_mut().expect("a fence");
                *v += 1;
                // `VICTORY_PARALLEL_LISTS=1`: prepared and encoded as in a run (the machine's
                // performance cores).
                if gputrace.is_some() {
                    // One submission per title list, so each list is a command buffer of its own
                    // (labelled with the execution, the list and the programs it runs) in a debug
                    // group; the fence is signalled by the last one.
                    let last = built.iter().rposition(|l| !l.cmds.is_empty()).unwrap_or(0);
                    for (li, l) in built.iter().enumerate().filter(|(_, l)| !l.cmds.is_empty()) {
                        let names = list_pass_names(&frame, &lists[li]);
                        victory_metal::gputrace::set_context(&format!("exec {index} list {li}{}{names}", if names.is_empty() { "" } else { ": " }));
                        let signals: &[(&_, u64)] = if li == last { &[(&**f, *v)] } else { &[] };
                        if let Err(e) = t.host.execute(&q, &[l], &[], signals) {
                            errors += 1;
                            rows.add(&["error", &index.to_string(), &e]);
                        }
                    }
                } else if let Err(e) = t.host.execute_lists(&q, &refs, &[], &[(&**f, *v)], crate::native::host::list_threads()) {
                    errors += 1;
                    rows.add(&["error", &index.to_string(), &e]);
                }
                if !t.host.backend.wait(f, *v, 60_000) {
                    errors += 1;
                    rows.add(&["error", &index.to_string(), "the GPU did not finish in 60 s"]);
                }
                execs += 1;
                // The GPU's textures against the capture's after this execution.
                if let Some(want) = digests.get(index).filter(|_| opts.per_execution && pass == 0) {
                    let now: HashMap<(u64, u8), u128> = texture_digests(&mut t, &st).into_iter().map(|(k, w, d)| ((k, w), d)).collect();
                    let mut mine: Vec<_> = now.iter().collect();
                    mine.sort();
                    for ((k, w), d) in mine {
                        own_digests.push(format!("{index}\t{k:#x}\t{w}\t{d:032x}"));
                    }
                    let (mut same, mut differ, mut missing) = (0, 0, 0);
                    let mut first: Vec<String> = Vec::new();
                    for (k, w, d) in want {
                        match now.get(&(*k, *w)) {
                            Some(x) if x == d => same += 1,
                            Some(_) => {
                                differ += 1;
                                texture_divergence.entry((*k, *w)).or_insert(*index);
                                if first.len() < 8 {
                                    first.push(format!("{k:#x}/{w}"));
                                }
                            }
                            None => missing += 1,
                        }
                    }
                    if differ > 0 {
                        first_divergence.get_or_insert(*index);
                    }
                    rows.add(&["textures_after", &index.to_string(), &format!("same {same}"), &format!("differ {differ}"), &format!("missing {missing}"), &first.join(" ")]);
                }
                // What the capture's GPU wrote in this execution (with other threads' writes
                // meanwhile) against what the replay's did: the first execution whose pages differ
                // is where the replay leaves the frame.
                let after = if pass + 1 == opts.passes.max(1) { post.remove(index).unwrap_or_default() } else { post.get(index).cloned().unwrap_or_default() };
                let (mut same, mut differ) = (0u64, 0u64);
                let mut first_differ = None;
                for (pool, o, b) in &after {
                    let now = mem.read_page(*pool, *o);
                    let want = b.as_deref();
                    if now.as_deref() == want.or(Some(&[0u8; PAGE][..])) {
                        same += 1;
                    } else {
                        differ += 1;
                        first_differ.get_or_insert((*pool, *o));
                    }
                }
                rows.add(&["execute", &index.to_string(), &format!("queue {queue:#x}"), &format!("lists {}", lists.len()), &format!("cmds {}", lists.iter().map(Vec::len).sum::<usize>()), &format!("post_pages_same {same}"), &format!("post_pages_differ {differ}"), &first_differ.map_or(String::new(), |(p, o)| format!("first pool {p} offset {o:#x}"))]);
                if opts.apply_post {
                    for (pool, o, b) in after {
                        mem.write_page(pool, o, b.as_deref());
                    }
                }
            }
        }
    }
    }
    time("execute", &mut lap, &mut times);
    if let Some((path, _)) = gputrace {
        t.host.backend.stop_gpu_capture();
        victory_metal::gputrace::enable(false);
        eprintln!("replay: GPU capture written: {}", path.display());
    }
    if let Some(b) = &opts.bench {
        let lines = super::bench::run(&mut t, &mut st, &bench_execs, b, &out)?;
        victory_platform::frame::finish();
        for l in &lines {
            println!("{}", l.replace('\t', " "));
        }
        rows.0.extend(lines);
        time("bench", &mut lap, &mut times);
        for (what, s) in &times {
            rows.add(&["time", what, &format!("{s:.2}")]);
        }
        std::fs::write(out.join("result.tsv"), rows.0.join("\n") + "\n").map_err(|e| e.to_string())?;
        for (_, info) in mem.pools.values() {
            table.pool_released(info);
        }
        drop(t);
        drop(mem);
        return Ok(Outcome { out, gpu_errors: errors, summary: format!("bench of {execs} executions") });
    }
    rows.add(&["textures", "made", &st.tex_keys.len().to_string(), "not_made_no_view_or_command", &st.not_made.to_string()]);
    if !st.summary.is_empty() {
        rows.add(&["dropped", "a placed texture no view of which the capture met", &st.summary.len().to_string()]);
    }
    for ((k, w), i) in &texture_divergence {
        rows.add(&["diverges", &format!("{k:#x}"), &w.to_string(), &i.to_string()]);
    }
    match first_divergence {
        Some(i) => {
            let names: Vec<String> = texture_divergence.iter().filter(|(_, x)| **x == i).map(|((k, w), _)| format!("{k:#x}/{w}")).collect();
            rows.add(&["first_divergence", &i.to_string(), &names.join(" ")]);
        }
        None => rows.add(&["first_divergence", "none"]),
    }
    for (why, n) in &st.dropped {
        rows.add(&["dropped", why, &n.to_string()]);
    }
    rows.add(&["host", "dropped_unset_root", &t.host.unset_roots().to_string()]);
    rows.add(&["host", "dropped_unmapped", &t.host.unmapped().to_string()]);
    rows.add(&["host", "dropped_failed", &t.host.failed().to_string()]);
    rows.add(&["host", "no_targets", &t.host.no_targets().to_string()]);

    let mut differ = 0;
    let mut targets = 0;
    if snapshot.is_some() {
        // A snapshot: what its range wrote against the reference (the full replay's).
        let (lines, t_n, t_differ, pages_differ) = snapshot_results(&mut t, &frame, std::mem::take(&mut ref_tex), &end_pages, &bases, &out)?;
        targets = t_n;
        differ = t_differ;
        rows.0.extend(lines);
        rows.add(&["snapshot", "reference_pages_differ", &pages_differ.to_string()]);
    } else {
    // The frame's results against the capture's.
    #[allow(clippy::type_complexity)]
    let mut pngs: Vec<(PathBuf, u32, u32, Vec<u8>)> = Vec::new();
    let mut png_bytes: usize;
    let mut keys: Vec<u64> = st.tex_keys.iter().filter(|(_, gpu)| **gpu).map(|(k, _)| *k).collect();
    keys.sort_unstable();
    for key in keys {
        let Some(tex) = t.texture_of(key as usize) else { continue };
        let Some(info) = t.textures.get(&(key as usize)).map(|x| x.info().clone()) else { continue };
        let Some(desc) = info.desc() else { continue };
        let one = TextureDesc { mips: 1, depth_or_layers: 1, dim: victory_backend::resources::TexDim::D2, ..desc };
        let Some((_, _, dims, row, bytes)) = super::read_back(&t.host.backend, &tex, &one).into_iter().next() else { continue };
        let base = end_tex.remove(&(key, 0, 0)).map(|p| p.unpack()).transpose()?;
        let base = base.as_ref();
        let s = stats(desc.format, &bytes);
        let (equal, diff) = match base {
            Some(b) if b.len() == bytes.len() => {
                let d = differing(desc.format, b, &bytes);
                ((b == &bytes).to_string(), format!("{d:.6}"))
            }
            _ => ("no_baseline".to_owned(), String::new()),
        };
        targets += 1;
        differ += usize::from(equal == "false");
        let name = format!("t{key:x}_f{}_{}x{}", info.format, dims[0], dims[1]);
        if let Some(rgba) = to_rgba8(desc.format, &bytes, dims[0] as usize, dims[1] as usize, row as usize) {
            pngs.push((out.join(format!("{name}.png")), dims[0], dims[1], rgba));
            if let Some(b) = base
                && equal == "false"
                && let Some(base_rgba) = to_rgba8(desc.format, b, dims[0] as usize, dims[1] as usize, row as usize)
            {
                pngs.push((out.join(format!("{name}.capture.png")), dims[0], dims[1], base_rgba));
            }
            png_bytes = pngs.iter().map(|p| p.3.len()).sum();
            if png_bytes > 1 << 30 {
                write_pngs(&mut pngs);
            }
        }
        let presented = if key == frame.presented { "presented" } else { "" };
        let sig = signature(desc.format, &bytes, dims[0] as usize, dims[1] as usize, row as usize);
        rows.add(&["target", &format!("{key:#x}"), &format!("{:?}", desc.format), &format!("{}x{}", dims[0], dims[1]), &blake3::hash(&bytes).to_hex()[..16], &format!("{:.4}", s.0), &format!("{:.4}", s.1), &equal, &diff, presented, &sig]);
    }
    write_pngs(&mut pngs);
    }
    // A contact sheet of the targets written.
    let mut sheet = String::from("<!doctype html><meta charset=utf-8><title>replay</title><style>body{background:#222;color:#ddd;font:12px sans-serif}div{display:inline-block;margin:4px;vertical-align:top}img{max-width:320px;max-height:200px;display:block}</style>\n");
    for r in rows.0.iter().filter(|r| r.starts_with("target\t")) {
        let c: Vec<&str> = r.split('\t').collect();
        let key = u64::from_str_radix(c[1].trim_start_matches("0x"), 16).unwrap_or(0);
        let png = std::fs::read_dir(&out).ok().into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).find(|n| n.starts_with(&format!("t{key:x}_")) && n.ends_with(".png") && !n.ends_with(".capture.png"));
        if let Some(png) = png {
            let cap = png.replace(".png", ".capture.png");
            let cap = if out.join(&cap).exists() { format!("<img src=\"{cap}\" title=capture>") } else { String::new() };
            sheet += &format!("<div><img src=\"{png}\">{cap}{} {} {} lit {} equal {} diff {} {}</div>\n", c[1], c[2], c[3], c[5], c[7], c[8], c.get(9).unwrap_or(&""));
        }
    }
    let _ = std::fs::write(out.join("index.html"), sheet);
    // The records the frame's culling passes write, against the capture's.
    let (mut rec_equal, mut rec_zero) = (0, 0);
    for r in &frame.records {
        let Some(b) = &r.end else { continue };
        let mut now = vec![0u8; b.0.len()];
        let read = table.read(r.address as usize, &mut now);
        if !read.holes.is_empty() {
            continue;
        }
        rec_equal += usize::from(now == b.0);
        rec_zero += usize::from(r.kind != "count" && now[..4].iter().all(|&x| x == 0));
    }
    rows.add(&["records", &frame.records.len().to_string(), &format!("equal {rec_equal}"), &format!("zero {rec_zero}")]);
    time("results", &mut lap, &mut times);
    for (what, s) in &times {
        rows.add(&["time", what, &format!("{s:.2}")]);
    }
    rows.add(&["time", "total", &format!("{:.2}", started.elapsed().as_secs_f64())]);
    let made = st.pipes.iter().filter(|p| matches!(p, Pipe::Compute(_) | Pipe::Render(..))).count();
    let summary = format!(
        "replayed {execs} executions, {made}/{} pipelines made, {targets} targets ({differ} differ from the capture), records equal {rec_equal}/{}, {base_pages} pages, {errors} GPU errors, {:.1} s",
        st.pipes.len(),
        frame.records.len(),
        started.elapsed().as_secs_f64()
    );
    rows.add(&["summary", &summary]);
    std::fs::write(out.join("result.tsv"), rows.0.join("\n") + "\n").map_err(|e| e.to_string())?;
    let _ = std::fs::write(out.join("digests.tsv"), own_digests.join("\n") + "\n");
    // The pools must outlive the host's buffers over them, and the texture scanner (a thread of
    // the process, reading through the table) must not see them after.
    for (_, info) in mem.pools.values() {
        table.pool_released(info);
    }
    drop(t);
    drop(mem);
    Ok(Outcome { out, gpu_errors: errors, summary })
}

/// The queue of the capture's `queue`, made the first time.
pub(super) fn queue_of(t: &mut MetalTitle, st: &mut State, queue: u64) -> Result<Arc<<Metal as ComputeBackend>::Queue>, String> {
    if let Some(q) = st.queues.get(&queue) {
        return Ok(q.clone());
    }
    let q = Arc::new(t.host.backend.create_queue()?);
    st.queues.insert(queue, q.clone());
    Ok(q)
}

/// Runs `lists` (records) as one execution on `q` and waits for it.
fn run(t: &mut MetalTitle, st: &mut State, q: &Arc<<Metal as ComputeBackend>::Queue>, lists: &[Vec<CmdRec>]) -> Result<(), String> {
    let built: Vec<NativeList<Metal>> = lists.iter().map(|l| list(t, st, l)).collect();
    if built.iter().all(|l| l.cmds.is_empty()) {
        return Ok(());
    }
    let refs: Vec<&NativeList<Metal>> = built.iter().collect();
    let (f, v) = st.fence.clone().expect("a fence");
    let v = v + 1;
    t.host.execute(q, &refs, &[], &[(&*f, v)])?;
    st.fence.as_mut().expect("a fence").1 = v;
    if t.host.backend.wait(&f, v, 60_000) { Ok(()) } else { Err("the GPU did not finish in 60 s".into()) }
}

/// A snapshot's results: each texture its range wrote in the full replay against that
/// reference (`target` rows, the reference's picture as `.capture.png` where they differ), and
/// the pages it wrote (`buffer` rows). Returns the rows, targets, targets differing, and pages
/// differing.
#[allow(clippy::type_complexity)]
fn snapshot_results(t: &mut MetalTitle, frame: &FrameFile, ref_tex: Vec<(TexHead, Packed)>, end_pages: &Deltas, bases: &HashMap<u64, (usize, usize)>, out: &Path) -> Result<(Vec<String>, usize, usize, u64), String> {
    let mut by_key: BTreeMap<u64, Vec<(TexHead, Vec<u8>)>> = BTreeMap::new();
    for (h, p) in ref_tex {
        let b = p.unpack()?;
        by_key.entry(h.key).or_default().push((h, b));
    }
    let mut lines = Vec::new();
    let mut pngs: Vec<(PathBuf, u32, u32, Vec<u8>)> = Vec::new();
    let (mut targets, mut differ) = (0, 0);
    for (key, refs) in by_key {
        let now: Vec<(TexHead, Vec<u8>)> = super::cut::texture_records(t, key, 1).into_iter().filter_map(|(h, b)| tex_head(&h).ok().map(|h| (h, b))).collect();
        let want = super::cut::first_mip(&refs).map(|x| x.4);
        let Some((row, png)) = super::cut::target_row(key, &now, want.as_deref(), frame.presented) else {
            lines.push(format!("missing\t{key:#x}\tthe play has no such texture"));
            continue;
        };
        let c: Vec<&str> = row.split('\t').collect();
        let name = format!("t{key:x}_{}_{}", c[2], c[3]);
        targets += 1;
        let same = c[7] == "true";
        differ += usize::from(!same);
        if let Some((w, h, p)) = png {
            pngs.push((out.join(format!("{name}.png")), w, h, p));
        }
        if !same
            && let Some((f, w, h, r, b, _)) = super::cut::first_mip(&refs)
            && let Some(p) = to_rgba8(f, &b, w as usize, h as usize, r as usize)
        {
            pngs.push((out.join(format!("{name}.capture.png")), w, h, p));
        }
        // Every mip and slice, not only the first mip's.
        let all_same = refs.len() == now.len() && refs.iter().all(|(h, b)| now.iter().any(|(x, y)| x.mip == h.mip && x.slice == h.slice && x.format == h.format && y == b));
        lines.push(row);
        lines.push(format!("texture_all\t{key:#x}\trecords {}\tequal {all_same}", refs.len()));
    }
    write_pngs(&mut pngs);
    let mut pages: Vec<(u64, u64)> = Vec::new();
    let mut against: HashMap<(u64, u64), Option<Vec<u8>>> = HashMap::new();
    for (pool, o, b) in end_pages.get(&0).into_iter().flatten() {
        pages.push((*pool, *o));
        against.insert((*pool, *o), b.clone());
    }
    pages.sort_unstable();
    let read = |p: u64, o: u64| -> Option<Vec<u8>> {
        let &(base, len) = bases.get(&p)?;
        // SAFETY: inside the pool's own mapping.
        (o as usize + PAGE <= len).then(|| unsafe { std::slice::from_raw_parts((base + o as usize) as *const u8, PAGE) }.to_vec())
    };
    let buffer = super::cut::buffer_rows(&pages, read, Some(&against));
    let pages_differ: u64 = buffer.iter().filter_map(|r| r.split('\t').find_map(|c| c.strip_prefix("differ_pages ")).and_then(|n| n.parse::<u64>().ok())).sum();
    lines.extend(buffer);
    Ok((lines, targets, differ, pages_differ))
}

pub(super) struct State {
    pipes: Vec<Pipe<Metal>>,
    heaps_dirty: bool,
    views: HashMap<(u64, (u8, usize, usize, usize, usize)), Arc<Tex>>,
    queues: HashMap<u64, Arc<<Metal as ComputeBackend>::Queue>>,
    fence: Option<(Arc<<Metal as ComputeBackend>::Fence>, u64)>,
    dropped: BTreeMap<String, u64>,
    heap_copy: HashMap<u64, Vec<u8>>,
    /// Each captured heap's start, and where the replay made it.
    heap_alias: HashMap<u64, u64>,
    unplaced_heaps: std::collections::HashSet<u64>,
    /// Title textures described and not made yet (with whether each is the GPU's), and which the
    /// capture made as views of another's host texture (`forced_aliases`: it says so for all).
    unrealized: Vec<(u64, bool)>,
    /// Title textures a view or a command of the frame names, and those left unmade.
    needed: std::collections::HashSet<u64>,
    not_made: u64,
    /// Placed textures listed before any view of them was met.
    summary: HashMap<u64, TexRec>,
    aliases: HashMap<u64, u64>,
    forced_aliases: bool,
    /// Title textures made, and whether each is the GPU's.
    tex_keys: HashMap<u64, bool>,
}

impl State {
    /// The replay's fence and the next value to signal on it.
    pub(super) fn fence_next(&mut self) -> (Arc<<Metal as ComputeBackend>::Fence>, u64) {
        let (f, v) = self.fence.as_mut().expect("a fence");
        *v += 1;
        (f.clone(), *v)
    }
}

/// Sets every GPU texture and depth twin that some execution of the frame changed (its digest in
/// the capture after an execution differs from what it held when the frame started) to 0xab
/// bytes, every mip, slice and plane. Returns how many.
fn scrub_written(t: &mut MetalTitle, st: &State, frame: &FrameFile) -> usize {
    use victory_backend::resources::Format;
    let start: HashMap<(u64, u8), u128> = texture_digests(t, st).into_iter().map(|(k, w, d)| ((k, w), d)).collect();
    let mut written: std::collections::BTreeSet<(u64, u8)> = std::collections::BTreeSet::new();
    for e in &frame.events {
        if let Event::Digests { textures, .. } = e {
            for (k, w, d) in textures {
                if start.get(&(*k, *w)).is_some_and(|s| s != d) {
                    written.insert((*k, *w));
                }
            }
        }
    }
    let fill = |t: &MetalTitle, tex: &Tex, desc: &TextureDesc| {
        for (mip, slice, dims, row, bytes) in super::read_back(&t.host.backend, tex, desc) {
            let ab = vec![scrub_byte(); bytes.len()];
            let rows = bytes.len() / (row as usize).max(1) / dims[2].max(1) as usize;
            t.host.backend.upload_texture(tex, mip as usize, slice as usize, &ab, row as usize, row as usize * rows);
        }
    };
    let twins = t.host.twin_list();
    let mut n = 0;
    for (key, what) in &written {
        let Some(tex) = t.texture_of(*key as usize) else { continue };
        match what {
            0 => {
                let Some(desc) = t.textures.get(&(*key as usize)).and_then(|x| x.info().desc()) else { continue };
                fill(t, &tex, &desc);
                if desc.format == Format::D32FloatS8
                    && let Some(plane) = t.host.backend.stencil_plane(&tex)
                {
                    fill(t, &plane, &TextureDesc { format: Format::S8Plane, ..desc });
                }
            }
            w => {
                let Some((_, twin, desc, stencil, _)) = twins.iter().find(|x| Arc::ptr_eq(&x.0, &tex)) else { continue };
                if *w == 1 {
                    fill(t, twin, desc);
                } else if let Some(s) = stencil {
                    fill(t, s, &TextureDesc { format: Format::R8Uint, ..*desc });
                }
            }
        }
        n += 1;
    }
    n
}

/// The byte `--scrub-written` fills with: `VICTORY_SCRUB_BYTE` (decimal or 0x hex), default 0xab.
/// 0 is what memory the title never wrote holds in a run (a dropped writer's target reads as 0:
/// reverse-Z "far", an empty count), which 0xab hides from a test against 0 (as a float it is
/// -1.2e-12, as a count 2.9e9).
fn scrub_byte() -> u8 {
    static B: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let v = std::env::var("VICTORY_SCRUB_BYTE").unwrap_or_default();
        let v = v.trim();
        v.strip_prefix("0x").map_or_else(|| v.parse().ok(), |h| u8::from_str_radix(h, 16).ok()).unwrap_or(0xab)
    })
}

/// Sets to 0xab bytes (or `VICTORY_SCRUB_BYTE`) the buffer ranges the frame's dispatches can write (unordered-access views
/// in their tables, root UAVs) where the capture shows the GPU's work changed them (a page of
/// the range in some execution's after-scan): what a dropped writer would otherwise leave as
/// the previous frame did. A root UAV has no size: it is scrubbed over the run of changed pages
/// from its address (at most 64 MiB). A dispatch whose pipeline this replay did not make (a
/// program the change under test refuses or drops) is scrubbed all the same, its writable slots
/// read from its program's resource list: its writes are what such a change removes, and left
/// as the previous frame wrote them they hide it. Returns the ranges and bytes scrubbed, and
/// the dispatches found that way.
fn scrub_buffers(t: &mut MetalTitle, st: &mut State, frame: &FrameFile, changed: &std::collections::HashSet<(u64, u64)>, bases: &HashMap<u64, (usize, usize)>, containers: &HashMap<[u8; 32], Vec<u8>>) -> (usize, u64, usize) {
    let table = t.host.memory();
    // The pool page a title address shows (pool, page offset), and the pool byte.
    let locate = |a: u64| -> Option<(u64, u64, *mut u8)> {
        let (pool, ptr) = table.resolve(a, 1)?;
        let (base, _) = bases.get(&(pool.id as u64))?;
        let off = ptr as u64 - *base as u64;
        Some((pool.id as u64, off & !(PAGE as u64 - 1), ptr as *mut u8))
    };
    let mut ranges: std::collections::BTreeSet<(u64, u64)> = std::collections::BTreeSet::new();
    let mut unmade_uavs: HashMap<u32, Option<(usize, Vec<u8>)>> = HashMap::new();
    let mut unmade = 0;
    for e in &frame.events {
        let Event::Execute { lists, .. } = e else { continue };
        for c in lists.iter().flatten() {
            let (CmdRec::Dispatch { pipe, root: r, .. } | CmdRec::Refused { pipe, root: r, .. }) = c else { continue };
            let (entries, uav_slots) = match st.pipes.get(*pipe as usize).cloned() {
                Some(Pipe::Compute(pso)) => (
                    pso.binding.as_ref().and_then(|b| b.table_entries.iter().map(|e| e.1).max()).unwrap_or(0).max(64),
                    pso.binding.as_ref().map(|b| b.views.iter().filter(|(_, k)| *k == crate::native::list::View::Uav).map(|(s, _)| *s).collect()).unwrap_or_default(),
                ),
                _ => {
                    let Some(found) = unmade_uavs.entry(*pipe).or_insert_with(|| frame.pipes.get(*pipe as usize).and_then(|p| program_uavs(p, containers))).clone() else { continue };
                    unmade += 1;
                    found
                }
            };
            let Some(root) = root(t, st, r) else { continue };
            for (a, n) in t.host.uav_buffer_ranges(&root, entries) {
                ranges.insert((a, n));
            }
            for slot in uav_slots {
                let Some(Some(RootRec::View(a))) = r.get(slot as usize) else { continue };
                // The run of changed pages from it.
                let mut end = *a;
                while end - *a < 64 << 20 {
                    match locate(end) {
                        Some((p, o, _)) if changed.contains(&(p, o)) => end = (end & !(PAGE as u64 - 1)) + PAGE as u64,
                        _ => break,
                    }
                }
                if end > *a {
                    ranges.insert((*a, end - *a));
                }
            }
        }
    }
    let (mut n, mut bytes) = (0usize, 0u64);
    for (a, len) in ranges {
        // Only what the GPU's work changed: a range none of whose pages it touched is input.
        let touched = (a & !(PAGE as u64 - 1)..a + len).step_by(PAGE).any(|p| locate(p).is_some_and(|(pool, o, _)| changed.contains(&(pool, o))));
        if !touched {
            continue;
        }
        let mut at = a;
        while at < a + len {
            let Some((_, _, ptr)) = locate(at) else { break };
            // Within one 16 KiB page of the pool at a time (title pages may lie apart in it).
            let room = (PAGE as u64 - (at % PAGE as u64)).min(a + len - at);
            // SAFETY: `room` bytes inside one page of the pool's own mapping.
            unsafe { std::ptr::write_bytes(ptr, scrub_byte(), room as usize) };
            at += room;
        }
        n += 1;
        bytes += len;
    }
    (n, bytes, unmade)
}

/// A compute pipeline's table depth (entries) and root UAV slots, from its program's own
/// resource list (for a dispatch the replay has no pipeline for).
fn program_uavs(p: &PipeRec, containers: &HashMap<[u8; 32], Vec<u8>>) -> Option<(usize, Vec<u8>)> {
    use victory_shader::native::{ResourceType, RootType};
    let stage = p.stages.iter().find(|s| s.stage == "compute")?;
    let prog = victory_gfx10_interp::container_program(containers.get(&stage.blake3)?).ok()?;
    let entries = prog.used.iter().filter(|u| u.root == RootType::Table).map(|u| (u.table_offset_dwords / 8) as usize + 1).max().unwrap_or(0).max(64);
    let mut slots: Vec<u8> = prog.used.iter().filter(|u| u.root == RootType::Descriptor && u.kind == ResourceType::Uav).map(|u| u.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    Some((entries, slots))
}

/// The same digests as the capture's `Frame::digests`: every GPU texture (all mips and slices,
/// a depth and stencil texture's two planes) and depth twin.
fn texture_digests(t: &mut MetalTitle, st: &State) -> Vec<(u64, u8, u128)> {
    use victory_backend::resources::Format;
    let mut out = Vec::new();
    let mut keys: Vec<u64> = st.tex_keys.iter().filter(|(_, g)| **g).map(|(k, _)| *k).collect();
    keys.sort_unstable();
    for key in keys {
        let Some(info) = t.textures.get(&(key as usize)).map(|x| x.info().clone()) else { continue };
        let Some(desc) = info.desc() else { continue };
        let Some(tex) = t.texture_of(key as usize) else { continue };
        let mut bytes: Vec<u8> = super::read_back(&t.host.backend, &tex, &desc).into_iter().flat_map(|r| r.4).collect();
        if desc.format == Format::D32FloatS8
            && let Some(plane) = t.host.backend.stencil_plane(&tex)
        {
            bytes.extend(super::read_back(&t.host.backend, &plane, &TextureDesc { format: Format::S8Plane, ..desc }).into_iter().flat_map(|r| r.4));
        }
        out.push((key, 0, crate::native::digest::digest(&bytes).0));
    }
    for (depth, twin, desc, stencil, _) in t.host.twin_list() {
        let Some(key) = t.textures.iter().find(|(_, x)| Arc::ptr_eq(&x.texture, &depth)).map(|(k, _)| *k as u64) else { continue };
        let b: Vec<u8> = super::read_back(&t.host.backend, &twin, &desc).into_iter().flat_map(|r| r.4).collect();
        out.push((key, 1, crate::native::digest::digest(&b).0));
        if let Some(s) = stencil {
            let b: Vec<u8> = super::read_back(&t.host.backend, &s, &TextureDesc { format: Format::R8Uint, ..desc }).into_iter().flat_map(|r| r.4).collect();
            out.push((key, 2, crate::native::digest::digest(&b).0));
        }
    }
    out
}

/// A title texture made again from its record.
fn texture(t: &mut MetalTitle, r: &TexRec, st: &mut State) {
    let (address, desc) = match r.origin {
        TexOrigin::Object { desc, memory } => {
            super::replayed_desc(r.key as usize, desc, memory);
            (memory, desc)
        }
        TexOrigin::Placed { address, desc } => (address, desc),
        TexOrigin::Summary => {
            // A placed texture whose view the capture had not met when it listed the texture:
            // made when a view of it comes (`Event::Views`).
            st.summary.insert(r.key, r.clone());
            return;
        }
    };
    // Memory this process moved (`capture::shadow`) is read where it is.
    let Some(info) = crate::resource::placed_info(address + super::shadow(address), &desc) else {
        *st.dropped.entry("a texture whose description this build does not read".into()).or_default() += 1;
        return;
    };
    t.texture_created(r.key as usize, info);
    st.unrealized.push((r.key, r.gpu));
}

/// Every title texture a view (in any heap record the capture met) or a command of the frame
/// names, and the writers of aliases.
fn needed_textures(frame: &FrameFile) -> std::collections::HashSet<u64> {
    let mut out = std::collections::HashSet::new();
    let refs = |r: &TexRef, out: &mut std::collections::HashSet<u64>| {
        if r.key != 0 {
            out.insert(r.key);
        }
    };
    for e in &frame.events {
        match e {
            Event::Views { added } => {
                for (_, _, v) in added {
                    match v {
                        ViewRec::Shader(r, _) => {
                            out.insert(*r);
                        }
                        ViewRec::Unordered(r, c, _) => {
                            out.insert(*r);
                            out.insert(*c);
                        }
                        ViewRec::Placed(_, res, d) if res[0] > 1 => {
                            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                            out.insert(crate::native::textures::placed_key(address, res) as u64);
                        }
                        _ => {}
                    }
                }
            }
            Event::Aliases { pairs } => out.extend(pairs.iter().map(|p| p.1)),
            Event::Execute { lists, .. } => {
                for c in lists.iter().flatten() {
                    match c {
                        CmdRec::CopyTexture { src, dst, .. } => {
                            refs(src, &mut out);
                            refs(dst, &mut out);
                        }
                        CmdRec::CopyBufferToTexture { dst, .. } => refs(dst, &mut out),
                        CmdRec::CopyTextureToBuffer { src, .. } => refs(src, &mut out),
                        CmdRec::Clear { color, depth, .. } => {
                            if let Some((r, _)) = color {
                                refs(r, &mut out);
                            }
                            if let Some((r, ..)) = depth {
                                refs(r, &mut out);
                            }
                        }
                        CmdRec::ClearTexture { texture, .. } => refs(texture, &mut out),
                        CmdRec::Draw { color, depth, .. } => {
                            color.iter().for_each(|r| refs(r, &mut out));
                            if let Some(r) = depth {
                                refs(r, &mut out);
                            }
                        }
                        CmdRec::Dispatch { .. } | CmdRec::Copy { .. } | CmdRec::Fill { .. } | CmdRec::ClearBuffer { .. } | CmdRec::Refused { .. } => {}
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Makes the textures described since the last call: as the capture says each was made (a view
/// of another's host texture or its own) when it says so, else as this build would.
fn realize_described(t: &mut MetalTitle, st: &mut State) {
    let list = std::mem::take(&mut st.unrealized);
    // Textures of their own first, so that the views have their writers.
    let (views, own): (Vec<_>, Vec<_>) = list.into_iter().partition(|(k, _)| st.aliases.contains_key(k));
    for (k, gpu) in own.into_iter().chain(views) {
        // A texture no view and no command of the frame names is not made (a run's host makes
        // every texture a view was ever written for: tens of thousands, most of them gone from
        // the heaps by this frame). The GPU's are made whatever: the frame starts from them.
        if !gpu && !st.needed.contains(&k) {
            st.not_made += 1;
            continue;
        }
        let made = if st.forced_aliases {
            t.realize_as(k as usize, st.aliases.get(&k).map(|w| *w as usize))
        } else {
            t.realize(k as usize)
        };
        if made {
            st.tex_keys.insert(k, gpu);
        }
    }
}

/// A host pipeline made again from its record, through the host's own code.
fn object(p: &PipeRec, containers: &HashMap<[u8; 32], Vec<u8>>) -> Result<usize, String> {
    if p.title == 0 || p.stages.is_empty() {
        return Err("the capture does not know what this pipeline was made from".into());
    }
    let stages: Vec<(&str, Vec<u8>)> = p
        .stages
        .iter()
        .map(|s| containers.get(&s.blake3).map(|b| (s.stage.as_str(), b.clone())).ok_or_else(|| format!("no container for {} {}", s.stage, s.hash)))
        .collect::<Result<_, _>>()?;
    let graphics = match &p.graphics {
        Some(b) => Some(wire::from_bytes::<crate::native::state::Graphics>(&b.0).map_err(|e| e.to_string())?),
        None => None,
    };
    Ok(crate::pipeline::rebuild(p.origin.as_deref().unwrap_or("stream"), &stages, graphics).ok_or("the pipeline object could not be made")? as usize)
}

/// The host pipeline of title pipeline object `key` for the variant the capture names.
fn make(t: &mut MetalTitle, p: &PipeRec, key: usize, containers: &HashMap<[u8; 32], Vec<u8>>) -> Result<Pipe<Metal>, String> {
    let formats = |v: &Variant| match v {
        Variant::Console { color, depth } => TargetFormats { color: color.clone(), depth: *depth },
        _ => TargetFormats::default(),
    };
    match &p.variant {
        Variant::Plain | Variant::Console { .. } => Ok(glue::make_pipe(t, key, &formats(&p.variant)).0),
        Variant::Guess { under, key: k } => {
            let Pipe::Guess(g) = glue::make_pipe(t, key, &formats(under)).0 else { return Err("not a guessed pipeline in this build".into()) };
            let rect = k.ends_with("true");
            let strides: Vec<u32> = k.trim_end_matches("true").trim_end_matches("false").trim_matches(|c| c == '[' || c == ']').split(',').filter_map(|s| s.trim().parse().ok()).collect();
            let mut l = TitleList::<Metal>::default();
            l.strides = strides;
            l.targets = formats(under);
            Ok(glue::guess(t, &l, &g, rect))
        }
        Variant::Threads => {
            // Its compute container translated for thread counts, as `pipeline::native_threads` does.
            let stage = p.stages.iter().find(|s| s.stage == "compute").ok_or("a thread-count pipeline without a compute stage")?;
            let container = containers.get(&stage.blake3).ok_or("no container")?;
            // Translated once: the pipeline is asked for again until Metal has made it.
            static MADE: std::sync::Mutex<Option<HashMap<[u8; 32], Result<Arc<victory_shader::emit::HostShader>, String>>>> = std::sync::Mutex::new(None);
            let cs = MADE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_default()
                .entry(stage.blake3)
                .or_insert_with(|| crate::native::shaders::translate_threads(container).map(Arc::new))
                .clone()?;
            Ok(t.compute_pipe(&cs, &format!("compute {} by thread counts", stage.hash)))
        }
        Variant::Unknown => Err("not in the host's caches when captured".into()),
        Variant::Rect { color, depth, strides } => {
            t.made.insert(key);
            let mut l = TitleList::<Metal>::default();
            l.strides = strides.clone();
            l.targets = TargetFormats { color: color.clone(), depth: *depth };
            glue::described_rects(t, &l, key).ok_or_else(|| "not a rectangle-list pipeline in this build".into())
        }
    }
}

fn drop_cmd(st: &mut State, why: &str) {
    *st.dropped.entry(why.to_owned()).or_default() += 1;
}

/// A host texture for a command's reference: the title texture, or a view of it.
fn tex(t: &mut MetalTitle, st: &mut State, r: &TexRef) -> Option<Arc<Tex>> {
    if r.key == 0 {
        return None;
    }
    let base = t.texture_of(r.key as usize)?;
    let Some(v) = r.view else { return Some(base) };
    let k = (r.key, (victory_backend::resources::Format::get(&mut wire::Dec::new(&[wire::format_index(&v.format)])).map_or(0, |f| wire::format_index(&f)), v.mips.0, v.mips.1, v.slices.0, v.slices.1));
    if let Some(t) = st.views.get(&k) {
        return Some(t.clone());
    }
    let view: ViewDesc = v;
    let made = Arc::new(t.host.backend.create_texture_view(&base, &view).ok()?);
    st.views.insert(k, made.clone());
    Some(made)
}

fn root(t: &MetalTitle, st: &State, r: &[Option<RootRec>]) -> Option<Vec<Option<Root<Metal>>>> {
    r.iter()
        .map(|r| match r {
            None => Some(None),
            Some(RootRec::Constants(c)) => Some(Some(Root::Constants(c.clone()))),
            Some(RootRec::View(a)) => Some(Some(Root::View(*a))),
            Some(RootRec::Table(h, i)) => t.host.heap_at(st.heap_alias.get(h).copied().unwrap_or(*h)).map(|(heap, _)| Some(Root::Table(heap, *i as usize))),
        })
        .collect()
}

#[allow(clippy::type_complexity)]
fn heaps(t: &MetalTitle, st: &State, h: &(Option<u64>, Option<u64>)) -> (Option<Arc<crate::native::list::NativeHeap<Metal>>>, Option<Arc<crate::native::list::NativeHeap<Metal>>>) {
    let at = |s: u64| t.host.heap_at(st.heap_alias.get(&s).copied().unwrap_or(s)).map(|x| x.0);
    (h.0.and_then(at), h.1.and_then(at))
}

/// A list of host commands from the records; a command the replay cannot make is left out
/// and counted by why.
pub(super) fn list(t: &mut MetalTitle, st: &mut State, recs: &[CmdRec]) -> NativeList<Metal> {
    let mut l = NativeList::default();
    let u = |v: [u64; 3]| v.map(|x| x as usize);
    for c in recs {
        let cmd = match c {
            CmdRec::Dispatch { pipe, root: r, heaps: h, groups, threads, indirect, count } => {
                let Some(Pipe::Compute(pso)) = st.pipes.get(*pipe as usize).cloned() else {
                    drop_cmd(st, "a dispatch whose pipeline was not made");
                    continue;
                };
                let pso: Arc<ComputePso<Metal>> = pso;
                let Some(root) = root(t, st, r) else {
                    drop_cmd(st, "a dispatch whose table's heap is missing");
                    continue;
                };
                Cmd::Dispatch { pso: crate::native::list::ComputeRef::Ready(pso), root, heaps: heaps(t, st, h), groups: u(*groups), threads: *threads, indirect: *indirect, count: *count, barrier: true }
            }
            CmdRec::Copy { dst, src, len } => Cmd::Copy { dst: *dst, src: *src, len: *len as usize },
            CmdRec::Fill { dst, len, value } => Cmd::Fill { dst: *dst, len: *len as usize, value: *value },
            CmdRec::CopyTexture { src, src_mip, src_slice, src_origin, size, dst, dst_mip, dst_slice, dst_origin } => {
                let (Some(s), Some(d)) = (tex(t, st, src), tex(t, st, dst)) else {
                    drop_cmd(st, "a texture copy of a texture the replay does not have");
                    continue;
                };
                Cmd::CopyTexture { src: s, src_mip: *src_mip as usize, src_slice: *src_slice as usize, src_origin: u(*src_origin), size: u(*size), dst: d, dst_mip: *dst_mip as usize, dst_slice: *dst_slice as usize, dst_origin: u(*dst_origin) }
            }
            CmdRec::CopyBufferToTexture { src, len, row_pitch, slice_pitch, size, dst, dst_mip, dst_slice, dst_origin } => {
                let Some(d) = tex(t, st, dst) else {
                    drop_cmd(st, "a copy into a texture the replay does not have");
                    continue;
                };
                Cmd::CopyBufferToTexture { src: *src, len: *len as usize, row_pitch: *row_pitch as usize, slice_pitch: *slice_pitch as usize, size: u(*size), dst: d, dst_mip: *dst_mip as usize, dst_slice: *dst_slice as usize, dst_origin: u(*dst_origin) }
            }
            CmdRec::CopyTextureToBuffer { src, src_mip, src_slice, src_origin, size, dst, len, row_pitch, slice_pitch } => {
                let Some(s) = tex(t, st, src) else {
                    drop_cmd(st, "a copy from a texture the replay does not have");
                    continue;
                };
                Cmd::CopyTextureToBuffer { src: s, src_mip: *src_mip as usize, src_slice: *src_slice as usize, src_origin: u(*src_origin), size: u(*size), dst: *dst, len: *len as usize, row_pitch: *row_pitch as usize, slice_pitch: *slice_pitch as usize }
            }
            CmdRec::Clear { color, depth, rects } => {
                let color = match color {
                    Some((r, c)) => match tex(t, st, r) {
                        Some(x) => Some((x, *c)),
                        None => {
                            drop_cmd(st, "a clear of a texture the replay does not have");
                            continue;
                        }
                    },
                    None => None,
                };
                let depth = match depth {
                    Some((r, d, s)) => match tex(t, st, r) {
                        Some(x) => Some((x, *d, *s)),
                        None => {
                            drop_cmd(st, "a clear of a texture the replay does not have");
                            continue;
                        }
                    },
                    None => None,
                };
                Cmd::Clear { color, depth, rects: rects.as_ref().map(|r| Arc::from(&r[..])) }
            }
            CmdRec::ClearTexture { texture, value, rects } => {
                let Some(x) = tex(t, st, texture) else {
                    drop_cmd(st, "a clear of a texture the replay does not have");
                    continue;
                };
                Cmd::ClearTexture { texture: x, value: *value, rects: rects.as_ref().map(|r| Arc::from(&r[..])) }
            }
            CmdRec::ClearBuffer { dst, len, pattern, words } => Cmd::ClearBuffer { dst: *dst, len: *len as usize, pattern: *pattern, words: *words as usize },
            CmdRec::Refused { .. } => {
                // Refused in the run: skipped, as the run did (the oracle runs it).
                drop_cmd(st, "a dispatch the capture recorded as refused by the host");
                continue;
            }
            CmdRec::Draw { pipe, binding: _, topology, root: r, heaps: h, color, depth, vertex, index, state, call, indirect, count, rects } => {
                let Some(Pipe::Render(pso, binding)) = st.pipes.get(*pipe as usize).cloned() else {
                    drop_cmd(st, "a draw whose pipeline was not made");
                    continue;
                };
                let Some(root) = root(t, st, r) else {
                    drop_cmd(st, "a draw whose table's heap is missing");
                    continue;
                };
                let colors: Option<Vec<Arc<Tex>>> = color.iter().map(|c| tex(t, st, c)).collect();
                let depth = match depth {
                    Some(d) => match tex(t, st, d) {
                        Some(x) => Some(x),
                        None => {
                            drop_cmd(st, "a draw into a texture the replay does not have");
                            continue;
                        }
                    },
                    None => None,
                };
                let Some(colors) = colors else {
                    drop_cmd(st, "a draw into a texture the replay does not have");
                    continue;
                };
                Cmd::Draw {
                    pso,
                    binding,
                    topology: *topology,
                    root,
                    heaps: heaps(t, st, h),
                    targets: Targets { none: colors.is_empty() && depth.is_none(), color: colors, depth },
                    vertex: vertex.iter().map(|&(s, a)| (s as usize, a)).collect(),
                    index: *index,
                    state: *state,
                    call: *call,
                    indirect: *indirect,
                    count: *count,
                    rects: rects.map(Box::new),
                }
            }
        };
        l.cmds.push(cmd);
    }
    l
}

/// The lit share (texels not all zero) and the largest value of a readback.
/// Bytes of a texel (of a block) as a readback holds it: a depth and stencil texture's depth plane.
fn texel(f: victory_backend::resources::Format) -> usize {
    if f == victory_backend::resources::Format::D32FloatS8 { 4 } else { f.block().1 }
}

pub(super) fn stats(f: victory_backend::resources::Format, b: &[u8]) -> (f64, f64) {
    let n = texel(f);
    let n = n.max(1);
    let texels = (b.len() / n).max(1);
    let lit = b.chunks(n).filter(|t| t.iter().any(|&x| x != 0)).count();
    let max = decode(f, b).map_or_else(|| f64::from(b.iter().copied().max().unwrap_or(0)), |v| v.iter().copied().filter(|x| x.is_finite()).fold(0f32, f32::max) as f64);
    (lit as f64 / texels as f64, max)
}

/// The share of texels that differ by more than a little (1/255 of an 8-bit channel, 1e-3
/// relative for floats).
pub(super) fn differing(f: victory_backend::resources::Format, a: &[u8], b: &[u8]) -> f64 {
    let n = texel(f);
    let n = n.max(1);
    let texels = (a.len() / n).max(1);
    if let (Some(x), Some(y)) = (decode(f, a), decode(f, b)) {
        let per = x.len() / texels.max(1);
        let d = x.chunks(per.max(1)).zip(y.chunks(per.max(1))).filter(|(p, q)| p.iter().zip(q.iter()).any(|(u, v)| (u - v).abs() > 1e-3 * u.abs().max(v.abs()).max(1.0) && !(u.is_nan() && v.is_nan()))).count();
        return d as f64 / texels as f64;
    }
    let d = a.chunks(n).zip(b.chunks(n)).filter(|(p, q)| p.iter().zip(q.iter()).any(|(u, v)| u.abs_diff(*v) > 1)).count();
    d as f64 / texels as f64
}

fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = if e == 0 {
        m as f32 * 2f32.powi(-24)
    } else if e == 31 {
        if m == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits(((e + 112) << 23) | (m << 13))
    };
    if s != 0 { -v } else { v }
}

/// Small unsigned floats of `bits` mantissa bits over a 5-bit exponent.
fn small(v: u32, mbits: u32) -> f32 {
    let e = (v >> mbits) & 0x1f;
    let m = v & ((1 << mbits) - 1);
    if e == 0 {
        m as f32 / (1 << mbits) as f32 * 2f32.powi(-14)
    } else if e == 31 {
        f32::INFINITY
    } else {
        (1.0 + m as f32 / (1 << mbits) as f32) * 2f32.powi(e as i32 - 15)
    }
}

/// Float formats as floats, channel by channel.
fn decode(f: victory_backend::resources::Format, b: &[u8]) -> Option<Vec<f32>> {
    use victory_backend::resources::Format::*;
    Some(match f {
        Rgba16Float | Rg16Float | R16Float => b.as_chunks::<2>().0.iter().map(|c| half(u16::from_le_bytes(*c))).collect(),
        R32Float | D32Float | D32FloatS8 | Rg32Float | Rgba32Float => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        Rg11b10Float => b
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| {
                let w = u32::from_le_bytes(*c);
                [small(w & 0x7ff, 6), small((w >> 11) & 0x7ff, 6), small(w >> 22, 5)]
            })
            .collect(),
        _ => return None,
    })
}

/// A displayable 8-bit RGBA image of the first mip, or `None` for formats not shown.
pub(super) fn to_rgba8(f: victory_backend::resources::Format, b: &[u8], w: usize, h: usize, row: usize) -> Option<Vec<u8>> {
    use victory_backend::resources::Format::*;
    let mut out = Vec::with_capacity(w * h * 4);
    let tone = |v: f32| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 };
    for y in 0..h {
        let r = b.get(y * row..)?;
        for x in 0..w {
            let px: [u8; 4] = match f {
                Rgba8Unorm | Rgba8UnormSrgb | Rgba8Uint => r.get(x * 4..x * 4 + 4)?.try_into().ok()?,
                Bgra8Unorm | Bgra8UnormSrgb => {
                    let p = r.get(x * 4..x * 4 + 4)?;
                    [p[2], p[1], p[0], p[3]]
                }
                R8Unorm | A8Unorm | R8Uint => {
                    let v = *r.get(x)?;
                    [v, v, v, 255]
                }
                Rgb10a2Unorm => {
                    let w = u32::from_le_bytes(r.get(x * 4..x * 4 + 4)?.try_into().ok()?);
                    [((w & 0x3ff) >> 2) as u8, ((w >> 12) & 0xff) as u8, ((w >> 22) & 0xff) as u8, 255]
                }
                D32Float | D32FloatS8 | R32Float => {
                    let v = f32::from_le_bytes(r.get(x * 4..x * 4 + 4)?.try_into().ok()?);
                    let g = (v.clamp(0.0, 1.0) * 255.0) as u8;
                    [g, g, g, 255]
                }
                R16Unorm | D16Unorm => {
                    let g = r.get(x * 2 + 1).copied()?;
                    [g, g, g, 255]
                }
                Rgba16Float | Rg16Float | R16Float | Rg11b10Float | Rg32Float | Rgba32Float => {
                    let (_, n) = f.block();
                    let v = decode(f, r.get(x * n..x * n + n)?)?;
                    let c = |i: usize| v.get(i).copied().map_or(0, tone);
                    [c(0), c(1), c(2), 255]
                }
                _ => return None,
            };
            out.extend_from_slice(&px);
        }
    }
    Some(out)
}

/// Writes the images on every core (zlib is most of a replay's results time).
#[allow(clippy::type_complexity)]
pub(super) fn write_pngs(pngs: &mut Vec<(PathBuf, u32, u32, Vec<u8>)>) {
    let work = std::sync::Mutex::new(std::mem::take(pngs).into_iter());
    let threads = victory_platform::cpu::parallelism().unwrap_or(8);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some((path, w, h, rgba)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() {
                    let _ = write_png(&path, w, h, &rgba);
                }
            });
        }
    });
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    !data.iter().fold(!0u32, |c, &b| t[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8))
}

/// An 8-bit RGBA PNG.
pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut raw = Vec::with_capacity(rgba.len() + h as usize);
    for row in rgba.chunks((w as usize * 4).max(1)) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut c = kind.to_vec();
        c.extend_from_slice(data);
        png.extend_from_slice(&c);
        png.extend_from_slice(&crc32(&c).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 1));
    chunk(b"IEND", &[]);
    std::fs::write(path, png)
}

/// The targets of two `result.tsv` files that differ (by hash), as lines of text.
/// A 16 x 9 grid of the image's means (each of three channels as shown, `to_rgba8`; formats not
/// shown: the mean of their bytes), as hex: what `compare` measures a visible change by.
pub(super) fn signature(f: victory_backend::resources::Format, b: &[u8], w: usize, h: usize, row: usize) -> String {
    let (gw, gh) = (16usize, 9usize);
    let mut sums = vec![0f64; gw * gh * 3];
    let mut counts = vec![0f64; gw * gh];
    if let Some(rgba) = to_rgba8(f, b, w, h, row) {
        for y in 0..h {
            for x in 0..w {
                let c = (y * gh / h.max(1)) * gw + x * gw / w.max(1);
                for ch in 0..3 {
                    sums[c * 3 + ch] += f64::from(rgba[(y * w + x) * 4 + ch]);
                }
                counts[c] += 1.0;
            }
        }
    } else {
        let rows = b.len() / row.max(1);
        for y in 0..rows {
            for (x, v) in b[y * row..(y + 1) * row].iter().enumerate() {
                let c = (y * gh / rows.max(1)) * gw + x * gw / row.max(1);
                for ch in 0..3 {
                    sums[c * 3 + ch] += f64::from(*v);
                }
                counts[c] += 1.0;
            }
        }
    }
    sums.iter().enumerate().map(|(i, s)| format!("{:02x}", (s / counts[i / 3].max(1.0)).round().clamp(0.0, 255.0) as u8)).collect()
}

/// How far apart two signatures are: the largest difference of one cell's channel (0 to 255).
fn signature_distance(a: &str, b: &str) -> Option<u32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let byte = |s: &str, i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(0);
    Some((0..a.len() / 2).map(|i| u32::from(byte(a, 2 * i).abs_diff(byte(b, 2 * i)))).max().unwrap_or(0))
}

/// What two replays of one capture may differ by without a change of code: the frame's own work
/// is not deterministic (atomics), and two replays of capture-1780 differed by up to 8.5 (of 255)
/// in a cell; a target further apart than this changed visibly.
pub const VISIBLE: u32 = 12;

pub fn compare(a: &Path, b: &Path) -> Result<Vec<String>, String> {
    compare_with(a, b, None)
}

/// `compare`, allowing each target the larger of the noise beside `a` and in `extra` (a
/// `noise.tsv`); `buffer` rows (a snapshot's pages) whose digests differ are reported unless the
/// noise names them (`buffer:<key>`: they differed between plays of the same code).
pub fn compare_with(a: &Path, b: &Path, extra: Option<&Path>) -> Result<Vec<String>, String> {
    let read = |p: &Path| -> Result<BTreeMap<String, Vec<String>>, String> {
        Ok(std::fs::read_to_string(p)
            .map_err(|e| format!("{}: {e}", p.display()))?
            .lines()
            .filter_map(|l| {
                let c: Vec<String> = l.split('\t').map(str::to_owned).collect();
                (c.first().map(String::as_str) == Some("target") && c.len() > 4).then(|| (c[1].clone(), c))
            })
            .collect())
    };
    let (x, y) = (read(a)?, read(b)?);
    // What each target moved by between two replays of the baseline's code, if measured
    // (`noise.tsv` beside the baseline's result.tsv, written by `noise`).
    let mut noise: HashMap<String, u32> = HashMap::new();
    for p in [a.parent().map(|d| d.join("noise.tsv")), extra.map(Path::to_path_buf)].into_iter().flatten() {
        for l in std::fs::read_to_string(p).unwrap_or_default().lines() {
            if let Some((k, v)) = l.split_once('\t').and_then(|(k, v)| Some((k.to_owned(), v.parse::<u32>().ok()?))) {
                let e = noise.entry(k).or_insert(0);
                *e = (*e).max(v);
            }
        }
    }
    let mut out = Vec::new();
    let buffers = |p: &Path| -> BTreeMap<String, (String, String)> {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (c.first() == Some(&"buffer") && c.len() > 3).then(|| (c[1].to_owned(), (c[2].to_owned(), c[3].to_owned())))
            })
            .collect()
    };
    let (bx, by) = (buffers(a), buffers(b));
    for (k, (pages, h)) in &by {
        match bx.get(k) {
            Some((_, o)) if o != h && noise.get(&format!("buffer:{k}")).is_none_or(|n| *n == 0) => out.push(format!("changed\tbuffer:{k}\t{pages} pages")),
            None => out.push(format!("new\tbuffer:{k}\t{pages} pages")),
            _ => {}
        }
    }
    for (k, c) in &y {
        match x.get(k) {
            None => out.push(format!("new\t{k}\t{}\t{}", c[2], c[3])),
            Some(o) if o[4] != c[4] => {
                // Changed bytes; visibly so when the signatures are further apart than replays
                // of unchanged code are.
                let d = match (o.get(10), c.get(10)) {
                    (Some(x), Some(y)) => signature_distance(x, y),
                    _ => None,
                };
                let allowed = noise.get(k).map_or(VISIBLE, |n| VISIBLE.max(n + VISIBLE));
                let how = match d {
                    Some(d) if d <= allowed => continue,
                    Some(d) => format!("visibly {d}"),
                    None => "bytes".to_owned(),
                };
                out.push(format!("changed\t{k}\t{}\t{}\t{how}\tlit {} -> {}\tmax {} -> {}", c[2], c[3], o[5], c[5], o[6], c[6]))
            }
            _ => {}
        }
    }
    for k in x.keys().filter(|k| !y.contains_key(*k)) {
        out.push(format!("gone\t{k}"));
    }
    Ok(out)
}

/// For each of `keys` (targets by key, as `result.tsv` names them): how far it moved between two
/// replays, whatever the noise: the lines `--compare --watch` prints for the targets a change is
/// meant to reach (the lit HDR target before the temporal resolve, the presented frame).
pub fn watch(a: &Path, b: &Path, keys: &[String]) -> Result<Vec<String>, String> {
    let read = |p: &Path| -> Result<HashMap<String, Vec<String>>, String> {
        Ok(std::fs::read_to_string(p)
            .map_err(|e| format!("{}: {e}", p.display()))?
            .lines()
            .filter_map(|l| {
                let c: Vec<String> = l.split('\t').map(str::to_owned).collect();
                (c.first().map(String::as_str) == Some("target") && c.len() > 10).then(|| (c[1].clone(), c))
            })
            .collect())
    };
    let (x, y) = (read(a)?, read(b)?);
    let presented = x.values().find(|c| c[9] == "presented").map(|c| c[1].clone());
    let mut out = Vec::new();
    for k in keys.iter().cloned().chain(presented) {
        let (Some(o), Some(c)) = (x.get(&k), y.get(&k)) else {
            out.push(format!("watched\t{k}\tnot in both"));
            continue;
        };
        let d = signature_distance(&o[10], &c[10]).map_or("?".into(), |d| d.to_string());
        out.push(format!("watched\t{k}\t{}\t{}\tdistance {d} (visible above {VISIBLE} plus its noise)\tlit {} -> {}\tmax {} -> {}", c[2], c[3], o[5], c[5], o[6], c[6]));
    }
    Ok(out)
}

/// How far each target of two replays of the same code moved (`compare`'s distance), as the
/// lines of `noise.tsv`: what a later `compare` with the first allows each target beyond `VISIBLE`.
pub fn noise(a: &Path, b: &Path) -> Result<Vec<String>, String> {
    let read = |p: &Path| -> Result<HashMap<String, String>, String> {
        Ok(std::fs::read_to_string(p)
            .map_err(|e| format!("{}: {e}", p.display()))?
            .lines()
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (c.first() == Some(&"target") && c.len() > 10).then(|| (c[1].to_owned(), c[10].to_owned()))
            })
            .collect())
    };
    let (x, y) = (read(a)?, read(b)?);
    let mut out: Vec<String> = x.iter().filter_map(|(k, s)| Some(format!("{k}\t{}", signature_distance(s, y.get(k)?)?))).collect();
    out.sort();
    Ok(out)
}

/// How the `buffer` rows (a snapshot's pages) of `repeat` plays in `out` differ from the first
/// play's: each run's count of plays it differed in goes into `out/noise.tsv` as `buffer:<key>`.
pub fn buffer_noise(out: &Path, repeat: u32) -> Result<Vec<(String, String)>, String> {
    let rows = |p: &Path| -> BTreeMap<String, String> {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (c.first() == Some(&"buffer") && c.len() > 3).then(|| (c[1].to_owned(), c[3].to_owned()))
            })
            .collect()
    };
    let first = rows(&out.join("result.tsv"));
    let mut noisy: BTreeMap<String, u32> = BTreeMap::new();
    for n in 2..=repeat {
        let other = rows(&out.join(format!("repeat-{n}")).join("result.tsv"));
        for (k, h) in &first {
            if other.get(k) != Some(h) {
                *noisy.entry(k.clone()).or_insert(0) += 1;
            }
        }
    }
    let mut text = std::fs::read_to_string(out.join("noise.tsv")).unwrap_or_default();
    for (k, n) in &noisy {
        text += &format!("buffer:{k}\t{n}\n");
    }
    std::fs::write(out.join("noise.tsv"), text).map_err(|e| e.to_string())?;
    Ok(vec![("buffers".into(), format!("{} runs of written pages, {} differ between plays", first.len(), noisy.len()))])
}

/// Where the commands of the programs whose hash starts with `prefix` run in the capture in
/// `dir`: a line each, `exec:list:cmd`, its place among the execution's commands, the kind and
/// the pipeline (for `--cut`). No GPU.
pub fn find(dir: &Path, prefix: &str) -> Result<String, String> {
    let frame = read_frame(&std::fs::read(dir.join("frame.bin")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let hit = |p: &u32| frame.pipes.get(*p as usize).is_some_and(|p| p.stages.iter().any(|s| s.hash.starts_with(prefix)));
    let mut out = String::new();
    for e in &frame.events {
        let Event::Execute { index, lists, .. } = e else { continue };
        let mut flat = 0;
        for (li, l) in lists.iter().enumerate() {
            for (ci, c) in l.iter().enumerate() {
                let (kind, pipe) = match c {
                    CmdRec::Dispatch { pipe, .. } => ("dispatch", Some(pipe)),
                    CmdRec::Draw { pipe, .. } => ("draw", Some(pipe)),
                    CmdRec::Refused { pipe, .. } => ("refused", Some(pipe)),
                    _ => ("", None),
                };
                if let Some(p) = pipe.filter(|p| hit(p)) {
                    let stages: Vec<String> = frame.pipes[*p as usize].stages.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
                    out += &format!("{index}:{li}:{ci}\t{index}:{flat}\t{kind}\t#{p}\t{}\n", stages.join(" "));
                }
                flat += 1;
            }
        }
    }
    Ok(out)
}

/// What execution `index` of the capture in `dir` does, a line a command (pipelines by their
/// shaders, textures by key and format), for finding what a diverging execution ran. No GPU.
pub fn listing(dir: &Path, index: u32) -> Result<String, String> {
    let frame = read_frame(&std::fs::read(dir.join("frame.bin")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut formats: HashMap<u64, String> = HashMap::new();
    for e in &frame.events {
        if let Event::Textures { added, .. } = e {
            for r in added {
                let f = r.desc.map_or("?".to_owned(), |d| format!("{:?} {}x{}", d.format, d.width, d.height));
                formats.insert(r.key, f);
            }
        }
    }
    let tex = |r: &TexRef| format!("{:#x}({})", r.key, formats.get(&r.key).map_or("?", String::as_str));
    let pipe = |i: &u32| frame.pipes.get(*i as usize).map_or("?".to_owned(), |p| format!("#{i} {} [{}]", p.kind, p.stages.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect::<Vec<_>>().join(", ")));
    let mut out = String::new();
    for e in &frame.events {
        let Event::Execute { index: i, queue, lists, .. } = e else { continue };
        if *i != index {
            continue;
        }
        out += &format!("execution {i} on queue {queue:#x}: {} lists\n", lists.len());
        for (n, l) in lists.iter().enumerate() {
            for c in l {
                let line = match c {
                    CmdRec::Dispatch { pipe: p, groups, indirect, .. } => format!("dispatch {} groups {groups:?} indirect {indirect:?}", pipe(p)),
                    CmdRec::Draw { pipe: p, color, depth, call, indirect, .. } => format!("draw {} into {:?} depth {} {call:?} indirect {indirect:?}", pipe(p), color.iter().map(&tex).collect::<Vec<_>>(), depth.as_ref().map_or("-".into(), &tex)),
                    CmdRec::Clear { color, depth, .. } => format!("clear {} {}", color.as_ref().map_or("-".into(), |c| format!("{} {:?}", tex(&c.0), c.1)), depth.as_ref().map_or("-".into(), |d| format!("{} {:?} {:?}", tex(&d.0), d.1, d.2))),
                    CmdRec::ClearTexture { texture, value, .. } => format!("clear_texture {} {value:?}", tex(texture)),
                    CmdRec::CopyTexture { src, dst, .. } => format!("copy_texture {} -> {}", tex(src), tex(dst)),
                    CmdRec::CopyBufferToTexture { src, dst, .. } => format!("copy_buffer_to_texture {src:#x} -> {}", tex(dst)),
                    CmdRec::CopyTextureToBuffer { src, dst, .. } => format!("copy_texture_to_buffer {} -> {dst:#x}", tex(src)),
                    CmdRec::Refused { pipe: p, groups, indirect, .. } => format!("REFUSED in the capture: dispatch {} groups {groups:?} indirect {indirect:?}", pipe(p)),
                    other => format!("{}", CmdRec::KIND_NAMES[other.kind()]),
                };
                out += &format!("  list {n}: {line}\n");
            }
        }
    }
    Ok(out)
}
