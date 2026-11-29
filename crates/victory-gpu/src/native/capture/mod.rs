//! One title frame written down, to run again without the title (`VICTORY_CAPTURE_FRAME`).
//!
//! Off unless `VICTORY_CAPTURE_FRAME=<dir>[,<trigger>][,all]` is set: then [`Recorder::from_env`]
//! makes a recorder when the host starts, shader containers are kept after their translation
//! (`pipeline::Shader::native`), and every execution carries one more fence signal. When the
//! trigger fires, the next frame (from one `PresentX` to the next, in the order the GPU is given
//! work) is captured into `<dir>/capture-<present>`:
//!
//! - `frame.bin` ([`rec::FrameFile`]): every execution of the frame in order (its queue, its
//!   lists' commands with all their arguments, the fences it signals), each title
//!   `ExecuteCommandLists` and present, and before the execution that first meets them, the
//!   pools, title mappings, descriptor heaps, descriptor views their records name, registered
//!   resources and title textures the host has, as the title made them; the frame's pipelines by
//!   what they were made from (title pipeline, stages, graphics state, which variant of it); the
//!   `ExecuteIndirect` records and count words the commands read, with their bytes at the end.
//! - `bulk.bin`: the bytes. Every resident, non-zero 16 KiB page of every pool at the frame's
//!   start, then before each execution the pages that changed while the GPU was idle (the CPU's
//!   writes), and after it the pages that changed while it ran (see [`pages`]); the shader
//!   containers by BLAKE3; the GPU's textures (render, depth and unordered-access targets, and
//!   textures a GPU copy wrote) read back at the frame's start, as inputs, and at its end, as the
//!   baseline; descriptor memory and texture memory that lies outside every pool.
//! - `manifest.txt`: counts, sizes, hashes, the commit and the switches in effect; its last line
//!   is `complete = true` once both files are written.
//!
//! The frame runs one execution at a time while it is captured: the GPU is idle at every scan.
//! Everything happens on the thread that holds the host's lock (`glue::TITLE`), where the work
//! goes to the GPU, except the file writes, which a thread of the recorder's does. The GPU waits
//! only for fences that work already given to it signals (`title::Ahead`: title fence waits stay
//! on the CPU) and Metal's completion handlers do not take the lock, so waiting for the GPU under
//! it cannot deadlock; each wait has a deadline all the same. Title threads that call the host
//! meanwhile wait for the lock.
//! After 64bitmango's replay recorder (VIctory-macOS, `crates/victory-gpu/src/replay`), which
//! does this for the Wine route's D3D12 calls.

#[cfg(target_os = "macos")]
pub mod oracle;
#[cfg(target_os = "macos")]
pub mod snapshot;
pub mod cut;
pub mod bench;
pub mod pages;
pub mod rec;
#[cfg(target_os = "macos")]
pub mod replay;
pub mod wire;

#[cfg(test)]
mod tests;

use super::host::NativeHost;
use super::list::{Cmd, NativeList, Root};
use super::textures::Textures;
use super::title::{Pipe, TargetFormats};
use rec::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use victory_backend::resources::{DrawCall, Format, HeapKind, PresentBackend, ResourceBackend, TexDim, TextureDesc, ViewDesc};
use wire::{Bytes, Wire};

/// `bulk.bin` record kinds.
pub const REC_PAGES: u8 = 1;
pub const REC_TEXTURE: u8 = 2;
pub const REC_CONTAINER: u8 = 3;
pub const REC_HEAP: u8 = 4;
pub const REC_TEXTURE_MEMORY: u8 = 5;
/// A depth twin's contents (`NativeHost::twin_list`): phase, depth texture's key, which (0 the
/// depth plane's twin, 1 the stencil plane's), whether the twins are newer, size, format, row.
pub const REC_TWIN: u8 = 6;

/// How long one wait for the GPU may take before the capture goes on without it (and says so).
const GPU_DEADLINE_MS: u64 = 60_000;

/// A `bulk.bin` record: its kind, its header (length first), then its payload packed
/// ([`wire::pack`]): method, raw length, stored length, stored bytes.
pub fn bulk_record(kind: u8, head: &[u8], raw: &[u8]) -> Vec<u8> {
    let (method, stored) = wire::pack(raw);
    let mut out = Vec::with_capacity(head.len() + stored.len() + 32);
    out.push(kind);
    (head.len() as u32).put(&mut out);
    out.extend_from_slice(head);
    out.push(method);
    (raw.len() as u64).put(&mut out);
    (stored.len() as u64).put(&mut out);
    out.extend_from_slice(&stored);
    out
}

/// One record of `bulk.bin` read back: kind, header, payload unpacked.
pub struct BulkRecord {
    pub kind: u8,
    pub head: Vec<u8>,
    pub raw: Vec<u8>,
}

/// Every record of `bulk.bin`'s bytes, in order.
pub fn read_bulk(bytes: &[u8]) -> Result<Vec<BulkRecord>, wire::Bad> {
    let mut d = wire::Dec::new(bytes);
    if d.take(8)? != wire::BULK_MAGIC {
        return Err(wire::Bad("not a capture's bulk file"));
    }
    if u32::get(&mut d)? != wire::VERSION {
        return Err(wire::Bad("a capture of another layout version"));
    }
    let mut out = Vec::new();
    while !d.bytes.is_empty() {
        let kind = u8::get(&mut d)?;
        let n = u32::get(&mut d)? as usize;
        let head = d.take(n)?.to_vec();
        let method = u8::get(&mut d)?;
        let raw_len = usize::get(&mut d)?;
        let stored_len = usize::get(&mut d)?;
        let raw = wire::unpack(method, d.take(stored_len)?, raw_len)?;
        out.push(BulkRecord { kind, head, raw });
    }
    Ok(out)
}

/// When to capture.
#[derive(Clone, Debug, PartialEq)]
pub enum Trigger {
    /// `f<n>`: the frame that starts at the `n`th present.
    Frame(u64),
    /// `<s>s`: the first frame that starts that many seconds after the host started.
    Seconds(f64),
    /// `w<n>` (default `w20`): the first frame after `n` frames that ran world work (mesh
    /// dispatches or `ExecuteIndirect` records), so that the world's shaders are made by then.
    World(u64),
}

/// `VICTORY_CAPTURE_FRAME` read.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub dir: PathBuf,
    pub trigger: Trigger,
    /// `all`: read every page of every pool, not only those the kernel says are resident.
    pub all: bool,
    /// The variable as given.
    pub text: String,
}

impl Settings {
    /// `<dir>[,<trigger>][,all]`; `None` without a folder or with a part it does not know.
    pub fn parse(text: &str) -> Option<Settings> {
        let mut parts = text.split(',').map(str::trim);
        let dir = parts.next().filter(|d| !d.is_empty())?;
        let mut s = Settings { dir: PathBuf::from(dir), trigger: Trigger::World(20), all: false, text: text.to_owned() };
        for p in parts {
            if p == "all" {
                s.all = true;
            } else if let Some(n) = p.strip_prefix('f') {
                s.trigger = Trigger::Frame(n.parse().ok()?);
            } else if let Some(n) = p.strip_prefix('w') {
                s.trigger = Trigger::World(n.parse().ok()?);
            } else {
                s.trigger = Trigger::Seconds(p.strip_suffix('s')?.parse().ok()?);
            }
        }
        Some(s)
    }

    fn from_env() -> Option<Settings> {
        let text = std::env::var("VICTORY_CAPTURE_FRAME").ok().filter(|v| !v.is_empty())?;
        let s = Settings::parse(&text);
        if s.is_none() {
            tracing::warn!(value = %text, "VICTORY_CAPTURE_FRAME not understood: <dir>[,f<present>|,w<world frames>|,<seconds>s][,all]");
        }
        s
    }
}

/// While a replay runs: the resource descriptions of the captured frame's texture objects, by
/// object address, which code that reads a resource object's description reads instead
/// (`resource::texture_desc`); there are no objects at those addresses.
static REPLAYED_DESCS: std::sync::OnceLock<std::sync::RwLock<HashMap<usize, ([u32; 14], u64)>>> = std::sync::OnceLock::new();

pub fn replayed_descs() -> Option<std::sync::RwLockReadGuard<'static, HashMap<usize, ([u32; 14], u64)>>> {
    REPLAYED_DESCS.get().map(|m| m.read().unwrap_or_else(|e| e.into_inner()))
}

/// `victory replay`: title ranges mapped at `SHADOW` above their own address (this process
/// cannot have them where the title had them), start to end.
static SHADOWED: std::sync::OnceLock<std::sync::RwLock<BTreeMap<u64, u64>>> = std::sync::OnceLock::new();

/// How far above itself title address `at` is mapped in this process: 0 but in a replay, for
/// a range it moved (`replay::Memory::map`).
pub fn shadow(at: u64) -> u64 {
    let Some(s) = SHADOWED.get() else { return 0 };
    let s = s.read().unwrap_or_else(|e| e.into_inner());
    s.range(..=at).next_back().filter(|(_, e)| at < **e).map_or(0, |_| SHADOW)
}

/// The distance [`shadow`] gives: past every title address (2^40) and this process's own.
pub const SHADOW: u64 = 0x1000_0000_0000;

/// Notes that `[at, at + len)` of title memory is mapped at `at + SHADOW` in this process.
pub fn shadowed(at: u64, len: u64) {
    SHADOWED.get_or_init(Default::default).write().unwrap_or_else(|e| e.into_inner()).insert(at, at + len);
}

/// This process replays a capture: no resource object is real.
pub fn replaying() {
    REPLAYED_DESCS.get_or_init(Default::default);
}

/// Notes a replayed texture object's description (see [`replayed_descs`]).
pub fn replayed_desc(key: usize, desc: [u32; 14], memory: u64) {
    REPLAYED_DESCS.get_or_init(Default::default).write().unwrap_or_else(|e| e.into_inner()).insert(key, (desc, memory));
}

/// Whether a capture is asked for (read once): shader containers are then kept after their
/// translation, for the capture to hold them.
pub fn armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAPTURE_FRAME").is_some_and(|v| !v.is_empty()))
}

/// What the recorder reads of the title's host at each step (shared borrows of `Title`'s fields).
pub struct Seen<'a, B: PresentBackend> {
    pub host: &'a NativeHost<B>,
    pub textures: &'a Textures<B>,
    pub pipelines: &'a HashMap<usize, Pipe<B>>,
    pub console_pipes: &'a HashMap<(usize, TargetFormats), Pipe<B>>,
    pub thread_pipes: &'a HashMap<usize, Pipe<B>>,
    pub rect_pipes: &'a HashMap<(usize, TargetFormats, Vec<u32>), Pipe<B>>,
    pub queues: &'a HashMap<usize, Arc<B::Queue>>,
    pub fences: &'a HashMap<usize, Arc<B::Fence>>,
}

enum State<B: PresentBackend> {
    Waiting,
    Capturing(Box<Frame<B>>),
    Done(Option<std::thread::JoinHandle<()>>),
}

/// The recorder a `Title` keeps while a capture is asked for.
pub struct Recorder<B: PresentBackend> {
    settings: Settings,
    state: State<B>,
    started: std::time::Instant,
    /// Presents so far, frames so far that ran world work, and whether the current one did.
    presents: u64,
    world_frames: u64,
    world_now: bool,
    /// A fence of the recorder's per title queue, signalled by every execution, and its last value.
    tracking: HashMap<usize, (Arc<B::Fence>, u64)>,
}

/// The recorder's slot in `Title`.
pub type Slot<B> = RefCell<Option<Box<Recorder<B>>>>;

impl<B: PresentBackend> Recorder<B> {
    pub fn from_env() -> Option<Box<Recorder<B>>> {
        Settings::from_env().map(Recorder::new)
    }

    pub fn new(settings: Settings) -> Box<Recorder<B>> {
        tracing::info!(settings = %settings.text, trigger = ?settings.trigger, "frame capture armed");
        Box::new(Recorder {
            settings,
            state: State::Waiting,
            started: std::time::Instant::now(),
            presents: 0,
            world_frames: 0,
            world_now: false,
            tracking: HashMap::new(),
        })
    }

    /// Whether the capture is written (or failed) and nothing more is recorded.
    pub fn done(&self) -> bool {
        matches!(self.state, State::Done(_))
    }

    /// Waits for the files to be written (tests).
    pub fn wait_written(&mut self) {
        if let State::Done(h) = &mut self.state
            && let Some(h) = h.take()
        {
            let _ = h.join();
        }
    }

    fn tracking_signal(&mut self, host: &NativeHost<B>, queue: usize) -> Option<(Arc<B::Fence>, u64)> {
        let entry = match self.tracking.entry(queue) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert((Arc::new(host.backend.create_fence(0).ok()?), 0)),
        };
        entry.1 += 1;
        Some((entry.0.clone(), entry.1))
    }

    /// Waits until every title queue has finished what it was given: the tracking fences of
    /// queues that executed while armed, and a signal of a new one on queues that did not.
    fn drain(&mut self, seen: &Seen<B>) -> bool {
        let mut ok = true;
        let keys: Vec<usize> = seen.queues.keys().copied().collect();
        for k in keys {
            if !self.tracking.contains_key(&k)
                && let Some((f, v)) = self.tracking_signal(seen.host, k)
                && let Some(q) = seen.queues.get(&k)
                && seen.host.execute(q, &[], &[], &[(&*f, v)]).is_err()
            {
                ok = false;
                continue;
            }
            if let Some((f, v)) = self.tracking.get(&k) {
                ok &= seen.host.backend.wait(f, *v, GPU_DEADLINE_MS);
            }
        }
        ok
    }
}

/// `NativeHost::execute` of the title's work on title queue `queue`, as the recorder in `slot`
/// (if any) wants it: plain when none, with a tracking signal while armed, written down and run
/// alone while a frame is captured.
pub fn run<B: PresentBackend>(
    slot: &Slot<B>,
    seen: &Seen<B>,
    queue: usize,
    q: &B::Queue,
    lists: &[&NativeList<B>],
    waits: &[(&B::Fence, u64)],
    signals: &[(&B::Fence, u64)],
) -> Result<(), String> {
    let mut slot = slot.borrow_mut();
    // `VICTORY_PARALLEL_LISTS=1`: prepared and encoded by the machine's performance cores (while a
    // frame is captured, on this thread alone).
    let threads = super::host::list_threads();
    let Some(r) = slot.as_deref_mut() else {
        return seen.host.execute_lists(q, lists, waits, signals, threads);
    };
    match &mut r.state {
        State::Done(_) => seen.host.execute_lists(q, lists, waits, signals, threads),
        State::Waiting => {
            if lists.iter().flat_map(|l| l.cmds.iter()).any(cmd_world) {
                r.world_now = true;
            }
            let Some((f, v)) = r.tracking_signal(seen.host, queue) else {
                return seen.host.execute_lists(q, lists, waits, signals, threads);
            };
            let mut all = signals.to_vec();
            all.push((&*f, v));
            seen.host.execute_lists(q, lists, waits, &all, threads)
        }
        State::Capturing(_) => {
            if lists.iter().flat_map(|l| l.cmds.iter()).any(cmd_world) {
                r.world_now = true;
            }
            let tracked = r.tracking_signal(seen.host, queue);
            let State::Capturing(frame) = &mut r.state else { unreachable!() };
            frame.execute(seen, queue, q, lists, waits, signals, tracked)
        }
    }
}

/// The title's `ExecuteCommandLists` on `queue` (its textures were just brought in step).
pub fn submitted<B: PresentBackend>(slot: &Slot<B>, queue: usize, segments: usize) {
    if let Some(r) = slot.borrow_mut().as_deref_mut()
        && let State::Capturing(f) = &mut r.state
    {
        f.file.events.push(Event::Submit { queue: queue as u64, segments: segments as u32 });
        f.stats.submits += 1;
    }
}

/// A present the GPU was given, of `texture`.
pub fn presented<B: PresentBackend>(slot: &Slot<B>, seen: &Seen<B>, texture: &B::Texture) {
    if let Some(r) = slot.borrow_mut().as_deref_mut()
        && let State::Capturing(f) = &mut r.state
    {
        let t = f.tex_ref(seen, texture);
        f.file.events.push(Event::Present { key: t.key });
        f.stats.presents += 1;
    }
}

/// Whether a recorder in `slot` still wants frame boundaries.
pub fn wants_marks<B: PresentBackend>(slot: &Slot<B>) -> bool {
    slot.borrow().as_deref().is_some_and(|r| !r.done())
}

/// A frame boundary, in the GPU's order: the title presented title texture `key` on a queue
/// whose earlier work has all been given to the GPU. Starts or ends the capture.
pub fn boundary<B: PresentBackend>(slot: &Slot<B>, seen: &Seen<B>, key: usize) {
    let mut slot = slot.borrow_mut();
    let Some(r) = slot.as_deref_mut() else { return };
    r.presents += 1;
    let world = std::mem::take(&mut r.world_now);
    match &mut r.state {
        State::Done(_) => {}
        State::Waiting => {
            r.world_frames += u64::from(world);
            let go = r.presents.is_multiple_of(16) && std::fs::remove_file(r.settings.dir.join("go")).is_ok();
            let seconds = r.started.elapsed().as_secs_f64();
            let fire = go
                || match r.settings.trigger {
                    Trigger::Frame(n) => r.presents >= n,
                    Trigger::Seconds(s) => seconds >= s,
                    Trigger::World(n) => r.world_frames >= n,
                };
            if !fire {
                return;
            }
            let trigger = if go { "the go file".to_owned() } else { format!("{:?}", r.settings.trigger) };
            let drained = r.drain(seen);
            match Frame::start(seen, &r.settings, trigger, r.presents, seconds, drained) {
                Ok(f) => r.state = State::Capturing(f),
                Err(e) => {
                    tracing::warn!(error = %e, "the frame capture could not start");
                    r.state = State::Done(None);
                }
            }
        }
        State::Capturing(_) => {
            let drained = r.drain(seen);
            let State::Capturing(f) = std::mem::replace(&mut r.state, State::Done(None)) else { unreachable!() };
            let handle = f.end(seen, key, world, drained);
            r.state = State::Done(Some(handle));
        }
    }
}

/// The title textures a command writes by name (targets, clears, copy destinations).
fn written_keys(c: &CmdRec) -> Vec<u64> {
    match c {
        CmdRec::Draw { color, depth, .. } => color.iter().chain(depth).map(|t| t.key).collect(),
        CmdRec::Clear { color, depth, .. } => color.iter().map(|c| c.0.key).chain(depth.iter().map(|d| d.0.key)).collect(),
        CmdRec::ClearTexture { texture, .. } => vec![texture.key],
        CmdRec::CopyTexture { dst, .. } | CmdRec::CopyBufferToTexture { dst, .. } => vec![dst.key],
        CmdRec::Dispatch { .. } | CmdRec::Copy { .. } | CmdRec::Fill { .. } | CmdRec::CopyTextureToBuffer { .. } | CmdRec::ClearBuffer { .. } | CmdRec::Refused { .. } => Vec::new(),
    }
}

/// Whether `c` is world work: a mesh dispatch, or an `ExecuteIndirect` record.
fn cmd_world<B: PresentBackend>(c: &Cmd<B>) -> bool {
    match c {
        Cmd::Dispatch { indirect, .. } => indirect.is_some(),
        Cmd::Draw { call, indirect, .. } => indirect.is_some() || matches!(call, DrawCall::Mesh { .. }),
        _ => false,
    }
}

/// What goes to the writer thread.
enum Msg {
    Record(Vec<u8>),
    Finish { frame: Vec<u8>, manifest: Vec<(String, String)> },
}

#[derive(Default)]
struct Stats {
    base: pages::Scan,
    pre: pages::Scan,
    post: pages::Scan,
    end: pages::Scan,
    scans: u32,
    executes: u32,
    signal_executes: u32,
    lists: u32,
    cmds: [u64; CMD_KINDS],
    world_cmds: u64,
    refused: u64,
    submits: u32,
    presents: u32,
    containers: u32,
    container_bytes: u64,
    gpu_textures: u32,
    twins: u32,
    digest_seconds: f64,
    texture_raw: [u64; 2],
    texture_stored: [u64; 2],
    textures_not_read: BTreeSet<u64>,
    outside_textures: u32,
    outside_heaps: u32,
    unknown_textures: u32,
    timeouts: u32,
    gpu_seconds: f64,
    mapping_changes: u32,
    stall: f64,
    drained: bool,
}

/// What the recorder holds of a heap: its record and its descriptor bytes as last read.
struct HeapState {
    rec: HeapRec,
    bytes: Vec<u8>,
}

/// A frame being captured.
struct Frame<B: PresentBackend> {
    dir: PathBuf,
    sink: mpsc::Sender<Msg>,
    writer: Option<std::thread::JoinHandle<()>>,
    pages: pages::Pages,
    file: FrameFile,
    stats: Stats,
    threads: usize,
    /// Host pipeline (by address) to its index in `file.pipes`, and where each host pipeline the
    /// title's caches hold came from (made again when a pipeline is not found in it).
    pipe_ids: HashMap<usize, u32>,
    /// Refused dispatches' title pipelines, by object, to their index in `file.pipes`.
    refused_pipes: HashMap<usize, u32>,
    pipe_index: HashMap<usize, (usize, Variant)>,
    pipe_index_at: Option<u32>,
    /// Host texture (by address) to the title texture and view it is, rebuilt when one is missing.
    tex_index: HashMap<usize, (u64, Option<ViewDesc>)>,
    tex_index_at: Option<u32>,
    unknown_tex: HashMap<usize, u32>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    containers: HashSet<[u8; 32]>,
    /// The registries as last written into `file.events`.
    pools: BTreeMap<u64, u64>,
    maps: (u64, BTreeSet<MapRec>),
    heaps: BTreeMap<u64, HeapState>,
    views: HashSet<(u32, u32)>,
    placed: HashMap<u64, (u64, [u32; 14])>,
    textures: BTreeMap<u64, bool>,
    resources: (u64, HashMap<u64, ResRec>),
    /// `ExecuteIndirect` records and count words the commands read, by address.
    records: BTreeMap<u64, &'static str>,
    executes: u32,
    _backend: std::marker::PhantomData<B>,
}

impl<B: PresentBackend> Frame<B> {
    fn start(seen: &Seen<B>, settings: &Settings, trigger: String, present: u64, seconds: f64, drained: bool) -> Result<Box<Frame<B>>, String> {
        let started = std::time::Instant::now();
        let mut dir = settings.dir.join(format!("capture-{present}"));
        if dir.exists() {
            dir = settings.dir.join(format!("capture-{present}-{}", std::process::id()));
        }
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let (sink, writer) = writer(&dir)?;
        let mut f = Box::new(Frame {
            dir,
            sink,
            writer: Some(writer),
            pages: pages::Pages::new(settings.all),
            file: FrameFile {
                settings: settings.text.clone(),
                trigger,
                present,
                seconds,
                console: console_name(),
                translator: victory_shader::SOURCE_HASH.to_owned(),
                page: pages::PAGE as u64,
                ..Default::default()
            },
            stats: Stats { drained, ..Default::default() },
            threads: pages::threads(),
            pipe_ids: HashMap::new(),
            refused_pipes: HashMap::new(),
            pipe_index: HashMap::new(),
            pipe_index_at: None,
            tex_index: HashMap::new(),
            tex_index_at: None,
            unknown_tex: HashMap::new(),
            containers: HashSet::new(),
            pools: BTreeMap::new(),
            maps: (u64::MAX, BTreeSet::new()),
            heaps: BTreeMap::new(),
            views: HashSet::new(),
            placed: HashMap::new(),
            textures: BTreeMap::new(),
            resources: (u64::MAX, HashMap::new()),
            records: BTreeMap::new(),
            executes: 0,
            _backend: std::marker::PhantomData,
        });
        tracing::info!(dir = %f.dir.display(), present, "frame capture: the frame starts (the title stands still while its memory is read)");
        f.sync(seen);
        f.scan(seen, pages::Phase::Base);
        f.outside_textures(seen);
        f.read_textures(seen, 0, None);
        f.stats.stall += started.elapsed().as_secs_f64();
        Ok(f)
    }

    fn send(&self, record: Vec<u8>) {
        let _ = self.sink.send(Msg::Record(record));
    }

    fn scan(&mut self, seen: &Seen<B>, phase: pages::Phase) {
        let sink = std::sync::Mutex::new(self.sink.clone());
        let send = |r: Vec<u8>| {
            let _ = sink.lock().unwrap_or_else(|e| e.into_inner()).send(Msg::Record(r));
        };
        let (scan, _) = self.pages.scan(&seen.host.memory(), phase, self.threads, &send);
        self.stats.scans += 1;
        match phase {
            pages::Phase::Base => self.stats.base = scan,
            pages::Phase::Pre(_) => self.stats.pre.add(&scan),
            pages::Phase::Post(_) => self.stats.post.add(&scan),
            pages::Phase::End => self.stats.end = scan,
        }
    }

    /// Brings the registries in `file.events` up to date with the host: what is new or gone.
    fn sync(&mut self, seen: &Seen<B>) {
        let table = seen.host.memory();
        // Pools and title mappings.
        if table.generation() != self.maps.0 {
            let (generation, maps) = table.mappings();
            let pools: BTreeMap<u64, u64> = table.pool_list().iter().map(|p| (p.id as u64, p.len as u64)).collect();
            let added: Vec<PoolRec> = pools.iter().filter(|(id, _)| !self.pools.contains_key(id)).map(|(&id, &len)| PoolRec { id, len }).collect();
            let removed: Vec<u64> = self.pools.keys().filter(|id| !pools.contains_key(id)).copied().collect();
            if !added.is_empty() || !removed.is_empty() {
                self.file.events.push(Event::Pools { added, removed });
            }
            self.pools = pools;
            let now: BTreeSet<MapRec> = maps
                .iter()
                .map(|(at, len, pool, offset)| MapRec { at: *at as u64, len: *len as u64, pool: pool.id as u64, offset: *offset as u64 })
                .collect();
            let added: Vec<MapRec> = now.difference(&self.maps.1).copied().collect();
            let removed: Vec<MapRec> = self.maps.1.difference(&now).copied().collect();
            if !added.is_empty() || !removed.is_empty() {
                if self.maps.0 != u64::MAX {
                    self.stats.mapping_changes += 1;
                }
                self.file.events.push(Event::Mappings { added, removed });
            }
            self.maps = (generation, now);
        }
        self.sync_heaps(seen);
        // Registered resources.
        let (epoch, registered) = seen.host.registered();
        if epoch != self.resources.0 {
            let now: HashMap<u64, ResRec> = registered
                .into_iter()
                .map(|(k, r)| (k as u64, r.map_or(ResRec::Texture, |(a, l)| ResRec::Buffer(a, l))))
                .collect();
            let mut added: Vec<(u64, ResRec)> = now.iter().filter(|(k, r)| self.resources.1.get(k) != Some(r)).map(|(k, r)| (*k, r.clone())).collect();
            let mut removed: Vec<u64> = self.resources.1.keys().filter(|k| !now.contains_key(k)).copied().collect();
            added.sort_by_key(|a| a.0);
            removed.sort_unstable();
            if !added.is_empty() || !removed.is_empty() {
                self.file.events.push(Event::Resources { added, removed });
            }
            self.resources = (epoch, now);
        }
        // Title textures with a host texture.
        let removed: Vec<u64> = self.textures.keys().filter(|k| !seen.textures.contains_key(&(**k as usize))).copied().collect();
        let mut added = Vec::new();
        let mut keys: Vec<usize> = seen.textures.keys().filter(|k| !self.textures.contains_key(&(**k as u64))).copied().collect();
        keys.sort_unstable();
        let mut pairs = Vec::new();
        for k in keys {
            let rec = self.tex_rec(seen, k);
            self.textures.insert(k as u64, rec.gpu);
            if let Some(w) = seen.textures[&k].alias_of() {
                pairs.push((k as u64, w as u64));
            }
            added.push(rec);
        }
        for k in &removed {
            self.textures.remove(k);
        }
        if !added.is_empty() || !removed.is_empty() {
            self.file.events.push(Event::Textures { added, removed });
        }
        if !pairs.is_empty() {
            self.file.events.push(Event::Aliases { pairs });
        }
    }

    /// Heaps new and gone, the views their records name that were not seen before, and the
    /// descriptor bytes of heaps outside every pool when they changed.
    fn sync_heaps(&mut self, seen: &Seen<B>) {
        let table = seen.host.memory();
        let list = seen.host.heap_list();
        let mut added = Vec::new();
        let removed: Vec<u64> = self.heaps.keys().filter(|s| !list.iter().any(|h| h.start == **s)).copied().collect();
        for s in &removed {
            self.heaps.remove(s);
        }
        let mut records: Vec<[u32; 3]> = Vec::new();
        for h in &list {
            let step = if h.kind == HeapKind::Sampler { 16 } else { 32 };
            let len = h.count * step;
            let mut bytes = vec![0u8; len];
            if !super::safe_read(h.start as *const u8, &mut bytes) {
                // Part of it cannot be read: entry by entry.
                for (i, e) in bytes.chunks_mut(step).enumerate() {
                    super::safe_read((h.start + (i * step) as u64) as *const u8, e);
                }
            }
            let known = self.heaps.get(&h.start).map(|s| &s.bytes);
            let changed: Vec<usize> = match known {
                None => (0..h.count).collect(),
                Some(old) => (0..h.count).filter(|&i| old[i * step..][..12] != bytes[i * step..][..12]).collect(),
            };
            records.extend(changed.iter().map(|&i| {
                let r = &bytes[i * step..][..12];
                [0, 1, 2].map(|w| u32::from_le_bytes(r[4 * w..4 * w + 4].try_into().expect("4 bytes")))
            }));
            let state = match self.heaps.entry(h.start) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    let rec = HeapRec {
                        start: h.start,
                        kind: h.kind,
                        count: h.count as u64,
                        in_pool: table.mapping_at(h.start).is_some(),
                    };
                    if !rec.in_pool {
                        self.stats.outside_heaps += 1;
                    }
                    added.push(rec.clone());
                    e.insert(HeapState { rec, bytes: Vec::new() })
                }
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            };
            if !state.rec.in_pool && (state.bytes != bytes) {
                let mut head = Vec::new();
                h.start.put(&mut head);
                self.executes.put(&mut head);
                let r = bulk_record(REC_HEAP, &head, &bytes);
                let _ = self.sink.send(Msg::Record(r));
            }
            state.bytes = bytes;
        }
        if !added.is_empty() || !removed.is_empty() {
            self.file.events.push(Event::Heaps { added, removed });
        }
        // The views those records name, once each.
        records.sort_unstable();
        records.dedup();
        records.retain(|r| r[0] != 0 && !self.views.contains(&(r[1], r[2])));
        let views = crate::descriptor::views_of(&records);
        let mut added = Vec::new();
        for (r, v) in records.iter().zip(views) {
            let Some(v) = v else { continue };
            self.views.insert((r[1], r[2]));
            if let crate::descriptor::View::Placed(_, res, d) = &v
                && res[0] > 1
            {
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                self.placed.insert(super::textures::placed_key(address, res) as u64, (address, *res));
            }
            added.push((r[1], r[2], ViewRec::of(&v)));
        }
        if !added.is_empty() {
            self.file.events.push(Event::Views { added });
        }
    }

    fn tex_rec(&mut self, seen: &Seen<B>, key: usize) -> TexRec {
        let t = &seen.textures[&key];
        let info = t.info();
        let origin = if key as u64 >> 63 != 0 {
            match self.placed.get(&(key as u64)) {
                Some(&(address, desc)) => TexOrigin::Placed { address, desc },
                None => TexOrigin::Summary,
            }
        } else {
            match object_desc(key) {
                Some(desc) => TexOrigin::Object { desc, memory: info.memory as u64 },
                None => TexOrigin::Summary,
            }
        };
        let desc = info.desc();
        TexRec {
            key: key as u64,
            origin,
            format: info.format,
            size: [info.width, info.height, info.depth_or_layers],
            flags: info.flags,
            mips: info.layout.mips.len() as u32,
            memory: info.memory as u64,
            bytes: info.size as u64,
            desc,
            gpu: info.render_target() || info.flags & 4 != 0 || t.gpu_written_now(),
            in_pool: seen.host.memory().mapping_at(info.memory as u64).is_some(),
            uploads: t.uploads,
        }
    }

    /// The tiled bytes of sampled textures whose memory lies in no pool (the base scan has the
    /// others), read once at the frame's start.
    fn outside_textures(&mut self, seen: &Seen<B>) {
        let table = seen.host.memory();
        for (&key, t) in seen.textures {
            let info = t.info();
            if self.textures.get(&(key as u64)).copied().unwrap_or(true) || table.mapping_at(info.memory as u64).is_some() || info.memory.is_null() {
                continue;
            }
            let bytes = super::textures::read_memory(info.memory, info.size);
            let mut head = Vec::new();
            (key as u64).put(&mut head);
            (info.memory as u64).put(&mut head);
            self.send(bulk_record(REC_TEXTURE_MEMORY, &head, &bytes));
            self.stats.outside_textures += 1;
        }
    }

    /// Reads back the GPU's textures (`phase` 0: the frame's start, 1: its end), every mip and
    /// slice, and sends them packed. With `also`, that texture too (the presented one).
    fn read_textures(&mut self, seen: &Seen<B>, phase: u8, also: Option<usize>) {
        let mut raw: Vec<(u8, Vec<u8>, Vec<u8>)> = Vec::new();
        let mut keys: Vec<usize> = self.textures.iter().filter(|(_, gpu)| **gpu).map(|(k, _)| *k as usize).collect();
        if let Some(k) = also.filter(|k| !keys.contains(k)) {
            keys.push(k);
        }
        for key in keys {
            let Some(t) = seen.textures.get(&key) else { continue };
            let Some(desc) = t.info().desc() else { continue };
            // Depth with stencil: its depth plane, and its stencil plane as an `S8Plane` record.
            let mut planes = read_back(&seen.host.backend, &t.texture, &desc).into_iter().map(|r| (desc.format, r)).collect::<Vec<_>>();
            if desc.format == Format::D32FloatS8 {
                match seen.host.backend.stencil_plane(&t.texture) {
                    Some(plane) => {
                        let s = TextureDesc { format: Format::S8Plane, ..desc };
                        planes.extend(read_back(&seen.host.backend, &plane, &s).into_iter().map(|r| (Format::S8Plane, r)));
                    }
                    None => {
                        self.stats.textures_not_read.insert(key as u64);
                    }
                }
            }
            for (format, (mip, slice, dims, row, bytes)) in planes {
                let mut head = Vec::new();
                phase.put(&mut head);
                (key as u64).put(&mut head);
                [mip, slice].put(&mut head);
                dims.put(&mut head);
                format.put(&mut head);
                row.put(&mut head);
                raw.push((REC_TEXTURE, head, bytes));
            }
            if phase == 0 {
                self.stats.gpu_textures += 1;
            }
        }
        // The depth twins (`NativeHost::twin_list`): what compute last wrote of a depth texture.
        for (depth, twin, desc, stencil, newer) in seen.host.twin_list() {
            let Some(key) = seen.textures.iter().find(|(_, t)| Arc::ptr_eq(&t.texture, &depth)).map(|(k, _)| *k as u64) else { continue };
            let s = TextureDesc { format: Format::R8Uint, ..desc };
            let both = [(0u8, Some(twin), desc), (1u8, stencil, s)];
            for (which, tex, d) in both {
                let Some(tex) = tex else { continue };
                for (_, _, dims, row, bytes) in read_back(&seen.host.backend, &tex, &d) {
                    let mut head = Vec::new();
                    phase.put(&mut head);
                    key.put(&mut head);
                    which.put(&mut head);
                    newer.put(&mut head);
                    dims.put(&mut head);
                    d.format.put(&mut head);
                    row.put(&mut head);
                    raw.push((REC_TWIN, head, bytes));
                }
            }
            self.stats.twins += u32::from(phase == 0);
        }
        // Packed on the scanning threads; read on this one (the backend's objects stay on it).
        let work = std::sync::Mutex::new(raw.into_iter());
        let sizes = std::sync::Mutex::new((0u64, 0u64));
        let sink = std::sync::Mutex::new(self.sink.clone());
        std::thread::scope(|s| {
            for _ in 0..self.threads {
                s.spawn(|| {
                    loop {
                        let Some((kind, head, bytes)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else { break };
                        let r = bulk_record(kind, &head, &bytes);
                        let mut z = sizes.lock().unwrap_or_else(|e| e.into_inner());
                        z.0 += bytes.len() as u64;
                        z.1 += r.len() as u64;
                        drop(z);
                        let _ = sink.lock().unwrap_or_else(|e| e.into_inner()).send(Msg::Record(r));
                    }
                });
            }
        });
        let (r, s) = sizes.into_inner().unwrap_or_else(|e| e.into_inner());
        self.stats.texture_raw[usize::from(phase)] += r;
        self.stats.texture_stored[usize::from(phase)] += s;
    }

    /// A digest of every GPU texture (all mips and slices; a depth and stencil texture's planes)
    /// and depth twin as the GPU left them, after an execution: `(key, what, digest)`, `what` 0
    /// the texture, 1 its depth twin, 2 its stencil twin. Read here, digested on the scanning
    /// threads a batch at a time.
    fn digests(&mut self, seen: &Seen<B>, named: &HashSet<u64>) -> Vec<(u64, u8, u128)> {
        let started = std::time::Instant::now();
        let mut out = Vec::new();
        let mut batch: Vec<(u64, u8, Vec<u8>)> = Vec::new();
        let mut held = 0usize;
        let threads = self.threads;
        let flush = |batch: &mut Vec<(u64, u8, Vec<u8>)>, out: &mut Vec<(u64, u8, u128)>| {
            let work = std::sync::Mutex::new(std::mem::take(batch).into_iter());
            let done = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        while let Some((k, w, b)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() {
                            let d = super::digest::digest(&b).0;
                            done.lock().unwrap_or_else(|e| e.into_inner()).push((k, w, d));
                        }
                    });
                }
            });
            out.extend(done.into_inner().unwrap_or_else(|e| e.into_inner()));
        };
        // Only what this execution can have written: a texture its commands name (a target, a
        // clear, a copy's destination), and every texture shaders may write (unordered access:
        // through any table). A render target the execution did not name kept its digest.
        let keys: Vec<usize> = self
            .textures
            .iter()
            .filter(|(k, gpu)| **gpu && (named.contains(k) || seen.textures.get(&(**k as usize)).is_some_and(|t| t.info().flags & 4 != 0 || t.gpu_written_now())))
            .map(|(k, _)| *k as usize)
            .collect();
        for key in keys {
            let Some(t) = seen.textures.get(&key) else { continue };
            let Some(desc) = t.info().desc() else { continue };
            let mut bytes: Vec<u8> = read_back(&seen.host.backend, &t.texture, &desc).into_iter().flat_map(|r| r.4).collect();
            if desc.format == Format::D32FloatS8
                && let Some(plane) = seen.host.backend.stencil_plane(&t.texture)
            {
                bytes.extend(read_back(&seen.host.backend, &plane, &TextureDesc { format: Format::S8Plane, ..desc }).into_iter().flat_map(|r| r.4));
            }
            held += bytes.len();
            batch.push((key as u64, 0, bytes));
            if held > 1 << 30 {
                flush(&mut batch, &mut out);
                held = 0;
            }
        }
        for (depth, twin, desc, stencil, _) in seen.host.twin_list() {
            let Some(key) = seen.textures.iter().find(|(_, t)| Arc::ptr_eq(&t.texture, &depth)).map(|(k, _)| *k as u64) else { continue };
            batch.push((key, 1, read_back(&seen.host.backend, &twin, &desc).into_iter().flat_map(|r| r.4).collect()));
            if let Some(s) = stencil {
                batch.push((key, 2, read_back(&seen.host.backend, &s, &TextureDesc { format: Format::R8Uint, ..desc }).into_iter().flat_map(|r| r.4).collect()));
            }
        }
        flush(&mut batch, &mut out);
        out.sort_unstable();
        self.stats.digest_seconds += started.elapsed().as_secs_f64();
        out
    }

    fn execute(
        &mut self,
        seen: &Seen<B>,
        queue: usize,
        q: &B::Queue,
        lists: &[&NativeList<B>],
        waits: &[(&B::Fence, u64)],
        signals: &[(&B::Fence, u64)],
        tracked: Option<(Arc<B::Fence>, u64)>,
    ) -> Result<(), String> {
        let started = std::time::Instant::now();
        let index = self.executes;
        self.sync(seen);
        let work = lists.iter().any(|l| !l.cmds.is_empty());
        if work {
            self.scan(seen, pages::Phase::Pre(index));
        }
        let recs: Vec<Vec<CmdRec>> = lists.iter().map(|l| self.list_recs(seen, l)).collect();
        for r in recs.iter().flatten() {
            self.stats.cmds[r.kind()] += 1;
            self.stats.world_cmds += u64::from(r.world());
        }
        let fence_keys: HashMap<usize, usize> = seen.fences.iter().map(|(k, f)| (Arc::as_ptr(f) as usize, *k)).collect();
        let signal_recs: Vec<(u64, u64)> = signals
            .iter()
            .map(|(f, v)| (fence_keys.get(&(std::ptr::from_ref(*f) as usize)).map_or(0, |k| *k as u64), *v))
            .collect();
        let mut all = signals.to_vec();
        if let Some((f, v)) = &tracked {
            all.push((&**f, *v));
        }
        let gpu = std::time::Instant::now();
        // Its GPU waits are on fences that work already given to the GPU signals (`title::Ahead`):
        // that work was waited for before this, so they hold at once.
        let result = seen.host.execute(q, lists, waits, &all);
        let completed = match &tracked {
            Some((f, v)) => seen.host.backend.wait(f, *v, GPU_DEADLINE_MS),
            None => false,
        };
        let gpu_ms = gpu.elapsed().as_secs_f32() * 1000.0;
        self.stats.gpu_seconds += f64::from(gpu_ms) / 1000.0;
        if !completed {
            self.stats.timeouts += 1;
            tracing::warn!(index, "frame capture: an execution did not complete in time; the capture goes on");
        }
        if work {
            self.scan(seen, pages::Phase::Post(index));
            let named: HashSet<u64> = recs.iter().flatten().flat_map(written_keys).collect();
            let digests = self.digests(seen, &named);
            self.file.events.push(Event::Digests { index, textures: digests });
            self.stats.executes += 1;
            self.stats.lists += lists.len() as u32;
        } else {
            self.stats.signal_executes += 1;
        }
        self.file.events.push(Event::Execute { index, queue: queue as u64, lists: recs, signals: signal_recs, completed, gpu_ms });
        self.executes += 1;
        self.stats.stall += started.elapsed().as_secs_f64() - f64::from(gpu_ms) / 1000.0;
        result
    }

    fn end(mut self: Box<Self>, seen: &Seen<B>, presented: usize, world: bool, drained: bool) -> std::thread::JoinHandle<()> {
        let started = std::time::Instant::now();
        self.stats.drained &= drained;
        self.sync(seen);
        self.scan(seen, pages::Phase::End);
        self.read_textures(seen, 1, Some(presented).filter(|k| seen.textures.contains_key(k)));
        // The records and counts the frame's commands read, as the frame left them.
        let table = seen.host.memory();
        for (&address, &kind) in &self.records {
            let len = match kind {
                "draw" => 16,
                "draw_indexed" => 20,
                "count" => 4,
                _ => 12,
            };
            let mut bytes = vec![0u8; len];
            let read = table.read(address as usize, &mut bytes);
            let end = read.holes.is_empty().then_some(Bytes(bytes));
            self.file.records.push(RecordRec { address, kind: kind.to_owned(), end });
        }
        self.file.presented = presented as u64;
        self.file.world = world;
        self.stats.stall += started.elapsed().as_secs_f64();
        let manifest = self.manifest(seen, presented);
        let frame = frame_bytes(&self.file);
        tracing::info!(dir = %self.dir.display(), executes = self.stats.executes, stall_s = format!("{:.1}", self.stats.stall), "frame capture: the frame ends; its files are being written");
        let _ = self.sink.send(Msg::Finish { frame, manifest });
        self.writer.take().expect("a writer")
    }

    fn manifest(&self, seen: &Seen<B>, presented: usize) -> Vec<(String, String)> {
        let s = &self.stats;
        let mib = |b: u64| format!("{:.1}", b as f64 / (1u64 << 20) as f64);
        let mut m: Vec<(String, String)> = Vec::new();
        let mut put = |k: &str, v: String| m.push((k.to_owned(), v));
        put("executable", std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default());
        put("translator", self.file.translator.clone());
        put("console", self.file.console.clone());
        put("settings", self.file.settings.clone());
        put("trigger", self.file.trigger.clone());
        let mut switches: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("VICTORY_")).map(|(k, v)| format!("{k}={v}")).collect();
        switches.sort();
        put("switches", switches.join(" "));
        put("present", self.file.present.to_string());
        put("world_frame", self.file.world.to_string());
        put("seconds_since_start", format!("{:.1}", self.file.seconds));
        put("stall_seconds", format!("{:.1}", s.stall));
        put("gpu_seconds", format!("{:.2}", s.gpu_seconds));
        put("drained", s.drained.to_string());
        put("gpu_timeouts", s.timeouts.to_string());
        put("pools", self.pools.len().to_string());
        put("pool_mib", mib(self.pools.values().sum()));
        put("mappings", self.maps.1.len().to_string());
        put("mapping_changes", s.mapping_changes.to_string());
        put("resident_mib", mib(s.base.resident * pages::PAGE as u64));
        put("base_pages", (s.base.changed - s.base.zeroed).to_string());
        put("base_mib", mib(s.base.raw));
        put("base_stored_mib", mib(s.base.stored));
        put("pre_pages", s.pre.changed.to_string());
        put("pre_mib", mib(s.pre.raw));
        put("post_pages", s.post.changed.to_string());
        put("post_mib", mib(s.post.raw));
        put("end_pages", s.end.changed.to_string());
        put("scans", s.scans.to_string());
        put("scan_seconds", format!("{:.1}", s.base.seconds + s.pre.seconds + s.post.seconds + s.end.seconds));
        put("executes", s.executes.to_string());
        put("signal_executes", s.signal_executes.to_string());
        put("lists", s.lists.to_string());
        put("commands", s.cmds.iter().sum::<u64>().to_string());
        put("commands_by_kind", CmdRec::KIND_NAMES.iter().zip(s.cmds).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>().join(" "));
        put("world_commands", s.world_cmds.to_string());
        put("refused_dispatches", s.refused.to_string());
        put("submits", s.submits.to_string());
        put("presents", s.presents.to_string());
        let unknown = self.file.pipes.iter().filter(|p| p.variant == Variant::Unknown).count();
        put("pipelines", self.file.pipes.len().to_string());
        put("pipelines_unknown", unknown.to_string());
        put("pipelines_compute", self.file.pipes.iter().filter(|p| p.kind == "compute").count().to_string());
        put("containers", s.containers.to_string());
        put("container_mib", mib(s.container_bytes));
        put("textures", self.textures.len().to_string());
        put("gpu_textures", s.gpu_textures.to_string());
        put("depth_twins", s.twins.to_string());
        put("digest_seconds", format!("{:.1}", s.digest_seconds));
        put("gpu_texture_mib_start", mib(s.texture_raw[0]));
        put("gpu_texture_mib_end", mib(s.texture_raw[1]));
        put("textures_not_read", format!("{} {:x?}", s.textures_not_read.len(), s.textures_not_read.iter().take(8).collect::<Vec<_>>()));
        put("textures_outside_pools", s.outside_textures.to_string());
        put("unknown_textures", s.unknown_textures.to_string());
        put("heaps", self.heaps.len().to_string());
        put("heap_entries", self.heaps.values().map(|h| h.rec.count).sum::<u64>().to_string());
        put("heaps_outside_pools", s.outside_heaps.to_string());
        put("views", self.views.len().to_string());
        put("resources", self.resources.1.len().to_string());
        let zero = self.file.records.iter().filter(|r| r.kind != "count" && r.end.as_ref().is_some_and(|b| b.0[..4].iter().all(|&x| x == 0))).count();
        put("indirect_records", self.file.records.iter().filter(|r| r.kind != "count").count().to_string());
        put("count_words", self.file.records.iter().filter(|r| r.kind == "count").count().to_string());
        put("zero_records_at_end", zero.to_string());
        let p = seen.textures.get(&presented).map(|t| t.info());
        put("presented", format!("{presented:#x}"));
        put("presented_texture", p.map_or("none".into(), |i| format!("format {} {}x{}", i.format, i.width, i.height)));
        put("presented_read_back", (p.is_some() && !s.textures_not_read.contains(&(presented as u64))).to_string());
        m
    }

    fn heap_start(h: &Option<Arc<super::list::NativeHeap<B>>>) -> Option<u64> {
        h.as_ref().map(|h| h.start)
    }

    fn root(root: &[Option<Root<B>>]) -> Vec<Option<RootRec>> {
        root.iter()
            .map(|r| {
                r.as_ref().map(|r| match r {
                    Root::Constants(c) => RootRec::Constants(c.clone()),
                    Root::View(a) => RootRec::View(*a),
                    Root::Table(h, i) => RootRec::Table(h.start, *i as u64),
                })
            })
            .collect()
    }

    /// A command as a record. Every field of every kind is taken apart without `..`: a command
    /// or a field added to [`Cmd`] does not build until a capture holds it.
    fn cmd_rec(&mut self, seen: &Seen<B>, c: &Cmd<B>) -> CmdRec {
        let u = |v: [usize; 3]| v.map(|x| x as u64);
        match c {
            // `barrier` (a title barrier came before it, `VICTORY_CONCURRENT_DISPATCH`) only lets the
            // host run it beside the one before; a replay runs dispatches in order.
            Cmd::Dispatch { pso, root, heaps, groups, threads, indirect, count, barrier: _ } => {
                if let Some(a) = indirect {
                    self.records.insert(*a, "dispatch");
                }
                if let Some((a, _)) = count {
                    self.records.insert(*a, "count");
                }
                // A put-off pipeline is settled before its segment runs (`Title::pump`).
                let pipe = match pso.ready() {
                    Some(p) => self.pipe(seen, std::ptr::from_ref(p) as usize, "compute", p.threads, p.binding.as_ref().map(|b| (b.name.to_string(), b.memory))),
                    None => self.pipe(seen, 0, "compute", [0; 3], None),
                };
                CmdRec::Dispatch {
                    pipe,
                    root: Self::root(root),
                    heaps: (Self::heap_start(&heaps.0), Self::heap_start(&heaps.1)),
                    groups: u(*groups),
                    threads: *threads,
                    indirect: *indirect,
                    count: *count,
                }
            }
            Cmd::Copy { dst, src, len } => CmdRec::Copy { dst: *dst, src: *src, len: *len as u64 },
            Cmd::Fill { dst, len, value } => CmdRec::Fill { dst: *dst, len: *len as u64, value: *value },
            Cmd::CopyTexture { src, src_mip, src_slice, src_origin, size, dst, dst_mip, dst_slice, dst_origin } => CmdRec::CopyTexture {
                src: self.tex_ref(seen, src),
                src_mip: *src_mip as u32,
                src_slice: *src_slice as u32,
                src_origin: u(*src_origin),
                size: u(*size),
                dst: self.tex_ref(seen, dst),
                dst_mip: *dst_mip as u32,
                dst_slice: *dst_slice as u32,
                dst_origin: u(*dst_origin),
            },
            Cmd::CopyBufferToTexture { src, len, row_pitch, slice_pitch, size, dst, dst_mip, dst_slice, dst_origin } => CmdRec::CopyBufferToTexture {
                src: *src,
                len: *len as u64,
                row_pitch: *row_pitch as u64,
                slice_pitch: *slice_pitch as u64,
                size: u(*size),
                dst: self.tex_ref(seen, dst),
                dst_mip: *dst_mip as u32,
                dst_slice: *dst_slice as u32,
                dst_origin: u(*dst_origin),
            },
            Cmd::CopyTextureToBuffer { src, src_mip, src_slice, src_origin, size, dst, len, row_pitch, slice_pitch } => CmdRec::CopyTextureToBuffer {
                src: self.tex_ref(seen, src),
                src_mip: *src_mip as u32,
                src_slice: *src_slice as u32,
                src_origin: u(*src_origin),
                size: u(*size),
                dst: *dst,
                len: *len as u64,
                row_pitch: *row_pitch as u64,
                slice_pitch: *slice_pitch as u64,
            },
            Cmd::Clear { color, depth, rects } => CmdRec::Clear {
                color: color.as_ref().map(|(t, c)| (self.tex_ref(seen, t), *c)),
                depth: depth.as_ref().map(|(t, d, s)| (self.tex_ref(seen, t), *d, *s)),
                rects: rects.as_ref().map(|r| r.to_vec()),
            },
            Cmd::ClearTexture { texture, value, rects } => CmdRec::ClearTexture {
                texture: self.tex_ref(seen, texture),
                value: *value,
                rects: rects.as_ref().map(|r| r.to_vec()),
            },
            Cmd::ClearBuffer { dst, len, pattern, words } => CmdRec::ClearBuffer { dst: *dst, len: *len as u64, pattern: *pattern, words: *words as u64 },
            Cmd::Draw { pso, binding, topology, root, heaps, targets, vertex, index, state, call, indirect, count, rects } => {
                if let Some(a) = indirect {
                    let kind = match call {
                        DrawCall::Arrays { .. } => "draw",
                        DrawCall::Indexed { .. } => "draw_indexed",
                        DrawCall::Mesh { .. } => "mesh",
                    };
                    self.records.insert(*a, kind);
                }
                if let Some((a, _)) = count {
                    self.records.insert(*a, "count");
                }
                let kind = if matches!(call, DrawCall::Mesh { .. }) { "mesh" } else { "render" };
                let pipe = self.pipe(seen, Arc::as_ptr(pso) as usize, kind, [0; 3], binding.as_ref().map(|b| (b.name.to_string(), b.memory)));
                CmdRec::Draw {
                    pipe,
                    binding: binding.is_some(),
                    topology: *topology,
                    root: Self::root(root),
                    heaps: (Self::heap_start(&heaps.0), Self::heap_start(&heaps.1)),
                    color: targets.color.iter().map(|t| self.tex_ref(seen, t)).collect(),
                    depth: targets.depth.as_ref().map(|t| self.tex_ref(seen, t)),
                    vertex: vertex.iter().map(|&(s, a)| (s as u64, a)).collect(),
                    index: *index,
                    state: *state,
                    call: *call,
                    indirect: *indirect,
                    count: *count,
                    rects: rects.as_deref().copied(),
                }
            }
        }
    }

    /// The title texture host texture `t` is (or shows, for a render-target view).
    fn tex_ref(&mut self, seen: &Seen<B>, t: &B::Texture) -> TexRef {
        let ptr = std::ptr::from_ref(t) as usize;
        if !self.tex_index.contains_key(&ptr) && self.tex_index_at != Some(self.executes) {
            self.tex_index_at = Some(self.executes);
            self.tex_index.clear();
            for (&key, tracked) in seen.textures {
                self.tex_index.insert(Arc::as_ptr(&tracked.texture) as usize, (key as u64, None));
                for (view, texture) in tracked.views() {
                    self.tex_index.insert(Arc::as_ptr(texture) as usize, (key as u64, Some(view)));
                }
            }
        }
        match self.tex_index.get(&ptr) {
            Some((key, view)) => TexRef { key: *key, view: *view, unknown: 0 },
            None => {
                let n = self.unknown_tex.len() as u32 + 1;
                let unknown = *self.unknown_tex.entry(ptr).or_insert(n);
                if unknown == n {
                    self.stats.unknown_textures += 1;
                }
                TexRef { key: 0, view: None, unknown }
            }
        }
    }

    /// The index in `file.pipes` of host pipeline `ptr`, written down the first time.
    /// A list's commands as records, with the dispatches the host refused in their places
    /// (`NativeList::refused`, `CmdRec::Refused`).
    fn list_recs(&mut self, seen: &Seen<B>, l: &NativeList<B>) -> Vec<CmdRec> {
        let mut out = Vec::with_capacity(l.cmds.len() + l.refused.len());
        let mut refused = l.refused.iter().peekable();
        for (i, c) in l.cmds.iter().enumerate() {
            while let Some(r) = refused.next_if(|r| r.at <= i) {
                out.push(self.refused_rec(seen, r));
            }
            out.push(self.cmd_rec(seen, c));
        }
        for r in refused {
            out.push(self.refused_rec(seen, r));
        }
        out
    }

    fn refused_rec(&mut self, seen: &Seen<B>, r: &super::list::Refused<B>) -> CmdRec {
        if let Some(a) = r.indirect {
            self.records.insert(a, "dispatch");
        }
        if let Some((a, _)) = r.count {
            self.records.insert(a, "count");
        }
        // Its pipeline by title object (it has no host pipeline): once, in the pipeline table.
        let pipe = match self.refused_pipes.get(&r.key) {
            Some(&id) => id,
            None => {
                let (origin, stages, graphics) = self.title_pipeline(r.key);
                let id = self.file.pipes.len() as u32;
                self.file.pipes.push(PipeRec {
                    title: r.key as u64,
                    variant: Variant::Plain,
                    kind: "refused compute".into(),
                    origin,
                    stages,
                    graphics,
                    name: String::new(),
                    threads: [0; 3],
                    memory: false,
                });
                self.refused_pipes.insert(r.key, id);
                id
            }
        };
        self.stats.refused += 1;
        CmdRec::Refused {
            pipe,
            root: Self::root(&r.root),
            heaps: (Self::heap_start(&r.heaps.0), Self::heap_start(&r.heaps.1)),
            groups: r.groups,
            indirect: r.indirect,
            count: r.count,
        }
    }

    fn pipe(&mut self, seen: &Seen<B>, ptr: usize, kind: &str, threads: [usize; 3], binding: Option<(String, bool)>) -> u32 {
        if let Some(&id) = self.pipe_ids.get(&ptr) {
            return id;
        }
        if !self.pipe_index.contains_key(&ptr) && self.pipe_index_at != Some(self.executes) {
            self.pipe_index_at = Some(self.executes);
            self.pipe_index = pipe_index(seen);
        }
        let (title, variant) = self.pipe_index.get(&ptr).cloned().unwrap_or((0, Variant::Unknown));
        let (origin, stages, graphics) = self.title_pipeline(title);
        let (name, memory) = binding.unwrap_or_default();
        let id = self.file.pipes.len() as u32;
        self.file.pipes.push(PipeRec {
            title: title as u64,
            variant,
            kind: kind.to_owned(),
            origin,
            stages,
            graphics,
            name,
            threads: threads.map(|t| t as u64),
            memory,
        });
        self.pipe_ids.insert(ptr, id);
        id
    }

    /// What title pipeline object `key` was made from, its containers sent to `bulk.bin` once each.
    #[cfg(target_os = "macos")]
    fn title_pipeline(&mut self, key: usize) -> (Option<String>, Vec<StageRec>, Option<Bytes>) {
        if key == 0 {
            return (None, Vec::new(), None);
        }
        let origin = crate::pipeline::origin(key as crate::object::This).map(|o| format!("{o:?}").to_lowercase());
        let Some((stages, graphics)) = crate::pipeline::native_stages(key as crate::object::This) else {
            return (origin, Vec::new(), None);
        };
        let stages = stages
            .iter()
            .map(|(stage, shader)| {
                let bytes = shader.container_bytes();
                let hash = *blake3::hash(&bytes).as_bytes();
                if !bytes.is_empty() && self.containers.insert(hash) {
                    let mut head = Vec::new();
                    hash.put(&mut head);
                    stage.to_string().put(&mut head);
                    shader.hash.put(&mut head);
                    self.stats.containers += 1;
                    self.stats.container_bytes += bytes.len() as u64;
                    self.send(bulk_record(REC_CONTAINER, &head, &bytes));
                }
                StageRec { stage: stage.to_string(), hash: shader.hash.clone(), blake3: hash, size: bytes.len() as u64 }
            })
            .collect();
        (origin, stages, graphics.map(|g| Bytes(wire::to_bytes(&g))))
    }

    #[cfg(not(target_os = "macos"))]
    fn title_pipeline(&mut self, _key: usize) -> (Option<String>, Vec<StageRec>, Option<Bytes>) {
        (None, Vec::new(), None)
    }
}

/// Where every host pipeline the title's caches hold came from: its title pipeline object and
/// which variant of it.
fn pipe_index<B: PresentBackend>(seen: &Seen<B>) -> HashMap<usize, (usize, Variant)> {
    fn add<B: PresentBackend>(out: &mut HashMap<usize, (usize, Variant)>, pipe: &Pipe<B>, key: usize, variant: Variant) {
        match pipe {
            Pipe::Compute(p) => {
                out.insert(Arc::as_ptr(p) as usize, (key, variant));
            }
            Pipe::Render(p, _) => {
                out.insert(Arc::as_ptr(p) as usize, (key, variant));
            }
            Pipe::Guess(g) => {
                for (k, made) in g.made.borrow().iter() {
                    add(out, made, key, Variant::Guess { under: Box::new(variant.clone()), key: k.clone() });
                }
            }
            #[cfg(target_os = "macos")]
            Pipe::Skipped => {}
            Pipe::Refused => {}
        }
    }
    let mut out = HashMap::new();
    for (&k, p) in seen.pipelines {
        add(&mut out, p, k, Variant::Plain);
    }
    for ((k, targets), p) in seen.console_pipes {
        add(&mut out, p, *k, Variant::Console { color: targets.color.clone(), depth: targets.depth });
    }
    for (&k, p) in seen.thread_pipes {
        add(&mut out, p, k, Variant::Threads);
    }
    for ((k, targets, strides), p) in seen.rect_pipes {
        add(&mut out, p, *k, Variant::Rect { color: targets.color.clone(), depth: targets.depth, strides: strides.clone() });
    }
    out
}

/// A resource object's description words, if `key` is a live one (macOS: the objects are ours).
#[cfg(target_os = "macos")]
fn object_desc(key: usize) -> Option<[u32; 14]> {
    crate::resource::desc_words(key as crate::object::This)
}

#[cfg(not(target_os = "macos"))]
fn object_desc(_key: usize) -> Option<[u32; 14]> {
    None
}

#[cfg(target_os = "macos")]
fn console_name() -> String {
    crate::console::current().name().to_owned()
}

#[cfg(not(target_os = "macos"))]
fn console_name() -> String {
    String::new()
}

/// Every mip and slice of `tex` (for a 3D texture, each mip's whole volume as slice 0), rows
/// packed tight: `(mip, slice, [width, height, depth], row bytes, bytes)`.
#[allow(clippy::type_complexity)]
pub fn read_back<B: ResourceBackend>(backend: &B, tex: &B::Texture, desc: &TextureDesc) -> Vec<(u32, u32, [u32; 3], u64, Vec<u8>)> {
    let mut out = Vec::new();
    let (bw, _) = desc.format.block();
    for mip in 0..desc.mips.max(1) {
        let w = (desc.width >> mip).max(1);
        let h = (desc.height >> mip).max(1);
        let (slices, d) = match desc.dim {
            TexDim::D3 => (1, (desc.depth_or_layers >> mip).max(1)),
            TexDim::D2Array => (desc.depth_or_layers.max(1), 1),
            TexDim::D2 => (1, 1),
        };
        // A depth and stencil texture is read as its depth plane (4 bytes a texel).
        let row = if desc.format == Format::D32FloatS8 { w * 4 } else { desc.format.row_bytes(w) };
        let rows = h.div_ceil(bw);
        for slice in 0..slices {
            let mut bytes = vec![0u8; row * rows * d];
            backend.read_texture(tex, mip, slice, &mut bytes, row, row * rows);
            out.push((mip as u32, slice as u32, [w as u32, h as u32, d as u32], row as u64, bytes));
        }
    }
    out
}

/// The writer thread of a capture in `dir`: `bulk.bin` as records come, then at `Finish`
/// `frame.bin` and `manifest.txt` (through temporary names, renamed when whole).
fn writer(dir: &Path) -> Result<(mpsc::Sender<Msg>, std::thread::JoinHandle<()>), String> {
    use std::io::Write;
    let (tx, rx) = mpsc::channel::<Msg>();
    let dir = dir.to_owned();
    let bulk_path = dir.join("bulk.bin");
    let file = std::fs::File::create(&bulk_path).map_err(|e| format!("{}: {e}", bulk_path.display()))?;
    let handle = std::thread::Builder::new()
        .name("frame-capture-writer".into())
        .spawn(move || {
            let mut out = std::io::BufWriter::with_capacity(8 << 20, file);
            let mut hash = blake3::Hasher::new();
            let mut size = 0u64;
            let mut failed: Option<String> = None;
            let mut write = |bytes: &[u8], out: &mut std::io::BufWriter<std::fs::File>| {
                hash.update(bytes);
                size += bytes.len() as u64;
                if failed.is_none()
                    && let Err(e) = out.write_all(bytes)
                {
                    failed = Some(e.to_string());
                }
            };
            let mut head = wire::BULK_MAGIC.to_vec();
            wire::VERSION.put(&mut head);
            write(&head, &mut out);
            let mut finish = None;
            for msg in rx {
                match msg {
                    Msg::Record(r) => write(&r, &mut out),
                    Msg::Finish { frame, manifest } => {
                        finish = Some((frame, manifest));
                        break;
                    }
                }
            }
            if let Err(e) = out.flush() {
                failed.get_or_insert(e.to_string());
            }
            drop(out);
            let Some((frame, mut manifest)) = finish else {
                tracing::warn!(dir = %dir.display(), "frame capture: the frame did not end; no frame.bin");
                return;
            };
            let frame_path = dir.join("frame.bin");
            if let Err(e) = std::fs::write(&frame_path, &frame) {
                failed.get_or_insert(e.to_string());
            }
            let (commit, dirty) = commit();
            let mut text = String::from("format = victory-native-frame-capture\n");
            text += &format!("version = {}\n", wire::VERSION);
            text += &format!("commit = {commit}\n");
            text += &format!("uncommitted_files = {dirty}\n");
            manifest.push(("frame_bin_bytes".into(), frame.len().to_string()));
            manifest.push(("frame_bin_blake3".into(), blake3::hash(&frame).to_hex().to_string()));
            manifest.push(("bulk_bin_bytes".into(), size.to_string()));
            manifest.push(("bulk_bin_blake3".into(), hash.finalize().to_hex().to_string()));
            for (k, v) in &manifest {
                text += &format!("{k} = {v}\n");
            }
            match &failed {
                Some(e) => text += &format!("error = {e}\ncomplete = false\n"),
                None => text += "complete = true\n",
            }
            let tmp = dir.join("manifest.txt.part");
            if std::fs::write(&tmp, &text).is_ok() {
                let _ = std::fs::rename(&tmp, dir.join("manifest.txt"));
            }
            tracing::info!(dir = %dir.display(), bulk_mib = size >> 20, complete = failed.is_none(), "frame capture written");
        })
        .map_err(|e| e.to_string())?;
    Ok((tx, handle))
}

/// The commit of the checkout the executable was built in, and how many files differ from it
/// (asked of `git` in the executable's folder; "unknown" outside a checkout).
fn commit() -> (String, String) {
    let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) else {
        return ("unknown".into(), "unknown".into());
    };
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
    };
    let head = git(&["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).map_or("unknown".into(), |s| s.lines().count().to_string());
    (head, dirty)
}
