//! What the title-facing objects (`queue.rs`, `fence.rs`, `list.rs`) need from the native host,
//! generic over the backend: queues and fences by the title's object address, title lists cut at
//! memory-value waits, and `hold.rs`'s per-queue FIFO of held work in front of
//! [`NativeHost::execute`]. The macOS glue (`glue.rs`) instantiates it once with Metal.
//!
//! Ordering. Work on one title queue is one backend queue, so submissions run in the order they
//! were made. A list segment that waits for a memory value another queue's list writes stays on
//! the CPU side until the value is there (`hold.rs`; the GPU's own writes into title memory are
//! visible to the CPU as they land, there is no copy); everything else goes to the GPU at once and
//! is never waited for. Fence signals that need no CPU decision are encoded on the GPU
//! (`MTLSharedEvent`); behind held work they are held too, so that they stay in order. Fence
//! waits stay on the CPU until the backend reports completion. A committed producer can be
//! delayed or fail asynchronously; submission is not proof that an event will be signalled.

use super::host::NativeHost;
use super::list::{Binding, ComputePso, NativeList};
use super::memory::PoolTable;
use crate::hold::{Held, Item, ValueWait, World};
use std::collections::HashMap;
use std::sync::Arc;
use victory_backend::resources::{Format, GraphicsBackend, PresentBackend};

/// A wait for a memory value (`Wait32BitValueX`, `Wait64BitValueX`): the value at `address`
/// (`bytes` 4 or 8, masked) compared with `reference` by a D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wait {
    pub address: u64,
    pub bytes: u8,
    pub comparison: u32,
    pub reference: u64,
    pub mask: u64,
}

impl From<Wait> for ValueWait {
    fn from(w: Wait) -> ValueWait {
        ValueWait {
            address: w.address,
            bytes: w.bytes,
            comparison: w.comparison,
            reference: w.reference,
            mask: w.mask,
        }
    }
}

/// A title list: the recording [`NativeList`] plus the segments cut off it at waits recorded after
/// commands, each with the waits at its start.
pub struct TitleList<B: GraphicsBackend> {
    done: Vec<(NativeList<B>, Vec<Wait>)>,
    /// The list the calls record into, and the waits at its start.
    pub list: NativeList<B>,
    waits: Vec<Wait>,
    /// Waits recorded: the ones that cut a segment.
    pub cuts: u32,
    /// The title pipeline object `SetPipelineState` named last (0: none), and the primitive
    /// topology set (the console's `D3D_PRIMITIVE_TOPOLOGY`).
    pub pipeline: usize,
    pub topology: u32,
    /// The formats of the targets `OMSetRenderTargets` bound last.
    pub targets: TargetFormats,
    /// Whether every target `OMSetRenderTargets` bound last has a host texture. When one has
    /// none the binding is refused (a partial one would renumber the slots) and draws are
    /// dropped until the title binds a set the host can make.
    pub targets_ready: bool,
    /// The strides of the bound vertex buffers by slot, which a guessed pipeline is made from at
    /// its draw, and the title resources bound as targets (for the target trace).
    pub strides: Vec<u32>,
    pub target_keys: Vec<usize>,
    /// The pipeline the last draw set draws rectangle lists by the vertex id
    /// (`NativeList::draw_rects`'s `vertex_ids`: a described pipeline's rectangle-list
    /// translation).
    pub rect_ids: bool,
    /// By root slot (graphics, then compute): the [`super::host::heap_changes`] count at which the
    /// slot's table was set under the lock from a heap no other heap overlaps, 0 if it was not.
    /// While the count is the same, `glue::root_table` may point the slot at another entry of that
    /// heap without the lock.
    pub table_heaps: [Vec<u64>; 2],
}

/// The formats of a draw's bound colour and depth targets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct TargetFormats {
    pub color: Vec<Format>,
    pub depth: Option<Format>,
}

impl<B: GraphicsBackend> Default for TitleList<B> {
    fn default() -> Self {
        TitleList {
            done: Vec::new(),
            list: NativeList::default(),
            waits: Vec::new(),
            cuts: 0,
            pipeline: 0,
            topology: 0,
            targets: TargetFormats::default(),
            targets_ready: true,
            strides: Vec::new(),
            target_keys: Vec::new(),
            rect_ids: false,
            table_heaps: Default::default(),
        }
    }
}

impl<B: GraphicsBackend> TitleList<B> {
    /// `Reset`.
    pub fn reset(&mut self) {
        *self = TitleList::default();
    }

    /// A wait recorded at the current position: at the start of the segment if it has no commands
    /// yet, else the segment ends here and the wait starts the next one (state carries over).
    pub fn wait(&mut self, w: Wait) {
        if !self.list.is_empty() {
            let segment = self.list.cut();
            self.done
                .push((segment, std::mem::replace(&mut self.waits, vec![w])));
            self.cuts += 1;
        } else {
            self.waits.push(w);
        }
    }

    /// The segments a submission runs, in order (copies: the title may reset and re-record).
    pub fn segments(&self) -> Vec<(NativeList<B>, Vec<Wait>)> {
        self.done
            .iter()
            .map(|(l, w)| (l.snapshot(), w.clone()))
            .chain([(self.list.snapshot(), self.waits.clone())])
            .collect()
    }
}

/// Counters for the frame line and the tests.
#[derive(Default, Debug, Clone)]
pub struct Stats {
    /// Segments queued by `ExecuteCommandLists`.
    pub segments: u64,
    /// Groups of segments handed to the GPU (a piece is what `hold` runs together).
    pub pieces: u64,
    /// Pieces the host refused (an address outside the mapped pools, ...): logged, their fences
    /// are signalled all the same.
    pub refused: u64,
    /// Segments that waited for a memory value before they ran.
    pub waited: u64,
    /// Of those, segments let go by the order of a committed write (`VICTORY_HELD_BY_ORDER`).
    pub ordered: u64,
    /// Dispatches recorded with a put-off pipeline (`list::LaterCompute`), held until it was
    /// made.
    pub later: u64,
    /// Title textures detiled (again) because their memory changed.
    pub detiles: u64,
    /// Textures whose layout the host cannot detile (counted once per content).
    pub undetilable: u64,
}

/// What a title pipeline object became on the host.
pub enum Pipe<B: GraphicsBackend> {
    Compute(Arc<ComputePso<B>>),
    /// With the argument layout of its translated shaders (none: the title's root as it is).
    Render(Arc<B::RenderPipeline>, Option<Arc<Binding>>),
    /// A guessed graphics pipeline (`VICTORY_GUESS_GRAPHICS`): made, per target formats and
    /// vertex strides, at its draws.
    Guess(Arc<Guessed<B>>),
    /// A guessed graphics slot without a vertex producer.
    #[cfg(target_os = "macos")]
    Skipped,
    /// The host refused it (the reason is logged and counted once); work using it is dropped.
    Refused,
}

impl<B: GraphicsBackend> Clone for Pipe<B> {
    fn clone(&self) -> Self {
        match self {
            Pipe::Compute(p) => Pipe::Compute(p.clone()),
            Pipe::Render(p, b) => Pipe::Render(p.clone(), b.clone()),
            Pipe::Guess(g) => Pipe::Guess(g.clone()),
            #[cfg(target_os = "macos")]
            Pipe::Skipped => Pipe::Skipped,
            Pipe::Refused => Pipe::Refused,
        }
    }
}

/// The shaders of a guessed pipeline and the host pipelines made from them so far.
pub struct Guessed<B: GraphicsBackend> {
    pub vs: Arc<victory_shader::emit::HostShader>,
    pub ps: Option<Arc<victory_shader::emit::HostShader>>,
    pub name: String,
    /// The pipeline's state with the targets of its draw ([`Graphics::for_draw`] completes it).
    pub state: super::state::Graphics,
    /// The vertex shader's container, translated again for rectangle lists at the first such draw.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) vs_source: Arc<crate::pipeline::Shader>,
    /// By the formats and strides they were made for.
    pub made: std::cell::RefCell<HashMap<String, Pipe<B>>>,
}

/// An operation that must keep its place between list submissions in the held FIFO.
enum QueuedAction<B: PresentBackend> {
    Signal(Arc<B::Queue>, Arc<B::Fence>, u64),
    Present(Arc<B::Queue>, Arc<B::Surface>, Arc<B::Texture>),
    /// A frame boundary for the frame capture (`native::capture`): title texture `key` is
    /// presented next on this queue.
    Mark(usize),
}

/// What [`Title::retire`] keeps, and the values its fences must reach first.
type Retired<F> = (Vec<(Arc<F>, u64)>, Box<dyn std::any::Any>);

/// `VICTORY_ENCODE_OFF_TITLE=1` (default off): `pump` decides what runs and in what order under
/// `TITLE` (the ticket: queue order, copy-back and value-write bookkeeping, waits and signals),
/// then puts each piece in the [`Outbox`]; the thread that let go of `TITLE` prepares, encodes and
/// commits them, one thread at a time, in ticket order. Not used while a frame capture is
/// recording or with texture copy-back on (both read state a piece changes).
pub(crate) fn encode_off_title() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ENCODE_OFF_TITLE").is_some_and(|v| v == "1"))
}

/// One piece of work for a queue, as `capture::run` takes it, owning what it uses.
pub(crate) struct Piece<B: PresentBackend> {
    queue: Arc<B::Queue>,
    lists: Vec<Arc<NativeList<B>>>,
    waits: Vec<(Arc<B::Fence>, u64)>,
    signals: Vec<(Arc<B::Fence>, u64)>,
}

/// Pieces ticketed under `TITLE`, in ticket order, and the lock that makes one thread encode them
/// at a time in that order (Metal's in-queue order follows encode order). Lock order is always
/// `TITLE` then `encode`; the thread holding `encode` never takes `TITLE`.
pub(crate) struct Outbox<B: PresentBackend> {
    host: Arc<NativeHost<B>>,
    items: std::sync::Mutex<std::collections::VecDeque<Piece<B>>>,
    encode: std::sync::Mutex<()>,
    refused: std::sync::atomic::AtomicU64,
}

impl<B: PresentBackend> Outbox<B> {
    fn new(host: Arc<NativeHost<B>>) -> Self {
        Outbox { host, items: Default::default(), encode: Default::default(), refused: Default::default() }
    }

    /// Under `TITLE`: the next ticket.
    fn push(&self, p: Piece<B>) {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).push_back(p);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.items.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    fn take_refused(&self) -> u64 {
        self.refused.swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    fn run_all(&self) {
        loop {
            let Some(p) = self.items.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else { return };
            let refs: Vec<&NativeList<B>> = p.lists.iter().map(|l| &**l).collect();
            let waits: Vec<(&B::Fence, u64)> = p.waits.iter().map(|(f, v)| (&**f, *v)).collect();
            let signals: Vec<(&B::Fence, u64)> = p.signals.iter().map(|(f, v)| (&**f, *v)).collect();
            if let Err(e) = victory_metal::metal::autoreleased(|| self.host.execute_lists(&p.queue, &refs, &waits, &signals, super::host::list_threads())) {
                self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tracing::warn!(error = %e, "a piece of title work was refused");
            }
        }
    }

    /// Without `TITLE`: encodes what is ticketed unless another thread is at it, which then takes
    /// what this caller added before it lets go of the lock.
    pub(crate) fn help(&self) {
        loop {
            match self.encode.try_lock() {
                Ok(g) => {
                    self.run_all();
                    drop(g);
                }
                Err(std::sync::TryLockError::Poisoned(g)) => {
                    self.run_all();
                    drop(g);
                }
                Err(std::sync::TryLockError::WouldBlock) => return,
            }
            if self.is_empty() {
                return;
            }
        }
    }

    /// Everything ticketed so far is committed when this returns (the caller may hold `TITLE`).
    pub(crate) fn flush(&self) {
        let g = self.encode.lock().unwrap_or_else(|e| e.into_inner());
        self.run_all();
        drop(g);
    }
}

pub struct Title<B: PresentBackend> {
    pub host: Arc<NativeHost<B>>,
    /// `VICTORY_ENCODE_OFF_TITLE=1`: pieces of work ticketed under `TITLE`, prepared, encoded and
    /// committed after it is let go ([`Outbox`]).
    pub(super) outbox: Arc<Outbox<B>>,
    /// Host pipelines by title pipeline object, made at first use.
    pub pipelines: HashMap<usize, Pipe<B>>,
    /// Host pipelines of the console's pipelines (whose state names no target formats) by title
    /// pipeline object and the targets of the draw ([`super::console_state`]).
    pub console_pipes: HashMap<(usize, TargetFormats), Pipe<B>>,
    /// Host pipelines of described pipelines (not guessed) for rectangle-list draws, their vertex
    /// shader translated with `Options::rect_list` (`glue::described_rects`), by title pipeline
    /// object, the targets and the bound vertex strides.
    pub rect_pipes: HashMap<(usize, TargetFormats, Vec<u32>), Pipe<B>>,
    /// The title pipeline objects host pipelines were made for (not installed by a test), whose
    /// stages a rectangle-list draw can translate again.
    pub made: std::collections::HashSet<usize>,
    /// Host pipelines of compute pipelines dispatched with thread counts (`DispatchX`), whose
    /// shader is translated for that, by title pipeline object.
    pub thread_pipes: HashMap<usize, Pipe<B>>,
    /// What the shader path did, and refused.
    pub shaders: super::shaders::ShaderStats,
    /// How long a new pipeline may hold the frame while Metal compiles it (`glue::compile_wait`);
    /// past it the pipeline is put off (`ShaderStats::put_off`).
    pub compile_wait: std::time::Duration,
    pub(super) libraries: super::shaders::Libraries<B>,
    pub(super) textures: super::textures::Textures<B>,
    /// GPU-written textures waiting to be copied back into title memory.
    pub(super) back: super::textures::Back<B>,
    /// Sampled textures realized but not yet uploaded once.
    pub(super) unloaded: std::collections::HashSet<usize>,
    /// Submission sync serial advanced by `Title::sync_jobs_within`, used to expire `hot_keys`
    /// after `HOT` submissions even when a round-robin probe budget cannot visit all of them.
    pub(super) sync_serial: u64,
    /// Keys of textures currently in the fast per-submission probe set (`hot_until > 0`).
    pub(super) hot_keys: Vec<usize>,
    /// Round-robin cursor into `hot_keys` when the time budget ends before all are probed.
    pub(super) hot_cursor: usize,
    /// Keys of textures whose last upload was blank, probed after `hot_keys` until written.
    pub(super) blank_keys: Vec<usize>,
    pub(super) blank_cursor: usize,
    /// Reusable scratch buffer for hot-texture probes (avoids per-submission allocations).
    pub(super) probe_buf: Vec<u8>,
    /// Textures the probes without the host's lock found changed (`textures::ProbePlan`), for the
    /// next submission.
    pub(super) probed: HashMap<usize, super::texture_churn::Why>,
    /// Where `Present` shows frames, if the app gave a layer.
    pub(super) surface: Option<Arc<B::Surface>>,
    /// Title textures no view has named yet.
    pub(super) pending: HashMap<usize, super::textures::TextureInfo>,
    /// Textures placed in title memory (no resource object), by key: their address and pool.
    /// Several descriptions at one address are all kept ([`super::textures::ONE_PER_ADDRESS`]).
    pub(super) placed: HashMap<usize, (u64, usize)>,
    /// The description placed last at each address.
    pub(super) placed_at: HashMap<u64, usize>,
    /// Placed textures another description took the address of, kept in case it comes back.
    pub(super) parked: super::textures::Parked<B>,
    queues: HashMap<usize, Arc<B::Queue>>,
    fences: HashMap<usize, Arc<B::Fence>>,
    held: Held<Arc<NativeList<B>>>,
    /// Operations held behind work, indexed by the token in a FIFO Signal item.
    actions: HashMap<usize, QueuedAction<B>>,
    next_action: usize,
    /// The highest value each fence was told to reach, and when that changed (diagnostics).
    requested: HashMap<usize, (u64, std::time::Instant)>,
    /// Unique wait tokens retain fence instances independently of title address reuse.
    waiting: HashMap<usize, Arc<B::Fence>>,
    /// A fence of our own per queue for [`Title::retire`], and the last value asked of it.
    retire_fences: HashMap<usize, (Arc<B::Fence>, u64)>,
    retired: Vec<Retired<B::Fence>>,
    /// Marks on queues the title released, until the GPU is past them.
    draining: Vec<(Arc<B::Fence>, u64)>,
    /// Bottom-of-pipe writes committed and not yet landed (`VICTORY_HELD_BY_ORDER`).
    ahead: Ahead<B>,
    /// Makes the host pipeline of a title pipeline object a held dispatch was put off for
    /// (`list::LaterCompute`): `None` while it is still being made, then the pipeline or `None`
    /// (refused). The backend's glue sets it; without it a put-off dispatch is never held.
    pub settle_later: Option<SettleLater<B>>,
    pub stats: Stats,
    /// `VICTORY_CAPTURE_FRAME`: the frame capture's recorder (none: off).
    pub(super) capture: super::capture::Slot<B>,
}

/// [`Title::settle_later`].
pub type SettleLater<B> = fn(&mut Title<B>, usize) -> Option<Option<Arc<ComputePso<B>>>>;

/// A held dispatch still waiting for its put-off pipeline after this is logged (once). It is not
/// dropped: some programs accumulate their output over the dispatches of one frame and run once
/// (the hair's `b22a16a178976e1b`), so a dropped dispatch is wrong for the rest of the run, which
/// is worse than a long frame. Every put-off pipeline is settled in the end: made, or refused.
const LATER_LIMIT: std::time::Duration = std::time::Duration::from_secs(20);

/// `VICTORY_HELD_BY_ORDER` (default on; `0`: held work waits for the value in memory): a segment
/// that waits for a memory value which a bottom-of-pipe write the host has already committed will
/// leave there (a byte fill of a list, `NativeList::write_value`) runs at once, ordered on the GPU
/// behind that write's command buffer (behind it in its queue on the same queue; an event wait on
/// the writer's order fence on another), instead of after the value has landed and a pump has
/// seen it. In the world each frame was a chain of some 12 such waits, each held about half a
/// second: a command buffer's whole round trip and the next pump per link. What the GPU sees is
/// what it saw: the segment's commands run after the writer's, as when it waited. What the host
/// reads on the CPU to encode the segment is the title's own: descriptor records the title
/// stores, the pool table, root arguments; indirect arguments and counts are read on the GPU. A
/// wait whose value no committed write gives (a CPU store of the title's, a write not yet
/// committed, a shader's store, a copy) still waits in memory.
pub(crate) fn held_by_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_BY_ORDER").is_none_or(|v| v != "0"))
}

/// What [`held_by_order`] knows: per title queue an order fence of the host's and the last value
/// asked of it, and by title address the byte a committed write will leave there, its queue and
/// the order fence value its command buffer signals.
pub(crate) struct Ahead<B: GraphicsBackend> {
    fences: HashMap<usize, (Arc<B::Fence>, u64)>,
    bytes: HashMap<u64, (u8, usize, u64)>,
}

impl<B: GraphicsBackend> Default for Ahead<B> {
    fn default() -> Self {
        Ahead { fences: HashMap::new(), bytes: HashMap::new() }
    }
}

impl<B: GraphicsBackend> Ahead<B> {
    /// The value `wait` will see once every committed write has landed, if a committed write
    /// gives any of its bytes: then whether it holds.
    fn holds(&self, wait: &ValueWait, now: Option<u64>) -> bool {
        let n = u64::from(wait.bytes.min(8));
        if self.bytes.is_empty() || !(0..n).any(|i| self.bytes.contains_key(&(wait.address + i))) {
            return false;
        }
        let mut v = now.unwrap_or(0).to_le_bytes();
        let mut all = true;
        for i in 0..n {
            match self.bytes.get(&(wait.address + i)) {
                Some(&(b, ..)) => v[i as usize] = b,
                None => all = false,
            }
        }
        if now.is_none() && !all {
            return false;
        }
        let value = u64::from_le_bytes(v);
        wait.holds(&|_, _| Some(value)) == Some(true)
    }

    /// The order fence values of other queues than `queue` that the writes `ordered` waits for
    /// are behind.
    fn after(&self, queue: usize, ordered: &[ValueWait]) -> Vec<(Arc<B::Fence>, u64)> {
        let mut by: HashMap<usize, u64> = HashMap::new();
        for w in ordered {
            for i in 0..u64::from(w.bytes.min(8)) {
                if let Some(&(_, q, v)) = self.bytes.get(&(w.address + i))
                    && q != queue
                {
                    let e = by.entry(q).or_insert(0);
                    *e = (*e).max(v);
                }
            }
        }
        by.into_iter()
            .filter_map(|(q, v)| self.fences.get(&q).map(|(f, _)| (f.clone(), v)))
            .collect()
    }

    /// The byte writes of `lists` in order, up to 8 bytes a fill (a value write); a wider fill or
    /// a copy over a byte forgets what was known of it (here and from other queues).
    /// Only writes into the pools (what the host runs: a write elsewhere is dropped).
    fn writes(&mut self, lists: &[&NativeList<B>], memory: &PoolTable) -> HashMap<u64, u8> {
        let mut out = HashMap::new();
        for l in lists {
            for c in &l.cmds {
                let (dst, len) = match c {
                    super::list::Cmd::Fill { dst, len, value }
                        if *len <= 8 && memory.resolve(*dst, *len as u64).is_some() =>
                    {
                        for i in 0..*len as u64 {
                            out.insert(dst + i, *value);
                        }
                        continue;
                    }
                    super::list::Cmd::Fill { dst, len, .. } | super::list::Cmd::Copy { dst, len, .. } => (*dst, *len as u64),
                    super::list::Cmd::CopyTextureToBuffer { dst, len, .. } => (*dst, *len as u64),
                    _ => continue,
                };
                let end = dst.saturating_add(len);
                out.retain(|a, _| !(dst..end).contains(a));
                self.bytes.retain(|a, _| !(dst..end).contains(a));
            }
        }
        out
    }
}

impl<B: PresentBackend> Title<B> {
    pub fn new(backend: B, memory: Arc<PoolTable>) -> Self {
        let host = Arc::new(NativeHost::with_memory(backend, memory));
        host.collect_written(std::env::var("VICTORY_TEXTURE_BACK").as_deref() == Ok("1"));
        Title {
            outbox: Arc::new(Outbox::new(host.clone())),
            host,
            pipelines: HashMap::new(),
            console_pipes: HashMap::new(),
            rect_pipes: HashMap::new(),
            made: Default::default(),
            thread_pipes: HashMap::new(),
            shaders: Default::default(),
            compile_wait: std::time::Duration::MAX,
            libraries: Default::default(),
            textures: Default::default(),
            back: Default::default(),
            unloaded: std::collections::HashSet::new(),
            sync_serial: 0,
            hot_keys: Vec::new(),
            hot_cursor: 0,
            blank_keys: Vec::new(),
            blank_cursor: 0,
            probe_buf: Vec::new(),
            probed: HashMap::new(),
            surface: None,
            pending: HashMap::new(),
            placed: HashMap::new(),
            placed_at: HashMap::new(),
            parked: Default::default(),
            queues: HashMap::new(),
            fences: HashMap::new(),
            requested: HashMap::new(),
            waiting: HashMap::new(),
            retire_fences: HashMap::new(),
            retired: Vec::new(),
            draining: Vec::new(),
            ahead: Default::default(),
            held: Held::new(),
            actions: HashMap::new(),
            next_action: 0,
            settle_later: None,
            stats: Stats::default(),
            capture: std::cell::RefCell::new(super::capture::Recorder::from_env()),
        }
    }

    /// Captures a frame as `settings` say, whatever `VICTORY_CAPTURE_FRAME` is (tests).
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn capture_with(&mut self, settings: super::capture::Settings) {
        *self.capture.get_mut() = Some(super::capture::Recorder::new(settings));
    }

    /// Whether work is ticketed into the outbox now (see [`encode_off_title`]).
    fn deferring(&self) -> bool {
        encode_off_title() && !self.host.collecting_written() && self.capture.borrow().is_none()
    }

    /// What the frame capture reads of the host.
    fn seen(&self) -> super::capture::Seen<'_, B> {
        super::capture::Seen {
            host: &self.host,
            textures: &self.textures,
            pipelines: &self.pipelines,
            console_pipes: &self.console_pipes,
            thread_pipes: &self.thread_pipes,
            rect_pipes: &self.rect_pipes,
            queues: &self.queues,
            fences: &self.fences,
        }
    }

    pub(crate) fn queue(&mut self, key: usize) -> Result<Arc<B::Queue>, String> {
        if let Some(q) = self.queues.get(&key) {
            return Ok(q.clone());
        }
        let q = Arc::new(self.host.backend.create_queue()?);
        self.queues.insert(key, q.clone());
        Ok(q)
    }

    /// The backend fence of title fence `key`, made with `initial` the first time.
    pub fn fence(&mut self, key: usize, initial: u64) -> Result<Arc<B::Fence>, String> {
        if let Some(f) = self.fences.get(&key) {
            return Ok(f.clone());
        }
        let f = Arc::new(self.host.backend.create_fence(initial)?);
        self.fences.insert(key, f.clone());
        Ok(f)
    }

    /// The title released fence `key`.
    pub fn forget_fence(&mut self, key: usize) {
        self.fences.remove(&key);
        self.requested.remove(&key);
    }

    /// The title released queue `key`; held work stays held (the title does not do it).
    pub fn forget_queue(&mut self, key: usize) {
        // What it already sent may still run: what is retired until then waits for it too.
        if let Some(q) = self.queues.remove(&key) {
            match self.mark(key, q) {
                Ok(m) => self.draining.push(m),
                Err(e) => tracing::warn!(error = %e, "a released queue's work is not waited for"),
            }
        }
        self.retire_fences.remove(&key);
    }

    /// Every title fence with a backend fence and the value it has completed: what the title's own
    /// copy of the value (read from memory) is raised to.
    pub fn completed(&mut self) -> Vec<(usize, u64)> {
        let values = self
            .fences
            .iter()
            .map(|(k, f)| (*k, self.host.backend.completed(f)))
            .collect();
        // After the values are read: the work they cover is done, so what it wrote is in title
        // memory before the title sees them.
        self.copy_back();
        values
    }

    /// Fence `key`'s completed value (made with `initial` if it has no backend fence yet).
    pub fn fence_value(&mut self, key: usize, initial: u64) -> u64 {
        let value = match self.fence(key, initial) {
            Ok(f) => self.host.backend.completed(&f).max(initial),
            Err(_) => initial,
        };
        // As in `completed`: read first, then copy back.
        self.copy_back();
        value
    }

    /// `ID3D12Fence::Signal`: the value is reached now; queues waiting for it go on.
    pub fn signal_cpu(&mut self, key: usize, initial: u64, value: u64) {
        if let Ok(f) = self.fence(key, initial) {
            self.host.backend.signal(&f, value);
        }
        self.pump();
    }

    /// Whether fence `key` reached `value`; pumps held work first, so that a wait for a fence
    /// signalled behind a memory-value wait can make progress when the caller polls.
    pub fn try_wait(&mut self, key: usize, initial: u64, value: u64) -> bool {
        self.pump();
        self.fence_value(key, initial) >= value
    }

    /// `ExecuteCommandLists` on title queue `queue`: the lists' segments join what the queue holds
    /// and whatever may run goes to the GPU.
    pub fn submit(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        self.sync_dirty();
        self.submit_synced(queue, segments);
    }

    /// [`Self::submit`] once the textures are in step with title memory ([`Self::sync_dirty`]).
    pub fn submit_synced(&mut self, queue: usize, segments: Vec<(NativeList<B>, Vec<Wait>)>) {
        super::capture::submitted(&self.capture, queue, segments.len());
        for (list, waits) in segments {
            self.stats.segments += 1;
            let waits: Vec<ValueWait> = waits.into_iter().map(Into::into).collect();
            self.held.push(queue, Item::Segment(Arc::new(list), waits));
        }
        self.pump();
    }

    /// `ID3D12CommandQueue::Signal`: behind work the queue still holds, else on the GPU at once
    /// (after the work already submitted to its queue).
    pub fn signal_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        let r = self.requested.entry(fence).or_insert((0, std::time::Instant::now()));
        if value > r.0 {
            *r = (value, std::time::Instant::now());
        }
        if self.held.holds_work(queue) {
            let n = self.next_action;
            self.next_action += 1;
            let (Ok(q), Ok(f)) = (self.queue(queue), self.fence(fence, initial)) else { return };
            self.actions.insert(n, QueuedAction::Signal(q, f, value));
            self.held.push(queue, Item::Signal(n, 0));
        } else {
            self.signal_gpu(queue, fence, initial, value);
        }
        self.pump();
    }

    fn signal_gpu(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        let (Ok(q), Ok(f)) = (self.queue(queue), self.fence(fence, initial)) else {
            return;
        };
        if self.deferring() {
            self.outbox.push(Piece { queue: q, lists: Vec::new(), waits: Vec::new(), signals: vec![(f, value)] });
        } else if let Err(e) = super::capture::run(&self.capture, &self.seen(), queue, &q, &[], &[], &[(&*f, value)]) {
            tracing::warn!(error = %e, "a fence signal was not queued");
        }
    }

    /// Keeps `what` until the GPU is past all work every queue was given so far, held work
    /// included, then drops it: memory the title gave back that queued work may still read.
    /// Queues made later cannot read it: they run only lists submitted later, recorded after the
    /// reset or release that retired it. Queues the title released are covered by the marks
    /// [`Title::forget_queue`] left on them.
    pub fn retire(&mut self, what: Box<dyn std::any::Any>) {
        let backend = &self.host.backend;
        self.draining.retain(|(f, v)| backend.completed(f) < *v);
        let mut marks = self.draining.clone();
        let queues: Vec<(usize, Arc<B::Queue>)> =
            self.queues.iter().map(|(k, q)| (*k, q.clone())).collect();
        for (key, q) in queues {
            match self.mark(key, q) {
                Ok(m) => marks.push(m),
                Err(e) => {
                    // Kept for good rather than freed under the GPU.
                    tracing::warn!(error = %e, "retired memory kept: no fence");
                    std::mem::forget(what);
                    return;
                }
            }
        }
        self.retired.push((marks, what));
        self.drop_retired();
    }

    /// A value our own fence of queue `key` reaches once the GPU is past everything the queue was
    /// given so far: signalled behind its held work, or after what it already sent.
    fn mark(&mut self, key: usize, q: Arc<B::Queue>) -> Result<(Arc<B::Fence>, u64), String> {
        let (f, value) = match self.retire_fences.get(&key) {
            Some((f, v)) => (f.clone(), v + 1),
            None => (Arc::new(self.host.backend.create_fence(0)?), 1),
        };
        self.retire_fences.insert(key, (f.clone(), value));
        if self.held.holds_work(key) {
            let n = self.next_action;
            self.next_action += 1;
            self.actions
                .insert(n, QueuedAction::Signal(q, f.clone(), value));
            self.held.push(key, Item::Signal(n, 0));
        } else if self.deferring() {
            self.outbox.push(Piece { queue: q, lists: Vec::new(), waits: Vec::new(), signals: vec![(f.clone(), value)] });
        } else {
            super::capture::run(&self.capture, &self.seen(), key, &q, &[], &[], &[(&*f, value)])?;
        }
        Ok((f, value))
    }

    /// Drops what [`Title::retire`] kept that the GPU is past.
    pub fn drop_retired(&mut self) {
        let backend = &self.host.backend;
        self.retired
            .retain(|(marks, _)| marks.iter().any(|(f, v)| backend.completed(f) < *v));
    }

    /// Queue waits remain on the CPU until completion, including committed producers.
    pub fn wait_queue(&mut self, queue: usize, fence: usize, initial: u64, value: u64) {
        let Ok(f) = self.fence(fence, initial) else { return };
        if self.held.holds_work(queue) || self.host.backend.completed(&f) < value {
            let token = self.next_action;
            self.next_action += 1;
            self.waiting.insert(token, f);
            self.held.push(queue, Item::FenceWait(token, value));
        }
        self.pump();
    }

    /// Settles the put-off pipelines of held dispatches that are made by now
    /// ([`Self::settle_later`]); one still waiting past [`LATER_LIMIT`] is logged once.
    fn settle_held(&mut self) {
        let Some(settle) = self.settle_later else { return };
        let later: Vec<_> = self.held.segments().flat_map(|s| s.unsettled()).collect();
        for l in later {
            if l.settled() {
                continue;
            }
            match settle(self, l.key) {
                Some(made) => l.settle(made),
                None if l.since.elapsed() >= LATER_LIMIT => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(limit = ?LATER_LIMIT, key = l.key, "a dispatch is still held for its put-off pipeline (first time)");
                    });
                }
                None => {}
            }
        }
    }

    /// Runs the heads of held queues that may run, until none can.
    pub fn pump(&mut self) {
        if self.held.is_empty() {
            return;
        }
        self.settle_held();
        let by_order = held_by_order();
        let outbox = self.outbox.clone();
        let defer = self.deferring();
        self.stats.refused += outbox.take_refused();
        // Writes whose command buffer has finished are in memory now.
        if !self.ahead.bytes.is_empty() {
            let (fences, backend) = (&self.ahead.fences, &self.host.backend);
            self.ahead
                .bytes
                .retain(|_, (_, q, v)| fences.get(q).is_none_or(|(f, _)| backend.completed(f) < *v));
        }
        let Title {
            host,
            queues,
            waiting,
            held,
            actions,
            stats,
            back,
            textures,
            pipelines,
            console_pipes,
            thread_pipes,
            rect_pipes,
            fences,
            capture,
            ahead,
            ..
        } = self;
        let (host, queues, capture) = (&*host, &*queues, &*capture);
        let seen = super::capture::Seen {
            host,
            textures,
            pipelines,
            console_pipes,
            thread_pipes,
            rect_pipes,
            queues,
            fences,
        };
        let ahead_cell = std::cell::RefCell::new(std::mem::take(ahead));
        let memory = host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        let fence = |f: usize| {
            waiting
                .get(&f)
                .map_or(0, |fence| host.backend.completed(fence))
        };
        let predict = |wait: &ValueWait| by_order && ahead_cell.borrow().holds(wait, read(wait.address, wait.bytes));
        let mut run = |queue: usize, lists: Vec<Arc<NativeList<B>>>, ordered: Vec<ValueWait>| {
            stats.pieces += 1;
            let Some(q) = queues.get(&queue).cloned() else {
                return;
            };
            let refs: Vec<&NativeList<B>> = lists.iter().map(|l| &**l).collect();
            let ours = {
                let _s = victory_platform::section!("submit.write_back");
                back.next(host, queue)
            };
            let mut signals: Vec<(&B::Fence, u64)> = ours.iter().map(|(f, v)| (&**f, *v)).collect();
            // Behind the writers of the values it was let go for, on their queues' order fences.
            let after = ahead_cell.borrow().after(queue, &ordered);
            for _ in &after {
                victory_platform::section_span!("held.order.cross_queue", 0);
            }
            if !ordered.is_empty() && after.is_empty() {
                victory_platform::section_span!("held.order.same_queue", 0);
            }
            let waits: Vec<(&B::Fence, u64)> = after.iter().map(|(f, v)| (&**f, *v)).collect();
            // This piece's own value writes: known to later waits once it is committed.
            let mut own = None;
            let writes = if by_order { ahead_cell.borrow_mut().writes(&refs, &memory) } else { HashMap::new() };
            if !writes.is_empty() {
                let mut a = ahead_cell.borrow_mut();
                if !a.fences.contains_key(&queue)
                    && let Ok(f) = host.backend.create_fence(0)
                {
                    a.fences.insert(queue, (Arc::new(f), 0));
                }
                if let Some((f, v)) = a.fences.get_mut(&queue) {
                    *v += 1;
                    own = Some((f.clone(), *v));
                }
            }
            if let Some((f, v)) = &own {
                signals.push((&**f, *v));
            }
            if defer {
                // Ticketed: prepared, encoded and committed after `TITLE` is let go.
                let own_arcs = own.as_ref().map(|(f, v)| (f.clone(), *v));
                drop((refs, waits, signals));
                outbox.push(Piece {
                    queue: q,
                    lists,
                    waits: after,
                    signals: own_arcs.into_iter().collect(),
                });
                if let Some((_, v)) = own {
                    let mut a = ahead_cell.borrow_mut();
                    for (at, b) in writes {
                        a.bytes.insert(at, (b, queue, v));
                    }
                }
                let _s = victory_platform::section!("submit.write_back");
                back.submitted(host, ours);
                return;
            }
            match super::capture::run(capture, &seen, queue, &q, &refs, &waits, &signals) {
                Ok(()) => {
                    if let Some((_, v)) = own {
                        let mut a = ahead_cell.borrow_mut();
                        for (at, b) in writes {
                            a.bytes.insert(at, (b, queue, v));
                        }
                    }
                }
                Err(e) => {
                    stats.refused += 1;
                    tracing::warn!(error = %e, "a piece of title work was refused");
                }
            }
            let _s = victory_platform::section!("submit.write_back");
            back.submitted(host, ours);
        };
        let mut signal = |n: usize, _: u64| {
            match actions.get(&n) {
                Some(QueuedAction::Signal(q, f, value)) if defer => {
                    outbox.push(Piece { queue: q.clone(), lists: Vec::new(), waits: Vec::new(), signals: vec![(f.clone(), *value)] });
                }
                Some(QueuedAction::Signal(q, f, value)) => {
                    let key = queues.iter().find(|(_, k)| Arc::ptr_eq(k, q)).map_or(0, |(k, _)| *k);
                    if let Err(e) = super::capture::run(capture, &seen, key, q, &[], &[], &[(&**f, *value)]) {
                        tracing::warn!(error = %e, "a held fence signal was not queued");
                    }
                }
                Some(QueuedAction::Mark(key)) => super::capture::boundary(capture, &seen, *key),
                Some(QueuedAction::Present(queue, surface, texture)) => {
                    // After the work ticketed before it is on the GPU's queue.
                    outbox.flush();
                    // The host's loading indicator over the drawable, while the title has
                    // drawn no content (`crate::loading`).
                    host.backend.set_loading(surface, crate::loading::frame());
                    // The statistics overlay's text, when it changed (`crate::stats`).
                    if let Some(hud) = crate::stats::hud_update() {
                        host.backend.set_hud(surface, hud);
                    }
                    match host.backend.try_present(queue, surface, texture) {
                        Ok(false) => return false,
                        Ok(true) => {
                            crate::stats::presented();
                            super::capture::presented(capture, &seen, texture);
                        }
                        Err(e) => tracing::warn!(error = %e, "a held present was not queued"),
                    }
                }
                None => {}
            }
            actions.remove(&n);
            true
        };
        let runnable = |s: &Arc<NativeList<B>>| s.settled();
        let done = held.pump(&mut World {
            read: &read,
            fence: &fence,
            ahead: &predict,
            runnable: &runnable,
            run: &mut run,
            signal: &mut signal,
        });
        stats.waited += (done.waited.len() + done.by_order.len()) as u64;
        stats.ordered += done.by_order.len() as u64;
        // `VICTORY_PROFILE_CALLS=1`: how long held work waited before this pump let it run, for a
        // memory value (`Wait32BitValueX`) and for a fence (`ID3D12CommandQueue::Wait`).
        for (_, d) in &done.waited {
            victory_platform::section_duration!("held.value_wait", *d);
        }
        for d in &done.fence_waited {
            victory_platform::section_duration!("held.fence_wait", *d);
        }
        for d in &done.by_order {
            victory_platform::section_duration!("held.by_order", *d);
        }
        for token in done.retired_waits {
            waiting.remove(&token);
        }
        *ahead = ahead_cell.into_inner();
    }

    /// The backend queue of each title queue made so far.
    pub fn backend_queues(&self) -> impl Iterator<Item = (usize, &B::Queue)> {
        self.queues.iter().map(|(k, q)| (*k, &**q))
    }

    /// Queues whose head has been held longer than `limit`: a line each, with the waits that do
    /// not hold (address, comparison, reference, mask, current value).
    pub fn stuck(&self, limit: std::time::Duration) -> Vec<String> {
        let mut out: Vec<String> = self
            .requested
            .iter()
            .filter_map(|(k, &(want, since))| {
                let f = self.fences.get(k)?;
                let done = self.host.backend.completed(f);
                (done < want && since.elapsed() >= limit)
                    .then(|| format!("fence {k:#x}: signal of {want} queued {:.1?} ago, GPU at {done}", since.elapsed()))
            })
            .collect();
        let memory = self.host.memory();
        let read = |address: u64, bytes: u8| read_title(&memory, address, bytes);
        out.extend(self
            .held
            .blocked(&read)
            .into_iter()
            .filter(|(.., since, _)| *since >= limit)
            .map(|(q, items, since, unmet)| {
                let waits: Vec<String> = unmet
                    .iter()
                    .map(|w| {
                        format!(
                            "{:#x} cmp {} ref {:#x} mask {:#x} now {:?}",
                            w.address,
                            w.comparison,
                            w.reference,
                            w.mask,
                            read(w.address, w.bytes)
                        )
                    })
                    .collect();
                format!("queue {q:#x}: {items} held, head for {since:.1?}, waits {waits:?}")
            }));
        out
    }

    /// Gives the host the app's drawable layer (`CAMetalLayer` on Metal, by address): frames the
    /// title presents are shown there from now on.
    pub fn set_surface(&mut self, layer: *mut std::ffi::c_void) -> Result<(), String> {
        self.surface = Some(Arc::new(self.host.backend.create_surface(layer)?));
        Ok(())
    }

    /// `PresentX`: show title texture `key` after all earlier work on `queue`, including held
    /// work. `Ok(true)` means accepted (possibly deferred); deferred errors are logged by pump.
    /// `Ok(false)` when there is no surface or the title has no such texture.
    pub fn present(&mut self, queue: usize, key: usize) -> Result<bool, String> {
        self.pump();
        // The frame capture's boundary goes before the present (with or without a surface).
        if super::capture::wants_marks(&self.capture) {
            self.ensure_queue(queue)?;
            let n = self.next_action;
            self.next_action += 1;
            self.actions.insert(n, QueuedAction::Mark(key));
            self.held.push(queue, Item::Signal(n, 0));
            self.pump();
        }
        if self.surface.is_none() {
            return Ok(false);
        }
        let Some(tex) = self.texture_of(key) else {
            return Ok(false);
        };
        let q = self.queue(queue)?;
        if let Some(surface) = &self.surface {
            let n = self.next_action;
            self.next_action += 1;
            self.actions.insert(n, QueuedAction::Present(q, surface.clone(), tex));
            self.held.push(queue, Item::Signal(n, 0));
        }
        self.pump();
        Ok(true)
    }

    /// The surface presented to (to read the frame counter, say).
    pub fn surface(&self) -> Option<&B::Surface> {
        self.surface.as_deref()
    }

    /// Whether any queue holds work (a timer should test it again soon).
    pub fn holds(&self) -> bool {
        !self.held.is_empty()
    }

    /// Makes sure title queue `key` has a backend queue before work is held for it.
    pub fn ensure_queue(&mut self, key: usize) -> Result<(), String> {
        self.queue(key).map(|_| ())
    }
}

/// The value a wait tests: from the pool when the address lies in one, else read from the
/// process's own memory (which may fault-free fail: the read is checked by the kernel).
fn read_title(memory: &PoolTable, address: u64, bytes: u8) -> Option<u64> {
    let n = usize::from(bytes.min(8));
    let at = match memory.resolve(address, n as u64) {
        Some((_, p)) => p,
        None => address as *const u8,
    };
    let mut v = [0u8; 8];
    crate::native::safe_read(at, &mut v[..n]).then(|| u64::from_le_bytes(v))
}

#[cfg(all(test, target_os = "macos"))]
mod scheduling_tests {
    use super::*;
    use victory_backend::backend::ComputeBackend;
    use victory_metal::metal::Metal;

    #[test]
    fn signalling_a_fence_releases_all_its_queued_wait_tokens() {
        let Ok(metal) = Metal::new() else {
            eprintln!("skipping fence test: no Metal device");
            return;
        };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        for _ in 0..1024 {
            title.wait_queue(1, 10, 0, 1);
        }
        title.wait_queue(2, 20, 0, 1);
        title.pump();
        title.pump();
        assert_eq!(title.waiting.len(), 1025);

        title.signal_cpu(10, 0, 1);
        assert!(!title.held.holds_work(1));
        assert!(title.held.holds_work(2));
        assert_eq!(title.waiting.len(), 1);
        title.signal_cpu(20, 0, 1);
        assert!(title.waiting.is_empty());
    }

    #[test]
    fn a_wait_retains_its_fence_across_release_and_address_reuse() {
        let Ok(metal) = Metal::new() else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        title.ensure_queue(1).unwrap();
        let old = title.fence(10, 0).unwrap();
        let weak = Arc::downgrade(&old);
        title.wait_queue(1, 10, 0, 5);
        title.forget_fence(10);
        drop(old);
        assert!(weak.upgrade().is_some(), "queued wait owns the backend fence");
        title.signal_cpu(10, 0, 5); // A new fence at the same title address.
        assert!(title.held.holds_work(1), "the replacement must not satisfy the old wait");
        title.host.backend.signal(&weak.upgrade().unwrap(), 5);
        title.pump();
        assert!(!title.held.holds_work(1));
        assert!(weak.upgrade().is_none(), "completed waits release their retained fences");
    }

    #[test]
    fn a_committed_producer_does_not_put_an_unsatisfied_wait_on_metal() {
        let Ok(metal) = Metal::new() else { return };
        let mut title = Title::new(metal, Arc::new(PoolTable::default()));
        let producer = title.queue(1).unwrap();
        title.ensure_queue(2).unwrap();
        let gate = title.fence(10, 0).unwrap();
        // Deliberately stall a backend producer. A title wait must stay CPU-side even after
        // its signal commits; the same rule applies if this producer subsequently fails.
        title.host.execute(&producer, &[], &[(&*gate, 1)], &[]).unwrap();
        title.signal_queue(1, 20, 0, 7);
        title.wait_queue(2, 20, 0, 7);
        assert!(title.held.holds_work(2));
        title.host.backend.signal(&gate, 1);
        let start = std::time::Instant::now();
        while title.held.holds_work(2) {
            assert!(start.elapsed() < std::time::Duration::from_secs(3));
            title.pump();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
