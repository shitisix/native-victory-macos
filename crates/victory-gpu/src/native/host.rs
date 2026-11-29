//! The native host: what `host.rs` is for D3D12, over any [`GraphicsBackend`].
//!
//! One thread drives it (backends hold Objective-C objects). Queues, fences, pipelines, descriptor
//! heaps and textures are made here; title lists are [`NativeList`]s; [`NativeHost::execute`] turns
//! lists into passes and submits them without waiting. Title memory is wrapped lazily, one buffer
//! per pool (see [`super::memory`]); nothing is copied to or from it.

use super::addr::{self, Mapping, Pages, Pairs};
use super::descriptors::{Decoded, Res, decode};
use super::list::{Binding, Cmd, ComputePso, NativeHeap, NativeList, Root, Targets};
use super::memory::PoolTable;
use victory_platform::shared::{Atom, Shared, SharedRw};
use std::collections::HashMap;
use std::sync::Arc;
use victory_backend::backend::{Dispatch, Heaps, RootArgs};
use victory_backend::resources::*;

#[cfg(test)]
thread_local! {
    /// Walks of the pool table for a wrap's signature ([`NativeHost::alias_signature`]), for tests.
    pub(crate) static SIGNATURES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Bound table spans read for plain-store copies ([`NativeHost::remirror_tables`]), for tests.
    pub(crate) static TABLE_READS: victory_platform::shared::Counter = const { victory_platform::shared::Counter::new(0) };
    /// [`mirror_from_span`] for this test thread, when set.
    pub(crate) static MIRROR_FROM_SPAN: Atom<Option<bool>> = const { Atom::new(None) };
    /// Entries mirrored from a span's record ([`NativeHost::mirror_entry`] with a known record).
    pub(crate) static FROM_SPAN: victory_platform::shared::Counter = const { victory_platform::shared::Counter::new(0) };
    /// [`persistent_heap`] for this test thread, when set.
    pub(crate) static PERSISTENT_HEAP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static DESC_ONCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static DESC_TAG: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static DESC_SKIP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Slots passed as unchanged since the span's memo ([`NativeHost::remirror_tables`]), for tests.
    pub(crate) static SKIPPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Entries copied from an entry translated before ([`NativeHost::copy_translated`]), and
    /// spans found as they were ([`NativeHost::remirror_tables`]), for tests.
    pub(crate) static COPIED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static SPANS_SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Entries a [`OnceStore`] keeps for each kind of heap.
const ONCE_SLOTS: usize = 1 << 16;

/// `VICTORY_DESC_ONCE`: a record's translation kept in a heap of the store's own (entry `slot`),
/// with the words of the stride and address tables and, for a buffer view, what the pool table
/// gave it.
struct OnceEntry {
    slot: usize,
    resource: Option<usize>,
    stride: u32,
    address: [u32; 4],
    buffer: Option<OnceBuffer>,
}

struct OnceBuffer {
    addr: u64,
    size: u64,
    buf: usize,
    ptr: usize,
    /// The pool-table generation the buffer was last found to resolve the same at.
    pool_gen: std::sync::atomic::AtomicU64,
}

/// The translations kept by `VICTORY_DESC_ONCE`, in two backend heaps (resources, samplers), by
/// `(is a sampler, record)`. `stamp`: the resources epoch and twin generation they were made at;
/// all are let go when either moves.
struct OnceStore<B: GraphicsBackend> {
    stamp: (u64, u64),
    heaps: [Option<B::Heap>; 2],
    next: [usize; 2],
    map: HashMap<(bool, [u8; 12]), OnceEntry>,
}

impl<B: GraphicsBackend> Default for OnceStore<B> {
    fn default() -> Self {
        OnceStore { stamp: (u64::MAX, u64::MAX), heaps: [None, None], next: [0; 2], map: HashMap::new() }
    }
}

/// Buffers over ranges of the title's own addresses, by `(start, end)`: the signature of the
/// mappings they were made over, when they were last used, and the buffer.
type TitleAliases<Buf> = Shared<HashMap<(u64, u64), (u64, u64, Arc<Buf>)>>;

/// A registered resource object for a capture: its key, and a buffer's title range (`None`: a
/// texture).
pub type Registered = (usize, Option<(u64, u64)>);

pub struct NativeHost<B: GraphicsBackend> {
    pub backend: B,
    memory: Arc<PoolTable>,
    /// A buffer over each pool, made the first time the GPU needs it.
    buffers: SharedRw<HashMap<usize, Arc<B::Buffer>>>,
    /// The rectangle indices a described pipeline's rectangle-list draw reads
    /// ([`super::list::RECT_INDEX`]), made at the first.
    rect_index: std::sync::OnceLock<(Arc<B::Buffer>, usize)>,
    /// Buffers over the title's own addresses, by page-aligned range ([`Self::title_alias`]).
    aliases: TitleAliases<B::Buffer>,
    /// The pool table's mappings as [`Self::mapping_list`] last read them, and their generation.
    maps: SharedRw<Option<(u64, Arc<[Mapping]>)>>,
    /// Pools released whose buffers went, not yet taken by [`Self::released_pools`].
    released: Shared<Vec<usize>>,
    /// The pool-table generation [`Self::follow_title_pages`] last looked at.
    followed: victory_platform::shared::Counter,
    resources: SharedRw<HashMap<usize, Res<Arc<B::Texture>>>>,
    /// Counts changes to [`Self::resources`], so unrealized table entries retry once registered.
    resources_epoch: victory_platform::shared::Counter,
    heaps: SharedRw<Vec<Arc<NativeHeap<B>>>>,
    /// The bound table spans (heap, first entry, end) [`Self::remirror_tables`] checked in the
    /// current [`Self::execute`], and the resource generation they were checked at
    /// (`VICTORY_TABLE_CHECK_ONCE`).
    tables_checked: Shared<(u64, std::collections::HashSet<(usize, usize, usize)>)>,
    /// Calls of [`Self::execute`] so far: the submission now being prepared.
    executes: victory_platform::shared::Counter,
    /// Table spans' records by content, and where in the heap they were last mirrored in this
    /// submission (`VICTORY_PROFILE_CALLS` counters `submit.prep.descriptors.reusable*`).
    spans_seen: Shared<HashMap<(usize, [u8; 32]), usize>>,
    /// `VICTORY_DESC_ONCE`: every record translated so far, by record bytes, across heaps.
    once: SharedRw<OnceStore<B>>,
    /// Counts the changes to what a translation shows that [`Self::resources_epoch`] does not
    /// count (a depth texture getting a colour twin).
    once_gen: victory_platform::shared::Counter,
    /// Texture views made for heap entries, by texture and view, with the texture they were made
    /// of (`VICTORY_VIEW_CACHE`).
    views_made: SharedRw<HashMap<(usize, ViewDesc), (std::sync::Weak<B::Texture>, Arc<B::Texture>)>>,
    /// Samplers made for heap entries, by description (`VICTORY_VIEW_CACHE`).
    samplers_made: SharedRw<Vec<(SamplerDesc, Arc<B::Sampler>)>>,
    contract: Shared<Contract<B>>,
    /// Draws and dispatches dropped because they read a root parameter the title never set.
    unset_roots: victory_platform::shared::Counter,
    /// Draws and clears dropped because none of their targets has a host texture.
    no_targets: victory_platform::shared::Counter,
    /// Commands dropped because they name title memory outside every mapped pool.
    unmapped: victory_platform::shared::Counter,
    /// Heap entries cleared because the texture they showed was released.
    cleared: victory_platform::shared::Counter,
    /// Commands dropped because the host could not prepare them for another reason.
    failed: victory_platform::shared::Counter,
    /// Passes handed to the backend.
    passes: victory_platform::shared::Counter,
    /// With texture copy-back on: the keys dispatches had bound for unordered access, not yet
    /// taken by [`Self::take_written`].
    written: Shared<Option<std::collections::HashSet<usize>>>,
    /// Texture keys the GPU writes through a host view (render targets, unordered-access views
    /// bound to a dispatch) since [`Self::take_view_written`] was last called.
    view_written: Shared<std::collections::HashSet<usize>>,
    /// Colour twins of depth textures compute writes, by the depth texture's address
    /// ([`Self::depth_twin`]).
    twins: SharedRw<HashMap<usize, Arc<DepthTwin<B>>>>,
    /// Held while a twin is made ([`Self::depth_twin`]).
    twin_making: Shared<()>,
}

/// A colour texture standing in for a depth texture that compute writes ([`NativeHost::depth_twin`]).
/// Metal does not support shader writes to a depth texture, so the title's unordered views of its depth plane,
/// and its one-channel colour reads made after the first of those, get this twin. The newer
/// contents move between the two by copies where the use changes ([`NativeHost::twin_copies`]):
/// into the twin before a compute pass, into the depth texture before a render pass whose depth
/// target it is. The lighting's material depth is written by compute and tested by draws; the
/// shadow maps are drawn into and also read by compute.
pub(crate) struct DepthTwin<B: GraphicsBackend> {
    depth: std::sync::Weak<B::Texture>,
    texture: Arc<B::Texture>,
    /// A buffer the copies go through: Metal copies a depth plane to and from buffers only.
    stage: Pages<B>,
    /// For a depth texture with stencil: an `R8Uint` twin of its stencil plane (the title's
    /// `R8_UINT` views of plane 1 write it), the plane itself as copies see it
    /// (`ResourceBackend::stencil_plane`), and a buffer of a byte a texel the copies go through.
    /// `VICTORY_STENCIL_TWINS=0`: none, as before.
    stencil: Option<(Arc<B::Texture>, Arc<B::Texture>, Pages<B>)>,
    width: usize,
    height: usize,
    /// Bytes of a texel of the depth plane, and of the twin: 2 for 16-bit depth, else 4.
    texel: usize,
    /// Whether the twin holds the newer contents (a compute pass may have written it since the
    /// depth texture was last drawn into or cleared); else the depth texture does.
    twin_newer: victory_platform::shared::Flag,
}

/// Warns that a dropped command was a fill: a bottom-of-pipe value write, which another queue's
/// list (or this queue's next segment) may wait for with no other way to go on.
fn lost_fill<B: GraphicsBackend>(c: &Cmd<B>, why: &str) {
    // Once per page: a title writes the same unmapped words every frame.
    static PAGES: std::sync::Mutex<std::collections::BTreeSet<u64>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    if let Cmd::Fill { dst, len, value } = c {
        let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        if pages.len() < 50 && pages.insert(dst >> 12) {
            tracing::warn!("native host drops a value write: byte {value:#x} x{len} at {dst:#x}: {why}");
        }
    }
}

/// `VICTORY_TRACE_UNMAPPED=1`: warns for the first 400 distinct (kind, address) commands dropped
/// because they name title memory outside every mapped pool, with what the command was.
fn trace_unmapped<B: GraphicsBackend>(c: &Cmd<B>, why: &str) {
    if !env_set!("VICTORY_TRACE_UNMAPPED") {
        return;
    }
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let roots = |root: &[Option<super::list::Root<B>>]| -> String {
        root.iter()
            .enumerate()
            .filter_map(|(i, r)| match r {
                Some(super::list::Root::View(a)) => Some(format!("{i}:{a:#x}")),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let what = match c {
        Cmd::Dispatch { pso, root, groups, indirect, .. } => format!(
            "dispatch threads {:?} groups {groups:?} indirect {:?} root views [{}]",
            pso.ready().map(|p| p.threads),
            indirect.map(|a| format!("{a:#x}")),
            roots(root)
        ),
        Cmd::Draw { root, targets, indirect, .. } => format!(
            "draw into {} colour target(s){} indirect {:?} root views [{}]",
            targets.color.len(),
            if targets.depth.is_some() { " and depth" } else { "" },
            indirect.map(|a| format!("{a:#x}")),
            roots(root)
        ),
        Cmd::Copy { dst, src, len } => format!("copy {len:#x} bytes {src:#x} -> {dst:#x}"),
        Cmd::Fill { dst, len, value } => format!("fill {len:#x} bytes of {value:#x} at {dst:#x}"),
        Cmd::CopyBufferToTexture { src, len, .. } => format!("copy {len:#x} bytes {src:#x} -> texture"),
        _ => "other".to_string(),
    };
    let key = format!("{} {}", what.split(' ').next().unwrap_or(""), why);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 400 && seen.insert(key) {
        tracing::warn!(error = %why, what = %what, "native host drops a command at unmapped title memory (VICTORY_TRACE_UNMAPPED)");
    }
}

/// How the error of a root parameter read with nothing set in it ends ([`NativeHost::execute`]
/// drops that draw or dispatch alone).
const NEVER_SET: &str = "was never set";

/// How the error of title memory outside every mapped pool ends ([`NativeHost::execute`] drops
/// that command alone).
const NOT_MAPPED: &str = "is not in a mapped pool";

/// The error of a dispatch whose put-off pipeline the host refused once it was made
/// (`list::LaterCompute`): that dispatch alone is dropped.
const LATER_REFUSED: &str = "a dispatch whose put-off pipeline the host refused";

/// The host's side of the pool-offset contract ([`super::addr`]).
struct Contract<B: GraphicsBackend> {
    pairs: Pairs,
    /// The memory the null view (pair 0) has, with size 0.
    null: Option<Arc<Pages<B>>>,
    /// A resource heap of the host's own, for shaders that need the pairs and the title bound none.
    heap: Option<Arc<NativeHeap<B>>>,
}

impl<B: GraphicsBackend> Default for Contract<B> {
    fn default() -> Self {
        Contract {
            pairs: Pairs::default(),
            null: None,
            heap: None,
        }
    }
}

/// What one command resolved to: title addresses are made into buffers here, kept alive until the
/// submission has been handed over.
struct Prep<B: GraphicsBackend> {
    root: RootArgs,
    /// The pixel stage's own arguments.
    ps_root: Option<RootArgs>,
    bufs: Vec<Arc<B::Buffer>>,
    vertex: Vec<(usize, Arc<B::Buffer>, *const u8)>,
    index: Option<(Arc<B::Buffer>, *const u8)>,
    blit: Vec<(Arc<B::Buffer>, *const u8)>,
    /// The `ExecuteIndirect` argument record.
    indirect: Option<(Arc<B::Buffer>, *const u8)>,
    /// Its count buffer word and the record's index.
    count: Option<(Arc<B::Buffer>, *const u8, u32)>,
    /// The resource heap the work needs in place of the one the title bound (none bound).
    heap: Option<Arc<NativeHeap<B>>>,
    /// The indirect light's estimate that follows this dispatch ([`super::ambient`]): its role,
    /// its image, the scene's depth, its settings.
    ambient: Option<AmbientPrep<B>>,
}

/// See [`Prep::ambient`].
struct AmbientPrep<B: GraphicsBackend> {
    role: AmbientRole,
    image: Arc<B::Texture>,
    depth: Option<Arc<B::Texture>>,
    settings: AmbientSettings,
}

/// What [`NativeHost::mirror_try_copy`] found.
pub enum FastMirror<B: GraphicsBackend> {
    NoHeap,
    Copied,
    Miss(Arc<NativeHeap<B>>, usize, [u8; 12]),
}

enum Group {
    Compute(usize, usize),
    Blit(usize, usize),
    Render(usize, usize),
    Clear(usize),
}

type HeapPair<B> = (Option<Arc<NativeHeap<B>>>, Option<Arc<NativeHeap<B>>>);

fn heaps<B: GraphicsBackend>(h: &HeapPair<B>) -> Heaps<'_, B> {
    Heaps {
        resource: h.0.as_ref().map(|h| &h.heap),
        sampler: h.1.as_ref().map(|h| &h.heap),
    }
}

/// The title's record in descriptor slot `handle` (tag, view index, generation).
fn record_at(handle: u64) -> [u8; 12] {
    let mut r = [0u8; 12];
    read_records(handle as *const u8, &mut r);
    r
}

impl<B: GraphicsBackend> NativeHost<B> {
    pub fn new(backend: B) -> Self {
        Self::with_memory(backend, Arc::new(PoolTable::default()))
    }

    /// The host buffer of [`super::list::RECT_INDEX`] `back` rectangles back: from the pointer,
    /// word n holds `n - back`, for [`super::list::RECT_INDICES`] rectangles. One buffer of twice
    /// as many words, word n holding `n - RECT_INDICES`, read from word `RECT_INDICES - back`.
    fn rect_index(&self, back: u32) -> Result<(Arc<B::Buffer>, *const u8), String> {
        let n = super::list::RECT_INDICES as usize;
        let (b, p) = match self.rect_index.get() {
            Some(made) => made.clone(),
            None => {
                let (buffer, ptr) = self.backend.host_buffer(4 * 2 * n)?;
                // SAFETY: the buffer was just made this long, and nothing else holds it yet.
                let words = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 2 * n) };
                for (k, w) in words.iter_mut().enumerate() {
                    *w = (k as u32).wrapping_sub(n as u32);
                }
                let made = (Arc::new(buffer), ptr as usize);
                let _ = self.rect_index.set(made.clone());
                made
            }
        };
        // SAFETY: `back` is at most `RECT_INDICES` (`list::rect_index_back`), inside the buffer.
        Ok((b, unsafe { (p as *const u8).add(4 * (n - back as usize)) }))
    }

    /// A host over a pool table the pool observer already feeds.
    pub fn with_memory(backend: B, memory: Arc<PoolTable>) -> Self {
        NativeHost {
            backend,
            memory,
            buffers: SharedRw::default(),
            rect_index: Default::default(),
            aliases: Shared::default(),
            released: Shared::default(),
            followed: victory_platform::shared::Counter::new(0),
            maps: SharedRw::default(),
            resources: SharedRw::default(),
            resources_epoch: victory_platform::shared::Counter::new(0),
            heaps: SharedRw::default(),
            tables_checked: Shared::default(),
            executes: victory_platform::shared::Counter::new(0),
            spans_seen: Shared::default(),
            once: SharedRw::default(),
            once_gen: victory_platform::shared::Counter::new(0),
            views_made: SharedRw::default(),
            samplers_made: SharedRw::default(),
            contract: Shared::default(),
            unset_roots: victory_platform::shared::Counter::new(0),
            no_targets: victory_platform::shared::Counter::new(0),
            unmapped: victory_platform::shared::Counter::new(0),
            cleared: victory_platform::shared::Counter::new(0),
            failed: victory_platform::shared::Counter::new(0),
            passes: victory_platform::shared::Counter::new(0),
            written: Default::default(),
            view_written: Default::default(),
            twins: SharedRw::default(),
            twin_making: Shared::default(),
        }
    }

    /// Draws and clears dropped so far because none of their targets has a host texture.
    pub fn no_targets(&self) -> u64 {
        self.no_targets.get()
    }

    /// Draws and dispatches dropped so far because they read a root parameter never set.
    pub fn unset_roots(&self) -> u64 {
        self.unset_roots.get()
    }

    /// Commands dropped so far because they name title memory outside every mapped pool.
    pub fn unmapped(&self) -> u64 {
        self.unmapped.get()
    }

    /// Commands dropped so far because the host could not prepare them (not an unset root
    /// parameter, not unmapped memory).
    pub fn failed(&self) -> u64 {
        self.failed.get()
    }

    /// Passes handed to the backend so far (compute, render and blit; a clear is a render pass).
    pub fn passes(&self) -> u64 {
        self.passes.get()
    }

    /// The table the pool observer keeps current; register it as (or call it from) the observer.
    pub fn memory(&self) -> Arc<PoolTable> {
        self.memory.clone()
    }

    /// The buffer and pool-mapping address of `[addr, addr + len)` of title memory.
    pub fn resolve(&self, addr: u64, len: u64) -> Result<(Arc<B::Buffer>, *const u8), String> {
        self.forget_released();
        let (pool, ptr) = self
            .memory
            .resolve(addr, len)
            .ok_or_else(|| format!("title address {addr:#x}+{len:#x} {NOT_MAPPED}"))?;
        Ok((self.pool_buffer(pool.id, pool.base, pool.len)?, ptr))
    }

    /// Drops what the host keeps of pools released since the last call: their buffers, and their
    /// view pairs (free for other pools from now on). [`Self::released_pools`] lists them.
    fn forget_released(&self) {
        let gone = self.memory.take_released();
        if gone.is_empty() {
            return;
        }
        // A wrap over pages of a released pool no longer matches the mappings there: later
        // mirrors make new ones. The others stay, so a heap entry mirrored again reuses its wrap
        // (dropping them all made a new 174 MB wrap at each release, while the old ones stayed
        // alive in the heap entries and in-flight work: Metal's count rose by gigabytes).
        self.aliases.borrow_mut().retain(|&(base, end), (sig, _, _)| self.memory.signature(base, end - base) == Some(*sig));
        let mut buffers = self.buffers.borrow_mut();
        let mut c = self.contract.borrow_mut();
        for &id in &gone {
            buffers.remove(&id);
            c.pairs.release(id);
        }
        self.released.borrow_mut().extend(gone);
    }

    /// Pools released since the last call (for what the title side keeps of them).
    pub(crate) fn released_pools(&self) -> Vec<usize> {
        self.forget_released();
        std::mem::take(&mut self.released.borrow_mut())
    }

    /// A buffer over the title's own addresses `[addr, addr + len)`, for a buffer view whose range
    /// is not one linear run of a pool but which the title maps without a gap: title memory is
    /// mapped at its own addresses in this process, so the view wraps those (whole 16 KiB host
    /// pages, the alignment the no-copy wrap needs, also under Rosetta's 4 KiB pages; the title's
    /// own pages are 64 KiB). The G-buffer's culling programs read
    /// their instances through a heap view of 174 MB whose pages the title mapped from scattered
    /// pool pages (#258); the null view gave them zeros. A wrap is reused while the mappings under
    /// it are the same ([`PoolTable::signature`]), made again when they change; every wrap a heap
    /// entry shows is kept and 64 others at most, and those over a released pool's pages are
    /// dropped. A range with a gap stays the null view. A wrap keeps
    /// the physical pages it was made over, so the heap entries that show one are mirrored again
    /// when the title's mappings under them change ([`Self::follow_title_pages`]).
    // shortcut: a range partly unmapped is the null view as a whole (zeros), where a reserved
    // resource reads zeros only at its unmapped tiles (D3D12 tier 2); give such a range a wrap of
    // its own with zero pages in the holes if a title reads a view it maps sparsely.
    fn title_alias(&self, addr: u64, len: u64) -> Option<(Arc<B::Buffer>, *const u8, u64)> {
        // Wraps kept for reuse: the heap entries that show one keep it alive themselves.
        const KEPT: usize = 64;
        static USE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (base, end) = Self::alias_range(addr, len)?;
        let Some(sig) = self.memory.signature(base, end - base) else {
            // A real gap: the title maps nothing at part of the view. It stays the null view.
            static GAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if GAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view over title memory with a gap stays the null view");
            }
            return None;
        };
        let now = USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut aliases = self.aliases.borrow_mut();
        if let Some((s, used, b)) = aliases.get_mut(&(base, end))
            && *s == sig
        {
            *used = now;
            return Some((b.clone(), (addr + super::capture::shadow(addr)) as *const u8, sig));
        }
        // What a large wrap costs (#267 review): the process footprint and Metal's own count.
        #[cfg(target_os = "macos")]
        let footprint = victory_platform::mem::footprint;
        #[cfg(not(target_os = "macos"))]
        let footprint = || 0usize;
        let measure = || (footprint(), self.backend.allocated_bytes());
        let before = (len >= 16 << 20).then(measure);
        // `victory replay`: title pages this process cannot have at their own addresses are
        // mapped at a fixed distance from them (`capture::shadow`).
        let shift = super::capture::shadow(base);
        let buf = Arc::new(self.backend.wrap_title_memory((base + shift) as *mut u8, (end - base) as usize).ok()?);
        if let Some(before) = before {
            static BIG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if BIG.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                let after = measure();
                tracing::info!(addr = format!("{addr:#x}"), len, signature = format!("{sig:#x}"), footprint_before = before.0, footprint_after = after.0, metal_before = before.1, metal_after = after.1, "a large buffer view wraps the title's own pages");
            }
        }
        if aliases.len() >= KEPT {
            // Only a wrap no heap entry shows goes: one that is shown would be made again, and the
            // entry's copy would stay alive beside it.
            let shown: std::collections::HashSet<(u64, u64, u64)> = self
                .heaps
                .borrow()
                .iter()
                .flat_map(|h| {
                    h.title_views
                        .entries()
                        .into_iter()
                        .filter_map(|(_, (a, l, s))| Some((Self::alias_range(a, l)?, s?)))
                        .map(|((b, e), s)| (b, e, s))
                        .collect::<Vec<_>>()
                })
                .collect();
            if let Some(&oldest) = aliases
                .iter()
                .filter(|&(&(b, e), &(s, _, _))| !shown.contains(&(b, e, s)))
                .min_by_key(|(_, (_, used, _))| *used)
                .map(|(k, _)| k)
            {
                aliases.remove(&oldest);
            }
        }
        aliases.insert((base, end), (sig, now, buf.clone()));
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(addr = format!("{addr:#x}"), len, "a buffer view not linear in its pool reads the title's own mapping (first time)");
        });
        Some((buf, (addr + shift) as *const u8, sig))
    }

    /// The whole 16 KiB host pages a wrap of `[addr, addr + len)` covers (the alignment the
    /// no-copy wrap needs, also under Rosetta's 4 KiB pages), as `(start, end)`.
    fn alias_range(addr: u64, len: u64) -> Option<(u64, u64)> {
        const PAGE: u64 = 1 << 14;
        if addr == 0 || len == 0 {
            return None;
        }
        let end = addr.checked_add(len)?.checked_add(PAGE - 1)? & !(PAGE - 1);
        Some((addr & !(PAGE - 1), end))
    }

    /// The signature of the title's mappings under a wrap of `[addr, addr + len)`; `None` where
    /// part of it is not mapped.
    fn alias_signature(&self, addr: u64, len: u64) -> Option<u64> {
        let (base, end) = Self::alias_range(addr, len)?;
        #[cfg(test)]
        SIGNATURES.with(|n| n.set(n.get() + 1));
        self.memory.signature(base, end - base)
    }

    /// Mirrors again, once per pool-table change and before the work that reads them, the heap
    /// buffer views over title memory no pool run holds whose pages changed since they were
    /// written: a wrap whose mappings the title changed or removed, and a null view whose gap the
    /// title has mapped since. A shader can load such an entry from the heap itself (the
    /// G-buffer culling programs' 174 MB view, #258), so no bound table brings it back to
    /// [`Self::remirror_tables`], and the title writes the entry once, early, while it keeps
    /// mapping pages into the range. Costs one comparison while the pool table is unchanged.
    fn follow_title_pages(&self) {
        let generation = self.memory.generation();
        if self.followed.replace(generation) == generation {
            return;
        }
        let heaps: Vec<Arc<NativeHeap<B>>> = self.heaps.borrow().clone();
        // The 1st, 10th, 100th... look: the large views followed and their signatures now.
        static LOOKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let looks = LOOKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if matches!(looks, 1 | 10 | 100 | 1_000 | 10_000 | 100_000 | 1_000_000) {
            let large: Vec<String> = heaps
                .iter()
                .flat_map(|h| h.title_views.entries().into_iter().filter(|v| v.1.1 >= 16 << 20).map(|(i, (a, l, _))| format!("{i}: {a:#x}+{l:#x} {:?}", self.alias_signature(a, l).map(|s| format!("{s:#x}")))).collect::<Vec<_>>())
                .collect();
            tracing::info!(looks, generation, ?large, "following the title's pages under heap buffer views");
        }
        // The title copies one view into many entries (54 of the 174 MiB one in a world run): each
        // range's walk is made once a look (about 3 ms a look before, the pool table locked).
        let mut walked: HashMap<(u64, u64), Option<u64>> = HashMap::new();
        for heap in heaps {
            let moved: Vec<_> = heap
                .title_views
                .entries()
                .into_iter()
                .filter_map(|(index, (addr, len, was))| {
                    let now = match Self::alias_range(addr, len) {
                        Some(range) => *walked.entry(range).or_insert_with(|| self.alias_signature(addr, len)),
                        None => None,
                    };
                    (now != was).then_some((index, addr, len, was, now))
                })
                .collect();
            for (index, addr, len, was, now) in moved {
                let handle = heap.start + index as u64 * Self::step(heap.kind);
                let result = self.mirror(handle);
                if let Ok(false) = result {
                    // No longer a view the host can write (the title put another record there):
                    // nothing to follow until it is one again.
                    heap.title_views.remove(index);
                }
                // Large views apart, so the few that matter are not lost among small ones.
                static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                static SMALL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let logged = if len >= 16 << 20 { &LARGE } else { &SMALL };
                if logged.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    let sig = |s: Option<u64>| s.map(|s| format!("{s:#x}"));
                    tracing::info!(index, addr = format!("{addr:#x}"), len, was = ?sig(was), now = ?sig(now), ?result, "a heap buffer view's title pages changed: mirrored again");
                }
            }
        }
    }

    /// The buffer over pool `id`, made the first time the GPU needs it.
    fn pool_buffer(&self, id: usize, base: usize, len: usize) -> Result<Arc<B::Buffer>, String> {
        if let Some(b) = self.buffers.borrow().get(&id) {
            return Ok(b.clone());
        }
        let mut buffers = self.buffers.borrow_mut();
        Ok(match buffers.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => e
                .insert(Arc::new(self.backend.wrap_title_memory(base as *mut u8, len)?))
                .clone(),
        })
    }

    pub fn compute_pipeline(
        &self,
        dxil: &[u8],
        threads: [usize; 3],
    ) -> Result<Arc<ComputePso<B>>, String> {
        Ok(Arc::new(ComputePso {
            pso: self.backend.create_compute_pipeline(dxil)?,
            threads,
            binding: None,
            ambient: Default::default(),
        }))
    }

    pub fn render_pipeline(
        &self,
        desc: &RenderPipelineDesc<'_>,
    ) -> Result<Arc<B::RenderPipeline>, String> {
        self.backend.create_render_pipeline(desc).map(Arc::new)
    }

    pub fn texture(&self, desc: &TextureDesc) -> Result<Arc<B::Texture>, String> {
        self.backend.create_texture(desc).map(Arc::new)
    }

    /// The colour twin of depth texture `depth` (title texture `resource`) that a view of format
    /// `format` shows instead of it, and the format of that view; made at the first unordered view
    /// of the depth plane. `None` for views that stay on the depth texture: depth formats, formats
    /// other than the one-channel 16- and 32-bit ones a depth plane takes, any view before the
    /// first unordered one, and every view with `VICTORY_DEPTH_TWINS=0`.
    ///
    /// The lighting's material depth (1280x720, DXGI 118, the console's `D16_UNORM_S8_UINT`) is
    /// written by compute through `R16_UNORM` views of its depth plane and `R8_UINT` views of its
    /// stencil plane, then tested equal by the tiled light draws. A view of the depth texture
    /// itself let compute write it, but Metal does not support shader writes to a depth texture:
    /// a blit reads them, a later render pass's depth test does not (M4 Pro; the test
    /// `a_draw_tests_against_the_depth_compute_wrote_through_an_unordered_view`).
    /// The host keeps that format as 32-bit float depth with stencil, so an `R16_UNORM` view of
    /// it writes the twin as 32-bit floats. Guess: the title writes `k / 65535` there, the very
    /// float its draws rasterise (VIctory's D3D12 path converts `k` to `k * 0x37800080`). A
    /// 16-bit depth texture (`D16Unorm`: the shadow maps) has a 16-bit twin, copied bit for bit.
    fn depth_twin(&self, resource: usize, depth: &Arc<B::Texture>, format: Format, unordered: bool) -> Option<(Arc<B::Texture>, Format)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
            return None;
        }
        let stencil_view = matches!(format, Format::R8Uint | Format::R8Unorm);
        if !stencil_view && !matches!(format, Format::R32Float | Format::R32Uint | Format::R16Unorm | Format::R16Uint) {
            return None;
        }
        let view_on = |texel: usize| match (texel, format) {
            (2, Format::R16Unorm | Format::R16Uint) | (4, Format::R32Float | Format::R32Uint) => Some(format),
            (4, Format::R16Unorm) => Some(Format::R32Float),
            _ => None,
        };
        let at = Arc::as_ptr(depth) as usize;
        let known = || {
            self.twins
                .borrow()
                .get(&at)
                .filter(|t| t.depth.upgrade().is_some_and(|d| Arc::ptr_eq(&d, depth)))
                .map(|t| (t.texture.clone(), t.texel, t.stencil.as_ref().map(|s| s.0.clone())))
        };
        let shown = |(texture, texel, stencil): (Arc<B::Texture>, usize, Option<Arc<B::Texture>>)| {
            if stencil_view {
                return stencil.map(|s| (s, format));
            }
            view_on(texel).map(|v| (texture, v))
        };
        if let Some(k) = known() {
            return shown(k);
        }
        if !unordered {
            return None;
        }
        let info = texture_info_of(resource)?;
        let desc = info.desc()?;
        if !desc.format.is_depth() || desc.dim != TexDim::D2 {
            return None;
        }
        // One twin a depth texture: made by one thread at a time (`VICTORY_PARALLEL_LISTS`), and
        // looked for again once this one may make it.
        let _making = self.twin_making.borrow_mut();
        if let Some(k) = known() {
            return shown(k);
        }
        let (texel, twin_format) = if desc.format == Format::D16Unorm { (2, Format::R16Unorm) } else { (4, Format::R32Float) };
        if stencil_view && desc.format != Format::D32FloatS8 {
            return None;
        }
        let texture = self
            .texture(&TextureDesc {
                dim: TexDim::D2,
                format: twin_format,
                width: desc.width,
                height: desc.height,
                depth_or_layers: 1,
                mips: 1,
                render_target: false,
                unordered_access: true,
            })
            .ok()?;
        let stage = Pages::new(&self.backend, desc.width * desc.height * texel).ok()?;
        // The stencil plane's twin ([`DepthTwin::stencil`]).
        static STENCIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stencil = if *STENCIL.get_or_init(|| std::env::var_os("VICTORY_STENCIL_TWINS").is_none_or(|v| v != "0")) {
            self.backend.stencil_plane(depth).and_then(|plane| {
                let twin = self
                    .texture(&TextureDesc {
                        dim: TexDim::D2,
                        format: Format::R8Uint,
                        width: desc.width,
                        height: desc.height,
                        depth_or_layers: 1,
                        mips: 1,
                        render_target: false,
                        unordered_access: true,
                    })
                    .ok()?;
                let stage = Pages::new(&self.backend, desc.width * desc.height).ok()?;
                Some((twin, Arc::new(plane), stage))
            })
        } else {
            None
        };
        let view = if stencil_view {
            let s = stencil.as_ref()?;
            (s.0.clone(), format)
        } else {
            (texture.clone(), view_on(texel)?)
        };
        tracing::info!(format = info.format, w = desc.width, h = desc.height, "a depth texture compute writes gets a colour twin");
        let twin = DepthTwin {
            depth: Arc::downgrade(depth),
            texture: texture.clone(),
            stage,
            width: desc.width,
            height: desc.height,
            texel,
            twin_newer: victory_platform::shared::Flag::new(false),
            stencil,
        };
        self.twins.borrow_mut().insert(at, Arc::new(twin));
        self.once_gen.update(|v| v + 1);
        // Entries mirrored before still show the depth texture: they are mirrored again, so that
        // colour reads of the depth plane read the twin.
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_entries(resource) {
                heap.unmirror(index);
            }
        }
        Some(view)
    }

    /// Every live depth twin, for a frame capture and its replay: the depth texture, the twin and
    /// its description, the stencil plane's twin, and whether the twins hold the newer contents.
    #[allow(clippy::type_complexity)]
    pub(crate) fn twin_list(&self) -> Vec<(Arc<B::Texture>, Arc<B::Texture>, TextureDesc, Option<Arc<B::Texture>>, bool)> {
        self.twins
            .borrow()
            .values()
            .filter_map(|t| {
                let depth = t.depth.upgrade()?;
                let format = if t.texel == 2 { Format::R16Unorm } else { Format::R32Float };
                let desc = TextureDesc { dim: TexDim::D2, format, width: t.width, height: t.height, depth_or_layers: 1, mips: 1, render_target: false, unordered_access: true };
                Some((depth, t.texture.clone(), desc, t.stencil.as_ref().map(|s| s.0.clone()), t.twin_newer.get()))
            })
            .collect()
    }

    /// Says which side of depth texture `depth`'s twin holds the newer contents (a replay putting
    /// back what a capture read).
    pub(crate) fn set_twin_newer(&self, depth: &Arc<B::Texture>, newer: bool) {
        if let Some(t) = self.twins.borrow().get(&(Arc::as_ptr(depth) as usize)) {
            t.twin_newer.set(newer);
        }
    }

    /// The colour twin of depth texture `depth`, if it has one.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn twin_of(&self, depth: &Arc<B::Texture>) -> Option<Arc<B::Texture>> {
        let twins = self.twins.borrow();
        let twin = twins.get(&(Arc::as_ptr(depth) as usize))?;
        twin.depth.upgrade().is_some_and(|d| Arc::ptr_eq(&d, depth)).then(|| twin.texture.clone())
    }

    /// The copies between depth textures and their twins that a pass needs before it runs, as
    /// (twin, its depth texture, whether into the depth texture); notes which side holds the
    /// newer contents after the pass ([`DepthTwin::twin_newer`]). Before a compute pass
    /// (`compute`), every twin whose depth texture is newer takes its contents. Before a pass
    /// that draws into, clears or copies to or from one of the textures `depths` names, a newer
    /// twin goes into it first (not when the pass writes it whole: a depth clear), and the
    /// depth texture is the newer side from then on. Guess: a render pass that only reads a twin
    /// (a shadow map sampled through a colour view) follows a compute pass, not the draws into
    /// its depth texture alone; else it reads the twin's older contents.
    #[allow(clippy::type_complexity)]
    fn twin_copies(&self, compute: bool, depths: &[(&Arc<B::Texture>, bool)]) -> Vec<(Arc<DepthTwin<B>>, Arc<B::Texture>, bool)> {
        let mut out = Vec::new();
        let mut twins = self.twins.borrow_mut();
        if twins.is_empty() {
            return out;
        }
        twins.retain(|_, t| t.depth.strong_count() > 0);
        if compute {
            for t in twins.values() {
                if !t.twin_newer.get()
                    && let Some(d) = t.depth.upgrade()
                {
                    t.twin_newer.set(true);
                    out.push((t.clone(), d, false));
                }
            }
        }
        for &(d, whole) in depths {
            if let Some(t) = twins.get(&(Arc::as_ptr(d) as usize))
                && t.depth.upgrade().is_some_and(|x| Arc::ptr_eq(&x, d))
            {
                if t.twin_newer.get() && !whole {
                    out.push((t.clone(), d.clone(), true));
                }
                t.twin_newer.set(false);
            }
        }
        out
    }

    /// The depth textures the commands `cmds` draw into, clear, or copy to or from, for
    /// [`Self::twin_copies`]: with whether the command writes the depth plane whole.
    fn twin_uses<'a>(&self, cmds: &[&'a Cmd<B>]) -> Vec<(&'a Arc<B::Texture>, bool)> {
        if self.twins.borrow().is_empty() {
            return vec![];
        }
        let mut uses = vec![];
        for &c in cmds {
            match c {
                Cmd::Draw { targets: Targets { depth: Some(d), .. }, .. } => uses.push((d, false)),
                // Whole only if it clears the stencil plane too (its twin's writes stay otherwise).
                Cmd::Clear { depth: Some((d, z, st)), .. } => uses.push((d, z.is_some() && st.is_some())),
                Cmd::CopyTexture { src, dst, .. } => uses.extend([(src, false), (dst, false)]),
                Cmd::CopyTextureToBuffer { src, .. } => uses.push((src, false)),
                Cmd::CopyBufferToTexture { dst, .. } => uses.push((dst, false)),
                _ => {}
            }
        }
        uses
    }

    /// [`Self::twin_copies`] for one depth texture, before a compute pass (`compute`) or a render
    /// pass into it: whether each copy it would make goes into the depth texture (`true`) or
    /// into the twin.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn twin_copies_for_test(&self, compute: bool, depth: &Arc<B::Texture>) -> Vec<bool> {
        let depths: &[(&Arc<B::Texture>, bool)] = if compute { &[] } else { &[(depth, false)] };
        self.twin_copies(compute, depths).into_iter().filter(|c| Arc::ptr_eq(&c.1, depth)).map(|c| c.2).collect()
    }

    /// The blits that make `copies` ([`Self::twin_copies`]): each through the twin's buffer, since
    /// Metal copies a depth plane only to and from buffers (`DepthFromDepthStencil`).
    #[allow(clippy::type_complexity)]
    fn twin_blits<'a>(copies: &'a [(Arc<DepthTwin<B>>, Arc<B::Texture>, bool)]) -> Vec<BlitOp<'a, B>> {
        let mut ops = Vec::new();
        for (twin, depth, to_depth) in copies {
            let (w, h, b) = (twin.width, twin.height, twin.texel);
            let stage = (&*twin.stage.buf, twin.stage.ptr().cast_const());
            let (src, dst): (&B::Texture, &B::Texture) = if *to_depth { (&twin.texture, depth) } else { (depth, &twin.texture) };
            ops.push(BlitOp::CopyTextureToBuffer {
                src,
                src_mip: 0,
                src_slice: 0,
                src_origin: [0; 3],
                size: [w, h, 1],
                dst: stage,
                len: w * h * b,
                row_pitch: w * b,
                slice_pitch: w * h * b,
            });
            ops.push(BlitOp::CopyBufferToTexture {
                src: stage,
                len: w * h * b,
                row_pitch: w * b,
                slice_pitch: w * h * b,
                size: [w, h, 1],
                dst,
                dst_mip: 0,
                dst_slice: 0,
                dst_origin: [0; 3],
            });
            // The stencil plane the same way, a byte a texel (`StencilFromDepthStencil`).
            if let Some((stencil, plane, pages)) = &twin.stencil {
                let stage = (&*pages.buf, pages.ptr().cast_const());
                let (src, dst): (&B::Texture, &B::Texture) = if *to_depth { (stencil, plane) } else { (plane, stencil) };
                ops.push(BlitOp::CopyTextureToBuffer {
                    src,
                    src_mip: 0,
                    src_slice: 0,
                    src_origin: [0; 3],
                    size: [w, h, 1],
                    dst: stage,
                    len: w * h,
                    row_pitch: w,
                    slice_pitch: w * h,
                });
                ops.push(BlitOp::CopyBufferToTexture {
                    src: stage,
                    len: w * h,
                    row_pitch: w,
                    slice_pitch: w * h,
                    size: [w, h, 1],
                    dst,
                    dst_mip: 0,
                    dst_slice: 0,
                    dst_origin: [0; 3],
                });
            }
        }
        ops
    }

    /// The copies [`Self::twin_copies`] gives, run on the GPU now and waited for.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn run_twin_copies_for_test(&self, compute: bool, depth: &Arc<B::Texture>) -> usize {
        let depths: &[(&Arc<B::Texture>, bool)] = if compute { &[] } else { &[(depth, false)] };
        let copies: Vec<_> = self.twin_copies(compute, depths).into_iter().filter(|c| Arc::ptr_eq(&c.1, depth)).collect();
        let q = self.backend.create_queue().unwrap();
        let f = self.backend.create_fence(0).unwrap();
        let passes = [Pass::Blit(Self::twin_blits(&copies))];
        self.backend.submit_passes(&q, &PassSubmission { waits: &[], passes: &passes, signals: &[(&f, 1)] }).unwrap();
        assert!(self.backend.wait(&f, 1, 10_000), "GPU did not finish");
        copies.len()
    }

    /// Names a buffer resource object `key` (what `CreateShaderResourceView` is passed) at title memory.
    pub fn register_buffer(&self, key: usize, addr: u64, len: u64) {
        self.resources
            .borrow_mut()
            .insert(key, Res::Buffer(addr, len));
        self.resources_epoch.update(|v| v + 1);
    }

    pub fn register_texture(&self, key: usize, texture: &Arc<B::Texture>) {
        self.resources
            .borrow_mut()
            .insert(key, Res::Texture(texture.clone()));
        self.resources_epoch.update(|v| v + 1);
        // The entries cleared when the texture last at this address was released are checked
        // again: the record the title writes for the new one may equal the old one's.
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_gone(key) {
                heap.unmirror(index);
                heap.pending_mirror.remove(index);
            }
        }
    }

    /// A shader-visible heap over the title's descriptor memory at `start` (zeroed memory the title
    /// writes views into; 32 bytes an entry, 16 for samplers).
    pub fn heap(
        &self,
        kind: HeapKind,
        start: u64,
        count: usize,
    ) -> Result<Arc<NativeHeap<B>>, String> {
        // A resource heap is longer than the title made it by the entries that hold the pool-offset
        // contract's view pairs.
        let entries = if kind == HeapKind::Resource {
            if !addr::fits(count) {
                tracing::warn!(
                    count,
                    "a resource heap too long for title memory views: shaders that find memory by address will not run with it"
                );
            }
            Self::resource_entries(count)
        } else {
            count
        };
        let heap = Arc::new(NativeHeap {
            heap: self.backend.create_heap(kind, entries)?,
            kind,
            start,
            count,
            pairs: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: Default::default(),
            pending_mirror: Default::default(),
            title_views: Default::default(),
            table_built: Default::default(),
            images: Default::default(),
            translated: Default::default(),
            spans: Default::default(),
            epoch: Default::default(),
        });
        self.heaps.borrow_mut().push(heap.clone());
        heaps_changed();
        Ok(heap)
    }

    /// The entries of a resource heap of `count` title entries: the title's, the view pairs of
    /// the pool-offset contract, and then up to the translator's clamp of heap indices
    /// (`HEAP_VIEWS`: a translated shader reads no entry past it, and reads the host's null
    /// buffer views just below it, see [`Self::write_null_buffers`]). A heap too long for the
    /// pairs ([`addr::fits`]) stays as long as it is.
    fn resource_entries(count: usize) -> usize {
        let entries = count + addr::RESERVED;
        if addr::fits(count) {
            entries.max(victory_shader::emit::HEAP_VIEWS as usize)
        } else {
            entries
        }
    }

    /// Writes the null raw buffer views a translated shader reads in place of a heap entry that
    /// holds no buffer view (`victory_shader::emit`, "Buffer views at computed heap indices"):
    /// the shader view at `NULL_BUFFER_VIEW` and the unordered one just below it. Written with
    /// the heap's view-stride table ([`Self::view_strides`]), which is what sends a shader there.
    fn write_null_buffers(&self, heap: &NativeHeap<B>) -> Result<(), String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for the null buffer views",
                heap.count
            ));
        }
        let null = self.null_view()?;
        let at = victory_shader::emit::NULL_BUFFER_VIEW as usize;
        for index in [at - 1, at] {
            self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
        }
        Ok(())
    }

    /// Each heap's descriptor records, `[start, end)` in the title's memory (its own view, which
    /// the device's view calls and the title's stores write).
    #[cfg(target_os = "macos")]
    pub(crate) fn heap_ranges(&self) -> Vec<(usize, usize)> {
        self.heaps
            .borrow()
            .iter()
            .map(|h| {
                let end = h.start + h.count as u64 * Self::step(h.kind);
                (h.start as usize, end as usize)
            })
            .collect()
    }

    /// The heap `handle` (a descriptor's address, a root table's) lies in, and the entry's index.
    pub fn heap_at(&self, handle: u64) -> Option<(Arc<NativeHeap<B>>, usize)> {
        self.heaps.borrow().iter().find_map(|h| {
            let index = (handle.checked_sub(h.start)? / Self::step(h.kind)) as usize;
            (index < h.count).then(|| (h.clone(), index))
        })
    }

    /// Every shader-visible heap the host made (for a capture).
    /// Forgets which record every heap entry was mirrored from, so that the next submissions
    /// mirror each entry their tables reach again (`victory replay --bench`: the title copies
    /// fresh records for every draw, a replay's records stay as they were).
    pub fn forget_mirrors(&self) {
        for h in self.heaps.borrow().iter() {
            h.forget_mirrored();
        }
    }

    pub fn heap_list(&self) -> Vec<Arc<NativeHeap<B>>> {
        self.heaps.borrow().clone()
    }

    /// Every registered resource object (for a capture): a buffer's title range, `None` for a
    /// texture; and a number that changes when they do.
    pub fn registered(&self) -> (u64, Vec<Registered>) {
        let r = self.resources.borrow();
        let list = r
            .iter()
            .map(|(&k, v)| (k, match v {
                Res::Buffer(a, l) => Some((*a, *l)),
                Res::Texture(_) => None,
            }))
            .collect();
        (self.resources_epoch.get(), list)
    }

    /// The title released the heap whose descriptors start at `start`.
    pub fn drop_heap(&self, start: u64) {
        self.heaps.borrow_mut().retain(|h| h.start != start);
        heaps_changed();
    }

    /// Whether `heap` is the only heap of this host whose title entries meet its own: then
    /// [`Self::heap_at`] gives `heap` for every handle in its range, for as long as
    /// [`heap_changes`] stays the same.
    pub fn heap_alone(&self, heap: &Arc<NativeHeap<B>>) -> bool {
        let span = |h: &NativeHeap<B>| (h.start, h.start + h.count as u64 * Self::step(h.kind));
        let (a, b) = span(heap);
        self.heaps.borrow().iter().all(|o| {
            let (c, d) = span(o);
            Arc::ptr_eq(o, heap) || d <= a || b <= c
        })
    }

    /// The title released resource object `key`: later views naming it decode to nothing.
    /// Texture `key` is shown by `texture` from now on: as [`Self::register_texture`], and the heap
    /// entries that showed the old one are written again when next bound.
    pub fn replace_texture(&self, key: usize, texture: &Arc<B::Texture>) {
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_entries(key) {
                heap.unmirror(index);
                heap.pending_mirror.remove(index);
            }
        }
        self.register_texture(key, texture);
    }

    pub fn forget_resource(&self, key: usize) {
        if self.resources.borrow_mut().remove(&key).is_some() {
            self.resources_epoch.update(|v| v + 1);
        }
    }

    /// The title released texture `key` for good (its object's last reference, or the pool it was
    /// placed in): besides [`Self::forget_resource`], the heap entries that show it are cleared.
    /// Left as they were, they kept the host texture alive and resident until the title happened
    /// to write another view there, so the memory the GPU holds wired grew with play time.
    /// A cleared entry is written again when the title writes another record there, or makes a
    /// texture at this address again ([`Self::register_texture`]). Its old record is not: it may
    /// name the next object at this address, of a format the view cannot be made over.
    pub fn release_resource(&self, key: usize) {
        let removed = self.resources.borrow_mut().remove(&key);
        if removed.is_some() {
            self.resources_epoch.update(|v| v + 1);
        }
        let texture = matches!(removed, Some(Res::Texture(_)));
        if !texture {
            return;
        }
        for heap in self.heaps.borrow().iter() {
            for index in heap.take_entries(key) {
                self.backend.clear_entry(&heap.heap, index);
                self.cleared.update(|v| v + 1);
            }
        }
    }

    /// Heap entries cleared so far because the texture they showed was released.
    pub fn cleared(&self) -> u64 {
        self.cleared.get()
    }

    /// What `view` names, as a heap entry would show it.
    pub(super) fn decode_view(&self, view: &crate::descriptor::View) -> Option<Decoded> {
        decode(view, &self.resources.borrow())
    }

    /// Whether resource object `key` is registered (as a buffer or a texture).
    pub fn knows(&self, key: usize) -> bool {
        self.resources.borrow().contains_key(&key)
    }

    pub(crate) fn step(kind: HeapKind) -> u64 {
        u64::from(crate::descriptor::increment(u32::from(kind == HeapKind::Sampler)).unwrap_or(32))
    }

    /// What [`Self::mirror`] binds for the view at heap slot `handle`, for the GFX10 oracle
    /// (`capture::oracle`): a buffer range with its typed format and element size, or the texture
    /// object (a depth texture's colour twin, a view of another format or of some mips) with the
    /// view's format, mips and slices. Changes nothing the title or the GPU sees (a twin it names
    /// is one a mirror of the same view made or would make).
    pub(crate) fn view_bound(&self, handle: u64) -> Option<Bound<B>> {
        let view = crate::descriptor::view(handle)?;
        let resources = self.resources.borrow();
        let stride = super::descriptors::stride_word(&view, &resources);
        let unordered = matches!(view, crate::descriptor::View::Unordered(..));
        Some(match decode(&view, &resources)? {
            Decoded::Buffer { addr, size, typed } => Bound::Buffer { addr, size, typed, stride, unordered },
            Decoded::Image { resource, mips, slices, format, cube } => {
                let Some(Res::Texture(tex)) = resources.get(&resource) else { return None };
                let twin = format.and_then(|f| self.depth_twin(resource, tex, f, unordered));
                let (tex, format) = match &twin {
                    Some((t, f)) => (t.clone(), Some(*f)),
                    None => (tex.clone(), format),
                };
                let tex = match (mips, format) {
                    (Some((first, count)), Some(format)) if count > 0 => {
                        let desc = ViewDesc {
                            format,
                            cube,
                            mips: (first as usize, count as usize),
                            slices: slices.map_or((0, usize::MAX), |(first, count)| (first as usize, count as usize)),
                        };
                        self.texture_view(&tex, desc).ok()?
                    }
                    _ => tex,
                };
                Bound::Image { resource, tex, format, mips, slices, unordered, twin: twin.is_some() }
            }
            Decoded::Sampler { .. } => Bound::Sampler,
        })
    }


    /// The title wrote a view at descriptor `handle` (the call `descriptor::mirror` makes on
    /// D3D12): decode its record and write the backend's entry; returns whether an entry was
    /// written. A buffer view of memory in no pool gets the null view (no bytes) and the error:
    /// left as it was, the entry would still show the buffer an earlier view named there, which
    /// the title may have given to something else since, and the shader would read and write it.
    /// The entry is not marked mirrored, so the real view is written once the memory is mapped.
    /// Undecodable records and image or sampler views the host cannot make still leave the entry
    /// as it was: a buffer in a texture or sampler entry is not something to hand the GPU.
    pub fn mirror(&self, handle: u64) -> Result<bool, String> {
        let find = victory_platform::section!("mirror.find");
        let found = self.heaps.borrow().iter().find_map(|h| {
            let at = handle.checked_sub(h.start)?;
            let index = (at / Self::step(h.kind)) as usize;
            (index < h.count).then(|| (h.clone(), index))
        });
        drop(find);
        let Some((heap, index)) = found else {
            return Ok(false);
        };
        self.mirror_entry(&heap, index, handle, None)
    }

    /// `VICTORY_MIRROR_FAST` (glue's `mirror`): the title's write of a view at `handle`, first as
    /// a copy of the translation kept of the slot's record (`VICTORY_DESC_ONCE`), found from the
    /// record just read, with no decode and no host texture check; `Miss` carries what
    /// [`Self::mirror_known`] needs to make the entry the long way.
    pub fn mirror_try_copy(&self, handle: u64) -> FastMirror<B> {
        let found = self.heaps.borrow().iter().find_map(|h| {
            let at = handle.checked_sub(h.start)?;
            let index = (at / Self::step(h.kind)) as usize;
            (index < h.count).then(|| (h.clone(), index))
        });
        let Some((heap, index)) = found else {
            return FastMirror::NoHeap;
        };
        let record = record_at(handle);
        if persistent_heap() && desc_once() && self.copy_once(&heap, index, record) {
            return FastMirror::Copied;
        }
        FastMirror::Miss(heap, index, record)
    }

    /// The rest of [`Self::mirror_try_copy`]: as [`Self::mirror`], from the record already read.
    pub fn mirror_known(&self, heap: &Arc<NativeHeap<B>>, index: usize, handle: u64, record: [u8; 12]) -> Result<bool, String> {
        self.mirror_entry(heap, index, handle, Some(record))
    }

    /// [`Self::mirror`] of entry `index` of `heap` (at `handle`). `known`: the slot's record as
    /// the caller read it; the entry is made from the view that record names and the record is
    /// kept as the one mirrored, with no second read of the slot (`VICTORY_MIRROR_FROM_SPAN`). A
    /// title store after the caller's read leaves a record that differs from the kept one, so
    /// the next check mirrors the entry again.
    fn mirror_entry(&self, heap: &Arc<NativeHeap<B>>, index: usize, handle: u64, known: Option<[u8; 12]>) -> Result<bool, String> {
        let persistent = known.is_some() && persistent_heap();
        let once = persistent && desc_once();
        if let Some(record) = known
            && persistent
            && if once { self.copy_once(heap, index, record) } else { self.copy_translated(heap, index, record) }
        {
            return Ok(true);
        }
        let once_gen_at = self.once_gen.get();
        let decoding = victory_platform::section!("mirror.decode");
        let view = match known {
            Some(record) => crate::descriptor::view_of_record(record),
            None => crate::descriptor::view(handle),
        };
        let record_now = || known.unwrap_or_else(|| record_at(handle));
        #[cfg(test)]
        if known.is_some() {
            FROM_SPAN.with(|n| n.set(n.get() + 1));
        }
        if heap.kind == HeapKind::Resource
            && let Some(strides) = &*heap.strides.borrow()
        {
            strides.write_at(index, &[self.stride_word(view.as_ref())]);
        }
        if heap.kind == HeapKind::Resource
            && let Some(addresses) = &*heap.addresses.borrow()
        {
            addresses.write_at(index * 4, &self.address_words(view.as_ref()));
        }
        // What a later copy of this translation writes into those tables
        // (`VICTORY_PERSISTENT_HEAP`), and what it keeps of the entry; `None`: not to be copied.
        let words = persistent.then(|| (self.stride_word(view.as_ref()), self.address_words(view.as_ref())));
        let mut keep: Option<(Option<usize>, Option<super::list::TranslatedBuffer>)> = None;
        let res_gen_at = self.resources_epoch.get();
        let Some(view) = view else {
            return Ok(false);
        };
        let resources = self.resources.borrow();
        let Some(decoded) = decode(&view, &resources) else {
            return Ok(false);
        };
        if !matches!(decoded, Decoded::Buffer { .. }) {
            heap.title_views.remove(index);
        }
        drop(decoding);
        let _entry = victory_platform::section!("mirror.entry");
        match decoded {
            // A buffer view of address 0 (what D3D12 writes for a null view): the null view, and
            // mirrored like any other entry. Taken for memory in no pool, it was tried again at
            // every draw after any change to the pool table, which world streaming makes all the
            // time (about 10,000 entries a submission in the world).
            Decoded::Buffer { addr: 0, .. } => {
                let null = self.null_view()?;
                self.backend.write_buffer(&heap.heap, index, &null.buf, null.ptr().cast_const(), 0);
                heap.shows(index, None);
                keep = Some((None, None));
            }
            Decoded::Buffer { addr, size, typed } => {
                // Read before resolving: a pool mapped by a title thread after a failed resolve
                // must bump past these, so the entry is retried.
                let (pool_gen, res_gen) = (self.memory.generation(), self.resources_epoch.get());
                let alias = || self.title_alias(addr, u64::from(size)).map(|(b, p, sig)| (b, p, Some(sig)));
                let resolving = victory_platform::section!("mirror.entry.resolve");
                let found = self.resolve(addr, u64::from(size)).map(|(b, p)| (b, p, None));
                drop(resolving);
                let (buf, ptr) = match found.map_or_else(|e| alias().ok_or(e), Ok) {
                    Ok((buf, ptr, wrapped)) => {
                        match wrapped {
                            // A wrap of the title's own pages is followed by its pages, entry by
                            // entry: not copied.
                            Some(sig) => {
                                heap.title_views.insert(index, (addr, u64::from(size), Some(sig)));
                            }
                            None => {
                                heap.title_views.remove(index);
                                keep = Some((None, Some(super::list::TranslatedBuffer {
                                    pool_gen,
                                    addr,
                                    size: u64::from(size),
                                    buf: Arc::as_ptr(&buf) as *const () as usize,
                                    ptr: ptr as usize,
                                })));
                            }
                        }
                        (buf, ptr)
                    }
                    Err(e) => {
                        // Tried again once the pages under it change: a gap the title maps
                        // later, say ([`Self::follow_title_pages`]).
                        if addr != 0 && size != 0 {
                            let sig = self.alias_signature(addr, u64::from(size));
                            heap.title_views.insert(index, (addr, u64::from(size), sig));
                        }
                        let null = self.null_view()?;
                        self.backend.write_buffer(
                            &heap.heap,
                            index,
                            &null.buf,
                            null.ptr().cast_const(),
                            0,
                        );
                        // The null view has replaced whatever the cached record used to show.
                        heap.unmirror(index);
                        heap.pending_mirror.insert(index, (record_now(), pool_gen, res_gen));
                        heap.shows(index, None);
                        return Err(e);
                    }
                };
                if typed.is_some() {
                    victory_platform::section_span!("mirror.kind.typed_buffer", 0);
                } else {
                    victory_platform::section_span!("mirror.kind.buffer", 0);
                }
                match typed {
                    Some((format, writable)) => self.backend.write_typed_buffer(
                        &heap.heap,
                        index,
                        &buf,
                        ptr,
                        size,
                        format,
                        writable,
                    ),
                    None => self
                        .backend
                        .write_buffer(&heap.heap, index, &buf, ptr, size),
                }
                heap.shows(index, None);
            }
            Decoded::Image {
                resource,
                mips,
                slices,
                format,
                cube,
            } => {
                let Some(Res::Texture(tex)) = resources.get(&resource) else {
                    return Ok(false);
                };
                victory_platform::section_span!("mirror.kind.image", 0);
                // A colour view of a depth texture that compute writes shows its twin. Twins are
                // made at unordered views of texture objects only (a placed view's key is no
                // object to read the description of); a placed view shows an existing one.
                let unordered = matches!(view, crate::descriptor::View::Unordered(..));
                let twin = format.and_then(|f| self.depth_twin(resource, tex, f, unordered));
                let (tex, format) = match &twin {
                    Some((t, f)) => (t, Some(*f)),
                    None => (tex, format),
                };
                // A packed 16-bit texture kept as RGBA8 is viewed as RGBA8. A placed view's key (bit 63,
                // `textures::placed_key`) is no object to read: in a game run it was read as one and
                // faulted at the first heap made; a replay keeps the captured descriptions by key.
                let object = resource >> 63 == 0 || super::capture::replayed_descs().is_some();
                let format = if twin.is_none() && object && texture_info_of(resource).is_some_and(|i| i.widened()) {
                    format.map(|_| Format::Rgba8Unorm)
                } else {
                    format
                };
                match (mips, format) {
                    (Some((first, count)), Some(format)) if count > 0 => {
                        let desc = ViewDesc {
                            format,
                            cube,
                            mips: (first as usize, count as usize),
                            slices: slices.map_or((0, usize::MAX), |(first, count)| {
                                (first as usize, count as usize)
                            }),
                        };
                        let v = self.texture_view(tex, desc)?;
                        self.backend.write_texture(&heap.heap, index, &v, 0.0);
                    }
                    _ => self.backend.write_texture(&heap.heap, index, tex, 0.0),
                }
                heap.shows(index, Some(resource));
                keep = Some((Some(resource), None));
            }
            Decoded::Sampler { desc, lod_bias } => {
                victory_platform::section_span!("mirror.kind.sampler", 0);
                let s = self.sampler(&desc)?;
                self.backend.write_sampler(&heap.heap, index, &s, lod_bias);
                heap.shows(index, None);
                keep = Some((None, None));
            }
        }
        // `resources` is not held past the translation: `store_once` below takes `once` for
        // writing, and a thread in `copy_once` holds `once` for reading while it waits for the
        // heap's strides table, which `view_strides` holds for writing while it reads `resources`.
        // With a writer of `resources` queued (a title thread outside the prep, under
        // `VICTORY_ENCODE_OFF_TITLE`) that closed a cycle. Lock order: once, strides, resources.
        drop(resources);
        let _done = victory_platform::section!("mirror.done");
        heap.pending_mirror.remove(index);
        heap.mirrored.insert(index, record_now());
        if let (Some(record), Some((stride, address)), Some((resource, buffer))) = (known, words, keep)
            && res_gen_at == self.resources_epoch.get()
        {
            if once {
                if once_gen_at == self.once_gen.get() {
                    self.store_once(heap, index, record, (res_gen_at, once_gen_at), resource, stride, address, buffer);
                }
                return Ok(true);
            }
            heap.translated.insert(record, super::list::Translated { src: index, res_gen: res_gen_at, resource, stride, address, buffer });
        }
        Ok(true)
    }

    /// `VICTORY_DESC_ONCE`: entry `index` of `heap` shows `record`, copied from the translation
    /// the host kept of that record (in a heap of its own, by the record's bytes, whatever heap or
    /// entry it was first made for, and whether that entry still shows it). Valid while the
    /// resources and the depth twins are as they were when it was made, and, for a buffer view,
    /// the pool table gives the same buffer. `false`: not kept (or no longer valid), nothing changed.
    fn copy_once(&self, heap: &Arc<NativeHeap<B>>, index: usize, record: [u8; 12]) -> bool {
        let _s = victory_platform::section!("mirror.once");
        let stamp = (self.resources_epoch.get(), self.once_gen.get());
        let sampler = heap.kind == HeapKind::Sampler;
        {
            let store = self.once.borrow();
            if store.stamp == stamp {
                let Some(t) = store.map.get(&(sampler, record)) else {
                    victory_platform::section_span!("mirror.once.new", 0);
                    return false;
                };
                if let Some(b) = &t.buffer {
                    let now = self.memory.generation();
                    if b.pool_gen.load(std::sync::atomic::Ordering::Relaxed) != now {
                        let _r = victory_platform::section!("mirror.once.recheck");
                        match self.resolve(b.addr, b.size) {
                            Ok((buf, ptr)) if Arc::as_ptr(&buf) as *const () as usize == b.buf && ptr as usize == b.ptr => {
                                b.pool_gen.store(now, std::sync::atomic::Ordering::Relaxed);
                            }
                            _ => {
                                victory_platform::section_span!("mirror.once.moved", 0);
                                return false;
                            }
                        }
                    }
                }
                let Some(kept) = store.heaps[usize::from(sampler)].as_ref() else { return false };
                if !self.backend.copy_entry_across(kept, t.slot, &heap.heap, index) {
                    return false;
                }
                if heap.kind == HeapKind::Resource {
                    if let Some(strides) = &*heap.strides.borrow() {
                        strides.write_at(index, &[t.stride]);
                    }
                    if let Some(addresses) = &*heap.addresses.borrow() {
                        addresses.write_at(index * 4, &t.address);
                    }
                }
                heap.title_views.remove(index);
                heap.shows(index, t.resource);
                heap.pending_mirror.remove(index);
                heap.mirrored.insert(index, record);
                #[cfg(test)]
                COPIED.with(|n| n.set(n.get() + 1));
                return true;
            }
        }
        // Made before the resources or the twins changed: all let go.
        let mut store = self.once.borrow_mut();
        if store.stamp != stamp {
            self.clear_once(&mut store);
            store.stamp = stamp;
        }
        victory_platform::section_span!("mirror.once.stale", 0);
        false
    }

    /// Lets go of every translation [`Self::copy_once`] kept (and what they keep alive).
    fn clear_once(&self, store: &mut OnceStore<B>) {
        for (kind, used) in store.next.iter_mut().enumerate() {
            if let Some(h) = &store.heaps[kind] {
                for slot in 0..*used {
                    self.backend.clear_entry(h, slot);
                }
            }
            *used = 0;
        }
        store.map.clear();
    }

    /// Keeps the translation of `record` that entry `index` of `heap` holds now, made at `stamp`
    /// (resources epoch, twin generation).
    #[allow(clippy::too_many_arguments)]
    fn store_once(
        &self,
        heap: &Arc<NativeHeap<B>>,
        index: usize,
        record: [u8; 12],
        stamp: (u64, u64),
        resource: Option<usize>,
        stride: u32,
        address: [u32; 4],
        buffer: Option<super::list::TranslatedBuffer>,
    ) {
        let _s = victory_platform::section!("mirror.once.store");
        let sampler = heap.kind == HeapKind::Sampler;
        let mut store = self.once.borrow_mut();
        if store.stamp != stamp {
            if stamp != (self.resources_epoch.get(), self.once_gen.get()) {
                return;
            }
            self.clear_once(&mut store);
            store.stamp = stamp;
        }
        let k = usize::from(sampler);
        if store.next[k] >= ONCE_SLOTS {
            self.clear_once(&mut store);
        }
        if store.heaps[k].is_none() {
            match self.backend.create_heap(heap.kind, ONCE_SLOTS) {
                Ok(h) => store.heaps[k] = Some(h),
                Err(_) => return,
            }
        }
        let slot = store.next[k];
        let Some(kept) = store.heaps[k].as_ref() else { return };
        if !self.backend.copy_entry_across(&heap.heap, index, kept, slot) {
            return;
        }
        store.next[k] += 1;
        let buffer = buffer.map(|b| OnceBuffer { addr: b.addr, size: b.size, buf: b.buf, ptr: b.ptr, pool_gen: std::sync::atomic::AtomicU64::new(b.pool_gen) });
        store.map.insert((sampler, record), OnceEntry { slot, resource, stride, address, buffer });
    }

    /// `VICTORY_PERSISTENT_HEAP`: entry `index` of `heap` shows `record`, copied from the entry
    /// that record was translated into before, if that translation still holds
    /// ([`super::list::Translated`]); `false`: it does not, nothing changed, and the caller
    /// translates the record.
    fn copy_translated(&self, heap: &Arc<NativeHeap<B>>, index: usize, record: [u8; 12]) -> bool {
        let _s = victory_platform::section!("mirror.persistent");
        let Some(t) = heap.translated.get(&record) else {
            victory_platform::section_span!("mirror.persistent.new", 0);
            return false;
        };
        if t.src == index
            || heap.mirrored.get(t.src) != Some(record)
            || t.res_gen != self.resources_epoch.get()
        {
            victory_platform::section_span!("mirror.persistent.stale", 0);
            return false;
        }
        if let Some(b) = &t.buffer {
            let now = self.memory.generation();
            if b.pool_gen != now {
                // The pool table changed since: the same buffer and place, or translate anew.
                let _r = victory_platform::section!("mirror.persistent.recheck");
                match self.resolve(b.addr, b.size) {
                    Ok((buf, ptr)) if Arc::as_ptr(&buf) as *const () as usize == b.buf && ptr as usize == b.ptr => {
                        heap.translated.set_pool_gen(&record, now);
                    }
                    _ => {
                        victory_platform::section_span!("mirror.persistent.moved", 0);
                        return false;
                    }
                }
            }
        }
        if !self.backend.copy_entry(&heap.heap, t.src, index) {
            return false;
        }
        if heap.kind == HeapKind::Resource {
            if let Some(strides) = &*heap.strides.borrow() {
                strides.write_at(index, &[t.stride]);
            }
            if let Some(addresses) = &*heap.addresses.borrow() {
                addresses.write_at(index * 4, &t.address);
            }
        }
        heap.title_views.remove(index);
        heap.shows(index, t.resource);
        heap.pending_mirror.remove(index);
        heap.mirrored.insert(index, record);
        #[cfg(test)]
        COPIED.with(|n| n.set(n.get() + 1));
        true
    }

    /// A view `desc` of `tex` for a heap entry: the one made before for the same texture and view
    /// while that texture lives (`VICTORY_VIEW_CACHE`, default on; `0` makes one at every entry
    /// mirrored). Views of one texture with one description are the same view; the title copies
    /// its records into new heap entries for every draw, and each was a new `MTLTexture`.
    pub(super) fn texture_view(&self, tex: &Arc<B::Texture>, desc: ViewDesc) -> Result<Arc<B::Texture>, String> {
        if !view_cache() {
            return self.backend.create_texture_view(tex, &desc).map(Arc::new);
        }
        let key = (Arc::as_ptr(tex) as usize, desc);
        if let Some((of, v)) = self.views_made.borrow().get(&key)
            && of.upgrade().is_some_and(|t| Arc::ptr_eq(&t, tex))
        {
            return Ok(v.clone());
        }
        let v = Arc::new(self.backend.create_texture_view(tex, &desc)?);
        let mut made = self.views_made.borrow_mut();
        if made.len() >= 16_384 {
            // Those of textures released since go; if that is not enough, all.
            made.retain(|_, (of, _)| of.strong_count() > 0);
            if made.len() >= 16_384 {
                made.clear();
            }
        }
        made.insert(key, (Arc::downgrade(tex), v.clone()));
        Ok(v)
    }

    /// A sampler for a heap entry: the one made before for the same description
    /// (`VICTORY_VIEW_CACHE`). A sampler is its description.
    pub(super) fn sampler(&self, desc: &SamplerDesc) -> Result<Arc<B::Sampler>, String> {
        if !view_cache() {
            return self.backend.create_sampler(desc).map(Arc::new);
        }
        if let Some((_, s)) = self.samplers_made.borrow().iter().find(|(d, _)| d == desc) {
            return Ok(s.clone());
        }
        let s = Arc::new(self.backend.create_sampler(desc)?);
        let mut made = self.samplers_made.borrow_mut();
        if made.len() >= 1024 {
            made.clear();
        }
        made.push((*desc, s.clone()));
        Ok(s)
    }

    /// Minimum entries of each bound table checked at submission when a shader has no
    /// metadata for that table (or declares fewer entries).
    const TABLE_CHECK: usize = 16;

    /// Turns the collection of GPU-written texture keys on or off.
    pub(super) fn collect_written(&self, on: bool) {
        *self.written.borrow_mut() = on.then(Default::default);
    }

    pub(super) fn collecting_written(&self) -> bool {
        self.written.borrow().is_some()
    }

    /// Texture `key` is written through a host view (a render target drawn or cleared into).
    pub(super) fn note_view_written(&self, key: usize) {
        self.view_written.borrow_mut().insert(key);
    }

    /// The textures written through host views since the last call.
    pub(super) fn take_view_written(&self) -> Vec<usize> {
        self.view_written.borrow_mut().drain().collect()
    }

    /// The keys collected since the last call.
    pub(super) fn take_written(&self) -> Vec<usize> {
        self.written.borrow_mut().as_mut().map_or_else(Vec::new, |w| w.drain().collect())
    }

    /// Notes the textures the tables `root` binds hold unordered access views of: what a dispatch
    /// may write. More than it does write (the shader may not use every entry).
    ///
    /// shortcut: a shader that indexes the descriptor heap itself, and pixel shader writes, are
    /// not seen; add them when a title texture needs it.
    /// The images of the indirect light's estimate after a dispatch of the program of `role`
    /// ([`super::ambient`]): the texture of the view at its table entry, and for the resolve the
    /// scene's depth (its colour twin, if compute writes it); `None`, said once, when they are
    /// not where that program has them or are not alike in size.
    fn ambient_prep(&self, role: AmbientRole, root: &[Option<Root<B>>], settings: AmbientSettings) -> Option<AmbientPrep<B>> {
        let texture = |(slot, dwords): (usize, usize)| -> Option<Arc<B::Texture>> {
            let Some(Some(Root::Table(h, at))) = root.get(slot) else { return None };
            let index = *at + dwords / 8;
            if h.kind != HeapKind::Resource || index >= h.count {
                return None;
            }
            let view = crate::descriptor::view(h.start + index as u64 * Self::step(h.kind))?;
            let resources = self.resources.borrow();
            let Decoded::Image { resource, format, .. } = decode(&view, &resources)? else { return None };
            let Some(Res::Texture(tex)) = resources.get(&resource) else { return None };
            // The depth is read through an SRV: its colour twin when compute writes it.
            let read = matches!(view, crate::descriptor::View::Shader(..));
            let twin = format.filter(|_| read).and_then(|f| self.depth_twin(resource, tex, f, false));
            Some(twin.map_or_else(|| tex.clone(), |(t, _)| t))
        };
        // The ambient map: the first 128x128 texture its tables' first entries view for
        // unordered access.
        let cube = || -> Option<Arc<B::Texture>> {
            for r in root.iter().flatten() {
                let Root::Table(h, at) = r else { continue };
                if h.kind != HeapKind::Resource {
                    continue;
                }
                for index in *at..(*at + 32).min(h.count) {
                    let Some(crate::descriptor::View::Unordered(key, _, _)) = crate::descriptor::view(h.start + index as u64 * Self::step(h.kind)) else {
                        continue;
                    };
                    let size = super::ambient::CUBE_SIZE;
                    if texture_info_of(key).is_some_and(|i| i.width == size && i.height == size)
                        && let Some(Res::Texture(tex)) = self.resources.borrow().get(&key)
                    {
                        return Some(tex.clone());
                    }
                }
            }
            None
        };
        let image = match super::ambient::image_slot(role) {
            Some(slot) => texture(slot),
            None => cube(),
        };
        let depth = if role == AmbientRole::Resolve { texture(super::ambient::DEPTH) } else { None };
        let found = image.is_some() && (role != AmbientRole::Resolve || depth.is_some());
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
            tracing::info!(?role, found, ?settings, "the indirect light's estimate after a title program");
        }
        Some(AmbientPrep { role, image: image?, depth: if found { depth } else { None }, settings }).filter(|_| found)
    }

    /// For `VICTORY_WRITE_LEDGER`: what the root parameters give the shaders to write in title memory:
    /// root unordered views (the whole pool), and raw memory access (every pool). The unordered buffer
    /// views of the tables are noted by [`Self::note_written`] (texture_churn's `unordered_view`).
    fn ledger_roots(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        if !super::write_ledger::on() {
            return;
        }
        use victory_shader::emit::ROOT_UAV_VIEW;
        for b in binding.into_iter().chain(binding.and_then(|b| b.ps.as_deref())) {
            if b.memory {
                super::write_ledger::wrote_all("raw memory access");
            }
            for u in &b.user_data {
                if u.dword == ROOT_UAV_VIEW
                    && let Some(Some(Root::View(a))) = root.get(usize::from(u.slot))
                {
                    super::write_ledger::wrote_pool("root uav view", *a);
                }
            }
            // The tables' buffer views, scanned as `note_written` scans them (draws too).
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else { continue };
                if h.kind != HeapKind::Resource {
                    continue;
                }
                // Past the 16 entries `note_written` checks: the ledger looks at 256.
                let end = (*at + 256).min(h.count);
                for index in *at..end {
                    if let Some(crate::descriptor::View::Unordered(key, ..)) =
                        crate::descriptor::view(h.start + index as u64 * Self::step(h.kind))
                        && key >> 63 == 0
                        && let Some((at, len)) = crate::resource::buffer_bytes(key as crate::object::This)
                    {
                        super::write_ledger::wrote("buffer uav (table)", at as u64, len as u64);
                    }
                }
            }
        }
    }

    fn note_written(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        // Gathered first, then noted under the locks at once (`VICTORY_PARALLEL_LISTS`: every
        // thread preparing a dispatch notes here).
        let mut keys = Vec::new();
        // What GPU work writes in title memory, for `VICTORY_TRACE_TEXTURE_CHURN`.
        let churn = super::texture_churn::tracking_gpu_writes();
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            let end = (*at + table_check_count(slot, binding, Self::TABLE_CHECK)).min(h.count);
            for index in *at..end {
                match crate::descriptor::view(h.start + index as u64 * Self::step(h.kind)) {
                    Some(crate::descriptor::View::Unordered(r, ..)) => {
                        keys.push(r);
                        #[cfg(target_os = "macos")]
                        super::glue::note_unordered(r, binding.map(|b| &*b.name));
                        if churn {
                            super::texture_churn::unordered_view(r);
                        }
                    }
                    Some(crate::descriptor::View::Placed(true, res, d)) if res[0] > 1 => {
                        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                        let key = super::textures::placed_key(address, &res);
                        keys.push(key);
                        if churn {
                            super::texture_churn::unordered_view(key);
                        }
                    }
                    _ => {}
                }
            }
        }
        if keys.is_empty() {
            return;
        }
        if let Some(w) = self.written.borrow_mut().as_mut() {
            w.extend(keys.iter().copied());
        }
        self.view_written.borrow_mut().extend(keys);
    }

    /// For `VICTORY_DUMP_UAVS`: the textures a draw's tables name as unordered views (the pixel
    /// stage's atomics into a tile grid), noted for the dump with the draw's name. Unlike
    /// [`Self::note_written`] it changes nothing else.
    #[cfg(target_os = "macos")]
    fn note_draw_unordered(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        if !super::glue::dumping_unordered() {
            return;
        }
        let stages = binding.into_iter().chain(binding.and_then(|b| b.ps.as_deref()));
        for b in stages {
            for (slot, r) in root.iter().enumerate() {
                let Some(Root::Table(h, at)) = r else { continue };
                if h.kind != HeapKind::Resource {
                    continue;
                }
                let end = (*at + table_check_count(slot, Some(b), Self::TABLE_CHECK)).min(h.count);
                for index in *at..end {
                    if let Some(crate::descriptor::View::Unordered(r, ..)) = crate::descriptor::view(h.start + index as u64 * Self::step(h.kind)) {
                        super::glue::note_unordered(r, Some(&*b.name));
                    }
                }
            }
        }
    }

    /// Mirrors again the entries of each table `root` binds whose title record changed since
    /// they were last mirrored. The title copies records into its shader-visible heaps with plain
    /// stores (the content draws' constant buffers, from frame ~700), which no device call reports,
    /// so their host entries stayed empty and the shaders read zeros.
    fn remirror_tables(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        let _s = victory_platform::section!("submit.prep.descriptors");
        let pool_gen = self.memory.generation();
        let res_gen = self.resources_epoch.get();
        let once = table_check_once();
        let by_resources = pending_by_resources();
        let persistent = persistent_heap();
        let desc_tag = persistent && desc_switch(DescSwitch::Tag);
        let desc_skip = persistent && desc_switch(DescSwitch::Skip);
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            let check = table_check_count(slot, binding, Self::TABLE_CHECK);
            let declared = victory_platform::profile::enabled().then(|| table_declared(slot, binding)).flatten();
            let (mut checked, mut changed) = (0, 0);
            let step = Self::step(h.kind) as usize;
            let end = (*at + check).min(h.count);
            if once {
                let mut done = self.tables_checked.borrow_mut();
                if done.0 != res_gen {
                    *done = (res_gen, Default::default());
                }
                if !done.1.insert((Arc::as_ptr(h) as usize, *at, end)) {
                    continue;
                }
            }
            #[cfg(test)]
            TABLE_READS.with(|n| n.set(n.get() + 1));
            // The whole span in one read (a system call each); entry by entry only if part of it
            // cannot be read.
            let mut span = vec![0u8; end.saturating_sub(*at) * step];
            let whole = {
                let _s = victory_platform::section!("submit.prep.descriptors.read");
                read_records((h.start + (*at * step) as u64) as *const u8, &mut span)
            };
            if victory_platform::frame::enabled() && whole {
                for (k, r) in span.chunks(step).enumerate() {
                    crate::descriptor::provenance(h.start + ((*at + k) * step) as u64, r);
                }
            }
            // `VICTORY_PERSISTENT_HEAP`: a span holding the records it held when every entry of it
            // was last found mirrored, none forgotten since, is mirrored still.
            // `VICTORY_DESC_SKIP`: when the span differs from that memo, the slots that still hold
            // the memo's records are as mirrored as when it was stored (nothing was forgotten
            // since, the resources are the same), and are passed without a look at the maps.
            let mut prior: Option<Vec<u8>> = None;
            let mut same = false;
            if persistent && whole {
                let spans = h.spans.borrow();
                if let Some((seen, epoch, rg)) = spans.get(&(*at, end))
                    && *epoch == h.epoch.get()
                    && *rg == res_gen
                {
                    if *seen == span {
                        same = true;
                    } else if desc_skip {
                        prior = Some(seen.clone());
                    }
                }
            }
            if same {
                victory_platform::section_span!("submit.prep.descriptors.span_seen", 0);
                #[cfg(test)]
                SPANS_SEEN.with(|n| n.set(n.get() + 1));
                continue;
            }
            let epoch_before = h.epoch.get();
            // Whether every entry ends mirrored, or unmade until the resources change.
            let mut settled = true;
            // `VICTORY_PROFILE_CALLS`: whether the same records are mirrored already at another
            // place of this heap (a table the host could point the draw at instead of mirroring).
            let content = (victory_platform::profile::enabled() && whole).then(|| {
                let records: Vec<[u8; 12]> =
                    span.chunks(step).map(|c| c[..12].try_into().expect("12 bytes")).collect();
                let key = (Arc::as_ptr(h) as usize, *blake3::hash(bytemuck_records(&records)).as_bytes());
                let reusable = self.spans_seen.borrow().get(&key).copied().is_some_and(|other| {
                    other != *at
                        && records.iter().enumerate().all(|(i, r)| {
                            *r == [0; 12] || h.mirrored.get(other + i).as_ref() == Some(r)
                        })
                });
                (key, reusable)
            });
            for index in *at..end {
                let handle = h.start + (index * step) as u64;
                let record = if whole {
                    span[(index - *at) * step..][..12].try_into().expect("12 bytes")
                } else {
                    record_at(handle)
                };
                checked += 1;
                if let Some(prior) = &prior {
                    let k = (index - *at) * step;
                    if prior[k..k + 12] == span[k..k + 12] {
                        #[cfg(test)]
                        SKIPPED.with(|n| n.set(n.get() + 1));
                        continue;
                    }
                }
                // `VICTORY_DESC_TAG`: the slot's record against the one it was mirrored from first
                // (nearly every slot read), the pending entry only for a slot that differs.
                let pending = if desc_tag {
                    if record == [0; 12] || h.mirrored.get(index) == Some(record) {
                        continue;
                    }
                    h.pending_mirror.get(index)
                } else {
                    h.pending_mirror.get(index)
                };
                if !desc_tag && (record == [0; 12] || h.mirrored.get(index) == Some(record)) {
                    continue;
                }
                if by_resources && pending == Some((record, 0, res_gen)) {
                    continue;
                }
                if pending == Some((record, pool_gen, res_gen)) {
                    // Tried again when the pool table changes.
                    settled = false;
                    continue;
                }
                if pending.is_some_and(|p| p.0 == record) {
                    // Tried before for the same record: a retry, as the pool table or the resources
                    // changed since.
                    victory_platform::section_span!("submit.prep.descriptors.retry", 0);
                }
                changed += 1;
                // shortcut: views of resources the host has not realized yet are not made here
                // (`glue::mirror` does that for device writes); such an entry stays as it was.
                if declared.is_some_and(|d| index - *at >= d) {
                    // Mirrored although the shaders say they do not read it.
                    victory_platform::section_span!("submit.prep.descriptors.beyond", 0);
                }
                let _m = victory_platform::section!("submit.prep.descriptors.mirror");
                let made = if (mirror_from_span() || persistent) && whole {
                    self.mirror_entry(h, index, handle, Some(record))
                } else {
                    self.mirror(handle)
                };
                match made {
                    Ok(true) => {}
                    Ok(false) => {
                        victory_platform::section_span!("submit.prep.descriptors.unmade", 0);
                        settled &= by_resources;
                        // Nothing here depends on the pool table ([`pending_by_resources`]).
                        let pg = if by_resources { 0 } else { pool_gen };
                        h.pending_mirror.insert(index, (record, pg, res_gen));
                    }
                    Err(e) => {
                        settled = false;
                        victory_platform::section_span!("submit.prep.descriptors.failed", 0);
                        tracing::debug!(error = %e, handle = format!("{handle:#x}"), "a table entry was not mirrored at submission");
                    }
                }
            }
            super::descriptor_trace::record(h.start, checked, changed);
            if persistent && whole && settled && h.epoch.get() == epoch_before && self.resources_epoch.get() == res_gen {
                let mut spans = h.spans.borrow_mut();
                if spans.len() >= 1 << 16 {
                    spans.clear();
                }
                spans.insert((*at, end), (span, epoch_before, res_gen));
            }
            if let Some((key, reusable)) = content {
                if reusable {
                    victory_platform::section_span!("submit.prep.descriptors.reusable", 0);
                    for _ in 0..changed {
                        victory_platform::section_span!("submit.prep.descriptors.reusable_saved", 0);
                    }
                }
                let mut seen = self.spans_seen.borrow_mut();
                if seen.len() > 1 << 16 {
                    seen.clear();
                }
                seen.insert(key, *at);
            }
        }
    }

    /// The arguments of a translated title shader: its user-data block, then its root views.
    /// `threads`: the dispatch's thread counts, for a shader that reads them.
    fn translated_args(
        &self,
        root: &[Option<Root<B>>],
        b: &Binding,
        heap: Option<&Arc<NativeHeap<B>>>,
        threads: [u32; 3],
        p: &mut Prep<B>,
    ) -> Result<(), String> {
        let _s = victory_platform::section!("submit.prep.root_args");
        use victory_shader::emit::{DISPATCH_THREADS, ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        use victory_shader::RootType;
        let set = |slot: u8| {
            root.get(usize::from(slot))
                .and_then(|r| r.as_ref())
                .ok_or_else(|| format!("root parameter {slot} {NEVER_SET}"))
        };
        let mut args = std::mem::take(&mut p.root);
        if b.dwords > 0 {
            let mut values = vec![0u32; b.dwords];
            for u in &b.user_data {
                if u.slot == DISPATCH_THREADS {
                    values[u.index as usize] = threads.get(u.dword as usize).copied().unwrap_or(u32::MAX);
                    continue;
                }
                values[u.index as usize] = match (u.root, set(u.slot)?) {
                    (RootType::Constants, Root::Constants(c)) => {
                        c.get(u.dword as usize).copied().unwrap_or(0)
                    }
                    // The byte offset of the table's first entry in its heap.
                    (RootType::Table, Root::Table(h, at)) => (*at as u64 * Self::step(h.kind)) as u32,
                    (RootType::Descriptor, Root::View(a)) if u.dword < 2 => {
                        (a >> (32 * u.dword)) as u32
                    }
                    // A view of the pool holding the root view, and the address's offset in it.
                    (RootType::Descriptor, Root::View(a))
                        if matches!(u.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW | ROOT_VIEW_OFFSET) =>
                    {
                        let heap = match &p.heap {
                            Some(h) => h.clone(),
                            None => match heap {
                                Some(h) => h.clone(),
                                None => self.host_heap()?,
                            },
                        };
                        p.heap = Some(heap.clone());
                        let (view, offset) = self.root_view(&heap, *a);
                        match u.dword {
                            ROOT_SRV_VIEW => view,
                            ROOT_UAV_VIEW => view + 1,
                            _ => offset,
                        }
                    }
                    (kind, _) => {
                        return Err(format!(
                            "root parameter {} is not what the shader reads it as ({kind:?}, dword {})",
                            u.slot, u.dword
                        ));
                    }
                };
            }
            args = args.constants(&values);
        }
        for &(slot, _) in &b.views {
            // The translator's own table, not a title root parameter: the strides of the views
            // in the heap the shader indexes.
            if slot == victory_shader::emit::VIEW_STRIDES {
                let heap = match (&p.heap, heap) {
                    (Some(h), _) | (None, Some(h)) => h.clone(),
                    (None, None) => {
                        let h = self.host_heap()?;
                        p.heap = Some(h.clone());
                        h
                    }
                };
                let pages = self.view_strides(&heap)?;
                let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
                p.bufs.push(pages.buf.clone());
                args = args.address(gpu);
                continue;
            }
            let Root::View(a) = set(slot)? else {
                return Err(format!("root parameter {slot} is not a root view"));
            };
            let (buf, ptr) = self.resolve(*a, 1)?;
            let gpu = self.backend.gpu_address(&buf, ptr);
            p.bufs.push(buf);
            args = args.address(gpu);
        }
        p.root = args;
        Ok(())
    }

    /// A heap entry's dword of the view-stride table ([`super::descriptors::stride_word`]).
    fn stride_word(&self, view: Option<&crate::descriptor::View>) -> u32 {
        view.map_or(0, |v| super::descriptors::stride_word(v, &self.resources.borrow()))
    }

    /// The view-stride table of `heap` (the translator's root SRV `t255`, which a shader that
    /// takes a buffer view from the resource heap itself looks up before it reads the entry).
    /// One dword for every index a shader can compute (`HEAP_VIEWS`): the buffer view's element
    /// size at the title's entries, 0 elsewhere (the shader then reads the null buffer view).
    /// Made at first use from the heap as the title's memory has it now and kept current by
    /// [`Self::mirror`]. shortcut: an entry the title copied as bytes outside a bound table
    /// keeps its old dword until it is mirrored.
    fn view_strides(&self, heap: &NativeHeap<B>) -> Result<Arc<Pages<B>>, String> {
        // Made under the lock: two threads making it at once would leave one with a table later
        // mirrors no longer write (`VICTORY_PARALLEL_LISTS`).
        let mut strides = heap.strides.borrow_mut();
        if let Some(made) = &*strides {
            return Ok(made.clone());
        }
        self.write_null_buffers(heap)?;
        let slots = heap.count.max(victory_shader::emit::HEAP_VIEWS as usize);
        let pages = Arc::new(Pages::new(&self.backend, slots * 4)?);
        let step = Self::step(heap.kind);
        for index in 0..heap.count {
            let view = crate::descriptor::view(heap.start + index as u64 * step);
            if view.is_some() {
                pages.write_at(index, &[self.stride_word(view.as_ref())]);
            }
        }
        *strides = Some(pages.clone());
        Ok(pages)
    }

    /// A heap entry's dwords of the view-address table ([`super::descriptors::address_words`]).
    fn address_words(&self, view: Option<&crate::descriptor::View>) -> [u32; 4] {
        view.map_or([0; 4], |v| super::descriptors::address_words(v, &self.resources.borrow()))
    }

    /// The view-address table of `heap` (the translator's root SRV `t1` in its memory space,
    /// which a shader that reads a descriptor's dwords as numbers reads them from: a buffer view's
    /// title address, a texture view's size fields). Four dwords for every index a shader can
    /// compute (`HEAP_VIEWS`), zeros where the title wrote no view. Made at first use from the
    /// heap as the title's memory has it now and kept current by [`Self::mirror`], as the
    /// view-stride table is. shortcut: an entry the title copied as bytes outside a bound table
    /// keeps its old dwords until it is mirrored, and an entry cleared because its texture was
    /// released keeps the texture's size.
    fn view_addresses(&self, heap: &NativeHeap<B>) -> Result<Arc<Pages<B>>, String> {
        let mut addresses = heap.addresses.borrow_mut();
        if let Some(made) = &*addresses {
            return Ok(made.clone());
        }
        let slots = heap.count.max(victory_shader::emit::HEAP_VIEWS as usize);
        let pages = Arc::new(Pages::new(&self.backend, slots * 16)?);
        let step = Self::step(heap.kind);
        for index in 0..heap.count {
            let view = crate::descriptor::view(heap.start + index as u64 * step);
            if view.is_some() {
                pages.write_at(index * 4, &self.address_words(view.as_ref()));
            }
        }
        *addresses = Some(pages.clone());
        Ok(pages)
    }

    /// The view-address argument of a binding that reads them ([`Binding::view_addresses`]),
    /// after its page table: the table of the heap the work indexes (the host's own when it has
    /// none, all zeros).
    fn view_address_args(&self, heap: Option<&Arc<NativeHeap<B>>>, p: &mut Prep<B>) -> Result<(), String> {
        let _s = victory_platform::section!("submit.prep.descriptors");
        let heap = match (&p.heap, heap) {
            (Some(h), _) | (None, Some(h)) => h.clone(),
            (None, None) => {
                let h = self.host_heap()?;
                p.heap = Some(h.clone());
                h
            }
        };
        let pages = self.view_addresses(&heap)?;
        let gpu = self.backend.gpu_address(&pages.buf, pages.ptr());
        p.bufs.push(pages.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        Ok(())
    }

    /// The page table of the pool-offset contract for `heap` and the pool table as it is now:
    /// rebuilt, into a buffer of its own, when a pool or a mapping changed since it was made.
    fn memory_table(&self, heap: &NativeHeap<B>) -> Result<Arc<Pages<B>>, String> {
        if !addr::fits(heap.count) {
            return Err(format!(
                "a resource heap of {} entries has no room for title memory views",
                heap.count
            ));
        }
        if let Some((g, t)) = &*heap.table.borrow()
            && (*g == self.memory.generation()
                || (memory_table_once() && heap.table_built.get() == self.executes.get()))
        {
            return Ok(t.clone());
        }
        let _s = victory_platform::section!("submit.prep.descriptors.table_build");
        let (generation, maps) = self.mapping_list();
        let mut c = self.contract.borrow_mut();
        let words = addr::build(&maps, &mut c.pairs, heap.count as u32);
        let table = Arc::new(Pages::new(&self.backend, words.len() * 4)?);
        table.write(&words);
        // The table it replaces stays with the submissions that read it ([`Pages`]).
        *heap.table.borrow_mut() = Some((generation, table.clone()));
        heap.table_built.set(self.executes.get());
        Ok(table)
    }

    /// The memory of the null view (a page, shown with size 0), made at first use. Borrows the
    /// contract only for the call.
    fn null_view(&self) -> Result<Arc<Pages<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if c.null.is_none() {
            c.null = Some(Arc::new(Pages::new(&self.backend, 1)?));
        }
        Ok(c.null.clone().expect("made above"))
    }

    /// Writes the view pairs the table names into `heap`'s reserved entries (those it lacks).
    fn write_pairs(&self, heap: &NativeHeap<B>) -> Result<(), String> {
        let _s = victory_platform::section!("submit.prep.descriptors");
        let null = self.null_view()?;
        let c = self.contract.borrow();
        let (epoch, have) = heap.pairs.get();
        let have = if epoch == c.pairs.epoch { have } else { 0 };
        let want = c.pairs.keys.len() + 1;
        for n in have..want {
            let index = addr::pair_index(heap.count as u32, n as u32) as usize;
            // Pair 0, and a pair whose pool was released: the null view.
            let (buffer, ptr, size) = match n.checked_sub(1).and_then(|k| c.pairs.keys[k]) {
                None => (null.buf.clone(), null.ptr().cast_const(), 0),
                Some(key) => {
                    let buffer = self.pool_buffer(key.pool, key.base, key.len as usize)?;
                    let (from, size) = Pairs::span(&key);
                    (buffer, (key.base + from as usize) as *const u8, size)
                }
            };
            // Both of the pair name the same bytes (the converter's descriptors are the same).
            for i in [index, index + 1] {
                self.backend.write_buffer(&heap.heap, i, &buffer, ptr, size);
            }
        }
        heap.pairs.set((c.pairs.epoch, want));
        Ok(())
    }

    /// The pair view and the offset in it of root view address `a` (see [`addr::root_view`]).
    fn root_view(&self, heap: &NativeHeap<B>, a: u64) -> (u32, u32) {
        let mapping = self.memory.mapping_at(a);
        addr::mapped_root_view(mapping.as_ref(), &mut self.contract.borrow_mut().pairs, heap.count as u32, a)
    }

    /// The pool table in title-address order, and its generation: made again only
    /// when the pool table changed.
    fn mapping_list(&self) -> (u64, Arc<[Mapping]>) {
        if let Some((g, maps)) = &*self.maps.borrow()
            && *g == self.memory.generation()
        {
            return (*g, maps.clone());
        }
        let (generation, mappings) = self.memory.mappings();
        let maps: Arc<[Mapping]> = mappings
            .iter()
            .map(|(at, len, pool, offset)| Mapping {
                at: *at as u64,
                len: *len as u64,
                pool: pool.id,
                base: pool.base,
                pool_len: pool.len as u64,
                offset: *offset as u64,
            })
            .collect();
        *self.maps.borrow_mut() = Some((generation, maps.clone()));
        (generation, maps)
    }

    /// What a shader that finds title memory through the page table is given besides its user data:
    /// the table (the last root parameter) and, in the heap it reads, the view pairs.
    fn memory_args(
        &self,
        heap: Option<&Arc<NativeHeap<B>>>,
        p: &mut Prep<B>,
    ) -> Result<(), String> {
        let _s = victory_platform::section!("submit.prep.descriptors");
        let heap = match heap {
            Some(h) => h.clone(),
            None => self.host_heap()?,
        };
        let table = self.memory_table(&heap)?;
        self.write_pairs(&heap)?;
        let gpu = self.backend.gpu_address(&table.buf, table.ptr());
        p.bufs.push(table.buf.clone());
        p.root = std::mem::take(&mut p.root).address(gpu);
        p.heap = Some(heap);
        Ok(())
    }

    /// A resource heap of the host's own, for work that needs the view pairs and has no heap.
    fn host_heap(&self) -> Result<Arc<NativeHeap<B>>, String> {
        let mut c = self.contract.borrow_mut();
        if let Some(h) = &c.heap {
            return Ok(h.clone());
        }
        let heap = Arc::new(NativeHeap {
            heap: self.backend.create_heap(HeapKind::Resource, Self::resource_entries(0))?,
            kind: HeapKind::Resource,
            start: 0,
            count: 0,
            pairs: Default::default(),
            table: Default::default(),
            strides: Default::default(),
            addresses: Default::default(),
            mirrored: Default::default(),
            pending_mirror: Default::default(),
            title_views: Default::default(),
            table_built: Default::default(),
            images: Default::default(),
            translated: Default::default(),
            spans: Default::default(),
            epoch: Default::default(),
        });
        c.heap = Some(heap.clone());
        Ok(heap)
    }

    fn root_args(&self, root: &[Option<Root<B>>], p: &mut Prep<B>) -> Result<(), String> {
        let _s = victory_platform::section!("submit.prep.root_args");
        for (i, r) in root.iter().enumerate() {
            let args = std::mem::take(&mut p.root);
            p.root = match r
                .as_ref()
                .ok_or_else(|| format!("root parameter {i} {NEVER_SET}"))?
            {
                Root::Constants(w) => args.constants(w),
                Root::View(a) => {
                    let (buf, ptr) = self.resolve(*a, 1)?;
                    let gpu = self.backend.gpu_address(&buf, ptr);
                    p.bufs.push(buf);
                    args.address(gpu)
                }
                Root::Table(h, at) => args.address(self.backend.heap_address(&h.heap, *at)),
            };
        }
        Ok(())
    }

    /// `VICTORY_TRACE_TARGETS=1`: the root parameters of the first draws that have vertex buffers,
    /// and the title memory they name (descriptor words, then the first 64 bytes at the address a
    /// constant buffer descriptor holds).
    fn trace_draw(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, dispatch: bool) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
        if !env_set!("VICTORY_TRACE_TARGETS") || N[usize::from(dispatch)].fetch_add(1, Ordering::Relaxed) >= 6 {
            return;
        }
        self.trace_args(root, binding);
    }

    /// `VICTORY_TRACE_ROOT_SPAN[=<bytes>]`: each root SRV or UAV a translated shader binds whose
    /// title range stays linear in its pool for less than `<bytes>` (default 1 MiB) from its address:
    /// what the shader reaches past that is not what the title has there when it reads the root
    /// view through a pair view (`through = "pair"`), linear in the pool. Once per pipeline, root
    /// parameter and mapping; at most 2000 lines of each kind.
    /// Programs reading title memory (`through = "table"`) look each access up in the page table.
    fn trace_root_span(&self, root: &[Option<Root<B>>], binding: Option<&Binding>, groups: &[usize; 3]) {
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW};
        static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let Some(limit) = *LIMIT.get_or_init(|| {
            let v = std::env::var("VICTORY_TRACE_ROOT_SPAN").ok()?;
            Some(v.parse().ok().filter(|&n| n > 1).unwrap_or(1 << 20))
        }) else {
            return;
        };
        type Seen = [std::collections::HashSet<(Arc<str>, u8, u64)>; 2];
        thread_local! {
            static SORTED: std::cell::RefCell<(u64, Vec<usize>)> = std::cell::RefCell::default();
            static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::default();
        }
        let (generation, maps) = self.mapping_list();
        for b in binding.into_iter().chain(binding.and_then(|b| b.ps.as_deref())) {
            for u in &b.user_data {
                let (through, k) = match u.dword {
                    ROOT_SRV_VIEW | ROOT_UAV_VIEW => ("pair", 0),
                    0 if b.memory && u.root == victory_shader::RootType::Descriptor => ("table", 1),
                    _ => continue,
                };
                let Some(Some(Root::View(a))) = root.get(usize::from(u.slot)) else { continue };
                let run = SORTED.with_borrow_mut(|(g, sorted)| {
                    if *g != generation || sorted.len() != maps.len() {
                        *sorted = (0..maps.len()).collect();
                        sorted.sort_by_key(|&i| maps[i].at);
                        *g = generation;
                    }
                    addr::linear_run(&maps, sorted, *a, limit)
                });
                let Some((run, m, next)) = run.filter(|r| r.0 < limit) else { continue };
                if !SEEN.with_borrow_mut(|s| s[k].len() < 2000 && s[k].insert((b.name.clone(), u.slot, m.at))) {
                    continue;
                }
                // Whose bytes the pool offsets past the run are: what a pair view reaches there.
                let pool_end = m.offset + (a + run - m.at);
                let linear = maps.iter().find(|n| n.pool == m.pool && pool_end >= n.offset && pool_end - n.offset < n.len);
                tracing::info!(
                    pipeline = &*b.name,
                    slot = u.slot,
                    uav = u.dword == ROOT_UAV_VIEW,
                    through,
                    ?groups,
                    address = format!("{a:#x}"),
                    run = format!("{run:#x}"),
                    mapping = format!("{:#x}+{:#x} pool {} at {:#x}", m.at, m.len, m.pool, m.offset),
                    title_next = ?next.map(|n| format!("pool {} at {:#x}", n.pool, n.offset)),
                    pool_next_is = ?linear.map(|n| format!("{:#x}", n.at + (pool_end - n.offset))),
                    "a root view's range leaves its pool's linear run"
                );
            }
        }
    }

    /// The root parameters and binding [`Self::trace_draw`] logs, for any one draw.
    pub(super) fn trace_args(&self, root: &[Option<Root<B>>], binding: Option<&Binding>) {
        let read = |at: u64, n: usize| {
            let mut b = vec![0u8; n];
            let ok = super::safe_read(at as *const u8, &mut b);
            let words: Vec<String> = b.chunks(4).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect();
            format!("{}{}", if ok { "" } else { "UNREADABLE " }, words.join(" "))
        };
        for (i, r) in root.iter().enumerate() {
            match r {
                Some(Root::Constants(w)) => tracing::info!(slot = i, ?w, "draw root constants"),
                Some(Root::View(a)) => tracing::info!(slot = i, addr = format!("{a:#x}"), mem = read(*a, 64), "draw root view"),
                Some(Root::Table(h, at)) => {
                    let base = h.start + *at as u64 * Self::step(h.kind);
                    let d = read(base, 32 * 4);
                    tracing::info!(slot = i, heap_start = format!("{:#x}", h.start), index = at, kind = ?h.kind, descriptors = d, "draw root table");
                    for k in 0..4u64 {
                        let handle = base + k * Self::step(h.kind);
                        match crate::descriptor::view(handle) {
                            Some(crate::descriptor::View::Constant(a, n)) => tracing::info!(entry = k, addr = format!("{a:#x}"), size = n, mem = read(a, 64), "table constant buffer"),
                            Some(crate::descriptor::View::Shader(r, d)) => {
                                #[cfg(target_os = "macos")]
                                let info = crate::resource::texture_info(r as crate::object::This);
                                #[cfg(not(target_os = "macos"))]
                                let info: Option<super::textures::TextureInfo> = None;
                                let (nz, total) = info.as_ref().map_or((0, 0), |i| {
                                    let m = super::textures::read_memory(i.memory, i.size.min(1 << 22));
                                    (m.iter().filter(|&&b| b != 0).count(), m.len())
                                });
                                tracing::info!(entry = k, resource = format!("{r:#x}"), desc = ?d, texture = ?info.as_ref().map(|i| (i.format, i.width, i.height, i.memory as usize, i.size)), nonzero_bytes = nz, of = total, "table texture");
                            }
                            Some(crate::descriptor::View::Unordered(r, counter, d)) => {
                                let info = texture_info_of(r);
                                let buffer = self.resources.borrow().get(&r).map(|b| match b {
                                    Res::Buffer(a, n) => (*a, *n),
                                    _ => (0, 0),
                                });
                                tracing::info!(entry = k, resource = format!("{r:#x}"), counter, desc = ?d, texture = ?info.as_ref().map(|i| (i.format, i.width, i.height, i.memory as usize, i.size)), buffer = ?buffer, "table unordered view");
                            }
                            Some(crate::descriptor::View::Placed(_, res, d)) => {
                                let at = u64::from(d[10]) | u64::from(d[11]) << 32;
                                let mem = if res[0] == 1 { read(at, 128) } else { String::new() };
                                tracing::info!(entry = k, ?res, ?d, mem, "table placed view")
                            }
                            Some(v) => tracing::info!(entry = k, ?v, "table view"),
                            None => {}
                        }
                    }
                }
                None => {}
            }
        }
        if let Some(b) = binding {
            tracing::info!(dwords = b.dwords, user_data = ?b.user_data, views = ?b.views, ps = ?b.ps.as_ref().map(|p| p.user_data.clone()), "draw binding");
        }
    }

    /// The textures the first 32 entries from each of `root`'s tables name as unordered-access
    /// views (for traces of work whose program is not known: a table may be shorter).
    #[cfg(target_os = "macos")]
    pub(super) fn table_uav_textures(&self, root: &[Option<Root<B>>]) -> Vec<usize> {
        let handles = root.iter().flatten().filter_map(|r| match r {
            Root::Table(h, at) if h.kind == HeapKind::Resource => Some((h.start, *at as u64)),
            _ => None,
        });
        let mut out: Vec<usize> = handles
            .flat_map(|(start, at)| (0..32).map(move |k| start + (at + k) * Self::step(HeapKind::Resource)))
            .filter_map(|handle| match crate::descriptor::view(handle) {
                Some(crate::descriptor::View::Unordered(r, _, _)) if texture_info_of(r).is_some() => Some(r),
                _ => None,
            })
            .collect();
        out.dedup();
        out
    }

    /// For `VICTORY_TRACE_RECORD_WRITERS`: what the first 64 entries from each of `root`'s tables
    /// name: the title memory (start, size) of buffers viewed for unordered access, the textures
    /// viewed as shader resources, and the textures viewed for unordered access. A table may be
    /// shorter, so a neighbour's views can be counted in; views of memory without a resource
    /// object are left out.
    #[cfg(target_os = "macos")]
    #[allow(clippy::type_complexity)]
    /// The buffer ranges (title address, bytes) of the unordered-access views in the tables
    /// `root` binds, `entries` deep from each table's start: what a dispatch may write through
    /// its tables (a frame replay scrubs them). Decoded from the registered resources, never
    /// from a resource object.
    pub(crate) fn uav_buffer_ranges(&self, root: &[Option<Root<B>>], entries: usize) -> Vec<(u64, u64)> {
        use crate::descriptor::View;
        let resources = self.resources.borrow();
        let mut out = Vec::new();
        for r in root.iter().flatten() {
            let Root::Table(h, at) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            for k in 0..entries.min(h.count.saturating_sub(*at)) {
                let handle = h.start + ((*at + k) as u64) * Self::step(HeapKind::Resource);
                let Some(view) = crate::descriptor::view(handle) else { continue };
                if !matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                    continue;
                }
                if let Some(Decoded::Buffer { addr, size, .. }) = decode(&view, &resources)
                    && addr != 0
                    && size > 0
                {
                    out.push((addr, u64::from(size)));
                }
            }
        }
        out
    }

    pub(super) fn table_views(&self, root: &[Option<Root<B>>]) -> (Vec<(u64, u64)>, Vec<usize>, Vec<usize>) {
        use crate::descriptor::View;
        let (mut buffers, mut reads, mut writes) = (Vec::new(), Vec::new(), Vec::new());
        for r in root.iter().flatten() {
            let Root::Table(h, at) = r else { continue };
            if h.kind != HeapKind::Resource {
                continue;
            }
            for k in 0..64u64 {
                match crate::descriptor::view(h.start + (*at as u64 + k) * Self::step(HeapKind::Resource)) {
                    Some(View::Shader(r, _)) if texture_info_of(r).is_some() => reads.push(r),
                    Some(View::Unordered(r, _, _)) if texture_info_of(r).is_some() => writes.push(r),
                    Some(View::Unordered(r, _, _)) => {
                        if let Some((p, n)) = crate::resource::buffer_bytes(r as crate::object::This) {
                            buffers.push((p as u64, n));
                        }
                    }
                    _ => {}
                }
            }
        }
        (buffers, reads, writes)
    }

    /// `VICTORY_TRACE_CONTENT=<dir>`: for the first draws into a depth target, every texture and
    /// constant buffer their descriptor tables hold: its view, the fraction of its title memory
    /// that is non-zero, and (8-bit colour textures) the title memory detiled and the host
    /// texture, written as `<dir>/c<n>_<entry>_{title,host}.ppm`.
    #[inline(never)]
    fn trace_content(&self, root: &[Option<Root<B>>], vertex: &[(usize, u64)], call: &victory_backend::resources::DrawCall, binding: Option<&Binding>, targets: &Targets<B>) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        // `<dir>[,<seconds>[,<format>]]`: from that many seconds after the first draw on; with a
        // format, only the draws into render targets of that title format, boot passes included.
        static OPTIONS: std::sync::OnceLock<Option<(std::path::PathBuf, u64, Option<u32>)>> = std::sync::OnceLock::new();
        let Some((dir, after, only)) = OPTIONS.get_or_init(|| {
            let v = std::env::var_os("VICTORY_TRACE_CONTENT")?.to_string_lossy().into_owned();
            let mut parts = v.split(',');
            let dir = std::path::PathBuf::from(parts.next().unwrap_or_default());
            let after: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            Some((dir, after, parts.next().and_then(|s| s.parse().ok())))
        }) else {
            return;
        };
        let (after, only) = (*after, *only);
        let start = START.get_or_init(std::time::Instant::now);
        if start.elapsed().as_secs() < after {
            return;
        }
        let target = targets.color.first().and_then(|c| {
            self.resources.borrow().iter().find_map(|(k, r)| matches!(r, Res::Texture(t) if Arc::ptr_eq(t, c)).then_some(*k))
        });
        if let Some(f) = only
            && target.and_then(texture_info_of).map(|i| i.format) != Some(f)
        {
            return;
        }
        // The boot passes (a 3840-wide texture sampled, nothing else) are skipped.
        let boot = root.iter().any(|r| {
            let Some(Root::Table(h, at)) = r else { return false };
            let base = h.start + *at as u64 * Self::step(h.kind);
            (0..8u64).any(|k| match crate::descriptor::view(base + k * Self::step(h.kind)) {
                Some(crate::descriptor::View::Shader(r, _)) => texture_info_of(r).is_some_and(|i| i.width >= 3840),
                _ => false,
            })
        });
        // ... and the fullscreen triangle's (one 96-byte constant buffer and no texture).
        let plain = !root.iter().any(|r| {
            let Some(Root::Table(h, at)) = r else { return false };
            let base = h.start + *at as u64 * Self::step(h.kind);
            (0..8u64).any(|k| match crate::descriptor::view(base + k * Self::step(h.kind)) {
                Some(crate::descriptor::View::Shader(..) | crate::descriptor::View::Placed(..)) => true,
                Some(crate::descriptor::View::Constant(_, n)) => n != 96,
                _ => false,
            })
        });
        if only.is_none() && (boot || plain) {
            return;
        }
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n >= 600 {
            return;
        }
        let ppm = |name: String, w: usize, h: usize, px: &[u8], bgra: bool| {
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            super::dump::write_image(&std::path::Path::new(&dir).join(name), out);
        };
        let kinds: Vec<String> = root
            .iter()
            .map(|r| match r {
                Some(Root::Constants(w)) => format!("constants{w:?}"),
                Some(Root::View(a)) => format!("view{a:#x}"),
                Some(Root::Table(_, at)) => format!("table@{at}"),
                None => "unset".into(),
            })
            .collect();
        let head = vertex.first().map(|&(_, a)| {
            let mut b = [0u8; 32];
            super::safe_read(a as *const u8, &mut b);
            b
        });
        let target = target.map(|k| format!("{k:#x}"));
        tracing::info!(draw = n, ?target, ?kinds, ?vertex, ?call, ?head, vs = ?binding.map(|b| (b.dwords, b.user_data.clone(), b.views.clone())), ps = ?binding.and_then(|b| b.ps.as_ref()).map(|p| (p.dwords, p.user_data.clone())), "content: draw");
        for (slot, r) in root.iter().enumerate() {
            let Some(Root::Table(h, at)) = r else { continue };
            let base = h.start + *at as u64 * Self::step(h.kind);
            for k in 0..8u64 {
                let handle = base + k * Self::step(h.kind);
                let (key, info, what) = match crate::descriptor::view(handle) {
                    Some(crate::descriptor::View::Constant(a, size)) => {
                        let mut b = vec![0u8; (size as usize).min(1 << 16)];
                        let ok = super::safe_read(a as *const u8, &mut b);
                        let nz = b.iter().filter(|&&x| x != 0).count();
                        let floats: Vec<f32> = b.as_chunks::<4>().0.iter().take(24).map(|w| f32::from_le_bytes(*w)).collect();
                        tracing::info!(draw = n, slot, entry = k, addr = format!("{a:#x}"), size, readable = ok, nonzero = nz, ?floats, "content: constant buffer");
                        continue;
                    }
                    Some(crate::descriptor::View::Shader(r, d)) => (r, texture_info_of(r), format!("srv {d:?}")),
                    Some(crate::descriptor::View::Placed(_, res, d)) if res[0] > 1 => {
                        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                        (super::textures::placed_key(address, &res), placed_info_of(address, &res), format!("placed {res:?}"))
                    }
                    _ => continue,
                };
                let Some(info) = info else {
                    tracing::info!(draw = n, slot, entry = k, what, "content: view without a texture");
                    continue;
                };
                let tiled = super::textures::read_memory(info.memory, info.size.min(1 << 26));
                let nz = tiled.iter().filter(|&&b| b != 0).count();
                tracing::info!(draw = n, slot, entry = k, key = format!("{key:#x}"), format = info.format, w = info.width, h = info.height, layers = info.depth_or_layers, flags = info.flags, at = format!("{:#x}", info.memory as usize), size = info.size, nonzero = nz, fraction = nz as f64 / tiled.len().max(1) as f64, what, "content: texture");
                // A single-channel 8-bit texture (A8, R8) is written as grey: the title's memory once,
                // the host texture at every draw (the last one standing).
                if matches!(info.format, 65 | 61) {
                    let (w, hh) = (info.width as usize, info.height as usize);
                    let grey = |px: &[u8]| px.iter().flat_map(|&v| [v, v, v, 255]).collect::<Vec<u8>>();
                    let mut px = vec![0u8; w * hh];
                    if !SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
                        SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(key);
                        if let Some(desc) = info.desc()
                            && let Ok(tmp) = self.backend.create_texture(&desc)
                            && super::textures::upload(&self.backend, &tmp, &info, &tiled).is_ok()
                        {
                            self.backend.read_texture(&tmp, 0, 0, &mut px, w, w * hh);
                            ppm(format!("{key:x}_title_{n}.ppm"), w, hh, &grey(&px), false);
                        }
                    }
                    if let Some(Res::Texture(t)) = self.resources.borrow().get(&key) {
                        self.backend.read_texture(t, 0, 0, &mut px, w, w * hh);
                        ppm(format!("{key:x}_host.ppm"), w, hh, &grey(&px), false);
                    }
                    continue;
                }
                if !matches!(info.format, 28 | 87 | 91 | 29) || SEEN.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
                    continue;
                }
                SEEN.lock().unwrap_or_else(|e| e.into_inner()).push(key);
                let (w, hh) = (info.width as usize, info.height as usize);
                let bgra = matches!(info.format, 87 | 91);
                let mut px = vec![0u8; w * hh * 4];
                if let Some(desc) = info.desc()
                    && let Ok(tmp) = self.backend.create_texture(&desc)
                    && super::textures::upload(&self.backend, &tmp, &info, &tiled).is_ok()
                {
                    self.backend.read_texture(&tmp, 0, 0, &mut px, w * 4, w * hh * 4);
                    ppm(format!("c{n}_{k}_title.ppm"), w, hh, &px, bgra);
                }
                if let Some(Res::Texture(t)) = self.resources.borrow().get(&key) {
                    self.backend.read_texture(t, 0, 0, &mut px, w * 4, w * hh * 4);
                    ppm(format!("c{n}_{k}_host.ppm"), w, hh, &px, bgra);
                }
            }
        }
    }

    fn prep(&self, cmd: &Cmd<B>) -> Result<Prep<B>, String> {
        if super::write_ledger::on() {
            let label = match cmd {
                Cmd::Dispatch { pso, .. } => pso.ready().and_then(|p| p.binding.as_ref().map(|b| b.name.to_string())).unwrap_or_else(|| "compute".into()),
                Cmd::Draw { binding, .. } => binding.as_ref().map_or_else(|| "draw".into(), |b| b.name.to_string()),
                _ => "copy/fill/clear".into(),
            };
            super::write_ledger::set_context(cmd as *const _ as usize, &label);
        }
        let mut p = Prep {
            root: RootArgs::default(),
            ps_root: None,
            bufs: vec![],
            vertex: vec![],
            index: None,
            blit: vec![],
            indirect: None,
            count: None,
            heap: None,
            ambient: None,
        };
        self.forget_released();
        match cmd {
            Cmd::Dispatch {
                root,
                pso,
                heaps,
                groups,
                threads,
                indirect,
                count,
                ..
            } => {
                // A put-off pipeline the host refused once it was made (its segment was held
                // for it, `Title::pump`): the dispatch alone is dropped.
                let pso = pso.ready().ok_or(LATER_REFUSED)?;
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve(*a, 12)?);
                }
                if let Some((a, index)) = count {
                    let (b, at) = self.resolve(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                tracing::debug!(?groups, "dispatch");
                if env_set!("VICTORY_TRACE_TARGETS") {
                    static G: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if G.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                        tracing::info!(?groups, threads = ?pso.threads, "dispatch");
                    }
                }
                self.trace_draw(root, pso.binding.as_ref(), true);
                self.trace_root_span(root, pso.binding.as_ref(), groups);
                self.remirror_tables(root, pso.binding.as_ref());
                self.note_written(root, pso.binding.as_ref());
                self.ledger_roots(root, pso.binding.as_ref());
                match &pso.binding {
                Some(b) => {
                    self.translated_args(root, b, heaps.0.as_ref(), *threads, &mut p)?;
                    if b.memory {
                        self.memory_args(heaps.0.as_ref(), &mut p)?;
                    }
                    if b.view_addresses {
                        self.view_address_args(heaps.0.as_ref(), &mut p)?;
                    }
                    if !b.memory && let Some(h) = p.heap.clone() {
                        self.write_pairs(&h)?;
                    }
                }
                None => self.root_args(root, &mut p)?,
            }
            if let Some(role) = pso.ambient.get()
                && let Some(settings) = super::ambient::settings()
            {
                p.ambient = self.ambient_prep(role, root, settings);
            }
            },
            Cmd::Draw {
                root,
                binding,
                heaps,
                vertex,
                index,
                call,
                targets,
                indirect,
                count,
                ..
            } => {
                if let Some(a) = indirect {
                    p.indirect = Some(self.resolve(*a, match call { DrawCall::Indexed { .. } => 20, DrawCall::Mesh { .. } => 12, DrawCall::Arrays { .. } => 16 })?);
                }
                if let Some((a, index)) = count {
                    let (b, at) = self.resolve(*a, 4)?;
                    p.count = Some((b, at, *index));
                }
                if !vertex.is_empty() {
                    self.trace_draw(root, binding.as_deref(), false);
                }
                self.remirror_tables(root, binding.as_deref());
                self.ledger_roots(root, binding.as_deref());
                #[cfg(target_os = "macos")]
                self.note_draw_unordered(root, binding.as_deref());
                self.trace_root_span(root, binding.as_deref(), &[0; 3]);
                self.trace_content(root, vertex, call, binding.as_deref(), targets);
                match binding {
                    Some(b) => {
                        self.translated_args(root, b, heaps.0.as_ref(), [u32::MAX; 3], &mut p)?;
                        if b.memory {
                            self.memory_args(heaps.0.as_ref(), &mut p)?;
                        }
                        if b.view_addresses {
                            self.view_address_args(heaps.0.as_ref(), &mut p)?;
                        }
                        if let Some(ps) = &b.ps {
                            let vs_args = std::mem::take(&mut p.root);
                            self.translated_args(root, ps, heaps.0.as_ref(), [u32::MAX; 3], &mut p)?;
                            if ps.memory {
                                self.memory_args(heaps.0.as_ref(), &mut p)?;
                            }
                            if ps.view_addresses {
                                self.view_address_args(heaps.0.as_ref(), &mut p)?;
                            }
                            p.ps_root = Some(std::mem::replace(&mut p.root, vs_args));
                        }
                        if !b.memory && !b.ps.as_ref().is_some_and(|ps| ps.memory)
                            && let Some(h) = p.heap.clone()
                        {
                            self.write_pairs(&h)?;
                        }
                    }
                    None => self.root_args(root, &mut p)?,
                }
                for &(slot, address) in vertex {
                    let (buffer, ptr) = match super::list::rect_index_back(address) {
                        Some(back) => self.rect_index(back)?,
                        None => self.resolve(address, 1)?,
                    };
                    p.vertex.push((slot, buffer, ptr));
                }
                if let Some((a, _)) = index {
                    p.index = Some(self.resolve(*a, 1)?);
                }
            }
            Cmd::Copy { dst, src, len } => {
                p.blit.push(self.resolve(*src, *len as u64)?);
                p.blit.push(self.resolve(*dst, *len as u64)?);
                super::texture_churn::gpu_wrote(*dst, *len as u64);
            }
            Cmd::Fill { dst, len, .. } => {
                p.blit.push(self.resolve(*dst, *len as u64)?);
                super::texture_churn::gpu_wrote(*dst, *len as u64);
            }
            Cmd::CopyBufferToTexture { src, len, .. } => {
                p.blit.push(self.resolve(*src, *len as u64)?);
            }
            Cmd::CopyTextureToBuffer { dst, len, .. } => {
                p.blit.push(self.resolve(*dst, *len as u64)?);
                super::texture_churn::gpu_wrote(*dst, *len as u64);
            }
            Cmd::ClearBuffer { dst, len, .. } => {
                p.blit.push(self.resolve(*dst, *len as u64)?);
                super::texture_churn::gpu_wrote(*dst, *len as u64);
            }
            Cmd::CopyTexture { .. } | Cmd::Clear { .. } | Cmd::ClearTexture { .. } => {}
        }
        Ok(p)
    }

    /// `ExecuteCommandLists` plus the queue's waits and signals: resolve every title address, group
    /// the commands into compute, render and blit passes in order, and queue them. Never waits.
    /// [`Self::execute`] with up to `workers` threads preparing and encoding the lists
    /// (`VICTORY_PARALLEL_LISTS=1`); otherwise the same as `execute`.
    pub fn execute_lists(
        &self,
        queue: &B::Queue,
        lists: &[&NativeList<B>],
        waits: &[(&B::Fence, u64)],
        signals: &[(&B::Fence, u64)],
        workers: usize,
    ) -> Result<(), String> {
        super::write_ledger::submitted(lists.iter().map(|l| (*l as *const NativeList<B> as usize, l.cmds.as_ptr(), l.cmds.len())));
        if !parallel_lists() || workers < 2 {
            return self.execute(queue, lists, waits, signals);
        }
        // Every list's commands prepared together, in chunks (a list's commands are as independent
        // of each other as of another list's: the descriptors are read at submission either way).
        let all: Vec<&Cmd<B>> = lists.iter().flat_map(|l| l.cmds.iter()).collect();
        let made = self.prep_all(&all, workers);
        self.execute_with(queue, lists, waits, signals, Some(made), workers)
    }

    pub fn execute(
        &self,
        queue: &B::Queue,
        lists: &[&NativeList<B>],
        waits: &[(&B::Fence, u64)],
        signals: &[(&B::Fence, u64)],
    ) -> Result<(), String> {
        super::write_ledger::submitted(lists.iter().map(|l| (*l as *const NativeList<B> as usize, l.cmds.as_ptr(), l.cmds.len())));
        self.execute_with(queue, lists, waits, signals, None, 1)
    }

    /// The commands' preparations ([`Self::prep`]) made by `workers` threads before the
    /// submission is built from them in order: chunks of [`PREP_CHUNK`] commands, taken in turn.
    /// `None` for a command dropped for having no target (not prepared, as before).
    fn prep_all(&self, cmds: &[&Cmd<B>], workers: usize) -> Vec<Option<Result<Prep<B>, String>>> {
        let _s = victory_platform::section!("submit.prep.parallel");
        let slots: Vec<std::sync::OnceLock<Made<Result<Prep<B>, String>>>> = (0..cmds.len()).map(|_| std::sync::OnceLock::new()).collect();
        let chunks = cmds.len().div_ceil(PREP_CHUNK);
        victory_platform::fanout::run(workers, chunks, &|k| {
            // Pool workers never drain an autorelease pool of their own.
            victory_metal::metal::autoreleased(|| {
                for i in k * PREP_CHUNK..((k + 1) * PREP_CHUNK).min(cmds.len()) {
                    if !no_target(cmds[i]) {
                        let _ = slots[i].set(Made(self.prep(cmds[i])));
                    }
                }
            })
        });
        slots.into_iter().map(|s| s.into_inner().map(|m| m.0)).collect()
    }

    fn execute_with(
        &self,
        queue: &B::Queue,
        lists: &[&NativeList<B>],
        waits: &[(&B::Fence, u64)],
        signals: &[(&B::Fence, u64)],
        made: Option<Vec<Option<Result<Prep<B>, String>>>>,
        workers: usize,
    ) -> Result<(), String> {
        let _counted = super::descriptor_trace::Submission;
        self.follow_title_pages();
        // Each table span is checked once in this submission ([`Self::remirror_tables`]).
        self.tables_checked.borrow_mut().1.clear();
        self.executes.update(|v| v + 1);
        // A span seen in an earlier submission may be rewritten by the title once that one is
        // done, while this one still runs: only this submission's count as reusable.
        self.spans_seen.borrow_mut().clear();
        let preparing = victory_platform::section!("submit.prep");
        // A draw or dispatch that reads a root parameter the title never set is dropped by itself:
        // refusing the whole piece for it also dropped the piece's value writes, and a queue that
        // waits for one of those then holds everything behind it for good. (What the console
        // gives a shader in a root slot the title set nothing in is not known. Slot 255 is not
        // one: it is the translator's view-stride table, which `translated_args` binds.) Any
        // other error drops its command alone too.
        // A dropped command still ends the pass it would have ended: the commands either side of it
        // that it kept apart stay in two passes (`cut`), so the backend still orders their
        // accesses to pool buffers. `VICTORY_TRACE_TARGETS=1` warns at the first drop of each kind.
        let same = |a: &Cmd<B>, b: &Cmd<B>| match (a, b) {
            (Cmd::Dispatch { .. }, Cmd::Dispatch { .. }) => true,
            (
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::CopyTexture { .. }
                | Cmd::CopyBufferToTexture { .. }
                | Cmd::CopyTextureToBuffer { .. },
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::CopyTexture { .. }
                | Cmd::CopyBufferToTexture { .. }
                | Cmd::CopyTextureToBuffer { .. },
            ) => true,
            (Cmd::Draw { targets: x, .. }, Cmd::Draw { targets: y, .. }) => x.same(y),
            _ => false,
        };
        let trace = env_set!("VICTORY_TRACE_TARGETS");
        // `VICTORY_PARALLEL_LISTS`: the preparations made first on several threads; then taken in
        // order below, as if made there.
        let mut made = made.unwrap_or_default().into_iter();
        let mut cmds: Vec<&Cmd<B>> = Vec::new();
        let mut preps = Vec::new();
        // Whether a pass ends before the kept command of that index, and the commands dropped since
        // the last kept one.
        let mut cut: Vec<bool> = Vec::new();
        let mut dropped: Vec<&Cmd<B>> = Vec::new();
        for c in lists.iter().flat_map(|l| l.cmds.iter()) {
            let prepared = made.next().flatten();
            if no_target(c) {
                self.no_targets.update(|v| v + 1);
                static ONCE: std::sync::Once = std::sync::Once::new();
                if trace {
                    ONCE.call_once(|| {
                        tracing::warn!("native host drops work: a draw or clear with no render target the host represents (first time)");
                    });
                }
                dropped.push(c);
                continue;
            }
            match prepared.unwrap_or_else(|| self.prep(c)) {
                Ok(p) => {
                    cut.push(dropped.drain(..).any(|d| !same(d, c)));
                    cmds.push(c);
                    preps.push(p);
                }
                Err(e)
                    if e.ends_with(NEVER_SET)
                        && matches!(c, Cmd::Draw { .. } | Cmd::Dispatch { .. }) =>
                {
                    self.unset_roots.update(|v| v + 1);
                    // Logged without a switch (the first of each root parameter): such work was
                    // dropped for a whole run unseen (every shader that reads root parameter 255,
                    // the view-stride table, before the host had one).
                    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if seen.len() < 16 && seen.insert(e.clone()) {
                        tracing::warn!(error = %e, "native host drops work: a draw or dispatch that reads a root parameter the title never set (first time for this parameter; counted as dropped_unset_root in \"native draws so far\")");
                    }
                    drop(seen);
                    dropped.push(c);
                }
                // The GPU cannot reach that memory, so the command is not encoded (no GPU fault),
                // but the rest of the piece still runs: refusing it all dropped its valid
                // dispatches, copies and value writes too, and the title read their buffers stale.
                Err(e) if e.ends_with(NOT_MAPPED) => {
                    self.unmapped.update(|v| v + 1);
                    // Logged without a switch, as the refused piece was: each one at debug level.
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(error = %e, "native host drops work: a command names title memory outside every mapped pool (first time; each at debug level)");
                    });
                    tracing::debug!(error = %e, "native host drops a command at unmapped title memory");
                    trace_unmapped(c, &e);
                    lost_fill(c, &e);
                    dropped.push(c);
                }
                // Anything else the host cannot give one command (arguments that are not what the
                // shader reads, a heap without room for the view pairs, a buffer not made) drops
                // that command alone too: refusing the piece also dropped its value writes.
                Err(e) => {
                    self.failed.update(|v| v + 1);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(error = %e, "native host drops work: a command the host could not prepare (first time; each at debug level)");
                    });
                    tracing::debug!(error = %e, "native host drops a command it could not prepare");
                    lost_fill(c, &e);
                    dropped.push(c);
                }
            }
        }

        drop(preparing);
        let grouping = victory_platform::section!("submit.passes");
        let mut groups = vec![];
        let mut i = 0;
        while i < cmds.len() {
            let mut j = i + 1;
            while j < cmds.len() && !cut[j] && same(cmds[i], cmds[j]) && preps[j - 1].ambient.is_none() {
                j += 1;
            }
            groups.push(match cmds[i] {
                Cmd::Dispatch { .. } => Group::Compute(i, j),
                Cmd::Copy { .. }
                | Cmd::Fill { .. }
                | Cmd::CopyTexture { .. }
                | Cmd::CopyBufferToTexture { .. }
                | Cmd::CopyTextureToBuffer { .. } => Group::Blit(i, j),
                Cmd::Draw { .. } => Group::Render(i, j),
                Cmd::Clear { .. } | Cmd::ClearTexture { .. } | Cmd::ClearBuffer { .. } => {
                    j = i + 1;
                    Group::Clear(i)
                }
            });
            i = j;
        }

        // Every pool buffer the work reaches is resident for the queue's work from now on (once).
        let mut buffers: Vec<&B::Buffer> = Vec::new();
        for p in &preps {
            buffers.extend(p.bufs.iter().map(|b| &**b));
            buffers.extend(p.vertex.iter().map(|(_, buffer, _)| &**buffer));
            buffers.extend(p.index.iter().map(|b| &*b.0));
            buffers.extend(p.blit.iter().map(|b| &*b.0));
            buffers.extend(p.indirect.iter().map(|b| &*b.0));
            buffers.extend(p.count.iter().map(|b| &*b.0));
        }
        let resident = victory_platform::section!("submit.residency");
        if let Err(e) = self.backend.make_resident(queue, &buffers) {
            tracing::warn!(error = %e, "pool buffers were not made resident");
        }
        drop(resident);

        let compute: Vec<Vec<Dispatch<'_, B>>> = groups
            .iter()
            .map(|g| match g {
                Group::Compute(a, b) => (*a..*b)
                    .map(|k| {
                        let Cmd::Dispatch {
                            pso,
                            heaps: h,
                            groups,
                            barrier,
                            ..
                        } = cmds[k]
                        else {
                            unreachable!()
                        };
                        let pso = pso.ready().expect("prepared: settled with a pipeline");
                        Dispatch {
                            pipeline: &pso.pso,
                            root: preps[k].root.clone(),
                            resources: preps[k].bufs.iter().map(|b| &**b).collect(),
                            heaps: match &preps[k].heap {
                                Some(m) => Heaps {
                                    resource: Some(&m.heap),
                                    sampler: h.1.as_ref().map(|s| &s.heap),
                                },
                                None => heaps(h),
                            },
                            groups: *groups,
                            threads_per_group: pso.threads,
                            barrier: *barrier,
                            indirect: preps[k].indirect.as_ref().map(|(b, p)| (&**b, *p)),
                            count: preps[k].count.as_ref().map(|(b, p, i)| (&**b, *p, *i)),
                        }
                    })
                    .collect(),
                _ => vec![],
            })
            .collect();

        // Copies between depth textures and their twins, before the passes that need them
        // ([`Self::twin_copies`]).
        #[allow(clippy::type_complexity)]
        let twin_copies: Vec<Vec<(Arc<DepthTwin<B>>, Arc<B::Texture>, bool)>> = groups
            .iter()
            .map(|g| match *g {
                Group::Compute(..) => self.twin_copies(true, &[]),
                // A render pass has one depth target, its first draw's.
                Group::Render(a, _) | Group::Clear(a) => self.twin_copies(false, &self.twin_uses(&cmds[a..a + 1])),
                Group::Blit(a, b) => self.twin_copies(false, &self.twin_uses(&cmds[a..b])),
            })
            .collect();
        let mut passes: Vec<Pass<'_, B>> = vec![];
        for (n, g) in groups.iter().enumerate() {
            if !twin_copies[n].is_empty() {
                passes.push(Pass::Blit(Self::twin_blits(&twin_copies[n])));
            }
            if let Group::Compute(_, b) = g
                && let Some(a) = &preps[*b - 1].ambient
            {
                passes.push(Pass::Compute(&compute[n]));
                passes.push(Pass::Ambient(AmbientPass {
                    role: a.role,
                    image: &a.image,
                    depth: a.depth.as_deref(),
                    settings: a.settings,
                }));
                continue;
            }
            passes.push(match g {
                Group::Compute(..) => Pass::Compute(&compute[n]),
                Group::Blit(a, b) => Pass::Blit(
                    (*a..*b)
                        .map(|k| match cmds[k] {
                            Cmd::Copy { len, .. } => {
                                let p = &preps[k].blit;
                                BlitOp::Copy {
                                    src: (&*p[0].0, p[0].1),
                                    dst: (&*p[1].0, p[1].1),
                                    len: *len,
                                }
                            }
                            Cmd::Fill { len, value, .. } => {
                                let p = &preps[k].blit[0];
                                BlitOp::Fill {
                                    dst: (&*p.0, p.1),
                                    len: *len,
                                    value: *value,
                                }
                            }
                            Cmd::CopyTexture {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                            } => BlitOp::CopyTexture {
                                src: &**src,
                                src_mip: *src_mip,
                                src_slice: *src_slice,
                                src_origin: *src_origin,
                                size: *size,
                                dst: &**dst,
                                dst_mip: *dst_mip,
                                dst_slice: *dst_slice,
                                dst_origin: *dst_origin,
                            },
                            Cmd::CopyBufferToTexture {
                                len,
                                row_pitch,
                                slice_pitch,
                                size,
                                dst,
                                dst_mip,
                                dst_slice,
                                dst_origin,
                                ..
                            } => {
                                let p = &preps[k].blit[0];
                                BlitOp::CopyBufferToTexture {
                                    src: (&*p.0, p.1),
                                    len: *len,
                                    row_pitch: *row_pitch,
                                    slice_pitch: *slice_pitch,
                                    size: *size,
                                    dst: &**dst,
                                    dst_mip: *dst_mip,
                                    dst_slice: *dst_slice,
                                    dst_origin: *dst_origin,
                                }
                            }
                            Cmd::CopyTextureToBuffer {
                                src,
                                src_mip,
                                src_slice,
                                src_origin,
                                size,
                                len,
                                row_pitch,
                                slice_pitch,
                                ..
                            } => {
                                let p = &preps[k].blit[0];
                                BlitOp::CopyTextureToBuffer {
                                    src: &**src,
                                    src_mip: *src_mip,
                                    src_slice: *src_slice,
                                    src_origin: *src_origin,
                                    size: *size,
                                    dst: (&*p.0, p.1),
                                    len: *len,
                                    row_pitch: *row_pitch,
                                    slice_pitch: *slice_pitch,
                                }
                            }
                            _ => unreachable!(),
                        })
                        .collect(),
                ),
                Group::Clear(k) => match cmds[*k] {
                    Cmd::Clear {
                        color: Some((target, color)),
                        rects: Some(rects),
                        ..
                    } => Pass::ClearColorRects {
                        target,
                        color: *color,
                        rects,
                    },
                    Cmd::ClearTexture { texture, value, rects } => Pass::ClearUnordered(UnorderedClear::Texture {
                        texture,
                        value: *value,
                        rects: rects.as_deref().unwrap_or(&[]),
                    }),
                    Cmd::ClearBuffer { len, pattern, words, .. } => {
                        let p = &preps[*k].blit[0];
                        Pass::ClearUnordered(UnorderedClear::Buffer {
                            dst: (&*p.0, p.1),
                            len: *len,
                            pattern: *pattern,
                            words: *words,
                        })
                    }
                    Cmd::Clear { color, depth, .. } => Pass::Render(RenderPass {
                        color: color
                            .iter()
                            .map(|(t, c)| ColorTarget {
                                texture: &**t,
                                clear: Some(*c),
                            })
                            .collect(),
                        depth: depth.as_ref().map(|(t, d, s)| DepthTarget {
                            texture: &**t,
                            clear: *d,
                            clear_stencil: *s,
                        }),
                        draws: vec![],
                    }),
                    _ => unreachable!(),
                },
                Group::Render(a, b) => {
                    let Cmd::Draw {
                        targets: Targets { color, depth, .. },
                        ..
                    } = cmds[*a]
                    else {
                        unreachable!()
                    };
                    Pass::Render(RenderPass {
                        color: color
                            .iter()
                            .map(|t| ColorTarget {
                                texture: &**t,
                                clear: None,
                            })
                            .collect(),
                        depth: depth.as_ref().map(|t| DepthTarget {
                            texture: &**t,
                            clear: None,
                            clear_stencil: None,
                        }),
                        draws: (*a..*b)
                            .map(|k| {
                                let Cmd::Draw {
                                    pso,
                                    topology,
                                    heaps: h,
                                    state,
                                    call,
                                    rects,
                                    ..
                                } = cmds[k]
                                else {
                                    unreachable!()
                                };
                                Draw {
                                    pipeline: &**pso,
                                    topology: *topology,
                                    state: *state,
                                    root: preps[k].root.clone(),
                                    fragment_root: preps[k].ps_root.clone(),
                                    heaps: match &preps[k].heap {
                                        Some(m) => Heaps {
                                            resource: Some(&m.heap),
                                            sampler: h.1.as_ref().map(|s| &s.heap),
                                        },
                                        None => heaps(h),
                                    },
                                    resources: preps[k].bufs.iter().map(|b| &**b).collect(),
                                    vertex_buffers: preps[k]
                                        .vertex
                                        .iter()
                                        .map(|(slot, b, p)| (*slot, &**b, *p))
                                        .collect(),
                                    index_buffer: preps[k].index.as_ref().map(|(b, p)| (&**b, *p)),
                                    call: *call,
                                    indirect: preps[k].indirect.as_ref().map(|(b, p)| (&**b, *p)),
                                    count: preps[k].count.as_ref().map(|(b, p, i)| (&**b, *p, *i)),
                                    rects: rects.as_deref().copied(),
                                }
                            })
                            .collect(),
                    })
                }
            });
        }
        self.passes.update(|v| v + passes.len() as u64);
        drop(grouping);
        let work = PassSubmission { waits, passes: &passes, signals };
        let submitted = if workers > 1 { self.backend.submit_passes_split(queue, &work, workers) } else { self.backend.submit_passes(queue, &work) };
        // A refused submission must not lose its bottom-of-pipe value writes: another queue waits
        // on one of them with no other way to go on, and a lost write is the title's
        // `Unsignaled CrossQueueBarrier`, which kills it (#80). The backend either committed what
        // it could encode (a dropped pass's fills never run) or refused before committing at all;
        // either way the piece's fills are made here on the CPU, in order. A fill the GPU still
        // runs repeats the same bytes.
        if submitted.is_err() {
            let mut paid = 0usize;
            for (c, p) in cmds.iter().zip(&preps) {
                if let Cmd::Fill { len, value, .. } = c {
                    let (_, ptr) = &p.blit[0];
                    // SAFETY: the range lies inside a mapped pool's title memory: it resolved.
                    unsafe { std::ptr::write_bytes(*ptr as *mut u8, *value, *len) };
                    paid += 1;
                }
            }
            if paid > 0 {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!("native host pays a refused submission's value writes on the CPU (first time; each after at debug level)");
                });
                tracing::debug!("native host paid {paid} value writes of a refused submission on the CPU");
            }
        }
        submitted
    }
}

/// Commands a thread prepares at a time ([`NativeHost::prep_all`]).
const PREP_CHUNK: usize = 8;

/// A preparation made on another thread, handed over once every thread is done
/// ([`NativeHost::prep_all`]).
struct Made<T>(T);
// SAFETY: made on one thread and read on the caller's only after `fanout::run` returned; its
// pointers are into title memory and pool buffers, which every thread may name.
unsafe impl<T> Send for Made<T> {}
unsafe impl<T> Sync for Made<T> {}

/// A draw or clear left with no target (the title's targets have formats the host does not
/// represent, so none was realized) is dropped. A draw for which the title bound no target at all
/// (`Targets::none`) is kept: its pass has no attachments, which the backend sizes by the draws'
/// viewports (`VICTORY_TARGETLESS_PASSES=0`: dropped too).
fn no_target<B: GraphicsBackend>(c: &Cmd<B>) -> bool {
    match c {
        Cmd::Draw { targets, .. } => targets.color.is_empty() && targets.depth.is_none() && !(targets.none && targetless_passes()),
        Cmd::Clear { color, depth, .. } => color.is_none() && depth.is_none(),
        _ => false,
    }
}

/// `VICTORY_PARALLEL_LISTS=1`: an execution's commands are prepared, and its passes encoded, by
/// several threads ([`NativeHost::execute_lists`]). Default off.
pub fn parallel_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARALLEL_LISTS").is_some_and(|v| v == "1"))
}

/// The threads [`NativeHost::execute_lists`] uses in a run: the machine's performance cores
/// (`VICTORY_PARALLEL_LISTS_THREADS=<n>` sets it).
pub fn list_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PARALLEL_LISTS_THREADS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or_else(|| victory_platform::cpu::capped(victory_platform::fanout::performance_cores()))
    })
}

/// The title texture a view names (macOS only; the target trace's).
#[cfg(target_os = "macos")]
fn texture_info_of(r: usize) -> Option<super::textures::TextureInfo> {
    crate::resource::texture_info(r as crate::object::This)
}

#[cfg(not(target_os = "macos"))]
fn texture_info_of(_: usize) -> Option<super::textures::TextureInfo> {
    None
}

#[cfg(target_os = "macos")]
fn placed_info_of(address: u64, res: &[u32; 14]) -> Option<super::textures::TextureInfo> {
    crate::resource::placed_info(address, res)
}

#[cfg(not(target_os = "macos"))]
fn placed_info_of(_: u64, _: &[u32; 14]) -> Option<super::textures::TextureInfo> {
    None
}

/// `VICTORY_TABLE_CHECK_ONCE` (default on; `0` checks at every draw and dispatch): a bound table
/// span (heap, first entry, entries checked) is checked for records the title copied with plain
/// stores once a submission, at its first draw or dispatch, and again only if the host's resources
/// changed since. The title writes its records before it submits; the second and later checks of
/// a span in one submission read the same records, mirrored by the first, and changed nothing but
/// the time spent: in the world many draws bind the same tables, and the checks were
/// `submit.prep.descriptors`, the host's largest work under `TITLE`. One thing they could change:
/// an entry the first check left pending (memory in no pool) was tried again at a later draw when
/// the pool table had changed meanwhile, which title threads do without the lock some 2,000 times
/// a second in the world, so it was tried at nearly every draw. Such an entry is now tried again
/// at the next submission: a mapping made while a submission is being prepared races with it
/// either way. docs/native-host.md, "Fewer waits for `TITLE`".
/// `VICTORY_MEMORY_TABLE_ONCE` (default on; `0` rebuilds whenever the pool table changed): a
/// heap's page table of title memory ([`NativeHost::memory_table`]) is built at most once a
/// submission. Title threads change the pool table without the lock about 2,000 times a second
/// in the world, so it was rebuilt (into a new buffer) between nearly any two draws of a
/// submission that read memory by address. The table a submission's first such draw builds holds
/// every mapping made before the submission; a mapping changed while the submission is prepared
/// races with it either way, and the next submission builds anew.
fn memory_table_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_TABLE_ONCE").is_none_or(|v| v != "0"))
}

/// Reads a span of descriptor records for [`NativeHost::remirror_tables`]: a plain copy when the
/// span lies in descriptor memory the device allocated itself (`VICTORY_PLAIN_RECORD_READS`,
/// default on), which stays mapped until the heap's release takes the registry's write lock; else
/// `safe_read` (a `mach_vm_read_overwrite` system call), for heaps placed in title memory.
fn read_records(at: *const u8, out: &mut [u8]) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(target_os = "macos")]
    if *ON.get_or_init(|| std::env::var_os("VICTORY_PLAIN_RECORD_READS").is_none_or(|v| v != "0"))
        && crate::descriptor::read_owned(at as u64, out)
    {
        return true;
    }
    #[cfg(not(target_os = "macos"))]
    let _ = &ON;
    // Its calls say how many reads still take the system call (heaps placed in title memory).
    let _s = victory_platform::section!("submit.prep.descriptors.read_syscall");
    super::safe_read(at, out)
}

/// `VICTORY_PENDING_BY_RESOURCES` (default on; `0`: retried whenever the pool table changed too):
/// a bound table entry the host could not make (`mirror` gave `Ok(false)`: its record names no
/// view, or a resource the host has not registered or realized) is tried again once the
/// resources change, not also at every change of the pool table: nothing on that path reads the
/// pool table, and title threads change it about 2,000 times a second in the world, so such
/// entries were made again, in vain, at nearly every draw. Entries that failed for their memory
/// (a buffer view in no pool) keep their pool-table generation.
fn pending_by_resources() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PENDING_BY_RESOURCES").is_none_or(|v| v != "0"))
}

/// The records as bytes, for hashing.
fn bytemuck_records(records: &[[u8; 12]]) -> &[u8] {
    // SAFETY: `[u8; 12]` has no padding; the slice is `12 * len` bytes.
    unsafe { std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), records.len() * 12) }
}

/// `VICTORY_MIRROR_FROM_SPAN=1` (default off until measured): a table entry found changed at
/// submission is mirrored from the record already read with its span, in the heap already
/// known, instead of finding the heap again and reading the slot twice more (one of those reads
/// a system call for heaps placed in title memory).
fn mirror_from_span() -> bool {
    #[cfg(test)]
    if let Some(on) = MIRROR_FROM_SPAN.with(Atom::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_FROM_SPAN").is_some_and(|v| v == "1"))
}

/// `VICTORY_PERSISTENT_HEAP=1` (default off until measured): the host heap keeps each record's
/// translation. A table entry found changed whose record was translated into another entry of
/// the same heap, still valid, is copied from that entry (24 bytes and what it keeps resident),
/// not translated again; and a bound span whose records are those it held when all of it was
/// last found mirrored is not checked entry by entry. Implies [`mirror_from_span`].
fn persistent_heap() -> bool {
    #[cfg(test)]
    if let Some(on) = PERSISTENT_HEAP.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PERSISTENT_HEAP").is_some_and(|v| v == "1")) || desc_once()
}

/// `VICTORY_DESC_ONCE=1` (default off; implies `VICTORY_PERSISTENT_HEAP`): the host keeps the
/// translation of each record it made by the record's bytes, in a heap of its own, and copies it
/// into any entry of any heap that the title copies the record to, whether or not the entry it
/// was first made for still shows it. Its invalidation is what the host tracks: the resources
/// epoch, depth twins, the pool table for a buffer view.
fn desc_once() -> bool {
    #[cfg(test)]
    if let Some(on) = DESC_ONCE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESC_ONCE").is_some_and(|v| v == "1"))
}

/// The descriptor-preparation switches, each default off and each implying
/// `VICTORY_PERSISTENT_HEAP`: `VICTORY_DESC_TAG=1` (a slot is judged by its record tag first, the
/// translation of a changed record is found and copied with the fewest lookups), and
/// `VICTORY_DESC_SKIP=1`, `VICTORY_DESC_PAR=1` (later steps).
#[derive(Clone, Copy)]
enum DescSwitch {
    Tag,
    Skip,
}

fn desc_switch(which: DescSwitch) -> bool {
    #[cfg(test)]
    if let Some(on) = match which {
        DescSwitch::Tag => DESC_TAG.with(std::cell::Cell::get),
        DescSwitch::Skip => DESC_SKIP.with(std::cell::Cell::get),
    } {
        return on;
    }
    static TAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match which {
        DescSwitch::Tag => *TAG.get_or_init(|| std::env::var_os("VICTORY_DESC_TAG").is_some_and(|v| v == "1")),
        DescSwitch::Skip => *SKIP.get_or_init(|| std::env::var_os("VICTORY_DESC_SKIP").is_some_and(|v| v == "1")),
    }
}

fn view_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_CACHE").is_none_or(|v| v != "0"))
}

fn table_check_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CHECK_ONCE").is_none_or(|v| v != "0"))
}

static HEAP_CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A count of the changes to any host's set of descriptor heaps (one made or dropped), never 0.
/// What a list's root table names stays what [`NativeHost::heap_at`] would give while it is the
/// same (`glue::root_table` without the lock).
pub fn heap_changes() -> u64 {
    HEAP_CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

fn heaps_changed() {
    HEAP_CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Entries of a bound table at root `slot` to check for plain-store updates at submission:
/// at least `floor`, extended to cover any higher table entry declared or read by the bound
/// shader(s).
/// The entries of the table at root `slot` the bound shader(s) say they read, if they say.
fn table_declared(slot: usize, binding: Option<&Binding>) -> Option<usize> {
    let slot = u8::try_from(slot).ok()?;
    let b = binding?;
    std::iter::once(b)
        .chain(b.ps.as_deref())
        .flat_map(|b| b.table_entries.iter())
        .filter(|&&(s, _)| s == slot)
        .map(|&(_, n)| n)
        .max()
}

/// `VICTORY_TABLE_CHECK_EXACT=1` (default off while it is measured): a bound table whose
/// shaders say how many of its entries they read is checked for the title's copies over those
/// entries only, not at least [`NativeHost::TABLE_CHECK`] (the floor stays for a table no shader
/// describes). In the world about five entries a table were mirrored again at every draw.
fn table_check_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLE_CHECK_EXACT").is_some_and(|v| v == "1"))
}

fn table_check_count(slot: usize, binding: Option<&Binding>, floor: usize) -> usize {
    if table_check_exact()
        && let Some(n) = table_declared(slot, binding)
    {
        return n.max(1);
    }
    let mut count = floor;
    let Ok(slot) = u8::try_from(slot) else {
        return count;
    };
    let mut scan = |b: &Binding| {
        for &(s, n) in &b.table_entries {
            if s == slot {
                count = count.max(n);
            }
        }
    };
    if let Some(b) = binding {
        scan(b);
        if let Some(ps) = &b.ps {
            scan(ps);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_check_count_uses_shader_metadata_above_default() {
        assert_eq!(table_check_count(0, None, 16), 16);
        let vs = Binding {
            table_entries: vec![(0, 4), (2, 24)],
            ps: Some(Arc::new(Binding {
                table_entries: vec![(2, 30), (3, 19)],
                ..Binding::default()
            })),
            ..Binding::default()
        };
        assert_eq!(table_check_count(0, Some(&vs), 16), 16);
        assert_eq!(table_check_count(1, Some(&vs), 16), 16);
        assert_eq!(table_check_count(2, Some(&vs), 16), 30);
        assert_eq!(table_check_count(3, Some(&vs), 16), 19);
    }

    /// The mappings are read from the pool table once per generation, not at every root view.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_mapping_list_is_read_again_only_when_the_pool_table_changes() {
        use super::super::memory::{PoolInfo, PoolObserver};
        let Ok(metal) = victory_metal::metal::Metal::new() else { return };
        let h = NativeHost::new(metal);
        let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0);
        let (g, a) = h.mapping_list();
        let (_, b) = h.mapping_list();
        assert!(Arc::ptr_eq(&a, &b));
        h.memory().mapped(0x7001_0000, 0x1_0000, &pool, 0x1_0000);
        let (g2, c) = h.mapping_list();
        assert!(g2 != g && c.len() == 2);
    }

    #[test]
    fn root_view_looks_up_pool_table_without_rebuilding_mapping_list() {
        use super::super::memory::{PoolInfo, PoolObserver};
        let h = NativeHost::new(super::super::vertex_tests::Capture::default());
        let heap = h.heap(HeapKind::Resource, 0x1000, 8).unwrap();
        let pool = PoolInfo { id: 1, base: 0x1000_0000, len: 0x10_0000, memory_entry: None };
        h.memory().mapped(0x7000_0000, 0x1_0000, &pool, 0x2000);

        let (view, offset) = h.root_view(&heap, 0x7000_0180);
        assert_eq!((view, offset), (addr::pair_index(8, 1), 0x2180));
        assert!(h.maps.borrow().is_none(), "root_view should not snapshot all mappings");

        // Streaming maps another tile and bumps generation; root_view still avoids mapping_list().
        h.memory().mapped(0x7002_0000, 0x1_0000, &pool, 0x4000);
        assert_eq!(h.root_view(&heap, 0x7002_0040), (addr::pair_index(8, 1), 0x4040));
        assert_eq!(h.root_view(&heap, 0x7001_5000), (addr::pair_index(8, 0), 0));
        assert!(h.maps.borrow().is_none());
    }
}

/// `VICTORY_TARGETLESS_PASSES=0` drops draws for which the title bound no render target, as the
/// host did before such passes were encoded.
fn targetless_passes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TARGETLESS_PASSES").map_or(true, |v| v != "0"))
}

/// What a heap entry binds ([`NativeHost::view_bound`]).
pub(crate) enum Bound<B: GraphicsBackend> {
    Buffer { addr: u64, size: u32, typed: Option<(Format, bool)>, stride: u32, unordered: bool },
    Image {
        resource: usize,
        tex: Arc<B::Texture>,
        format: Option<Format>,
        mips: Option<(u32, u32)>,
        slices: Option<(u32, u32)>,
        unordered: bool,
        twin: bool,
    },
    Sampler,
}

/// `VICTORY_PARALLEL_LISTS`: the host and the lists are shared by the threads that prepare and
/// encode an execution's lists ([`NativeHost::execute_lists`]).
#[cfg(target_os = "macos")]
#[allow(dead_code)]
fn parallel_lists_share_the_host() {
    fn shared<T: Sync + Send>() {}
    shared::<NativeHost<victory_metal::metal::Metal>>();
    shared::<NativeList<victory_metal::metal::Metal>>();
}
