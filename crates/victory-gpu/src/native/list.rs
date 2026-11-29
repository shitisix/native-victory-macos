//! A command list on the native host: the calls a title makes on its list (`SetPipelineState`,
//! `SetComputeRoot*`, `Dispatch`, `CopyBufferRegion`, `ClearRenderTargetView`, `DrawInstanced`, ...)
//! recorded as they arrive and turned into backend passes at submission ([`super::host::NativeHost::execute`]).
//!
//! Title addresses are kept as addresses: they resolve to GPU buffers when the list is submitted, by
//! which time the pool observer has told us about every mapping the title made.

use std::collections::BTreeMap;
use std::sync::Arc;
use victory_backend::backend::{RootLayout, RootParam};
use victory_backend::resources::{
    ClearRect, ClearValue, DrawCall, DrawState, GraphicsBackend, HeapKind, RectList, Topology, Viewport,
};

/// The most indices of one indexed indirect rectangle-list record the host gathers (16,384
/// rectangles): its gathered streams are sized for them before the GPU reads the record.
/// shortcut: a record of more indices draws only the first ones; warned once when a view is larger.
pub const MAX_RECT_INDICES: u32 = 3 << 14;

/// `(record, pool_generation, resources_epoch)` of a heap entry whose mirror attempt has not completed yet.
type PendingMirror = ([u8; 12], u64, u64);

/// A heap the title wrote views into: `start` is its descriptor memory (title addresses).
pub struct NativeHeap<B: GraphicsBackend> {
    pub heap: B::Heap,
    pub kind: HeapKind,
    pub start: u64,
    pub count: usize,
    /// View pairs of the pool-offset contract ([`super::addr`]) written into the heap's reserved
    /// entries so far, and the pairs' epoch they were written in.
    pub pairs: victory_platform::shared::Atom<(u64, usize)>,
    /// The page table built for this heap (its view indices are the heap's own) and the pool-table
    /// generation it is current for.
    pub table: victory_platform::shared::Shared<Option<(u64, Arc<super::addr::Pages<B>>)>>,
    /// The view-stride table (the translator's root SRV `t255`: a dword an entry, see
    /// `NativeHost::view_strides`), made the first time a shader needs it and kept current by
    /// every mirrored write after that.
    pub strides: victory_platform::shared::SharedRw<Option<Arc<super::addr::Pages<B>>>>,
    /// The view-address table (the translator's root SRV `t1` in its memory space: four dwords an
    /// entry, see `NativeHost::view_addresses`), made the first time a shader needs it and kept
    /// current by every mirrored write after that.
    pub addresses: victory_platform::shared::SharedRw<Option<Arc<super::addr::Pages<B>>>>,
    /// The title record (tag, view index, generation) each entry was last mirrored from.
    pub mirrored: victory_platform::shared::ShardedMap<[u8; 12]>,
    /// Entries whose last mirror attempt could not complete yet, keyed by `(record, pool_gen, res_gen)`
    /// so unchanged entries are retried only once the pool table or registered resources change.
    pub pending_mirror: victory_platform::shared::ShardedMap<PendingMirror>,
    pub images: Shown,
    /// Buffer views over title memory no pool run holds, by entry: their range and the signature
    /// of the title's mappings under it when the entry was written ([`super::memory::PoolTable::
    /// signature`]): `Some` for a wrap of the title's own pages, `None` for the null view a gap
    /// left. The host mirrors such an entry again when that changes (`NativeHost::follow_title_pages`).
    pub title_views: victory_platform::shared::ShardedMap<TitleView>,
    /// The submission (`NativeHost::execute`'s count) [`Self::table`] was built in, 0 if none
    /// (`VICTORY_MEMORY_TABLE_ONCE`).
    pub table_built: victory_platform::shared::Counter,
    /// `VICTORY_PERSISTENT_HEAP`: each record translated so far, by record, with the entry that
    /// holds its translation ([`Translated`]).
    pub translated: TranslatedMap,
    /// `VICTORY_PERSISTENT_HEAP`: the records each table span `[at, end)` held when every entry
    /// of it was last found mirrored, with [`Self::epoch`] and the resources' epoch then.
    pub spans: victory_platform::shared::Shared<std::collections::HashMap<(usize, usize), (Vec<u8>, u64, u64)>>,
    /// Counts the entries forgotten as mirrored ([`Self::unmirror`]): a span seen whole before
    /// one is forgotten is checked entry by entry again.
    pub epoch: victory_platform::shared::Counter,
}

/// `VICTORY_LOCK_SPLIT=1` (default off): [`TranslatedMap`] is [`TRANSLATED_SHARDS`] maps, each
/// behind a read-write lock, instead of one map behind one mutex. Every thread preparing commands
/// looks a record up at every entry it mirrors (some 30,000 a frame in the world, from the list
/// threads and the submit thread), and each lookup took the one mutex: in the world the threads
/// waited ~260 ms thread-time a frame for holds of 0.1 us.
pub fn lock_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOCK_SPLIT").is_some_and(|v| v == "1"))
}

pub const TRANSLATED_SHARDS: usize = 64;

type TranslatedShard = std::collections::HashMap<[u8; 12], Translated>;

/// [`NativeHeap::translated`]: each record's translation, by record.
pub struct TranslatedMap {
    one: victory_platform::shared::Shared<TranslatedShard>,
    shards: Box<[victory_platform::shared::SharedRw<TranslatedShard>]>,
}

impl Default for TranslatedMap {
    fn default() -> Self {
        Self::new(lock_split())
    }
}

impl TranslatedMap {
    pub fn new(split: bool) -> Self {
        let shards = if split { (0..TRANSLATED_SHARDS).map(|_| Default::default()).collect() } else { Box::default() };
        Self { one: Default::default(), shards }
    }

    fn shard(&self, record: &[u8; 12]) -> &victory_platform::shared::SharedRw<TranslatedShard> {
        let w = |i: usize| u32::from_le_bytes([record[i], record[i + 1], record[i + 2], record[i + 3]]) as u64;
        let h = (w(0) ^ w(4).rotate_left(11) ^ w(8).rotate_left(23)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.shards[(h >> 40) as usize % TRANSLATED_SHARDS]
    }

    pub fn get(&self, record: &[u8; 12]) -> Option<Translated> {
        if self.shards.is_empty() {
            return self.one.borrow().get(record).cloned();
        }
        self.shard(record).borrow().get(record).cloned()
    }

    /// Remembers `t` for `record`; a map that holds 2^18 records is emptied first.
    #[track_caller]
    pub fn insert(&self, record: [u8; 12], t: Translated) {
        if self.shards.is_empty() {
            let mut m = self.one.borrow_mut();
            if m.len() >= 1 << 18 {
                m.clear();
            }
            m.insert(record, t);
            return;
        }
        let mut m = self.shard(&record).borrow_mut();
        if m.len() >= (1 << 18) / TRANSLATED_SHARDS {
            m.clear();
        }
        m.insert(record, t);
    }

    /// The pool table's generation a record's buffer was last found valid under.
    #[track_caller]
    pub fn set_pool_gen(&self, record: &[u8; 12], now: u64) {
        if self.shards.is_empty() {
            if let Some(Some(b)) = self.one.borrow_mut().get_mut(record).map(|t| t.buffer.as_mut()) {
                b.pool_gen = now;
            }
            return;
        }
        if let Some(Some(b)) = self.shard(record).borrow_mut().get_mut(record).map(|t| t.buffer.as_mut()) {
            b.pool_gen = now;
        }
    }
}

/// A record's translation in a heap (`VICTORY_PERSISTENT_HEAP`): entry `src` was made from it,
/// and is still what that record shows while `src` stays mirrored from it, the resources do not
/// change (`res_gen`) and, for a buffer view, the pool table gives the same buffer (checked
/// again only when its generation moved past `pool_gen`). `stride` and `address`: the words of
/// the view-stride and view-address tables.
#[derive(Clone, Debug)]
pub struct Translated {
    pub src: usize,
    pub res_gen: u64,
    pub resource: Option<usize>,
    pub stride: u32,
    pub address: [u32; 4],
    /// A buffer view: its title range and the buffer and pointer the pool table gave it.
    pub buffer: Option<TranslatedBuffer>,
}

#[derive(Clone, Debug)]
pub struct TranslatedBuffer {
    pub pool_gen: u64,
    pub addr: u64,
    pub size: u64,
    pub buf: usize,
    pub ptr: usize,
}

/// A heap buffer view over title memory: its address, length and the signature of the mappings
/// under it when written (see [`NativeHeap::title_views`]).
pub type TitleView = (u64, u64, Option<u64>);

/// The title texture each heap entry shows (`of`), and each texture's entries (`entries`; those
/// may be stale: an entry counts only while `of` still names the texture).
#[derive(Default)]
pub struct Shown {
    /// By entry, in parts (written at every entry mirrored, by every thread that mirrors).
    of: victory_platform::shared::ShardedMap<usize>,
    /// Behind the lock (written only when an entry starts showing another texture).
    lists: victory_platform::shared::Shared<Lists>,
}

#[derive(Default)]
pub struct Lists {
    entries: std::collections::HashMap<usize, Vec<usize>>,
    /// The entries cleared when a texture was released, by its object's address.
    gone: std::collections::HashMap<usize, Vec<usize>>,
}

impl<B: GraphicsBackend> NativeHeap<B> {
    /// Entry `index` now shows title texture `resource` (`None`: a buffer or a sampler).
    pub fn shows(&self, index: usize, resource: Option<usize>) {
        let Shown { of, lists } = &self.images;
        match resource {
            Some(r) => {
                if of.insert(index, r) != Some(r) {
                    lists.borrow_mut().entries.entry(r).or_default().push(index);
                }
            }
            None => {
                of.remove(index);
            }
        }
    }

    /// Entry `index` is no longer known as mirrored from any record.
    pub fn unmirror(&self, index: usize) {
        if self.mirrored.remove(index).is_some() {
            self.epoch.update(|e| e + 1);
        }
    }

    /// No entry is known as mirrored any more.
    pub fn forget_mirrored(&self) {
        self.mirrored.clear();
        self.spans.borrow_mut().clear();
        self.epoch.update(|e| e + 1);
    }

    /// The entries that show title texture `resource`, which they stop showing.
    pub fn take_entries(&self, resource: usize) -> Vec<usize> {
        let Shown { of, lists } = &self.images;
        let mut lists = lists.borrow_mut();
        let mut listed = lists.entries.remove(&resource).unwrap_or_default();
        listed.retain(|i| of.get(*i) == Some(resource));
        listed.sort_unstable();
        listed.dedup();
        listed.iter().for_each(|i| {
            of.remove(*i);
        });
        if !listed.is_empty() {
            lists.gone.insert(resource, listed.clone());
        }
        listed
    }

    /// The entries [`Self::take_entries`] took when the texture last at `resource` was released,
    /// once: the title has made a texture at that address again.
    pub fn take_gone(&self, resource: usize) -> Vec<usize> {
        self.images.lists.borrow_mut().gone.remove(&resource).unwrap_or_default()
    }
}

/// How a translated title shader's arguments are laid out (`victory_shader::emit::HostShader`):
/// one block of root constants for the user data, then the root constant, shader resource and
/// unordered access views it reads, as addresses. Without it, the title's root parameters go to the
/// shader as they are, in order (shaders compiled for the native host).
#[derive(Clone, Debug, Default)]
pub struct Binding {
    /// Dwords of the user-data block (a multiple of 4).
    pub dwords: usize,
    pub user_data: Vec<victory_shader::emit::UserData>,
    /// Title root parameter indices of the root CBVs, SRVs and UAVs, in this order, with their
    /// kind ([`View`]).
    pub views: Vec<(u8, View)>,
    /// The shader finds title memory through the page table (`t0` of the memory space), which
    /// follows the views in the argument buffer, and the heap's reserved view pairs.
    pub memory: bool,
    /// The shader reads descriptors' dwords as numbers (a buffer view's address, a texture's
    /// size) from the heap's view-address table (`t1` of the memory space), which follows the page
    /// table in the argument buffer.
    pub view_addresses: bool,
    /// The pixel stage's own arguments, when the pipeline has a pixel shader that reads any
    /// (a stage has an argument block of its own; this one is the vertex stage's).
    pub ps: Option<Arc<Binding>>,
    /// Some user data takes the heap index of a view of a root view's buffer (and the address's
    /// offset in it): the heap needs the view pairs.
    pub root_views: bool,
    /// The shader's immediate samplers, as [`RootLayout::static_samplers`] declares them.
    pub static_samplers: Vec<[u32; 10]>,
    /// Minimum descriptor-table entries needed per `RootType::Table` root slot: `(slot, count)`.
    pub table_entries: Vec<(u8, usize)>,
    /// The pipeline's name (its shaders' hashes), for diagnostics.
    pub name: Arc<str>,
}

/// A root view's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Cbv,
    Srv,
    Uav,
}

impl Binding {
    pub fn of(shader: &victory_shader::emit::HostShader) -> Binding {
        Binding {
            dwords: shader.user_data_dwords() as usize,
            user_data: shader.user_data.clone(),
            views: shader
                .root_cbvs
                .iter()
                .map(|&r| (r, View::Cbv))
                .chain(shader.root_srvs.iter().map(|&r| (r, View::Srv)))
                .chain(shader.root_uavs.iter().map(|&r| (r, View::Uav)))
                .collect(),
            memory: shader.memory,
            view_addresses: shader.view_addresses,
            ps: None,
            root_views: shader.user_data.iter().any(|u| {
                u.root == victory_shader::RootType::Descriptor
                    && u.dword >= victory_shader::emit::ROOT_SRV_VIEW
            }),
            static_samplers: shader
                .static_samplers
                .iter()
                .map(|s| {
                    // Anisotropic filtering with a point mip filter becomes linear-mip, as on
                    // D3D12 devices without it.
                    let [u, v, w] = s.address;
                    [s.filter_for_host(false), u, v, w, s.mip_lod_bias.to_bits(), s.max_anisotropy, s.comparison, s.border, s.min_lod.to_bits(), s.max_lod.to_bits()]
                })
                .collect(),
            table_entries: shader
                .table_entries
                .iter()
                .map(|&(slot, count)| (slot, count as usize))
                .collect(),
            name: "".into(),
        }
    }

    /// The root signature the converter lays the argument buffer out by, in the order
    /// `NativeHost::translated_args` fills it: the user-data block, the views, the page table, the
    /// view addresses.
    /// `None` when the shader has no arguments (it takes its own signature, if it has one).
    pub fn layout(&self) -> Option<RootLayout> {
        use victory_shader::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, USER_DATA_SPACE};
        let mut params = Vec::new();
        if self.dwords > 0 {
            params.push(RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: self.dwords as u32,
            });
        }
        for &(slot, kind) in &self.views {
            let (register, space) = (u32::from(slot), ROOT_CBV_SPACE);
            params.push(match kind {
                View::Cbv => RootParam::Cbv { register, space },
                View::Srv => RootParam::Srv { register, space },
                View::Uav => RootParam::Uav { register, space },
            });
        }
        if self.memory {
            params.push(RootParam::Srv {
                register: 0,
                space: MEMORY_SPACE,
            });
        }
        if self.view_addresses {
            params.push(RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            });
        }
        (!params.is_empty() || !self.static_samplers.is_empty()).then(|| RootLayout {
            params,
            // Memory no mapped pool holds is read through a view of size 0.
            bounds_checked: true,
            static_samplers: self.static_samplers.clone(),
        })
    }
}

/// A compute pipeline and the group size its shader was written with (`numthreads`).
pub struct ComputePso<B: GraphicsBackend> {
    pub pso: B::Pipeline,
    pub threads: [usize; 3],
    pub binding: Option<Binding>,
    /// The title program it runs, when the indirect light's estimate follows it
    /// ([`super::ambient`]).
    pub ambient: victory_platform::shared::Atom<Option<victory_backend::resources::AmbientRole>>,
}

/// The compute pipeline a dispatch was recorded with: made, or one the frame's budget put off
/// while its shader was translated or Metal compiled it ([`LaterCompute`]).
pub enum ComputeRef<B: GraphicsBackend> {
    Ready(Arc<ComputePso<B>>),
    Later(Arc<LaterCompute<B>>),
}

impl<B: GraphicsBackend> Clone for ComputeRef<B> {
    fn clone(&self) -> Self {
        match self {
            ComputeRef::Ready(p) => ComputeRef::Ready(p.clone()),
            ComputeRef::Later(l) => ComputeRef::Later(l.clone()),
        }
    }
}

impl<B: GraphicsBackend> ComputeRef<B> {
    /// The pipeline, once there is one: `None` while a put-off one is being made, and for good
    /// if the host refused it in the end.
    pub fn ready(&self) -> Option<&ComputePso<B>> {
        match self {
            ComputeRef::Ready(p) => Some(p),
            ComputeRef::Later(l) => l.made.get().and_then(|m| m.as_deref()),
        }
    }
}

/// A dispatch's pipeline that was put off when the dispatch was recorded: the title pipeline
/// object it is made of, and once settled ([`Self::settle`]) the host pipeline or `None` (the host
/// refused it). A put-off dispatch is not dropped: its list segment is held until every one of
/// these in it is settled (`Title::pump`), so what the dispatch writes (a counter the title polls,
/// another queue's input) is written, in its place among the queue's work.
pub struct LaterCompute<B: GraphicsBackend> {
    pub key: usize,
    pub since: std::time::Instant,
    made: std::sync::OnceLock<Option<Arc<ComputePso<B>>>>,
}

impl<B: GraphicsBackend> LaterCompute<B> {
    pub fn new(key: usize) -> Self {
        LaterCompute { key, since: std::time::Instant::now(), made: std::sync::OnceLock::new() }
    }

    /// Gives the dispatch its pipeline, or none (it is then dropped). Once only: later calls do
    /// nothing.
    pub fn settle(&self, made: Option<Arc<ComputePso<B>>>) {
        let _ = self.made.set(made);
    }

    pub fn settled(&self) -> bool {
        self.made.get().is_some()
    }
}

/// One root parameter as the title set it.
pub enum Root<B: GraphicsBackend> {
    Constants(Vec<u32>),
    /// A root SRV, UAV or CBV: a title address.
    View(u64),
    /// A descriptor table: heap and the index of its first entry.
    Table(Arc<NativeHeap<B>>, usize),
}

impl<B: GraphicsBackend> Clone for Root<B> {
    fn clone(&self) -> Self {
        match self {
            Root::Constants(c) => Root::Constants(c.clone()),
            Root::View(a) => Root::View(*a),
            Root::Table(h, i) => Root::Table(h.clone(), *i),
        }
    }
}

type Heaps<B> = (Option<Arc<NativeHeap<B>>>, Option<Arc<NativeHeap<B>>>);

pub struct Targets<B: GraphicsBackend> {
    pub color: Vec<Arc<B::Texture>>,
    pub depth: Option<Arc<B::Texture>>,
    /// The title bound no target at all (its draws write only unordered views, as the game's light
    /// proxies into the tile grid do): such a draw has a pass with no attachments. False when the
    /// title bound targets the host could not make, whose draws are dropped.
    pub none: bool,
}

impl<B: GraphicsBackend> Clone for Targets<B> {
    fn clone(&self) -> Self {
        Targets {
            color: self.color.clone(),
            depth: self.depth.clone(),
            none: self.none,
        }
    }
}

impl<B: GraphicsBackend> Targets<B> {
    pub(super) fn same(&self, o: &Targets<B>) -> bool {
        self.color.len() == o.color.len()
            && self
                .color
                .iter()
                .zip(&o.color)
                .all(|(a, b)| Arc::ptr_eq(a, b))
            && match (&self.depth, &o.depth) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

/// `VICTORY_UAV_CLEARS=0`: `ClearUnorderedAccessView*` do nothing (the old behaviour). Read at
/// each call in tests, so one test can run both ways.
pub fn uav_clears() -> bool {
    #[cfg(test)]
    return std::env::var_os("VICTORY_UAV_CLEARS").is_none_or(|v| v != "0");
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_CLEARS").is_none_or(|v| v != "0"))
    }
}

/// Target and independent depth/stencil clear values (`None` preserves a plane).
type DepthClear<T> = (Arc<T>, Option<f32>, Option<u8>);

pub enum Cmd<B: GraphicsBackend> {
    Dispatch {
        pso: ComputeRef<B>,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        groups: [usize; 3],
        /// The thread counts of a dispatch that gives them (`DispatchX` with thread dimensions),
        /// for the pipeline's lanes to start EXEC by; `u32::MAX` for any other dispatch.
        threads: [u32; 3],
        /// A title barrier (or the start of its list or segment) came before it.
        barrier: bool,
        /// `ExecuteIndirect`: the title address of the group counts, read on the GPU.
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
    },
    Copy {
        dst: u64,
        src: u64,
        len: usize,
    },
    Fill {
        dst: u64,
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: Arc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: Arc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: Arc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: Arc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    Clear {
        color: Option<(Arc<B::Texture>, [f32; 4])>,
        depth: Option<DepthClear<B::Texture>>,
        rects: Option<Arc<[ClearRect]>>,
    },
    /// `ClearUnorderedAccessView*` of a texture view (one mip, the view's slices, the format the
    /// value is written in), inside `rects` if any.
    ClearTexture {
        texture: Arc<B::Texture>,
        value: ClearValue,
        rects: Option<Arc<[ClearRect]>>,
    },
    /// `ClearUnorderedAccessView*` of a buffer view: `len` bytes at title address `dst`, the
    /// first `words` dwords of `pattern` repeated (what one element holds).
    ClearBuffer {
        dst: u64,
        len: usize,
        pattern: [u32; 4],
        words: usize,
    },
    Draw {
        pso: Arc<B::RenderPipeline>,
        binding: Option<Arc<Binding>>,
        topology: Topology,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        targets: Targets<B>,
        vertex: Vec<(usize, u64)>,
        index: Option<(u64, bool)>,
        state: DrawState,
        call: DrawCall,
        /// `ExecuteIndirect`: the title address of the argument record, read on the GPU (`call`
        /// gives only its kind).
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
        /// `indirect` is a rectangle list's record, rewritten on the GPU before the pass.
        rects: Option<Box<RectList>>,
    },
}

impl<B: GraphicsBackend> Clone for Cmd<B> {
    fn clone(&self) -> Self {
        match self {
            Cmd::Dispatch {
                pso,
                root,
                heaps,
                groups,
                threads,
                barrier,
                indirect,
                count,
            } => Cmd::Dispatch {
                pso: pso.clone(),
                root: root.clone(),
                heaps: heaps.clone(),
                groups: *groups,
                threads: *threads,
                barrier: *barrier,
                indirect: *indirect,
                count: *count,
            },
            Cmd::Copy { dst, src, len } => Cmd::Copy {
                dst: *dst,
                src: *src,
                len: *len,
            },
            Cmd::Fill { dst, len, value } => Cmd::Fill {
                dst: *dst,
                len: *len,
                value: *value,
            },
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
            } => Cmd::CopyTexture {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyBufferToTexture {
                src,
                len,
                row_pitch,
                slice_pitch,
                size,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => Cmd::CopyBufferToTexture {
                src: *src,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyTextureToBuffer {
                src,
                src_mip,
                src_slice,
                src_origin,
                size,
                dst,
                len,
                row_pitch,
                slice_pitch,
            } => Cmd::CopyTextureToBuffer {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: *dst,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            Cmd::Clear { color, depth, rects } => Cmd::Clear {
                color: color.clone(),
                depth: depth.clone(),
                rects: rects.clone(),
            },
            Cmd::ClearTexture { texture, value, rects } => Cmd::ClearTexture {
                texture: texture.clone(),
                value: *value,
                rects: rects.clone(),
            },
            Cmd::ClearBuffer { dst, len, pattern, words } => Cmd::ClearBuffer {
                dst: *dst,
                len: *len,
                pattern: *pattern,
                words: *words,
            },
            Cmd::Draw {
                pso,
                binding,
                topology,
                root,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
                rects,
            } => Cmd::Draw {
                pso: pso.clone(),
                binding: binding.clone(),
                topology: *topology,
                root: root.clone(),
                heaps: heaps.clone(),
                targets: targets.clone(),
                vertex: vertex.clone(),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
                rects: rects.clone(),
            },
        }
    }
}

/// The state a title sets between commands.
struct State<B: GraphicsBackend> {
    compute: Option<Arc<ComputePso<B>>>,
    graphics: Option<(Arc<B::RenderPipeline>, Topology)>,
    graphics_binding: Option<Arc<Binding>>,
    compute_root: Vec<Option<Root<B>>>,
    graphics_root: Vec<Option<Root<B>>>,
    heaps: Heaps<B>,
    targets: Targets<B>,
    vertex: BTreeMap<usize, u64>,
    index: Option<(u64, bool)>,
    /// The bound index buffer view's size in bytes (`u32::MAX` when not given).
    index_bytes: u32,
    draw: DrawState,
}

/// The vertex slot a described pipeline's rectangle-list translation reads each rectangle's index
/// from (`victory-shader`'s `lower::RectOut`, its `RECTINDEX` input), a stream of the host's,
/// [`RECT_INDEX`], stepped per instance (Metal steps it from the base instance, the draw's first
/// rectangle): 0 for the draw's first rectangle with [`zero_based_rect_ids`], else that rectangle.
/// The last slot Metal takes (its vertex buffer 30: the converter's vertex buffers start at 6); a
/// title stream at this slot is not read in such a draw.
pub const RECT_INDEX_SLOT: usize = 24;
/// The address a draw's vertex binding names the host's rectangle indices by (not a title
/// address): word n holds n. `RECT_INDEX - back` (`back` up to [`RECT_INDICES`]) names them
/// `back` rectangles earlier: word n holds `n - back`, so a draw whose base instance is its first
/// rectangle reads its rectangles from 0 ([`zero_based_rect_ids`]).
pub const RECT_INDEX: u64 = u64::MAX;
/// Rectangles [`RECT_INDEX`] numbers (4 MiB); a later one reads past it.
pub const RECT_INDICES: u32 = 1 << 20;

/// How many rectangles back a vertex binding's address names the host's rectangle indices
/// ([`RECT_INDEX`]), or `None` for a title address.
pub fn rect_index_back(address: u64) -> Option<u32> {
    let back = RECT_INDEX - address;
    (back <= u64::from(RECT_INDICES)).then_some(back as u32)
}

/// `VICTORY_VERTEX_ID_BASE` (default on; `0` restores the old ids): whether a direct rectangle-list
/// draw of a described pipeline gives its corners the console's vertex ids, from 0 whatever the
/// draw's first vertex (D3D's `SV_VertexID` and GFX10's v0: the console's fetch adds the base
/// vertex, s2, to v0 itself), rather than from the first vertex. docs/native-host.md, "Vertex and
/// instance ids".
pub fn zero_based_rect_ids() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VERTEX_ID_BASE").is_none_or(|v| v != "0"))
}

pub struct NativeList<B: GraphicsBackend> {
    pub(super) cmds: Vec<Cmd<B>>,
    state: State<B>,
    /// Some dispatch of `cmds` has a put-off pipeline ([`LaterCompute`]).
    later: bool,
    /// Whether a dispatch was recorded since the list (or segment) started or the title's last
    /// resource barrier: the next dispatch is then not ordered after the one before it.
    unbarred: bool,
    /// While a frame capture is asked for (`capture::armed`): the dispatches the host refused
    /// (no host pipeline), with what they were recorded with, for the capture to hold them.
    pub(super) refused: Vec<Refused<B>>,
}

/// A dispatch the host dropped for want of a host pipeline, as recorded (`NativeList::refused`):
/// before command `at` of the list, title pipeline object `key`, and its arguments.
pub struct Refused<B: GraphicsBackend> {
    pub at: usize,
    pub key: usize,
    pub root: Vec<Option<Root<B>>>,
    pub heaps: Heaps<B>,
    pub groups: [u32; 3],
    pub indirect: Option<u64>,
    pub count: Option<(u64, u32)>,
}

impl<B: GraphicsBackend> Clone for Refused<B> {
    fn clone(&self) -> Self {
        Refused { at: self.at, key: self.key, root: self.root.clone(), heaps: self.heaps.clone(), groups: self.groups, indirect: self.indirect, count: self.count }
    }
}

fn set<B: GraphicsBackend>(root: &mut Vec<Option<Root<B>>>, slot: usize, value: Root<B>) {
    if root.len() <= slot {
        root.resize_with(slot + 1, || None);
    }
    root[slot] = Some(value);
}

impl<B: GraphicsBackend> Default for NativeList<B> {
    fn default() -> Self {
        NativeList {
            cmds: Vec::new(),
            unbarred: false,
            state: State {
                compute: None,
                graphics: None,
                graphics_binding: None,
                compute_root: Vec::new(),
                graphics_root: Vec::new(),
                heaps: (None, None),
                targets: Targets {
                    color: Vec::new(),
                    depth: None,
                    none: true,
                },
                vertex: BTreeMap::new(),
                index: None,
                index_bytes: u32::MAX,
                draw: DrawState::default(),
            },
            later: false,
            refused: Vec::new(),
        }
    }
}

impl<B: GraphicsBackend> NativeList<B> {
    /// A dispatch of title pipeline `key` the host refused, with the root arguments and heaps
    /// set now: kept for a frame capture (only called while one is asked for).
    pub fn note_refused(&mut self, key: usize, groups: [u32; 3], indirect: Option<u64>, count: Option<(u64, u32)>) {
        self.refused.push(Refused {
            at: self.cmds.len(),
            key,
            root: self.state.compute_root.clone(),
            heaps: self.state.heaps.clone(),
            groups,
            indirect,
            count,
        });
    }

    /// The graphics root parameters and binding the next draw takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn graphics_args(&self) -> (&[Option<Root<B>>], Option<&Binding>) {
        (&self.state.graphics_root, self.state.graphics_binding.as_deref())
    }

    /// The compute root parameters the next dispatch takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_args(&self) -> &[Option<Root<B>>] {
        &self.state.compute_root
    }

    /// `Reset`: forget everything recorded and set.
    pub fn reset(&mut self) {
        *self = NativeList::default();
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    /// What was recorded so far as a list of its own, leaving this one empty with its state kept
    /// (the title goes on recording after a wait with the pipeline and root arguments it had set).
    pub fn cut(&mut self) -> NativeList<B> {
        // The next segment's first dispatch starts after what came before, as a list's does.
        self.unbarred = false;
        NativeList {
            cmds: std::mem::take(&mut self.cmds),
            later: std::mem::take(&mut self.later),
            refused: std::mem::take(&mut self.refused),
            ..NativeList::default()
        }
    }

    /// `ResourceBarrier`: the next dispatch runs after the work recorded before it.
    pub fn barrier(&mut self) {
        self.unbarred = false;
    }

    /// A copy of the recorded commands (a title may reset and re-record a list it submitted).
    pub fn snapshot(&self) -> NativeList<B> {
        NativeList {
            cmds: self.cmds.clone(),
            later: self.later,
            refused: self.refused.clone(),
            ..NativeList::default()
        }
    }

    /// The put-off pipelines of its dispatches not settled yet ([`LaterCompute`]).
    pub fn unsettled(&self) -> Vec<Arc<LaterCompute<B>>> {
        if !self.later {
            return Vec::new();
        }
        self.cmds
            .iter()
            .filter_map(|c| match c {
                Cmd::Dispatch { pso: ComputeRef::Later(l), .. } if !l.settled() => Some(l.clone()),
                _ => None,
            })
            .collect()
    }

    /// Whether every put-off pipeline of its dispatches is settled: the list may run.
    pub fn settled(&self) -> bool {
        !self.later
            || self.cmds.iter().all(|c| match c {
                Cmd::Dispatch { pso: ComputeRef::Later(l), .. } => l.settled(),
                _ => true,
            })
    }

    /// A write of `value`'s low `bytes` (little endian) at title address `at`, in order with the
    /// rest of the list on the GPU (bottom-of-pipe value writes): byte fills.
    pub fn write_value(&mut self, at: u64, value: u64, bytes: usize) {
        for (i, b) in value.to_le_bytes().iter().take(bytes).enumerate() {
            self.fill(at + i as u64, 1, *b);
        }
    }

    /// `SetDescriptorHeaps`.
    pub fn set_heaps(
        &mut self,
        resource: Option<&Arc<NativeHeap<B>>>,
        sampler: Option<&Arc<NativeHeap<B>>>,
    ) {
        self.state.heaps = (resource.cloned(), sampler.cloned());
    }

    pub fn set_compute_pipeline(&mut self, pso: &Arc<ComputePso<B>>) {
        self.state.compute = Some(pso.clone());
    }

    pub fn set_graphics_pipeline(&mut self, pso: &Arc<B::RenderPipeline>, topology: Topology) {
        self.state.graphics = Some((pso.clone(), topology));
        self.state.graphics_binding = None;
    }

    /// The argument layout of the graphics pipeline set last (a translated title shader's).
    pub fn set_graphics_binding(&mut self, binding: Option<Arc<Binding>>) {
        self.state.graphics_binding = binding;
    }

    /// `SetComputeRoot32BitConstants` (the whole parameter).
    pub fn set_compute_root_constants(&mut self, slot: usize, words: &[u32]) {
        set(
            &mut self.state.compute_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    /// `SetComputeRoot32BitConstant(s)` / `SetGraphicsRoot32BitConstant(s)` at `offset` words into
    /// the parameter: the words before it keep what was set (zero if nothing was).
    pub fn set_root_constants_at(&mut self, compute: bool, slot: usize, offset: usize, words: &[u32]) {
        let root = if compute {
            &mut self.state.compute_root
        } else {
            &mut self.state.graphics_root
        };
        let mut all = match root.get(slot) {
            Some(Some(Root::Constants(c))) => c.clone(),
            _ => Vec::new(),
        };
        if all.len() < offset + words.len() {
            all.resize(offset + words.len(), 0);
        }
        all[offset..offset + words.len()].copy_from_slice(words);
        set(root, slot, Root::Constants(all));
    }

    /// Whether root `slot` holds a descriptor table: setting it then drops that table's heap
    /// `Arc`, which only a caller under the host's lock may do (`glue::root_constants`).
    pub fn root_holds_table(&self, compute: bool, slot: usize) -> bool {
        let root = if compute { &self.state.compute_root } else { &self.state.graphics_root };
        matches!(root.get(slot), Some(Some(Root::Table(..))))
    }

    /// Points the descriptor table root `slot` holds at `handle` of the heap it already names,
    /// with no `Arc` cloned or dropped: `false` (nothing changed) if the slot holds no table or
    /// `handle` is outside that heap's title entries. The index is the one
    /// `NativeHost::heap_at` gives.
    pub fn retarget_root_table(&mut self, compute: bool, slot: usize, handle: u64) -> bool {
        let root = if compute { &mut self.state.compute_root } else { &mut self.state.graphics_root };
        let Some(Some(Root::Table(h, at))) = root.get_mut(slot) else {
            return false;
        };
        let step = super::host::NativeHost::<B>::step(h.kind);
        match handle.checked_sub(h.start).map(|d| (d / step) as usize) {
            Some(index) if index < h.count => {
                *at = index;
                true
            }
            _ => false,
        }
    }

    /// `SetComputeRootShaderResourceView` / `UnorderedAccessView` / `ConstantBufferView`.
    pub fn set_compute_root_view(&mut self, slot: usize, address: u64) {
        set(&mut self.state.compute_root, slot, Root::View(address));
    }

    /// `SetComputeRootDescriptorTable`.
    pub fn set_compute_root_table(&mut self, slot: usize, heap: &Arc<NativeHeap<B>>, index: usize) {
        set(
            &mut self.state.compute_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    pub fn set_graphics_root_constants(&mut self, slot: usize, words: &[u32]) {
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    pub fn set_graphics_root_view(&mut self, slot: usize, address: u64) {
        set(&mut self.state.graphics_root, slot, Root::View(address));
    }

    pub fn set_graphics_root_table(&mut self, slot: usize, heap: &Arc<NativeHeap<B>>, index: usize) {
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    /// `Dispatch`. Needs the compute pipeline set.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.dispatch_from([x as usize, y as usize, z as usize], [u32::MAX; 3], None, None)
    }

    /// `DispatchX` with thread counts, of a pipeline translated for them
    /// (`victory_shader::emit::Options::thread_counts`): whole groups, rounded up, whose threads
    /// past the counts start with EXEC off.
    pub fn dispatch_threads(&mut self, threads: [u32; 3]) -> Result<(), String> {
        let per = self.state.compute.as_ref().ok_or("dispatch without a compute pipeline")?.threads;
        let groups = std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d]));
        self.dispatch_from(groups, threads, None, None)
    }

    /// One dispatch of `ExecuteIndirect`: its group counts are the three words at title address
    /// `record`, read on the GPU.
    pub fn dispatch_indirect(&mut self, record: u64) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), None)
    }

    /// Record `index` of an `ExecuteIndirect` of dispatches with a count buffer at title address
    /// `count`: it runs only if `index` is below the count, read on the GPU when it runs.
    pub fn dispatch_indirect_counted(
        &mut self,
        record: u64,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), Some((count, index)))
    }

    /// A dispatch (of group counts, or one record of an `ExecuteIndirect`, as
    /// [`Self::dispatch`] and [`Self::dispatch_indirect_counted`] take them) of a pipeline that was
    /// put off: recorded with `later`, which the list waits for before it runs ([`LaterCompute`]).
    pub fn dispatch_later(
        &mut self,
        later: &Arc<LaterCompute<B>>,
        groups: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) {
        let groups = groups.map(|g| g as usize);
        if indirect.is_none() && groups.contains(&0) {
            return;
        }
        self.later = true;
        // Ordered after what came before it and before what comes after it, whatever the title's
        // barriers say (`VICTORY_CONCURRENT_DISPATCH`): what it is made of is not known yet.
        self.cmds.push(Cmd::Dispatch {
            pso: ComputeRef::Later(later.clone()),
            root: self.state.compute_root.clone(),
            heaps: self.state.heaps.clone(),
            groups,
            threads: [u32::MAX; 3],
            barrier: true,
            indirect,
            count,
        });
        self.unbarred = false;
    }

    fn dispatch_from(
        &mut self,
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let pso = ComputeRef::Ready(
            self.state
                .compute
                .clone()
                .ok_or("dispatch without a compute pipeline")?,
        );
        if indirect.is_none() && groups.contains(&0) {
            return Ok(());
        }
        let barrier = !std::mem::replace(&mut self.unbarred, true);
        self.cmds.push(Cmd::Dispatch {
            pso,
            root: self.state.compute_root.clone(),
            heaps: self.state.heaps.clone(),
            groups,
            threads,
            barrier,
            indirect,
            count,
        });
        Ok(())
    }

    /// `CopyBufferRegion` between title addresses. Runs on the GPU, in order with the rest.
    pub fn copy_buffer_region(&mut self, dst: u64, src: u64, len: usize) {
        if len > 0 {
            self.cmds.push(Cmd::Copy { dst, src, len });
        }
    }

    /// A byte fill of title memory (the console's `FillMemoryX`).
    pub fn fill(&mut self, dst: u64, len: usize, value: u8) {
        if len > 0 {
            self.cmds.push(Cmd::Fill { dst, len, value });
        }
    }

    /// Texture-to-texture region copy, ordered on the GPU with the rest of the list.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_region(
        &mut self,
        src: &Arc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: &Arc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyTexture {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Linear buffer footprint to texture region copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture(
        &mut self,
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: &Arc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyBufferToTexture {
            src,
            len,
            row_pitch,
            slice_pitch,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Texture region to linear buffer footprint copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer(
        &mut self,
        src: &Arc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyTextureToBuffer {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst,
            len,
            row_pitch,
            slice_pitch,
        });
    }

    /// `OMSetRenderTargets`.
    pub fn set_render_targets(&mut self, color: &[Arc<B::Texture>], depth: Option<&Arc<B::Texture>>) {
        self.state.targets = Targets {
            color: color.to_vec(),
            depth: depth.cloned(),
            none: color.is_empty() && depth.is_none(),
        };
    }

    /// The title bound targets the host did not make: the draws until the next
    /// `OMSetRenderTargets` are dropped, not drawn into no attachment.
    pub fn targets_unmade(&mut self) {
        self.state.targets.none = false;
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn color_targets(&self) -> &[Arc<B::Texture>] {
        &self.state.targets.color
    }

    /// `ClearRenderTargetView`. shortcut: each clear is a render pass of its own (load action
    /// clear); folding it into the following draws' pass saves one pass per clear.
    pub fn clear_render_target(&mut self, target: &Arc<B::Texture>, color: [f32; 4]) {
        self.cmds.push(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: None,
        });
    }

    pub fn clear_render_target_rects(
        &mut self,
        target: &Arc<B::Texture>,
        color: [f32; 4],
        rects: &[ClearRect],
    ) {
        self.cmds.push(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: Some(Arc::from(rects)),
        });
    }

    /// `ClearUnorderedAccessView*` of a texture: `texture` is a view of the one mip and the slices
    /// the title's view names, in the format `value` is written in; empty `rects` clear it whole.
    /// Off with `VICTORY_UAV_CLEARS=0` (the clear does nothing, as before).
    pub fn clear_unordered_texture(&mut self, texture: &Arc<B::Texture>, value: ClearValue, rects: &[ClearRect]) {
        if !uav_clears() {
            return;
        }
        self.cmds.push(Cmd::ClearTexture {
            texture: texture.clone(),
            value,
            rects: (!rects.is_empty()).then(|| Arc::from(rects)),
        });
    }

    /// `ClearUnorderedAccessView*` of a buffer: `len` bytes at title address `dst` set to the
    /// first `words` dwords of `pattern` repeated. A pattern of one repeated byte is a fill.
    /// Off with `VICTORY_UAV_CLEARS=0`.
    pub fn clear_unordered_buffer(&mut self, dst: u64, len: usize, pattern: [u32; 4], words: usize) {
        if !uav_clears() || len == 0 || words == 0 {
            return;
        }
        let bytes = pattern[0].to_le_bytes();
        if pattern[..words.min(4)].iter().all(|w| w.to_le_bytes().iter().all(|&b| b == bytes[0])) {
            return self.fill(dst, len, bytes[0]);
        }
        self.cmds.push(Cmd::ClearBuffer { dst, len, pattern, words });
    }

    pub fn clear_depth(&mut self, target: &Arc<B::Texture>, depth: f32) {
        self.clear_depth_stencil(target, Some(depth), None);
    }

    /// Clear only the requested planes; absent values preserve their contents.
    pub fn clear_depth_stencil(
        &mut self,
        target: &Arc<B::Texture>,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) {
        if depth.is_some() || stencil.is_some() {
            self.cmds.push(Cmd::Clear {
                color: None,
                depth: Some((target.clone(), depth, stencil)),
                rects: None,
            });
        }
    }

    /// `RSSetViewports` (the first viewport; the host draws into one).
    pub fn set_viewport(&mut self, viewport: Option<Viewport>) {
        self.state.draw.viewport = viewport;
    }

    /// `RSSetScissorRects` (the first rectangle): left, top, right, bottom.
    pub fn set_scissor(&mut self, rect: Option<[i32; 4]>) {
        self.state.draw.scissor = rect;
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, reference: u32) {
        self.state.draw.stencil_ref = reference;
    }

    /// `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.state.draw.blend_factor = factor;
    }

    /// `IASetVertexBuffers` for one slot: the title address of its data (the stride is the pipeline's).
    pub fn set_vertex_buffer(&mut self, slot: usize, address: u64) {
        if address == 0 {
            self.state.vertex.remove(&slot);
        } else {
            self.state.vertex.insert(slot, address);
        }
    }

    /// The address bound as vertex buffer `slot`, if any (for the target trace).
    pub fn vertex_buffer_address(&self, slot: usize) -> Option<u64> {
        self.state.vertex.get(&slot).copied()
    }

    pub fn set_index_buffer(&mut self, address: u64, wide: bool) {
        self.set_index_buffer_view(address, u32::MAX, wide);
    }

    /// `IASetIndexBuffer` with the view's size in bytes.
    pub fn set_index_buffer_view(&mut self, address: u64, size: u32, wide: bool) {
        self.state.index = Some((address, wide));
        self.state.index_bytes = size;
    }

    pub fn clear_index_buffer(&mut self) {
        self.state.index = None;
    }

    fn draw_call(&mut self, call: DrawCall) -> Result<(), String> {
        let empty = match call {
            DrawCall::Arrays { vertex_count, instance_count, .. } => {
                vertex_count == 0 || instance_count == 0
            }
            DrawCall::Indexed { index_count, instance_count, .. } => {
                index_count == 0 || instance_count == 0
            }
            DrawCall::Mesh { groups } => groups.contains(&0),
        };
        if empty {
            self.state
                .graphics
                .as_ref()
                .ok_or("draw without a graphics pipeline")?;
            return Ok(());
        }
        self.draw_from(call, None, None)
    }

    /// One draw of `ExecuteIndirect`: its counts are the record at title address `record`
    /// (`D3D12_DRAW_INDEXED_ARGUMENTS` when `indexed`, else `D3D12_DRAW_ARGUMENTS`), read on the GPU.
    pub fn draw_indirect(&mut self, record: u64, indexed: bool) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, None)
    }

    /// Record `index` of an `ExecuteIndirect` of draws with a count buffer at title address
    /// `count`: it draws only if `index` is below the count, read on the GPU when it runs.
    pub fn draw_indirect_counted(
        &mut self,
        record: u64,
        indexed: bool,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, Some((count, index)))
    }

    fn draw_indirect_from(
        &mut self,
        record: u64,
        indexed: bool,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let call = if indexed {
            DrawCall::Indexed {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
                wide: self
                    .state
                    .index
                    .ok_or("indexed draw without an index buffer")?
                    .1,
            }
        } else {
            DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        };
        self.draw_from(call, Some(record), count)
    }

    /// A direct rectangle-list draw (topology 17) under a pipeline whose vertex shader was
    /// translated with `Options::rect_list` (set with `Topology::TriangleStrip`): each rectangle is
    /// one instance of four vertices. Title instancing is not drawn (one instance, from any count
    /// but 0), and the first vertex picks the first rectangle. `rect_index`: the translation is a
    /// described pipeline's (`lower::RectOut` in `victory-shader`), which reads each rectangle's
    /// index from [`RECT_INDEX_SLOT`], stepped per instance from the first rectangle as the
    /// vertices are. [`RectList`] is the same for an indirect record, on the GPU.
    pub fn draw_rects(&mut self, vertices: u32, instances: u32, first_vertex: u32, rect_index: bool) -> Result<(), String> {
        let rects = if instances == 0 { 0 } else { vertices / 3 };
        let n = self.cmds.len();
        self.draw_instanced(4, rects, 0, first_vertex / 3)?;
        if rect_index && self.cmds.len() > n {
            // The base instance is the first rectangle: indices that many back read 0 there.
            let back = if zero_based_rect_ids() { (first_vertex / 3).min(RECT_INDICES) } else { 0 };
            self.bind_rect_index(back);
        }
        Ok(())
    }

    /// Gives the draw just recorded the host's rectangle indices at [`RECT_INDEX_SLOT`], `back`
    /// rectangles back ([`RECT_INDEX`]).
    fn bind_rect_index(&mut self, back: u32) {
        if let Some(Cmd::Draw { vertex, .. }) = self.cmds.last_mut() {
            vertex.retain(|v| v.0 != RECT_INDEX_SLOT);
            vertex.push((RECT_INDEX_SLOT, RECT_INDEX - u64::from(back)));
        }
    }

    /// One draw of an `ExecuteIndirect` of a rectangle list (topology 17) under a pipeline whose
    /// vertex shader was translated with `Options::rect_list` (set with `Topology::TriangleStrip`):
    /// the title's record at `record` (gated by `count` as [`Self::draw_indirect_counted`]) is
    /// rewritten on the GPU into the host's, `(4, vertex_count / 3, 0, start_vertex / 3)`, what
    /// the direct draw of the same counts draws ([`RectList`]). An indexed record has its vertices
    /// gathered through the bound index buffer; `strides` are the bound slots' vertex strides.
    /// `rect_index`: as for [`Self::draw_rects`].
    pub fn draw_rects_indirect(
        &mut self,
        record: u64,
        indexed: bool,
        count: Option<(u64, u32)>,
        strides: &[u32],
        rect_index: bool,
    ) -> Result<(), String> {
        let mut rects = RectList { max_indices: 0, view_indices: 0, strides: [0; 32] };
        let call = if indexed {
            let (address, wide) = self.state.index.ok_or("indexed draw without an index buffer")?;
            let width = if wide { 4 } else { 2 };
            if !address.is_multiple_of(2) {
                return Err(format!("an index buffer at {address:#x} is not aligned"));
            }
            for &slot in self.state.vertex.keys() {
                let stride = strides.get(slot).copied().unwrap_or(0);
                if slot >= 32 || !stride.is_multiple_of(4) || stride > 2048 || !self.state.vertex[&slot].is_multiple_of(4) {
                    return Err(format!("vertex stream {slot} (stride {stride}) cannot be gathered in words"));
                }
                rects.strides[slot] = stride as u16;
            }
            rects.view_indices = self.state.index_bytes / width;
            rects.max_indices = (rects.view_indices / 3 * 3).min(MAX_RECT_INDICES);
            if rects.view_indices > MAX_RECT_INDICES {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        view_indices = rects.view_indices,
                        cap = MAX_RECT_INDICES,
                        "an indirect indexed rectangle list may draw only its first rectangles"
                    )
                });
            }
            DrawCall::Indexed {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
                wide,
            }
        } else {
            DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        };
        self.draw_from(call, Some(record), count)?;
        if let Some(Cmd::Draw { rects: r, .. }) = self.cmds.last_mut() {
            *r = Some(Box::new(rects));
        }
        if rect_index {
            // shortcut: the record's first rectangle is on the GPU, so a non-indexed record's
            // corners read ids from its first vertex (a gathered indexed one's base instance is 0).
            self.bind_rect_index(0);
        }
        Ok(())
    }

    fn draw_from(
        &mut self,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let (pso, topology) = self
            .state
            .graphics
            .clone()
            .ok_or("draw without a graphics pipeline")?;
        self.cmds.push(Cmd::Draw {
            pso,
            binding: self.state.graphics_binding.clone(),
            topology,
            root: self.state.graphics_root.clone(),
            heaps: self.state.heaps.clone(),
            targets: self.state.targets.clone(),
            vertex: self.state.vertex.iter().map(|(&slot, &addr)| (slot, addr)).collect(),
            index: self.state.index,
            state: self.state.draw,
            call,
            indirect,
            count,
            rects: None,
        });
        Ok(())
    }

    pub fn draw_instanced(
        &mut self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<(), String> {
        self.draw_call(DrawCall::Arrays {
            vertex_count: vertices,
            instance_count: instances,
            first_vertex,
            first_instance,
        })
    }

    /// `DispatchMesh` of a mesh pipeline.
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.draw_call(DrawCall::Mesh { groups: [x, y, z] })
    }

    /// One `DispatchMesh` of `ExecuteIndirect`: its group counts are the record at title address
    /// `record`, read on the GPU; with `count`, only if the record's index is below the count.
    pub fn dispatch_mesh_indirect(&mut self, record: u64, count: Option<(u64, u32)>) -> Result<(), String> {
        self.draw_from(DrawCall::Mesh { groups: [0; 3] }, Some(record), count)
    }

    pub fn draw_indexed_instanced(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Result<(), String> {
        let wide = self
            .state
            .index
            .ok_or("indexed draw without an index buffer")?
            .1;
        self.draw_call(DrawCall::Indexed {
            index_count: indices,
            instance_count: instances,
            first_index,
            base_vertex,
            first_instance,
            wide,
        })
    }
}

#[cfg(test)]
mod translated_tests {
    use super::*;

    /// One mutex or sharded, the map answers the same: a record's translation by record, its buffer's
    /// generation updated in place.
    #[test]
    fn a_split_translated_map_answers_as_the_single_one_does() {
        for split in [false, true] {
            let m = TranslatedMap::new(split);
            for i in 0..500u32 {
                let mut r = [0u8; 12];
                r[..4].copy_from_slice(&i.to_le_bytes());
                r[8] = (i % 7) as u8;
                let buffer = (i % 2 == 0).then_some(TranslatedBuffer { pool_gen: 1, addr: 0, size: 0, buf: 0, ptr: 0 });
                m.insert(r, Translated { src: i as usize, res_gen: 3, resource: None, stride: 4, address: [0; 4], buffer });
            }
            for i in 0..500u32 {
                let mut r = [0u8; 12];
                r[..4].copy_from_slice(&i.to_le_bytes());
                r[8] = (i % 7) as u8;
                assert_eq!(m.get(&r).map(|t| t.src), Some(i as usize), "split {split}");
                m.set_pool_gen(&r, 9);
                assert_eq!(m.get(&r).unwrap().buffer.map(|b| b.pool_gen), (i % 2 == 0).then_some(9));
            }
            assert!(m.get(&[255; 12]).is_none());
        }
    }
}
