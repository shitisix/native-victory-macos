//! `VICTORY_PROFILE=1`: where each frame's time goes and who waits on whom.
//!
//! Host code marks spans with a [`Col`] (the existing `section!` sites are mapped by name,
//! [`col_of_section`]); each thread keeps its own self-time per column (a nested span takes its
//! time off its parent's), its own counts of Metal calls, and the wait it is in now. The title's
//! present calls [`mark_frame`]; a writer thread (`writer.rs`) turns the totals between two marks
//! into one TSV row, with the threads' CPU time by class, the GPU time from command buffer
//! completions ([`gpu_ran`]) and the GPU's memory, and keeps a summary file up to date. Spans also
//! go to `os_signpost` (subsystem `victory`) for Instruments, and a watchdog logs waits longer
//! than `VICTORY_PROFILE_WAIT_MS` (default 200).
//!
//! Off, every entry point is one load and one branch.

pub mod chain;
mod signpost;
mod watchdog;
mod writer;
#[cfg(target_os = "macos")]
mod gpu_mem;
#[cfg(test)]
mod tests;

pub use signpost::Category;
pub use writer::{Summary, summarize};

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

// --- The switch.

static STATE: AtomicU8 = AtomicU8::new(0);

#[inline]
pub fn enabled() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => read_env(),
    }
}

#[cold]
fn read_env() -> bool {
    let on = std::env::var_os("VICTORY_PROFILE").is_some_and(|v| !v.is_empty() && v != "0");
    let _ = STATE.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
    let on = STATE.load(Relaxed) == 2;
    if on {
        writer::start();
        watchdog::start();
    }
    on
}

/// Tests: on without the writer and the watchdog.
#[cfg(test)]
pub(crate) fn set_enabled_quiet(on: bool) {
    STATE.store(if on { 2 } else { 1 }, Relaxed);
}

// --- The clock: ns on the clock of `GPUStartTime` (`mach_absolute_time`).

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut [u32; 2]) -> i32;
}

#[inline]
pub fn now_ns() -> u64 {
    #[cfg(target_os = "macos")]
    {
        static RATE: AtomicU64 = AtomicU64::new(0);
        let mut r = RATE.load(Relaxed);
        if r == 0 {
            let mut tb = [0u32; 2];
            // SAFETY: an out-pointer to two u32s.
            unsafe { mach_timebase_info(&mut tb) };
            r = (u64::from(tb[0].max(1)) << 32) | u64::from(tb[1].max(1));
            RATE.store(r, Relaxed);
        }
        let (numer, denom) = (r >> 32, r & 0xffff_ffff);
        // SAFETY: no preconditions.
        let t = unsafe { mach_absolute_time() };
        if numer == denom { t } else { (u128::from(t) * u128::from(numer) / u128::from(denom)) as u64 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
    }
}

// --- Columns.

macro_rules! cols {
    ($($v:ident = $name:literal, $cat:ident, $wait:literal;)*) => {
        /// What a span's time is. The TSV column is `<name>_ms`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum Col { $($v,)* }
        pub const COLS: usize = [$(Col::$v),*].len();
        impl Col {
            pub const ALL: [Col; COLS] = [$(Col::$v),*];
            pub fn name(self) -> &'static str { match self { $(Col::$v => $name,)* } }
            pub fn category(self) -> Category { match self { $(Col::$v => Category::$cat,)* } }
            /// Counted whole, the spans nested in it included (a call of the title's).
            pub fn whole(self) -> bool { matches!(self, Col::SubmitCall | Col::PresentCall) }
            /// Blocked time (the watchdog watches it).
            pub fn waits(self) -> bool { match self { $(Col::$v => $wait,)* } }
        }
    };
}

cols! {
    Encode = "encode", Encode, false;
    Prep = "prep", Encode, false;
    Textures = "textures", Encode, false;
    TexDetile = "tex_detile", Encode, false;
    TexProbe = "tex_probe", Encode, false;
    DeviceMirror = "device_mirror", Encode, false;
    SubmitHost = "submit_host", Submit, false;
    Indirect = "indirect", Encode, false;
    Timer = "timer", Submit, false;
    Pipeline = "pipeline_compile", Encode, false;
    SubmitCall = "submit_call", Submit, false;
    PresentCall = "present_call", Frame, false;
    LockWait = "lock_wait", Wait, true;
    GpuWait = "title_gpu_wait", Wait, true;
    TitleWait = "title_event_wait", Wait, true;
    TitleLock = "title_lock_wait", Wait, true;
    TitleSleep = "title_sleep", Wait, true;
    HostWait = "title_host_wait", Wait, true;
    HostIdle = "host_idle", Wait, true;
    PoolWait = "pool_wait", Wait, true;
    HeldWait = "held_wait", Wait, false;
    Drawable = "drawable_wait", Wait, true;
}

/// The column of an existing profile section (`section!` / `section_duration!` names).
pub fn col_of_section(name: &str) -> Option<Col> {
    let n = name.strip_prefix("section ").unwrap_or(name);
    let starts = |p: &str| n.starts_with(p);
    Some(if starts("submit.encode") || n == "submit.commit" || n == "submit.residency.heaps" {
        Col::Encode
    } else if n == "mirror.queued" {
        Col::DeviceMirror
    } else if starts("submit.prep") || starts("mirror.") {
        Col::Prep
    } else if n == "submit.texture.detile" {
        Col::TexDetile
    } else if starts("submit.texture.probe") {
        Col::TexProbe
    } else if starts("submit.texture") {
        Col::Textures
    } else if starts("submit.") || n == "reset.queued" {
        Col::SubmitHost
    } else if starts("indirect.") {
        Col::Indirect
    } else if starts("timer.") {
        Col::Timer
    } else if n == "pipeline.make" {
        Col::Pipeline
    } else if n == "fence.wait" || n == "wait.fence_event" {
        Col::GpuWait
    } else if starts("wait.") {
        Col::TitleWait
    } else if starts("held.") {
        Col::HeldWait
    } else {
        return None;
    })
}

macro_rules! calls {
    ($($v:ident = $name:literal;)*) => {
        /// Metal API calls counted per frame.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum Call { $($v,)* }
        pub const CALLS: usize = [$(Call::$v),*].len();
        impl Call {
            pub const ALL: [Call; CALLS] = [$(Call::$v),*];
            pub fn name(self) -> &'static str { match self { $(Call::$v => $name,)* } }
        }
    };
}

calls! {
    SetBuffer = "set_buffer";
    SetTexture = "set_texture";
    SetBytes = "set_bytes";
    SetSampler = "set_sampler";
    UseResource = "use_resource";
    Draw = "draw";
    Dispatch = "dispatch";
    Encoder = "encoder";
    EndEncoding = "end_encoding";
    SetPipeline = "set_pipeline";
    Barrier = "barrier";
    ArgWrite = "arg_write";
    Commit = "commit";
    DescOurs = "desc_ours";
    DescMoved = "desc_moved";
    DescEmpty = "desc_empty";
    DescForeign = "desc_foreign";
    ListsExecuted = "lists_executed";
    ListsEmpty = "lists_empty";
    ListCommands = "list_commands";
    TexFromDs = "tex_from_ds";
    TexFromCpu = "tex_from_cpu";
}

// --- Named locks: a small registry, by name.

pub const MAX_LOCKS: usize = 32;
static LOCK_NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The index of a lock's name (registered at first use; the last slot takes the overflow).
pub fn lock_index(name: &'static str) -> usize {
    let mut names = LOCK_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = names.iter().position(|n| *n == name) {
        return i;
    }
    if names.len() < MAX_LOCKS {
        names.push(name);
        names.len() - 1
    } else {
        MAX_LOCKS - 1
    }
}

/// The index of the lock named by a type (`Shared<T>`): the type's paths stripped, cut at 70
/// characters; cached per thread by the type name's address.
pub fn lock_index_of_type(full: &'static str) -> usize {
    thread_local! {
        static NEAR: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = full.as_ptr() as usize;
    if let Ok(Some(i)) = NEAR.try_with(|n| n.borrow().iter().find(|e| e.0 == key).map(|e| e.1)) {
        return i;
    }
    let mut short = String::new();
    let mut word = String::new();
    for c in full.chars() {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
        } else if c == ':' {
            word.clear();
        } else {
            short.push_str(&word);
            word.clear();
            short.push(c);
        }
    }
    short.push_str(&word);
    short.retain(|c| c != ' ');
    short.truncate(70);
    let i = {
        let mut names = LOCK_NAMES.lock().unwrap_or_else(|e| e.into_inner());
        match names.iter().position(|n| *n == short) {
            Some(i) => i,
            None if names.len() < MAX_LOCKS => {
                names.push(Box::leak(short.into_boxed_str()));
                names.len() - 1
            }
            None => MAX_LOCKS - 1,
        }
    };
    let _ = NEAR.try_with(|n| n.borrow_mut().push((key, i)));
    i
}

pub fn lock_names() -> Vec<&'static str> {
    LOCK_NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Who holds each named lock now (thread id, 0: nobody or unknown) and where it took it.
pub(crate) struct Holder {
    pub tid: AtomicU64,
    pub at: AtomicUsize,
}
pub(crate) static HOLDERS: [Holder; MAX_LOCKS] = [const { Holder { tid: AtomicU64::new(0), at: AtomicUsize::new(0) } }; MAX_LOCKS];

/// Records that this thread now holds lock `index`, taken at `at` (a `&'static Location`).
#[inline]
pub fn held(index: usize, at: &'static std::panic::Location<'static>) -> u64 {
    let h = &HOLDERS[index.min(MAX_LOCKS - 1)];
    h.tid.store(local(|l| l.table.tid).unwrap_or(0), Relaxed);
    h.at.store(std::ptr::from_ref(at) as usize, Relaxed);
    now_ns()
}

/// This thread let go of lock `index`, held since `since` ([`held`]'s value).
#[inline]
pub fn released(index: usize, since: u64) {
    let i = index.min(MAX_LOCKS - 1);
    let at = HOLDERS[i].at.load(Relaxed);
    HOLDERS[i].tid.store(0, Relaxed);
    let ns = now_ns().saturating_sub(since);
    let _ = local(|l| {
        bump(&l.table.held[i], ns);
        let mut m = l.table.sites.lock().unwrap_or_else(|e| e.into_inner());
        let e = m.entry((1, i as u32, 0, at)).or_default();
        e.0 += ns;
        e.1 += 1;
    });
}

// --- Per-thread tables.

/// What one thread did, totals since it started; only the thread writes them.
pub(crate) struct Table {
    pub tid: u64,
    pub title: bool,
    pub cols: [AtomicU64; COLS],
    pub calls: [AtomicU64; CALLS],
    pub locks: [AtomicU64; MAX_LOCKS],
    /// Time holding each named lock.
    pub held: [AtomicU64; MAX_LOCKS],
    /// Per lock, written by the thread and read by the writer: waits by (lock, holder thread, holder
    /// site) and holds by (lock, site), in ns and count (`lock-table.tsv`).
    pub sites: Mutex<std::collections::HashMap<(u8, u32, u64, usize), (u64, u64)>>,
    /// The wait in progress: its start (ns, 0: none), column, lock (or `u32::MAX`), detail.
    pub wait_since: AtomicU64,
    pub wait_col: AtomicU8,
    pub wait_lock: AtomicU32,
    pub wait_detail: AtomicU64,
    /// The title's return address (rva) of the host call this thread is in, at the wait.
    pub wait_rva: AtomicU64,
    /// The word that names the owner of what is waited for (a critical section's thread id).
    pub wait_owner: AtomicUsize,
    pub ended: AtomicBool,
}

pub(crate) static TABLES: Mutex<Vec<Arc<Table>>> = Mutex::new(Vec::new());

const MAX_DEPTH: usize = 32;

#[derive(Clone, Copy)]
struct Frame {
    col: u8,
    start: u64,
    child: u64,
    signpost: bool,
    /// A wait's object (handle, address, or `LOCK_OBJ | lock index`) and who held it at the start.
    obj: u64,
    holder: u64,
    /// The site (`&Location`) the holder took the lock at, for a named-lock wait.
    holder_at: usize,
}

struct Local {
    table: Arc<Table>,
    depth: usize,
    stack: [Frame; MAX_DEPTH],
}

impl Drop for Local {
    fn drop(&mut self) {
        self.table.ended.store(true, Relaxed);
    }
}

thread_local! {
    static LOCAL: UnsafeCell<Option<Local>> = const { UnsafeCell::new(None) };
}

fn thread_id() -> u64 {
    #[cfg(any(windows, target_os = "macos"))]
    {
        u64::from(crate::thread::current_id())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        0
    }
}

fn is_title_thread(tid: u64) -> bool {
    #[cfg(any(windows, target_os = "macos"))]
    {
        crate::thread::all_labels().iter().any(|(id, _)| u64::from(*id) == tid)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = tid;
        false
    }
}

#[inline]
fn local<R>(f: impl FnOnce(&mut Local) -> R) -> Option<R> {
    LOCAL
        .try_with(|l| {
            // SAFETY: this thread's own state; nothing called here re-enters it.
            let l = unsafe { &mut *l.get() };
            let l = l.get_or_insert_with(|| {
                let tid = thread_id();
                let table = Arc::new(Table {
                    tid,
                    title: is_title_thread(tid),
                    cols: [const { AtomicU64::new(0) }; COLS],
                    calls: [const { AtomicU64::new(0) }; CALLS],
                    locks: [const { AtomicU64::new(0) }; MAX_LOCKS],
                    held: [const { AtomicU64::new(0) }; MAX_LOCKS],
                    sites: Mutex::new(Default::default()),
                    wait_since: AtomicU64::new(0),
                    wait_col: AtomicU8::new(0),
                    wait_lock: AtomicU32::new(u32::MAX),
                    wait_detail: AtomicU64::new(0),
                    wait_rva: AtomicU64::new(0),
                    wait_owner: AtomicUsize::new(0),
                    ended: AtomicBool::new(false),
                });
                TABLES.lock().unwrap_or_else(|e| e.into_inner()).push(table.clone());
                Local { table, depth: 0, stack: [Frame { col: 0, start: 0, child: 0, signpost: false, obj: 0, holder: 0, holder_at: 0 }; MAX_DEPTH] }
            });
            f(l)
        })
        .ok()
}

#[inline]
fn bump(a: &AtomicU64, d: u64) {
    a.store(a.load(Relaxed).wrapping_add(d), Relaxed);
}

/// Starts a span of `col` on this thread; the token for [`exit`] (0: not recorded).
#[inline]
pub fn enter(col: Col) -> u32 {
    if !enabled() {
        return 0;
    }
    enter_on(col, u32::MAX, 0, 0)
}

fn enter_on(col: Col, lock: u32, detail: u64, owner: usize) -> u32 {
    local(|l| {
        let depth = l.depth;
        l.depth += 1;
        if depth >= MAX_DEPTH {
            return depth as u32 + 1;
        }
        let now = now_ns();
        // A signpost for the outermost span of a column only: nested sections of one column are
        // thousands a frame.
        let signpost = depth == 0 || l.stack[depth - 1].col != col as u8;
        if signpost {
            signpost::begin(col, l.table.tid, depth);
        }
        let mut holder_at = 0;
        let (obj, holder) = if !col.waits() {
            (0, 0)
        } else if lock != u32::MAX {
            let h = &HOLDERS[(lock as usize).min(MAX_LOCKS - 1)];
            holder_at = h.at.load(Relaxed);
            (chain::LOCK_OBJ | u64::from(lock), h.tid.load(Relaxed))
        } else if owner != 0 {
            // SAFETY: the owner word of what is waited for, alive during the wait.
            (detail, unsafe { &*(owner as *const AtomicU64) }.load(Relaxed))
        } else {
            (detail, 0)
        };
        l.stack[depth] = Frame { col: col as u8, start: now, child: 0, signpost, obj, holder, holder_at };
        if col.waits() && l.table.wait_since.load(Relaxed) == 0 {
            let t = &l.table;
            t.wait_col.store(col as u8, Relaxed);
            t.wait_lock.store(lock, Relaxed);
            t.wait_detail.store(detail, Relaxed);
            t.wait_owner.store(owner, Relaxed);
            t.wait_rva.store(title_caller() as u64, Relaxed);
            t.wait_since.store(now, Relaxed);
        }
        depth as u32 + 1
    })
    .unwrap_or(0)
}

/// Ends the span [`enter`] returned `token` for.
#[inline]
pub fn exit(token: u32) {
    if token != 0 {
        exit_on(token, None);
    }
}

fn exit_on(token: u32, lock: Option<usize>) {
    let _ = local(|l| {
        let depth = (token - 1) as usize;
        if l.depth <= depth {
            return;
        }
        l.depth = depth;
        if depth >= MAX_DEPTH {
            return;
        }
        let f = l.stack[depth];
        let now = now_ns();
        let total = now.saturating_sub(f.start);
        if depth > 0 {
            l.stack[depth - 1].child += total;
        }
        let col = Col::ALL[f.col as usize];
        let own = if col.whole() { total } else { total.saturating_sub(f.child) };
        bump(&l.table.cols[f.col as usize], own);
        if let Some(i) = lock {
            bump(&l.table.locks[i.min(MAX_LOCKS - 1)], total);
            let mut m = l.table.sites.lock().unwrap_or_else(|e| e.into_inner());
            let e = m.entry((0, i.min(MAX_LOCKS - 1) as u32, f.holder, f.holder_at)).or_default();
            e.0 += total;
            e.1 += 1;
        }
        if f.signpost {
            signpost::end(col, l.table.tid, depth);
        }
        if col.waits() && l.table.wait_since.load(Relaxed) == f.start {
            l.table.wait_since.store(0, Relaxed);
            chain::waited(l.table.tid, col, f.obj, total, f.holder);
            watchdog::ended(&l.table, col, f.start, total);
        }
    });
}

/// A span of `col` to the end of the scope.
pub struct Span(u32, u32);

impl Span {
    #[inline]
    pub const fn none() -> Span {
        Span(0, u32::MAX)
    }

    #[inline]
    pub fn new(col: Col) -> Span {
        Span(enter(col), u32::MAX)
    }

    /// A wait, with a detail the watchdog prints (a handle, an address).
    #[inline]
    pub fn wait(col: Col, detail: u64) -> Span {
        if !enabled() {
            return Span(0, u32::MAX);
        }
        Span(enter_on(col, u32::MAX, detail, 0), u32::MAX)
    }

    /// A wait for something whose owner's thread id is in `owner` (read by the watchdog while
    /// the wait lasts).
    #[inline]
    pub fn wait_owned(col: Col, detail: u64, owner: &AtomicU64) -> Span {
        if !enabled() {
            return Span(0, u32::MAX);
        }
        Span(enter_on(col, u32::MAX, detail, std::ptr::from_ref(owner) as usize), u32::MAX)
    }

    /// A wait for named lock `index` ([`lock_index`]).
    #[inline]
    pub fn lock_wait(index: usize) -> Span {
        if !enabled() {
            return Span(0, u32::MAX);
        }
        Span(enter_on(Col::LockWait, index as u32, 0, 0), index as u32)
    }
}

impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if self.0 != 0 {
            exit_on(self.0, (self.1 != u32::MAX).then_some(self.1 as usize));
        }
    }
}

/// Adds `ns` to `col` on this thread, outside the nesting (a span measured elsewhere).
#[inline]
pub fn add(col: Col, ns: u64) {
    if enabled() {
        let _ = local(|l| bump(&l.table.cols[col as usize], ns));
    }
}

/// Counts one Metal call.
#[inline]
pub fn count(call: Call) {
    if enabled() {
        let _ = local(|l| bump(&l.table.calls[call as usize], 1));
    }
}

#[inline]
pub fn count_n(call: Call, n: u64) {
    if enabled() {
        let _ = local(|l| bump(&l.table.calls[call as usize], n));
    }
}

// --- Who the threads are.

/// The thread that presents (the title's render thread), and the threads that submit.
pub(crate) static PRESENTER: AtomicU64 = AtomicU64::new(0);
pub(crate) static SUBMITTERS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The calling thread submitted work (`ExecuteCommandLists`).
#[inline]
pub fn submitter() {
    if !enabled() {
        return;
    }
    let Some(tid) = local(|l| l.table.tid) else { return };
    if SUBMITTERS.iter().any(|s| s.load(Relaxed) == tid) {
        return;
    }
    for s in &SUBMITTERS {
        if s.compare_exchange(0, tid, Relaxed, Relaxed).is_ok() {
            return;
        }
    }
}

/// The title presented a frame: the end of one row.
#[inline]
pub fn mark_frame() {
    if !enabled() {
        return;
    }
    let tid = local(|l| l.table.tid).unwrap_or(0);
    PRESENTER.store(tid, Relaxed);
    let now = now_ns();
    signpost::frame(now);
    writer::mark(now);
}

/// The title's world began (its first frame with many draws): the summary covers the frames from
/// here on (after `VICTORY_PROFILE_SKIP` more), and `VICTORY_PROFILE_WORLD_SECONDS=<s>` ends the
/// process that long after it.
pub fn world_started() {
    if enabled() {
        writer::world(now_ns());
    }
}

/// A command buffer ran on the GPU from `start` to `end` (seconds, `GPUStartTime`'s clock).
#[inline]
pub fn gpu_ran(start: f64, end: f64) {
    if enabled() && end > start {
        writer::gpu((start * 1e9) as u64, (end * 1e9) as u64);
    }
}

/// A command buffer was committed (`serial`) / completed: the `gpu` signpost between.
#[inline]
pub fn gpu_committed(serial: u64) {
    if enabled() {
        signpost::gpu_begin(serial);
    }
}

#[inline]
pub fn gpu_completed(serial: u64) {
    if enabled() {
        signpost::gpu_end(serial);
    }
}

// --- Hooks the other crates set.

static TITLE_CALLER: AtomicUsize = AtomicUsize::new(0);
static GPU_ALLOCATED: AtomicUsize = AtomicUsize::new(0);

/// `f()`: the rva of the title code that called the host on this thread (0: not a title call).
pub fn set_title_caller(f: fn() -> usize) {
    TITLE_CALLER.store(f as usize, Relaxed);
}

fn title_caller() -> usize {
    match TITLE_CALLER.load(Relaxed) {
        0 => 0,
        // SAFETY: only `set_title_caller` stores here, a `fn() -> usize`.
        f => unsafe { std::mem::transmute::<usize, fn() -> usize>(f)() },
    }
}

/// `f()`: the bytes the Metal device has allocated (`currentAllocatedSize`).
pub fn set_gpu_allocated(f: fn() -> u64) {
    GPU_ALLOCATED.store(f as usize, Relaxed);
}

pub(crate) fn gpu_allocated() -> u64 {
    match GPU_ALLOCATED.load(Relaxed) {
        0 => 0,
        // SAFETY: only `set_gpu_allocated` stores here, a `fn() -> u64`.
        f => unsafe { std::mem::transmute::<usize, fn() -> u64>(f)() },
    }
}

static REPORT: AtomicUsize = AtomicUsize::new(0);

/// `f()`: more lines for the summary file (the GPU crate's address-space report).
pub fn set_report(f: fn() -> String) {
    REPORT.store(f as usize, Relaxed);
}

pub(crate) fn report() -> String {
    match REPORT.load(Relaxed) {
        0 => String::new(),
        // SAFETY: only `set_report` stores here, a `fn() -> String`.
        f => unsafe { std::mem::transmute::<usize, fn() -> String>(f)() },
    }
}

/// Writes the summary now (the process is ending).
pub fn finish() {
    if enabled() {
        writer::finish();
    }
}
