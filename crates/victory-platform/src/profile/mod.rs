//! `VICTORY_PROFILE_CALLS=1`: where a thread's time goes when it calls the host.
//!
//! Title threads run the title's code (translated by Rosetta) and, inside every import and every
//! method of a bridged object, host code. The bridge (`victory-loader`'s `bridge.rs`) calls
//! [`enter`] after it switches to the host's GS and [`exit`] before it switches back, so every
//! title-to-host call that goes through a traced stub is counted here; host code marks the places
//! where it blocks ([`Scope`] with a [`Kind::Wait`] site) and its big locks ([`lock_timed`]).
//!
//! Per thread, per call site (an import, an object's method slot, a lock's call site), the
//! counts and times live in a table only that thread writes (plain loads and stores of atomics,
//! no read-modify-write), read once a second by the statistics sampler ([`take`], then
//! [`report`]). Calls nest: a host function that calls title code that calls the host again, or
//! that waits, has its children's time taken off its own ("self") time, so a wait is never
//! counted as work and nothing is counted twice.
//!
//! Time is the CPU's cycle counter (`rdtsc`, which Rosetta answers from the system counter;
//! `cntvct_el0` natively), calibrated against the wall clock by the reader: wall time, not CPU
//! time. Reading a thread's CPU time per call (`CLOCK_THREAD_CPUTIME_ID`) is a system call, far
//! too dear at a million calls a second (see the benchmark in `tests.rs`); the sampler takes each
//! thread's CPU time once a second instead, and the title's own share is what is left of it.
//!
//! Off (the default), [`enter`] is one load and one predictable branch, and the bridge's stubs
//! are not even traced (the bridge checks the switch when it makes them). On, every call is timed;
//! `VICTORY_PROFILE_CALLS_EVERY=<k>` times one call in `k` per site (and every call nested in a
//! timed one) and counts all, and the report scales the times by calls over timed calls.

mod lock;
mod report;
pub mod symbols;
#[cfg(test)]
mod tests;

pub use lock::{TimedGuard, lock_timed};
pub use report::{FnRow, LockRow, Options, Report, SECTION, SectionRow, ThreadInput, ThreadReport, build};

/// A named section of host code, timed to the end of the scope that keeps the value:
/// `let _s = victory_platform::section!("submit.encode.render");` (or `section!("name", Wait)`
/// for a span that blocks). A section is an ordinary [`Site`] whose name starts with
/// [`SECTION`]: nested in a host call (or in another section) it takes its time off the parent's
/// own time, so every section reports self time, and the report sums each section over every
/// thread into a `profile_section` line. Off, one branch and no clock read.
#[macro_export]
macro_rules! section {
    ($name:literal) => {
        $crate::section!($name, Work)
    };
    ($name:literal, $kind:ident) => {{
        static SITE: $crate::profile::Site = $crate::profile::Site::new(concat!("section ", $name), $crate::profile::Kind::$kind);
        $crate::profile::Scope::new(&SITE)
    }};
}

/// One call of a named section, `ticks` long, measured elsewhere ([`span`]): reported as
/// `profile_section` like [`section!`].
#[macro_export]
macro_rules! section_span {
    ($name:literal, $ticks:expr) => {{
        static SITE: $crate::profile::Site = $crate::profile::Site::new(concat!("section ", $name), $crate::profile::Kind::Work);
        $crate::profile::span(&SITE, $ticks)
    }};
}

/// As [`section_span!`], with a `Duration` ([`span_duration`]).
#[macro_export]
macro_rules! section_duration {
    ($name:literal, $d:expr) => {{
        static SITE: $crate::profile::Site = $crate::profile::Site::new(concat!("section ", $name), $crate::profile::Kind::Work);
        $crate::profile::span_duration(&SITE, $d)
    }};
}

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// What time at a site is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Host work on the calling thread.
    #[default]
    Work,
    /// Blocked: a wait, a sleep, a condition variable, a fence.
    Wait,
    /// Blocked getting one of the host's own locks.
    LockWait,
    /// Holding one of the host's locks: not part of the nesting (it overlaps the work), reported
    /// with the lock's waits.
    LockHeld,
}

impl Kind {
    fn bits(self) -> u32 {
        (self as u32) << KIND_SHIFT
    }

    /// Whether time here is blocked time (not work).
    pub fn waits(self) -> bool {
        matches!(self, Kind::Wait | Kind::LockWait)
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Work => "work",
            Kind::Wait => "wait",
            Kind::LockWait => "lock_wait",
            Kind::LockHeld => "lock_held",
        }
    }
}

/// A site id: its index in the registry, its kind in the top two bits; 0 is no site.
const KIND_SHIFT: u32 = 30;
const INDEX_MASK: u32 = (1 << KIND_SHIFT) - 1;
const CHUNK: usize = 256;
const CHUNKS: usize = 64;
/// Sites past this many are not recorded (imports and method slots come to a few thousand).
pub const MAX_SITES: usize = CHUNK * CHUNKS;
/// Calls nested deeper than this are counted, not timed.
const MAX_DEPTH: usize = 64;

// --- The switch.

/// 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
static EVERY: AtomicU32 = AtomicU32::new(1);

/// Whether the profiler is on (`VICTORY_PROFILE_CALLS` set, not empty, not 0).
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
    let set = |v: Option<std::ffi::OsString>| v.is_some_and(|v| !v.is_empty() && v != "0");
    let on = set(std::env::var_os("VICTORY_PROFILE_CALLS"));
    if let Some(k) = std::env::var("VICTORY_PROFILE_CALLS_EVERY").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
        EVERY.store(k.max(1), Relaxed);
    }
    let _ = STATE.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
    STATE.load(Relaxed) == 2
}

/// Turns the profiler on or off from code (tests; a host that decides itself). Stubs made while
/// it was off stay untraced.
pub fn set_enabled(on: bool) {
    STATE.store(if on { 2 } else { 1 }, Relaxed);
}

/// One call in this many is timed per site (`VICTORY_PROFILE_CALLS_EVERY`, default 1: all).
pub fn every() -> u32 {
    let _ = enabled();
    EVERY.load(Relaxed)
}

pub fn set_every(k: u32) {
    let _ = enabled();
    EVERY.store(k.max(1), Relaxed);
}

// --- The clock.

#[cfg(test)]
thread_local! {
    /// Tests: clock reads on this thread, and a clock they set by hand.
    static CLOCK_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static FAKE_CLOCK: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The cycle counter: `rdtsc` on x86-64 (under Rosetta, the system counter scaled), the virtual
/// counter on arm64. Not nanoseconds: [`Snapshot::ticks_per_second`] converts.
#[inline]
pub fn ticks() -> u64 {
    #[cfg(test)]
    {
        CLOCK_READS.with(|n| n.set(n.get() + 1));
        if let Some(t) = FAKE_CLOCK.with(|c| c.get()) {
            return t;
        }
    }
    raw_ticks()
}

#[inline]
fn raw_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: rdtsc has no preconditions.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // SAFETY: reading the virtual counter is allowed at EL0 on every OS we run on.
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack, preserves_flags)) };
        v
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }
}

// --- Sites.

/// A site's name: text, or a host function's address and a prefix (named from the symbol table
/// when a report first shows it: `d3d12 command list+0x118` becomes
/// `d3d12 command list+0x118 gpu::list::draw_indexed`).
#[derive(Clone, Debug)]
pub enum Name {
    Text(String),
    Target { prefix: String, target: usize },
}

struct SiteInfo {
    name: Name,
    kind: Kind,
    crossing: bool,
    resolved: OnceLock<String>,
}

/// What the report knows of a site.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SiteMeta {
    pub name: String,
    pub kind: Kind,
    /// A call through the bridge (an import, a method): each paid one crossing.
    pub crossing: bool,
}

static SITES: RwLock<Vec<SiteInfo>> = RwLock::new(Vec::new());

/// Registers a site of host code; its id (0 when the registry is full).
pub fn register(name: Name, kind: Kind) -> u32 {
    add(name, kind, false)
}

/// Registers a site the bridge enters (an import, a method slot).
pub fn register_crossing(name: Name, kind: Kind) -> u32 {
    add(name, kind, true)
}

fn add(name: Name, kind: Kind, crossing: bool) -> u32 {
    let mut sites = SITES.write().unwrap_or_else(|e| e.into_inner());
    if sites.is_empty() {
        // Index 0 stands for "no site".
        sites.push(SiteInfo { name: Name::Text(String::new()), kind: Kind::Work, crossing: false, resolved: OnceLock::new() });
    }
    if sites.len() >= MAX_SITES {
        return 0;
    }
    sites.push(SiteInfo { name, kind, crossing, resolved: OnceLock::new() });
    (sites.len() - 1) as u32 | kind.bits()
}

/// A site by index (what [`report`] shows).
pub fn site(index: u32) -> SiteMeta {
    let sites = SITES.read().unwrap_or_else(|e| e.into_inner());
    let Some(info) = sites.get(index as usize) else { return SiteMeta { name: format!("site {index}"), ..Default::default() } };
    let name = info.resolved.get_or_init(|| match &info.name {
        Name::Text(t) => t.clone(),
        Name::Target { prefix, target } => match symbols::name_of(*target) {
            Some(sym) => format!("{prefix} {}", symbols::short(&sym)),
            None => format!("{prefix} {target:#x}"),
        },
    });
    SiteMeta { name: name.clone(), kind: info.kind, crossing: info.crossing }
}

/// What one crossing of the bridge costs on this machine, in ns (its two GS switches and the
/// register shuffling, outside the timed span: the loader measures it when the profiler starts).
static CROSSING_NS: AtomicU64 = AtomicU64::new(0);

pub fn set_crossing_ns(ns: f64) {
    CROSSING_NS.store(ns.to_bits(), Relaxed);
}

pub fn crossing_ns() -> f64 {
    f64::from_bits(CROSSING_NS.load(Relaxed))
}

/// The kind of an import by its name: the Win32 and C runtime calls that block.
pub fn import_kind(symbol: &str) -> Kind {
    const WAITS: [&str; 13] = [
        "WaitFor",
        "Sleep",
        "SignalObjectAndWait",
        "WaitOnAddress",
        "GetQueuedCompletionStatus",
        "EnterCriticalSection",
        "AcquireSRWLock",
        "_Cnd_wait",
        "_Cnd_timedwait",
        "_Thrd_sleep",
        "_Thrd_join",
        "NtWaitFor",
        "NtDelayExecution",
    ];
    if WAITS.iter().any(|w| symbol.starts_with(w)) { Kind::Wait } else { Kind::Work }
}

/// A site in host code: a static, registered at its first use.
pub struct Site {
    id: AtomicU32,
    name: &'static str,
    kind: Kind,
    /// Its `VICTORY_PROFILE` column plus one; 0 not looked up yet, 255 none.
    frame_col: AtomicU8,
}

impl Site {
    pub const fn new(name: &'static str, kind: Kind) -> Site {
        Site { id: AtomicU32::new(0), name, kind, frame_col: AtomicU8::new(0) }
    }

    /// The frame profiler's column of this site (`crate::frame::col_of_section`).
    #[inline]
    pub fn frame_col(&self) -> Option<crate::frame::Col> {
        let c = match self.frame_col.load(Relaxed) {
            0 => {
                let c = crate::frame::col_of_section(self.name).map_or(255, |c| c as u8 + 1);
                self.frame_col.store(c, Relaxed);
                c
            }
            c => c,
        };
        (c != 255).then(|| crate::frame::Col::ALL[c as usize - 1])
    }

    #[inline]
    pub fn id(&self) -> u32 {
        match self.id.load(Relaxed) {
            0 => self.register(),
            id => id,
        }
    }

    #[cold]
    fn register(&self) -> u32 {
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        match self.id.load(Relaxed) {
            0 => {
                let id = register(Name::Text(self.name.into()), self.kind);
                self.id.store(id, Relaxed);
                id
            }
            id => id,
        }
    }
}

// --- Per-thread tables.

#[derive(Default)]
struct Stat {
    calls: AtomicU64,
    timed: AtomicU64,
    self_ticks: AtomicU64,
    total_ticks: AtomicU64,
    /// The longest timed call since the reader last took it.
    max_ticks: AtomicU64,
}

/// Adds to a counter only the owning thread writes: no locked instruction.
#[inline]
fn bump(a: &AtomicU64, d: u64) {
    a.store(a.load(Relaxed).wrapping_add(d), Relaxed);
}

struct Table {
    tid: u64,
    chunks: [OnceLock<Box<[Stat]>>; CHUNKS],
    ended: AtomicBool,
}

impl Table {
    #[inline]
    fn stat(&self, index: usize) -> &Stat {
        let chunk = self.chunks[index / CHUNK].get_or_init(|| (0..CHUNK).map(|_| Stat::default()).collect());
        &chunk[index % CHUNK]
    }
}

/// Every thread's table, for the reader.
static TABLES: Mutex<Vec<Arc<Table>>> = Mutex::new(Vec::new());

#[derive(Clone, Copy)]
struct Frame {
    site: u32,
    timed: bool,
    start: u64,
    /// Total time of the timed calls nested directly in this one.
    child: u64,
}

const NO_FRAME: Frame = Frame { site: 0, timed: false, start: 0, child: 0 };

struct Local {
    table: Option<Arc<Table>>,
    depth: usize,
    stack: [Frame; MAX_DEPTH],
}

impl Drop for Local {
    fn drop(&mut self) {
        if let Some(t) = &self.table {
            t.ended.store(true, Relaxed);
        }
    }
}

thread_local! {
    static LOCAL: UnsafeCell<Local> = const { UnsafeCell::new(Local { table: None, depth: 0, stack: [NO_FRAME; MAX_DEPTH] }) };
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

fn new_table() -> Arc<Table> {
    let table = Arc::new(Table { tid: thread_id(), chunks: [const { OnceLock::new() }; CHUNKS], ended: AtomicBool::new(false) });
    TABLES.lock().unwrap_or_else(|e| e.into_inner()).push(table.clone());
    table
}

/// A call at `site` starts on this thread; the token for [`exit`] (0: not profiled).
#[inline]
pub fn enter(site: u32) -> u64 {
    if !enabled() || site == 0 {
        return 0;
    }
    enter_on(site)
}

fn enter_on(site: u32) -> u64 {
    LOCAL
        .try_with(|l| {
            // SAFETY: this thread's own state; nothing here calls out while it is borrowed.
            let l = unsafe { &mut *l.get() };
            let table = l.table.get_or_insert_with(new_table);
            let stat = table.stat((site & INDEX_MASK) as usize);
            let calls = stat.calls.load(Relaxed) + 1;
            stat.calls.store(calls, Relaxed);
            let depth = l.depth;
            l.depth += 1;
            if depth < MAX_DEPTH {
                let every = u64::from(EVERY.load(Relaxed));
                // Nested in a timed call: timed too, or the parent's own time would keep it.
                let timed = every <= 1 || (depth > 0 && l.stack[depth - 1].timed) || (calls - 1) % every == 0;
                l.stack[depth] = Frame { site, timed, start: if timed { ticks() } else { 0 }, child: 0 };
            }
            depth as u64 + 1
        })
        .unwrap_or(0)
}

/// The call [`enter`] returned `token` for ends. Frames above it that never ended (a thread
/// that left a host call by unwinding) are dropped.
#[inline]
pub fn exit(token: u64) {
    if token != 0 {
        exit_on(token);
    }
}

fn exit_on(token: u64) {
    let _ = LOCAL.try_with(|l| {
        // SAFETY: as in `enter_on`.
        let l = unsafe { &mut *l.get() };
        let depth = (token - 1) as usize;
        if l.depth <= depth {
            return;
        }
        l.depth = depth;
        if depth >= MAX_DEPTH {
            return;
        }
        let f = l.stack[depth];
        if !f.timed {
            return;
        }
        let total = ticks().saturating_sub(f.start);
        let own = total.saturating_sub(f.child);
        if depth > 0 {
            l.stack[depth - 1].child += total;
        }
        let Some(table) = &l.table else { return };
        let stat = table.stat((f.site & INDEX_MASK) as usize);
        bump(&stat.timed, 1);
        bump(&stat.total_ticks, total);
        bump(&stat.self_ticks, own);
        if total > stat.max_ticks.load(Relaxed) {
            stat.max_ticks.store(total, Relaxed);
        }
    });
}

/// Records a span at `site` that is not part of the nesting (a lock held): one call, `ticks`
/// long.
pub fn record(site: u32, ticks: u64) {
    if site == 0 {
        return;
    }
    let _ = LOCAL.try_with(|l| {
        // SAFETY: as in `enter_on`.
        let l = unsafe { &mut *l.get() };
        let table = l.table.get_or_insert_with(new_table);
        let stat = table.stat((site & INDEX_MASK) as usize);
        bump(&stat.calls, 1);
        bump(&stat.timed, 1);
        bump(&stat.total_ticks, ticks);
        bump(&stat.self_ticks, ticks);
        if ticks > stat.max_ticks.load(Relaxed) {
            stat.max_ticks.store(ticks, Relaxed);
        }
    });
}

/// Records a span measured across threads or callbacks (from a command buffer's commit to its
/// completion handler, say) as one call of `site`, `ticks` long ([`ticks`] at both ends). Off,
/// nothing.
pub fn span(site: &'static Site, ticks: u64) {
    if enabled() {
        record(site.id(), ticks);
    }
}

/// [`span_duration`]'s part for `VICTORY_PROFILE`: the duration added to the site's column.
#[inline]
pub fn frame_duration(site: &'static Site, d: std::time::Duration) {
    if crate::frame::enabled()
        && let Some(c) = site.frame_col()
    {
        crate::frame::add(c, d.as_nanos() as u64);
    }
}

/// As [`span`], for a span measured as a `Duration`: converted at the rate [`ticks`] runs at,
/// measured once (2 ms, at the first call).
pub fn span_duration(site: &'static Site, d: std::time::Duration) {
    frame_duration(site, d);
    if !enabled() {
        return;
    }
    static PER_NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let per_ns = *PER_NS.get_or_init(|| {
        let (t, k) = (std::time::Instant::now(), raw_ticks());
        while t.elapsed() < std::time::Duration::from_millis(2) {
            std::hint::spin_loop();
        }
        (raw_ticks() - k) as f64 / t.elapsed().as_nanos() as f64
    });
    record(site.id(), (d.as_nanos() as f64 * per_ns) as u64);
}

/// A timed span of host code at a [`Site`], to the end of the scope: `let _w = Scope::new(&SITE)`.
/// Also a span of the site's `VICTORY_PROFILE` column. Off, two branches.
pub struct Scope(u64, #[allow(dead_code, reason = "held for its drop")] crate::frame::Span);

impl Scope {
    #[inline]
    pub fn new(site: &'static Site) -> Scope {
        let frame = match crate::frame::enabled() {
            true => match site.frame_col() {
                Some(c) => crate::frame::Span::new(c),
                None => crate::frame::Span::none(),
            },
            false => crate::frame::Span::none(),
        };
        if !enabled() {
            return Scope(0, frame);
        }
        Scope(enter_on(site.id()), frame)
    }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        exit(self.0);
    }
}

// --- The reader.

/// One site's figures on one thread over an interval.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StatDelta {
    pub calls: u64,
    pub timed: u64,
    pub self_ticks: u64,
    pub total_ticks: u64,
    pub max_ticks: u64,
}

/// One thread's sites that had calls in the interval, by site index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThreadDelta {
    pub tid: u64,
    pub sites: Vec<(u32, StatDelta)>,
}

/// What every thread did since the last [`take`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub ticks_per_second: f64,
    pub threads: Vec<ThreadDelta>,
}

#[derive(Default)]
struct Prev {
    by: HashMap<(u64, usize), [u64; 4]>,
    /// The first reading of the counter and the clock, for the calibration.
    first: Option<(u64, std::time::Instant)>,
}

static PREV: Mutex<Option<Prev>> = Mutex::new(None);

/// Counter ticks a second, measured from the first reading on (a 20 ms measurement the first
/// time).
fn calibrate(prev: &mut Prev) -> f64 {
    let (t0, i0) = *prev.first.get_or_insert_with(|| (raw_ticks(), std::time::Instant::now()));
    let mut elapsed = i0.elapsed();
    if elapsed < std::time::Duration::from_millis(20) {
        std::thread::sleep(std::time::Duration::from_millis(20) - elapsed);
        elapsed = i0.elapsed();
    }
    raw_ticks().saturating_sub(t0) as f64 / elapsed.as_secs_f64()
}

/// The figures of every thread since the last call (the first call: since the start). Tables of
/// threads that ended are read a last time and dropped.
pub fn take() -> Snapshot {
    let mut guard = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let prev = guard.get_or_insert_with(Prev::default);
    let ticks_per_second = calibrate(prev);
    let tables: Vec<Arc<Table>> = {
        let mut all = TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let now = all.clone();
        all.retain(|t| !t.ended.load(Relaxed));
        now
    };
    let mut threads = Vec::new();
    for table in &tables {
        let mut sites = Vec::new();
        for (c, chunk) in table.chunks.iter().enumerate() {
            let Some(chunk) = chunk.get() else { continue };
            for (i, stat) in chunk.iter().enumerate() {
                let calls = stat.calls.load(Relaxed);
                if calls == 0 {
                    continue;
                }
                let index = c * CHUNK + i;
                let now = [calls, stat.timed.load(Relaxed), stat.self_ticks.load(Relaxed), stat.total_ticks.load(Relaxed)];
                let last = prev.by.insert((table.tid, index), now).unwrap_or_default();
                if now[0] == last[0] {
                    continue;
                }
                let d = |k: usize| now[k].wrapping_sub(last[k]);
                sites.push((
                    index as u32,
                    StatDelta { calls: d(0), timed: d(1), self_ticks: d(2), total_ticks: d(3), max_ticks: stat.max_ticks.swap(0, Relaxed) },
                ));
            }
        }
        if table.ended.load(Relaxed) {
            prev.by.retain(|(tid, _), _| *tid != table.tid);
        }
        if !sites.is_empty() {
            threads.push(ThreadDelta { tid: table.tid, sites });
        }
    }
    Snapshot { ticks_per_second, threads }
}

/// The report of the interval since the last call: [`take`], named from the registry.
/// `threads` are the process's threads with their CPU time in the interval (the sampler's).
pub fn report(threads: &[ThreadInput], seconds: f64, at: f64) -> Report {
    let snap = take();
    build(&snap, &site, threads, seconds, at, every(), crossing_ns())
}
