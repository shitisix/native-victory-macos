//! The one native host the title-facing objects call on macOS: `queue.rs`, `fence.rs`, `list.rs`,
//! `descriptor.rs` and `resource.rs` forward to the functions here (the same call sites that go to
//! `crate::host` on Windows).
//!
//! Threads. The title calls from many threads; the backend's objects and the `Arc`s inside
//! [`Title`] are not thread safe, so everything that touches them runs under one lock (`TITLE`),
//! always taken before a list's own lock, and objects holding such `Arc`s (lists) are dropped under
//! it. The GPU never waits on the lock: submissions are asynchronous, and a timer thread moves held
//! work and fence values along.

use super::host::NativeHost;
use super::memory::{PoolObserver, PoolTable};
use super::state::Graphics;
use super::title::{Guessed, Pipe, TargetFormats, Title, TitleList, Wait};
use crate::object::This;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use victory_backend::resources::HeapKind;
use victory_metal::metal::Metal;

pub type MetalTitle = Title<Metal>;
pub type MetalList = TitleList<Metal>;

struct Shared(MetalTitle);
// SAFETY: every access to the title's `Arc`s and Objective-C objects is under `TITLE`.
unsafe impl Send for Shared {}

static TITLE: Mutex<Option<Shared>> = Mutex::new(None);
static FAILED: AtomicBool = AtomicBool::new(false);
static POOLS: OnceLock<Arc<PoolTable>> = OnceLock::new();

/// The table of the title's memory pools. Feed it through [`pool_observer`].
pub fn pools() -> &'static Arc<PoolTable> {
    POOLS.get_or_init(Default::default)
}

/// Crash reports (`victory_core::crash::DESCRIBE_ADDRESS`): whether the title maps `at` from a
/// GPU memory pool, so the GPU could have written it (every pool is one Metal buffer over the
/// whole pool), and where in the pool. `None` for memory that is in no pool.
pub fn describe(at: u64) -> Option<String> {
    let (pool, ptr) = POOLS.get()?.resolve(at, 1)?;
    Some(format!("pool {} +{:#x} (pool {:#x} bytes)", pool.id, ptr as usize - pool.base, pool.len))
}

/// Crash reports (`victory_core::crash::DESCRIBE_WRITERS`): the GPU writes the ledger
/// (`VICTORY_WRITE_LEDGER=1`) holds that cover `at` or the 64 bytes around it.
pub fn describe_writers(at: u64) -> Vec<String> {
    super::write_ledger::report(at, 6)
}

/// What `victory_hle`'s physical-memory observer forwards its four calls to
/// (`pool_created`, `pool_released`, `mapped`, `unmapped`): a plain handle on the pool table the
/// native host reads, safe to call from any title thread, before or after the GPU exists.
pub fn pool_observer() -> Arc<dyn PoolObserver> {
    pools().clone()
}

/// Called with the event handle (as the title gave it) when a fence a title waits on with
/// `SetEventOnCompletion` is reached. The runtime sets it; without one, events are not signalled.
static EVENT_HOOK: OnceLock<fn(usize)> = OnceLock::new();

pub fn set_event_hook(hook: fn(usize)) {
    let _ = EVENT_HOOK.set(hook);
}

pub(crate) fn signal_event(event: usize) {
    if let Some(hook) = EVENT_HOOK.get() {
        hook(event);
    }
}

/// `TITLE`, timed per caller under `VICTORY_PROFILE_CALLS` (the caller of `with_title`).
#[track_caller]
fn lock() -> victory_platform::profile::TimedGuard<'static, Option<Shared>> {
    victory_platform::profile::lock_timed(&TITLE, "TITLE")
}

/// Runs `f` on the native host, made on first use; `None` if there is no Metal device (the call
/// is then ignored, as when there is no host GPU on Windows).
#[track_caller]
pub(crate) fn with_title<R>(f: impl FnOnce(&mut MetalTitle) -> R) -> Option<R> {
    let mut guard = lock();
    if guard.is_none() {
        if FAILED.load(Ordering::Relaxed) {
            return None;
        }
        match Metal::new() {
            Ok(metal) => {
                let console = crate::console::current();
                let (gpu_optimal, standard) = console.title_memory();
                tracing::info!(
                    console = console.name(),
                    title_memory_mib = (gpu_optimal + standard) / (1 << 20),
                    recommended_working_set_mib = metal.recommended_working_set() / (1 << 20),
                    "native host: Metal"
                );
                MAX_BUFFER.store(metal.max_buffer_length(), Ordering::Relaxed);
                victory_platform::frame::set_report(address_space);
                let mut title = Title::new(metal, pools().clone());
                let _ = HOST.set(title.host.clone());
                if hold_put_off() {
                    title.settle_later = Some(settle_later);
                }
                *guard = Some(Shared(title));
                start_timer();
                start_pipeline_list();
            }
            Err(e) => {
                FAILED.store(true, Ordering::Relaxed);
                tracing::warn!(error = %e, "no native host GPU");
                return None;
            }
        }
    }
    // In an autorelease pool: the title's threads never drain one, and what Metal autoreleases in
    // a call (command buffers, encoders, descriptors) would live as long as the thread.
    let result = victory_metal::metal::autoreleased(|| {
        guard.as_mut().map(|t| {
            mirror_queued(&mut t.0);
            drop_queued();
            f(&mut t.0)
        })
    });
    // `VICTORY_ENCODE_OFF_TITLE`: what the call ticketed is prepared, encoded and committed
    // without `TITLE`.
    let outbox = (*guard).as_ref().filter(|t| !t.0.outbox.is_empty()).map(|t| t.0.outbox.clone());
    drop(guard);
    if let Some(outbox) = outbox {
        victory_metal::metal::autoreleased(|| outbox.help());
    }
    result
}

static MAX_BUFFER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_PROFILE=1`'s summary: the title's GPU-visible address space as the pool table maps
/// it, and whether one Metal buffer at a fixed offset could cover it.
fn address_space() -> String {
    let (_, maps) = pools().mappings();
    let (Some(first), Some(last)) = (maps.first(), maps.iter().max_by_key(|m| m.0 + m.1)) else {
        return "address space: no mappings\n".into();
    };
    let (lo, hi) = (first.0, last.0 + last.1);
    let mapped: usize = maps.iter().map(|m| m.1).sum();
    let (mut gap, mut reach) = (0usize, lo);
    for m in &maps {
        gap = gap.max(m.0.saturating_sub(reach));
        reach = reach.max(m.0 + m.1);
    }
    // Title pages that show the same pool bytes as other title pages (aliases).
    let mut by_pool: std::collections::BTreeMap<(usize, usize), usize> = Default::default();
    for m in &maps {
        *by_pool.entry((m.2.id, m.3)).or_default() += 1;
    }
    let aliased = by_pool.values().filter(|&&n| n > 1).count();
    let pools = pools().pool_list();
    let pool_bytes: usize = pools.iter().map(|p| p.len).sum();
    // One buffer at a fixed offset needs title address - pool address to be one constant.
    let mut deltas: std::collections::BTreeSet<isize> = Default::default();
    for m in &maps {
        deltas.insert(m.0 as isize - (m.2.base + m.3) as isize);
    }
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    let max = MAX_BUFFER.load(Ordering::Relaxed);
    format!(
        "address space: title mappings {} from {lo:#x} to {hi:#x} (span {:.2} GiB, mapped {:.2} GiB, largest gap {:.2} GiB); \
         pools {} ({:.2} GiB); pool pieces shown at more than one title address {aliased}; \
         title-to-pool offsets {} (one buffer at a fixed offset needs 1); maxBufferLength {:.2} GiB, span fits: {}\n",
        maps.len(),
        gib(hi - lo),
        gib(mapped),
        gib(gap),
        pools.len(),
        gib(pool_bytes),
        deltas.len(),
        gib(max as usize),
        (hi - lo) as u64 <= max
    )
}

/// Moves held work along and raises the title's copies of fence values as the GPU signals them
/// (titles read a fence's value from memory), without a call of the title's to drive it.
fn start_timer() {
    let _ = std::thread::Builder::new()
        .name("victory native host".into())
        .spawn(|| {
            let mut last = victory_platform::profile::ticks();
            loop {
                if timer_wakes() {
                    // Woken by a command buffer's completion, at most a millisecond after the last
                    // tick otherwise; never sooner than 0.5 ms after the last (a burst of
                    // completions would have it take the lock back to back).
                    let seen = victory_metal::stats::completions();
                    std::thread::sleep(std::time::Duration::from_micros(500));
                    victory_metal::stats::wait_completion(seen, std::time::Duration::from_micros(500));
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if victory_platform::profile::enabled() {
                    let now = victory_platform::profile::ticks();
                    victory_platform::section_span!("timer.interval", now.saturating_sub(last));
                    last = now;
                }
                victory_metal::metal::autoreleased(|| {
                    let mut guard = lock();
                    let outbox = if let Some(t) = guard.as_mut() {
                        // Its pump may run held work, which reads the heaps.
                        mirror_queued(&mut t.0);
                        drop_queued();
                        refresh(&mut t.0);
                        Some(t.0.outbox.clone()).filter(|o| !o.is_empty())
                    } else {
                        None
                    };
                    drop(guard);
                    if let Some(outbox) = outbox {
                        outbox.help();
                    }
                });
            }
        });
}

/// `VICTORY_TIMER_WAKES` (default on; `0`: a plain 1 ms sleep between ticks): the timer thread
/// also wakes when a command buffer completes, so held work and fence values move on at once
/// rather than up to a millisecond later.
fn timer_wakes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TIMER_WAKES").is_none_or(|v| v != "0"))
}

/// `VICTORY_RAISE_BEFORE_PUMP` (default on; `0`: only after): the timer raises the fence values
/// the GPU reached before it runs held work, as well as after. Running held work prepares and
/// encodes whole submissions (milliseconds each in the world), and the title's threads that wait
/// for a fence event waited that long more.
fn raise_before_pump() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAISE_BEFORE_PUMP").is_none_or(|v| v != "0"))
}

/// Raises the title's copies of the fence values the GPU reached; under `VICTORY_PROFILE_CALLS`
/// the time from the last command buffer's completion to a value raised is
/// `gpu.completed_to_signal`.
fn raise_completed(t: &mut MetalTitle) {
    let _s = victory_platform::section!("timer.completed");
    let mut rose = false;
    for (fence, value) in t.completed() {
        rose |= crate::fence::raise(fence as This, value);
    }
    if rose && victory_platform::profile::enabled() {
        let done = victory_metal::stats::last_completion_ticks();
        if done != 0 {
            victory_platform::section_span!(
                "gpu.completed_to_signal",
                victory_platform::profile::ticks().saturating_sub(done)
            );
        }
    }
}

fn refresh(t: &mut MetalTitle) {
    if raise_before_pump() {
        raise_completed(t);
    }
    // `VICTORY_PROFILE_CALLS=1`: what the timer thread's hold (`TITLE` at the `lock()` above) is
    // made of.
    {
        let _s = victory_platform::section!("timer.pump");
        t.pump();
    }
    {
        let _s = victory_platform::section!("timer.retired");
        t.drop_retired();
    }
    if crate::stats::wants_title() {
        crate::stats::publish_title(t);
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|l| l.elapsed().as_secs() >= 5) {
            let stuck = t.stuck(std::time::Duration::from_secs(2));
            if !stuck.is_empty() {
                *last = Some(std::time::Instant::now());
                tracing::warn!("work held for a wait that does not hold: {stuck:?}");
                crate::stats::held_warning();
                // What a held queue or a fence waits for may be owed by a command buffer the GPU
                // lost (out of memory): those are paid from the CPU so the title goes on.
                let lost = victory_metal::gfx::recover_lost();
                if lost > 0 {
                    tracing::warn!("recovered {lost} command buffers the GPU never reported on");
                }
                // Nothing is submitted while every queue is held, so the per-submission report
                // of command buffers the GPU has not finished would stay silent.
                if env_set!("VICTORY_TRACE_GPU_FAILS") {
                    let flying = victory_metal::gfx::report_in_flight();
                    let order: Vec<String> = t
                        .backend_queues()
                        .map(|(k, q)| (k, q.order_state()))
                        .filter(|(_, (done, made))| done != made)
                        .map(|(k, (done, made))| format!("queue {k:#x} at {done} of {made}"))
                        .collect();
                    tracing::warn!(
                        "command buffers in flight while work is held: {flying}; order events behind: {order:?}; commands dropped at unmapped memory so far: {}",
                        t.host.unmapped()
                    );
                }
            }
        }
    }
    raise_completed(t);
}

/// Runs `f` on the native host and a title list's recording.
#[track_caller]
pub(crate) fn with_list<R>(
    this: This,
    f: impl FnOnce(&mut MetalTitle, &mut MetalList) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    with_title(|t| {
        let list = crate::list::native(this);
        let mut list = list.lock().unwrap_or_else(|e| e.into_inner());
        f(t, &mut list)
    })
}

/// `VICTORY_RECORD_NO_TITLE=1` (default off): the title's command-list recording calls do not take
/// `TITLE`. A call that touches only its list takes the list's own lock; draws, dispatches and root
/// tables read the host pipelines and heaps from snapshots (`PIPES`, `HOST`) and fall back to
/// `TITLE` for what is not in them yet (a pipeline to make, a rectangle list, a trace). Views the
/// title writes are queued ([`defer_mirrors`]) and mirrored by the next holder of `TITLE`. Not taken
/// out of `TITLE`: queue signal/wait, present, `ExecuteCommandLists`, fences, resource lifecycle.
pub(crate) fn record_no_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_RECORD_NO_TITLE"))
}

/// The host, once the title is made: what the recording calls read without `TITLE` (its heaps are
/// behind their own lock).
static HOST: OnceLock<Arc<NativeHost<Metal>>> = OnceLock::new();

/// Host pipelines by title pipeline object (the cached ones of `Title::pipelines`, and the console
/// ones by target formats), for a recording call without `TITLE`. Filled by [`pipe`], emptied of a
/// pipeline when the title releases it.
#[derive(Default)]
struct PipeSnapshot {
    plain: std::collections::HashMap<usize, Fast>,
    console: std::collections::HashMap<(usize, TargetFormats), Fast>,
}

/// The two kinds of host pipeline a recording call without `TITLE` uses.
#[derive(Clone)]
enum Fast {
    Compute(Arc<super::list::ComputePso<Metal>>),
    Render(Arc<<Metal as victory_backend::resources::GraphicsBackend>::RenderPipeline>, Option<Arc<super::list::Binding>>),
}
static PIPES: std::sync::RwLock<Option<PipeSnapshot>> = std::sync::RwLock::new(None);

fn snapshot_pipe(key: usize, targets: &TargetFormats) -> Option<Fast> {
    let g = PIPES.read().unwrap_or_else(|e| e.into_inner());
    let s = g.as_ref()?;
    s.plain.get(&key).or_else(|| s.console.get(&(key, targets.clone()))).cloned()
}

/// Runs `f` on a title list's recording: under its own lock alone with `VICTORY_RECORD_NO_TITLE`
/// (and a host made), else as [`with_list`]. For calls that touch nothing but the list.
#[track_caller]
fn with_list_nt<R>(this: This, f: impl FnOnce(&mut MetalList) -> R) -> Option<R> {
    if record_no_title() && HOST.get().is_some() {
        return with_list_alone(this, f);
    }
    with_list(this, |_, l| f(l))
}

// --- queues and fences ---

/// `VICTORY_PROFILE_STUB_SUBMIT=1` (measurement only): `ExecuteCommandLists` takes the lists'
/// recordings and drops them: nothing is prepared, encoded or committed, so a profiled run shows
/// the title's own CPU time a frame. Fence signals still go through the queues (they come out
/// at once), the picture does not.
fn stub_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_PROFILE_STUB_SUBMIT"))
}

/// `ExecuteCommandLists`.
pub(crate) fn submit(queue: This, lists: &[This]) {
    victory_platform::frame::submitter();
    let _call = victory_platform::frame::Span::new(victory_platform::frame::Col::SubmitCall);
    if stub_submit() {
        snapshot(lists);
        return;
    }
    if victory_metal::stats::timeline() {
        tracing::info!("timeline submit q={queue:p} lists={} t={:.6}", lists.len(), victory_metal::stats::media_now());
    }
    if env_set!("VICTORY_TRACE_WRITES") {
        tracing::warn!("submit to queue {queue:p}: lists {lists:?}");
    }
    if submit_thread() {
        // The lists as they are now (the title may reset and record them again at once), then
        // the rest on the submit thread.
        let segments = with_title(|t| {
            let _ = t.ensure_queue(queue as usize);
            let _s = victory_platform::section!("submit.segments");
            snapshot(lists)
        });
        if let Some(segments) = segments {
            send(Job::Submit(queue as usize, segments));
        }
        return;
    }
    // One submission at a time, in the order they came: the lock below is let go while the
    // textures are read, and the next submission must not overtake this one meanwhile.
    // `VICTORY_PROFILE_CALLS=1`: what no section below takes is `submit.other`.
    let _other = victory_platform::section!("submit.other");
    static ORDER: Mutex<()> = Mutex::new(());
    let _order = victory_platform::profile::lock_timed(&ORDER, "submit order");
    // Tests share one title and count the uploads of their own `sync_dirty` calls, which another
    // test's submission with textures read but not yet uploaded would upset: there the lock is
    // kept from the probes to the uploads (`Title::submit`).
    let unlocked = !cfg!(test);
    if unlocked {
        let jobs = texture_jobs();
        for batch in super::textures::batches(jobs) {
            // Without the lock: the title's other threads go on recording.
            let prepared = {
                let _s = victory_platform::section!("submit.texture.prepare");
                super::textures::prepare(&batch)
            };
            with_title(|t| {
                let _s = victory_platform::section!("submit.texture.upload");
                t.sync_apply(prepared)
            });
        }
    }
    with_title(|t| {
        if t.ensure_queue(queue as usize).is_err() {
            return;
        }
        let gather = victory_platform::section!("submit.segments");
        let segments = snapshot(lists);
        drop(gather);
        if unlocked {
            t.submit_synced(queue as usize, segments);
        } else {
            t.submit(queue as usize, segments);
        }
        // `VICTORY_TRACE_DESCRIPTORS=sites`: the heaps' pages are closed again for the next
        // interval, so the title's first store into each is seen.
        if super::descriptor_trace::sites() {
            victory_platform::watch::watch(&t.host.heap_ranges());
        }
    });
}

pub(crate) fn queue_signal(queue: This, fence: This, value: u64) {
    if victory_metal::stats::timeline() {
        tracing::info!("timeline signal q={queue:p} fence={fence:p} value={value} t={:.6}", victory_metal::stats::media_now());
    }
    let initial = crate::fence::initial(fence);
    if submit_thread() {
        send(Job::Signal(queue as usize, fence as usize, initial, value));
        return;
    }
    with_title(|t| {
        let _ = t.ensure_queue(queue as usize);
        t.signal_queue(queue as usize, fence as usize, initial, value);
    });
}

pub(crate) fn queue_wait(queue: This, fence: This, value: u64) {
    if victory_metal::stats::timeline() {
        tracing::info!("timeline wait q={queue:p} fence={fence:p} value={value} t={:.6}", victory_metal::stats::media_now());
    }
    let initial = crate::fence::initial(fence);
    if submit_thread() {
        send(Job::Wait(queue as usize, fence as usize, initial, value));
        return;
    }
    with_title(|t| {
        let _ = t.ensure_queue(queue as usize);
        t.wait_queue(queue as usize, fence as usize, initial, value);
    });
}

pub(crate) fn queue_released(queue: This) {
    // What is queued for it goes first (`VICTORY_SUBMIT_THREAD`).
    drain();
    with_title(|t| t.forget_queue(queue as usize));
}

/// `ID3D12Fence::Signal`.
pub(crate) fn fence_signal(fence: This, value: u64) {
    let initial = crate::fence::initial(fence);
    with_title(|t| t.signal_cpu(fence as usize, initial, value));
}

/// The value fence `fence` has completed, queues pumped first.
pub(crate) fn fence_poll(fence: This) -> u64 {
    let initial = crate::fence::initial(fence);
    with_title(|t| {
        t.pump();
        t.fence_value(fence as usize, initial)
    })
    .unwrap_or(initial)
}

/// `GetCompletedValue` of a fence that has no GPU behind it yet: nothing to ask.
pub(crate) fn fence_released(fence: This) {
    drain();
    with_title(|t| t.forget_fence(fence as usize));
}

/// Blocks until fence `fence` reaches `value` (the title's `SetEventOnCompletion` with no event):
/// held work keeps moving while it waits. False after `timeout`.
pub(crate) fn fence_wait(fence: This, value: u64, timeout: std::time::Duration) -> bool {
    let initial = crate::fence::initial(fence);
    let start = std::time::Instant::now();
    let _w = victory_platform::frame::Span::wait(victory_platform::frame::Col::GpuWait, value);
    loop {
        match with_title(|t| t.try_wait(fence as usize, initial, value)) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if start.elapsed() >= timeout {
            return false;
        }
        static SLEEP: victory_platform::profile::Site = victory_platform::profile::Site::new("fence wait (sleep)", victory_platform::profile::Kind::Wait);
        let _waiting = victory_platform::profile::Scope::new(&SLEEP);
        let _section = victory_platform::section!("fence.wait", Wait);
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

// --- present ---

/// Gives the host the app's drawable layer (a `CAMetalLayer`, by address; it must outlive the
/// host): frames the title presents are drawn into it from then on. Without one, `PresentX` shows
/// nothing.
pub fn set_layer(layer: *mut std::ffi::c_void) -> Result<(), String> {
    with_title(|t| t.set_surface(layer)).unwrap_or_else(|| Err("no native host GPU".into()))
}

/// A layer drawing to the host's device, `width` by `height`, for an app that has none (or a test):
/// hand [`victory_metal::present::Layer::as_ptr`] to [`set_layer`] and keep the layer alive.
pub fn create_layer(width: usize, height: usize) -> Result<victory_metal::present::Layer, String> {
    with_title(|t| t.host.backend.create_layer(width, height)).ok_or_else(|| "no native host GPU".into())
}

/// `VICTORY_TRACE_TARGETS=1`: per frame, what drew into or cleared which title texture, and what
/// was presented (logged at each present).
pub(crate) fn tracing_targets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_TRACE_TARGETS"))
}

/// Draws and clears by title texture since the last present, and dropped texture operations.
static TRACE: Mutex<Option<std::collections::HashMap<usize, [u32; 3]>>> = Mutex::new(None);
/// Draws dropped since the last present, by reason (with `VICTORY_TRACE_TARGETS`).
static DROP_REASONS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
/// Draws dropped since the last present for want of a host pipeline, by shaders and targets.
static DROP_PIPES: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
static DROPPED_OPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn trace_bump(key: usize, which: usize) {
    if tracing_targets() {
        TRACE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(key).or_default()[which] += 1;
    }
}

/// `VICTORY_DUMP_TITLE=<dir>,<seconds>,<seconds>...`: at the first present after each time, the
/// title memory behind every 8-bit colour target drawn to since the last present is read whole,
/// the fraction of non-zero bytes logged, and the memory detiled into a scratch texture and
/// written as `<dir>/m<time>_<n>.ppm`: what the title (CPU, DMA) put there, whatever the GPU did.
#[inline(never)]
fn dump_title_memory(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static DONE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("VICTORY_DUMP_TITLE") else { return };
    let mut parts = v.split(',');
    let dir = parts.next().unwrap_or(".").to_owned();
    let now = start.elapsed().as_secs();
    let Some(time) = parts
        .filter_map(|p| p.parse::<u64>().ok())
        .find(|&t| now >= t && !DONE.lock().unwrap_or_else(|e| e.into_inner()).contains(&t))
    else {
        return;
    };
    DONE.lock().unwrap_or_else(|e| e.into_inner()).push(time);
    with_title(|t| {
        for (n, key) in stats.keys().enumerate() {
            let Some(info) = crate::resource::texture_info(*key as This) else { continue };
            if !matches!(info.format, 28 | 87 | 91 | 29) {
                continue;
            }
            let tiled = super::textures::read_memory(info.memory, info.size);
            let nz = tiled.iter().filter(|&&b| b != 0).count();
            tracing::info!(time, n, key = format!("{key:#x}"), at = format!("{:#x}", info.memory as usize), size = info.size, nonzero = nz, fraction = nz as f64 / tiled.len().max(1) as f64, "title memory of a colour target");
            let Some(desc) = info.desc() else { continue };
            let Ok(tex) = t.host.texture(&desc) else { continue };
            if super::textures::upload(&t.host.backend, &tex, &info, &tiled).is_err() {
                continue;
            }
            let (w, h) = (info.width as usize, info.height as usize);
            let mut px = vec![0u8; w * h * 4];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
            let bgra = matches!(info.format, 87 | 91);
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            super::dump::write_image(&std::path::Path::new(&dir).join(format!("m{time}_{n}.ppm")), out);
        }
    });
}

/// `VICTORY_DUMP_TARGETS=<dir>,<seconds>[,<every>]`, `<dir>,f<frame>:<frame>:...` (title
/// frames; files named by the frame reached) or `<dir>,w<frame>:...` (frames since the world's
/// first, `crate::queue::world_frames`): once, at the first present after that many seconds,
/// every 8-bit colour target drawn to since the last present is written as `<dir>/t<n>.ppm`; HDR
/// and 10-bit targets (DXGI 2, 10, 24, 26) are tone-mapped into `..._f<format>.ppm`, their range logged.
fn dump_targets(stats: &std::collections::HashMap<usize, [u32; 3]>) {
    use std::sync::atomic::AtomicBool;
    static DONE: AtomicBool = AtomicBool::new(false);
    static LAST: Mutex<Option<u64>> = Mutex::new(None);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    let Ok(v) = std::env::var("VICTORY_DUMP_TARGETS") else { return };
    // `<dir>,<seconds>[,<every>]`: from that second on, once or every that many seconds.
    // Or `<dir>,f<frame>:<frame>:...`: at the first present at or after each title frame
    // (presents counted, `crate::queue::presented`), the files named by that frame: the same
    // place in the game in runs of different speeds.
    let mut parts = v.split(',');
    let dir = parts.next().unwrap_or(".").to_owned();
    let when = parts.next().unwrap_or("25");
    let world = when.starts_with('w');
    let now = if let Some(frames) = when.strip_prefix('f').or_else(|| when.strip_prefix('w')) {
        let frame = if world {
            let Some(w) = crate::queue::world_frames() else { return };
            w
        } else {
            crate::queue::presented()
        };
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let next = frames.split(':').filter_map(|f| f.trim().trim_start_matches(['f', 'w']).parse::<u64>().ok()).filter(|&f| last.is_none_or(|l| f > l)).min();
        match next {
            Some(f) if frame >= f => {
                *last = Some(f);
                frame
            }
            _ => return,
        }
    } else {
        let secs = when.parse::<u64>().unwrap_or(25);
        let every = parts.next().and_then(|s| s.parse::<u64>().ok());
        let now = start.elapsed().as_secs();
        let due = match (every, *LAST.lock().unwrap_or_else(|e| e.into_inner())) {
            (Some(e), Some(last)) => now >= last + e,
            _ => true,
        };
        if now < secs || !due || (every.is_none() && DONE.swap(true, Ordering::Relaxed)) {
            return;
        }
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
        now
    };
    with_title(|t| {
        for (n, key) in stats.keys().enumerate() {
            let Some(info) = crate::resource::texture_info(*key as This) else { continue };
            let (w, h) = (info.width as usize, info.height as usize);
            if matches!(info.format, 2 | 10 | 24 | 26) {
                // HDR and 10-bit targets: tone-mapped to 8 bits, with their range logged.
                let Some(tex) = t.texture_of(*key) else { continue };
                let bpp = match info.format { 2 => 16, 10 => 8, _ => 4 };
                let mut raw = vec![0u8; w * h * bpp];
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                let rgb: Vec<[f32; 3]> = raw.chunks_exact(bpp).map(|p| decode_hdr(info.format, p)).collect();
                let finite = rgb.iter().flatten().filter(|v| v.is_finite());
                let (mut max, mut sum, mut count, mut lit) = (0f32, 0f64, 0usize, 0usize);
                for v in finite {
                    max = max.max(*v);
                    sum += f64::from(*v);
                    count += 1;
                    lit += usize::from(*v > 1e-4);
                }
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                out.extend(rgb.iter().flat_map(|c| c.map(|v| if v.is_finite() && v > 0.0 { ((v / (1.0 + v)).sqrt() * 255.0) as u8 } else { 0 })));
                super::dump::write_image(&std::path::Path::new(&dir).join(format!("t{n}_{now}_{:x}_f{}.ppm", info.memory as usize, info.format)), out);
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, max, mean = sum / count.max(1) as f64, lit = lit as f64 / (rgb.len() * 3).max(1) as f64, "target dumped");
                continue;
            }
            if let Some(bpp) = grey_bytes(info.format) {
                // Masks and single values (AO, shadows, depth-like): grey, from the first channel.
                let Some(tex) = t.texture_of(*key) else { continue };
                let mut raw = vec![0u8; w * h * bpp];
                victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
                let vals: Vec<f32> = raw.chunks_exact(bpp).map(|p| decode_grey(info.format, p)).collect();
                let finite = || vals.iter().copied().filter(|v| v.is_finite());
                let (max, mean) = (finite().fold(0f32, f32::max), finite().map(f64::from).sum::<f64>() / vals.len().max(1) as f64);
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                out.extend(vals.iter().flat_map(|&v| [grey_byte(info.format, v); 3]));
                super::dump::write_image(&std::path::Path::new(&dir).join(format!("t{n}_{now}_{:x}_g{}.ppm", info.memory as usize, info.format)), out);
                tracing::info!(n, key = format!("{key:#x}"), w, h, format = info.format, max, mean, "target dumped (grey)");
                continue;
            }
            if !matches!(info.format, 28 | 87 | 91 | 29) {
                continue;
            }
            let Some(tex) = t.texture_of(*key) else { continue };
            let mut px = vec![0u8; w * h * 4];
            victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut px, w * 4, w * h * 4);
            let bgra = matches!(info.format, 87 | 91);
            let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
            out.extend(px.as_chunks::<4>().0.iter().flat_map(|p| if bgra { [p[2], p[1], p[0]] } else { [p[0], p[1], p[2]] }));
            super::dump::write_image(&std::path::Path::new(&dir).join(format!("t{n}_{now}_{:x}.ppm", info.memory as usize)), out);
            // The alpha channel as grey.
            let mut alpha = format!("P6\n{w} {h}\n255\n").into_bytes();
            alpha.extend(px.as_chunks::<4>().0.iter().flat_map(|p| [p[3], p[3], p[3]]));
            super::dump::write_image(&std::path::Path::new(&dir).join(format!("t{n}_{now}_{:x}_alpha.ppm", info.memory as usize)), alpha);
            tracing::info!(n, key = format!("{key:#x}"), w, h, "target dumped");
        }
        if dump_unordered() {
            dump_written(t, &dir, now);
        }
    });
}

/// `VICTORY_DUMP_UAVS=1` (with `VICTORY_DUMP_TARGETS`): the float textures compute wrote through
/// unordered-access views since the last dump are dumped too, tone-mapped like HDR targets, as
/// `u<n>_<when>_<memory>_f<format>[_<w>x<h>x<d>].ppm`; a 3D texture as its depth slices side by
/// side (at most 16, evenly spaced). For the volumes the title marches through (its fog) and the
/// other images no render pass draws.
pub(crate) fn dumping_unordered() -> bool {
    dump_unordered()
}

fn dump_unordered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DUMP_UAVS").is_some_and(|v| v == "1"))
}

/// Textures compute wrote through unordered-access views since the last dump
/// ([`dump_unordered`]), each with the programs whose dispatches named it.
static WRITTEN: Mutex<Option<std::collections::HashMap<usize, Vec<String>>>> = Mutex::new(None);

/// A dispatch of program `name` has an unordered-access view of `key` in its tables.
pub(crate) fn note_unordered(key: usize, name: Option<&str>) {
    if dump_unordered() {
        let mut w = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        let names = w.get_or_insert_with(Default::default).entry(key).or_default();
        if let Some(n) = name
            && names.len() < 8
            && !names.iter().any(|x| x == n)
        {
            names.push(n.to_owned());
        }
    }
}

fn dump_written(t: &mut MetalTitle, dir: &str, now: u64) {
    let keys: Vec<(usize, Vec<String>)> = WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    for (n, (key, writers)) in keys.into_iter().enumerate() {
        let Some(info) = crate::resource::texture_info(key as This) else { continue };
        let grey = grey_bytes(info.format);
        if !matches!(info.format, 2 | 10 | 24 | 26) && grey.is_none() {
            continue;
        }
        let Some(tex) = t.texture_of(key) else { continue };
        let (w, h) = (info.width as usize, info.height as usize);
        let d = if info.dimension == victory_formats::texture::Dimension::Tex3d { info.depth_or_layers.max(1) as usize } else { 1 };
        let bpp = grey.unwrap_or(match info.format { 2 => 16, 10 => 8, _ => 4 });
        let mut raw = vec![0u8; w * h * d * bpp];
        victory_backend::resources::ResourceBackend::read_texture(&t.host.backend, &tex, 0, 0, &mut raw, w * bpp, w * h * bpp);
        let shown: Vec<usize> = if d <= 16 { (0..d).collect() } else { (0..16).map(|i| i * (d - 1) / 15).collect() };
        let (mut max, mut sum, mut count) = (0f32, 0f64, 0usize);
        let mut out = format!("P6\n{} {h}\n255\n", w * shown.len()).into_bytes();
        for y in 0..h {
            for &z in &shown {
                for x in 0..w {
                    let at = ((z * h + y) * w + x) * bpp;
                    let c = match grey {
                        Some(_) => [decode_grey(info.format, &raw[at..at + bpp]); 3],
                        None => decode_hdr(info.format, &raw[at..at + bpp]),
                    };
                    for v in c {
                        if v.is_finite() {
                            max = max.max(v);
                            sum += f64::from(v);
                            count += 1;
                        }
                    }
                    out.extend(c.map(|v| match grey {
                        Some(_) => grey_byte(info.format, v),
                        None if v.is_finite() && v > 0.0 => ((v / (1.0 + v)).sqrt() * 255.0) as u8,
                        None => 0,
                    }));
                }
            }
        }
        super::dump::write_image(&std::path::Path::new(dir).join(format!("u{n}_{now}_{:x}_f{}_{w}x{h}x{d}.ppm", info.memory as usize, info.format)), out);
        // R32_UINT holds bit masks and counts that a grey picture saturates: its words as well.
        if info.format == 42 {
            let _ = std::fs::write(std::path::Path::new(dir).join(format!("u{n}_{now}_{:x}_f{}_{w}x{h}x{d}.bin", info.memory as usize, info.format)), &raw);
        }
        tracing::info!(n, key = format!("{key:#x}"), w, h, d, format = info.format, max, mean = sum / count.max(1) as f64, ?writers, "unordered-access texture dumped");
    }
}

/// Bytes a texel of a one- or two-channel format dumped as grey: R32_FLOAT, R16_FLOAT, R16_UNORM,
/// R8_UNORM, R8G8_UNORM, R16G16_FLOAT (the first channel).
fn grey_bytes(format: u32) -> Option<usize> {
    match format {
        41 | 34 | 42 => Some(4),
        54 | 56 | 49 => Some(2),
        61 => Some(1),
        _ => None,
    }
}

fn decode_grey(format: u32, p: &[u8]) -> f32 {
    match format {
        41 => f32::from_le_bytes([p[0], p[1], p[2], p[3]]),
        // R32_UINT (bit masks, counts): its value, so any bit set is lit.
        42 => u32::from_le_bytes([p[0], p[1], p[2], p[3]]) as f32,
        54 | 34 => half_to_f32(u16::from_le_bytes([p[0], p[1]])),
        56 => f32::from(u16::from_le_bytes([p[0], p[1]])) / 65535.0,
        _ => f32::from(p[0]) / 255.0,
    }
}

/// A grey value as a byte: unorm formats as they are, floats tone-mapped as HDR targets.
fn grey_byte(format: u32, v: f32) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if matches!(format, 56 | 61 | 49) { (v.min(1.0) * 255.0) as u8 } else { ((v / (1.0 + v)).sqrt() * 255.0) as u8 }
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, f32::from(h & 0x3ff));
    let v = if e == 0 { m * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

/// One texel of an HDR or 10-bit colour target (DXGI 2, 10, 24, 26) as linear RGB.
fn decode_hdr(format: u32, p: &[u8]) -> [f32; 3] {
    let word = |i: usize| u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
    // An unsigned small float: `mbits` mantissa bits over a 5-bit exponent.
    let small = |v: u32, mbits: u32| {
        let (e, m) = ((v >> mbits) & 0x1f, v & ((1 << mbits) - 1));
        if e == 0 { m as f32 * 2f32.powi(-14 - mbits as i32) } else { (1.0 + m as f32 / (1 << mbits) as f32) * 2f32.powi(e as i32 - 15) }
    };
    match format {
        2 => [0, 4, 8].map(|i| f32::from_bits(word(i))),
        10 => [0, 2, 4].map(|i| {
            let h = u32::from(u16::from_le_bytes([p[i], p[i + 1]]));
            let v = small(h & 0x7fff, 10);
            if h >> 15 == 1 { -v } else if (h >> 10) & 0x1f == 0x1f { f32::NAN } else { v }
        }),
        24 => [0, 10, 20].map(|s| ((word(0) >> s) & 0x3ff) as f32 / 1023.0),
        _ => {
            let v = word(0);
            [small(v & 0x7ff, 6), small((v >> 11) & 0x7ff, 6), small(v >> 22, 5)]
        }
    }
}

/// A texture operation the native host does not do (copies, resolves), counted by the trace.
pub(crate) fn dropped_op(what: &str, dst: This, src: This) {
    crate::list::DROPPED_KINDS[3].fetch_add(1, Ordering::Relaxed);
    warn_once("a texture copy or resolve");
    // Once per operation and title formats (0: a buffer or not a texture), so a refused kind of
    // copy shows what it was.
    static SEEN: Mutex<Vec<(String, u32, u32)>> = Mutex::new(Vec::new());
    let format = |r: This| crate::resource::texture_info(r).map_or(0, |i| i.format);
    let key = (what.to_owned(), format(src), format(dst));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&key) {
        tracing::warn!(what, src_format = key.1, dst_format = key.2, "a texture copy refused (first of this kind)");
        seen.push(key);
    }
    drop(seen);
    if tracing_targets() {
        DROPPED_OPS.lock().unwrap_or_else(|e| e.into_inner()).push(format!("{what} {src:?}->{dst:?}"));
    }
}

/// `VICTORY_TRACE_RECORD_WRITERS`: one compute program's dispatches since the last present, run
/// or dropped: the buffers its tables hold for unordered access (title memory start and size),
/// and the textures they hold as shader resources and for unordered access.
#[derive(Default)]
struct RecordDispatches {
    buffers: std::collections::BTreeSet<(u64, u64)>,
    reads: std::collections::BTreeSet<usize>,
    writes: std::collections::BTreeSet<usize>,
}

/// `VICTORY_TRACE_RECORD_WRITERS`: the compute dispatches since the last present by program and
/// outcome, and each indirect mesh execution's first record address with its records and how
/// many had a group count of 0 in title memory as the execution was recorded.
#[derive(Default)]
struct RecordTrace {
    dispatches: std::collections::BTreeMap<String, RecordDispatches>,
    executions: std::collections::BTreeMap<u64, [u64; 2]>,
}

static RECORD_TRACE: Mutex<Option<RecordTrace>> = Mutex::new(None);

fn tracing_record_writers() -> bool {
    env_set!("VICTORY_TRACE_RECORD_WRITERS")
}

/// The records and zero records of the executions whose first record is inside one of `buffers`.
fn records_in(buffers: &std::collections::BTreeSet<(u64, u64)>, executions: &std::collections::BTreeMap<u64, [u64; 2]>) -> [u64; 2] {
    executions
        .iter()
        .filter(|(at, _)| buffers.iter().any(|&(start, size)| (start..start.saturating_add(size)).contains(at)))
        .fold([0; 2], |a, (_, n)| [a[0] + n[0], a[1] + n[1]])
}

#[cfg(test)]
#[test]
fn records_are_counted_for_the_buffers_that_hold_their_first_record() {
    let executions = [(0x1000, [4, 4]), (0x1ff4, [2, 1]), (0x2000, [8, 0])].into_iter().collect();
    assert_eq!(records_in(&[(0x1000, 0x1000)].into_iter().collect(), &executions), [6, 5]);
    assert_eq!(records_in(&[(0x1000, 0x1000), (0x1800, 0x1000)].into_iter().collect(), &executions), [14, 5]);
    assert_eq!(records_in(&[(0x3000, 0x10), (u64::MAX, 2)].into_iter().collect(), &executions), [0, 0]);
}

fn trace_record_dispatch(t: &MetalTitle, l: &MetalList, outcome: &str) {
    if !tracing_record_writers() {
        return;
    }
    let (buffers, reads, writes) = t.host.table_views(l.list.compute_args());
    let mut trace = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let d = trace.get_or_insert_default().dispatches.entry(format!("{:?} {outcome}", stage_hashes(l.pipeline))).or_default();
    d.buffers.extend(buffers);
    d.reads.extend(reads);
    d.writes.extend(writes);
}

/// `VICTORY_TRACE_RECORD_WRITERS`, at each present: the frame's indirect mesh records and how
/// many were 0 as recorded (the GPU may still write them: a culling pass that ran fills them
/// later, one that was dropped never does); each compute program whose tables hold a record
/// buffer for unordered access, with the records in those buffers and the textures it reads;
/// and for each such texture, the compute programs that hold it for unordered access.
#[inline(never)]
fn trace_record_writers() {
    let Some(trace) = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let total = trace.executions.values().fold([0u64; 2], |a, n| [a[0] + n[0], a[1] + n[1]]);
    if total[0] == 0 {
        return;
    }
    let texture = |r: usize| {
        let i = crate::resource::texture_info(r as This);
        let (f, w, h) = i.map_or((0, 0, 0), |i| (i.format, i.width, i.height));
        format!("{r:#x} fmt {f} {w}x{h}")
    };
    tracing::info!(records = total[0], zero = total[1], "mesh records");
    let mut read = std::collections::BTreeSet::new();
    for (name, d) in &trace.dispatches {
        let n = records_in(&d.buffers, &trace.executions);
        if n[0] == 0 {
            continue;
        }
        read.extend(&d.reads);
        let reads: Vec<String> = d.reads.iter().map(|&r| texture(r)).collect();
        tracing::info!(records = n[0], zero = n[1], holder = name, ?reads, "mesh record buffer holder");
    }
    for r in read {
        let writers: Vec<&String> = trace.dispatches.iter().filter(|(_, d)| d.writes.contains(&r)).map(|(n, _)| n).collect();
        tracing::info!(texture = texture(r), ?writers, "texture read by a mesh record buffer holder");
    }
}

#[inline(never)]
fn trace_present(resource: This) {
        let stats = TRACE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let ops = std::mem::take(&mut *DROPPED_OPS.lock().unwrap_or_else(|e| e.into_inner()));
        let reasons = std::mem::take(&mut *DROP_REASONS.lock().unwrap_or_else(|e| e.into_inner()));
        let mut pipes = std::mem::take(&mut *DROP_PIPES.lock().unwrap_or_else(|e| e.into_inner()));
        pipes.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (what, n) in &pipes {
            tracing::info!(n, what, "draws dropped (no host pipeline, or an indirect execution)");
        }
        let described: Vec<String> = with_title(|t| {
            stats
                .iter()
                .map(|(k, [d, c, x])| {
                    let i = crate::resource::texture_info(*k as This);
                    let (f, w, h, a) = i.map_or((0, 0, 0, 0), |i| (i.format, i.width, i.height, i.memory as usize));
                    let mark = if *k == resource as usize { " PRESENTED" } else { "" };
                    let _ = &t;
                    format!("{k:#x} fmt {f} {w}x{h} at {a:#x} draws {d} clears {c} dropped {x}{mark}")
                })
                .collect()
        })
        .unwrap_or_default();
        dump_targets(&stats);
        dump_title_memory(&stats);
        let pi = crate::resource::texture_info(resource);
        tracing::info!(
            present = ?resource,
            at = pi.as_ref().map_or(0, |i| i.memory as usize),
            fmt = pi.as_ref().map_or(0, |i| i.format),
            targets = ?described,
            dropped_ops = ?ops.iter().take(8).collect::<Vec<_>>(),
            dropped = ops.len(),
            copies = COPIES[1].swap(0, Ordering::Relaxed),
            ?reasons,
            "frame targets"
        );
}

/// `VICTORY_TRACE_PRESENT=<every>`: the title resources `PresentX` has shown.
static PRESENTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn present_every() -> Option<u32> {
    static EVERY: OnceLock<Option<u32>> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_TRACE_PRESENT").ok().and_then(|v| v.parse().ok()))
}

/// `VICTORY_TRACE_PRESENT=<every>`: a draw into a texture the title has presented (its present
/// pass), the first and then every `<every>`th, at most 12: its pipeline's shaders, root
/// parameters and binding, which textures its tables hold and how much of each is non-zero, and
/// the first bytes of its constant buffers, all as the draw is recorded.
fn trace_present_draw(t: &MetalTitle, l: &MetalList) {
    use std::sync::atomic::AtomicU32;
    static N: AtomicU32 = AtomicU32::new(0);
    let Some(every) = present_every().map(|e| e.max(1)) else { return };
    {
        let shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        if !l.target_keys.iter().any(|k| shown.contains(k)) {
            return;
        }
    }
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n % every != 0 || n / every >= 12 {
        return;
    }
    let shaders = stage_hashes(l.pipeline);
    let targets: Vec<String> = l.target_keys.iter().map(|k| format!("{k:#x}")).collect();
    tracing::info!(n, pipeline = format!("{:#x}", l.pipeline), ?shaders, ?targets, "present draw");
    let (root, binding) = l.list.graphics_args();
    if let Some(b) = binding {
        // Filter, address u v w, mip LOD bias, anisotropy, comparison, border, min and max LOD.
        let ps = b.ps.as_ref().map(|p| &p.static_samplers);
        tracing::info!(vs = ?b.static_samplers, ?ps, "present draw static samplers");
    }
    t.host.trace_args(root, binding);
}

/// `PresentX` on title queue `queue`: title texture `resource` over the layer.
pub(crate) fn present(queue: This, resource: This) {
    if victory_metal::stats::timeline() {
        tracing::info!("timeline present q={queue:p} t={:.6}", victory_metal::stats::media_now());
    }
    if present_every().is_some() {
        let mut shown = PRESENTED.lock().unwrap_or_else(|e| e.into_inner());
        if !shown.contains(&(resource as usize)) {
            shown.push(resource as usize);
        }
    }
    // Diagnostic: VICTORY_PRESENT_DELAY_MS slows every present, to tell a trigger that follows
    // frames from one that follows time.
    static DELAY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *DELAY.get_or_init(|| {
        std::env::var("VICTORY_PRESENT_DELAY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    });
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
    if tracing_record_writers() {
        trace_record_writers();
    }
    if tracing_targets() {
        trace_present(resource);
    }
    crate::loading::title_frame(ENCODED.load(Ordering::Relaxed));
    if submit_thread() {
        send(Job::Present(queue as usize, resource as usize));
        return;
    }
    present_now(queue as usize, resource as usize);
}

fn present_now(queue: usize, resource: usize) {
    let shown = with_title(|t| {
        let _ = t.ensure_queue(queue);
        t.present(queue, resource)
    });
    match shown {
        Some(Err(e)) => tracing::warn!(error = %e, "a frame was not presented"),
        Some(Ok(false)) => {
            NO_TEXTURE.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
}

/// Frames presented to the layer so far.
pub fn frames_presented() -> u64 {
    with_title(|t| t.surface().map_or(0, |s| s.frames())).unwrap_or(0)
}

/// The pixels (BGRA) of the last frame presented, once the GPU has drawn it; for tests.
pub fn last_frame() -> Option<(usize, usize, Vec<u8>)> {
    with_title(|t| t.surface().and_then(|s| s.read_last())).flatten()
}

// --- resources and descriptors ---

/// A buffer resource object `res` of `len` bytes at title address `addr`.
pub(crate) fn buffer_created(res: This, addr: u64, len: u64) {
    with_title(|t| t.host.register_buffer(res as usize, addr, len));
}

/// A pipeline object's last reference went: the host pipelines made for it are forgotten, as the
/// title makes thousands of variants (device slot 0x1b8) a minute and a new one often gets a freed
/// one's address (which drew text with the old variant's blend state: glyphs as boxes).
pub(crate) fn pipeline_released(pipeline: This) {
    let key = pipeline as usize;
    with_title(|t| {
        if let Some(s) = PIPES.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
            s.plain.remove(&key);
            s.console.retain(|(k, _), _| *k != key);
        }
        t.pipelines.remove(&key);
        t.console_pipes.retain(|(k, _), _| *k != key);
        t.thread_pipes.remove(&key);
    });
}

pub(crate) fn resource_released(res: This) {
    with_title(|t| {
        t.host.release_resource(res as usize);
        t.texture_released(res as usize);
    });
}

/// A title texture object: its host texture is made, and filled from title memory when work is
/// next submitted.
pub(crate) fn texture_created(res: This) {
    if let Some(info) = crate::resource::texture_info(res) {
        with_title(|t| t.texture_created(res as usize, info));
    }
}

/// `OMSetRenderTargets`: the host textures of the views' resources, in the views' formats.
pub(crate) fn targets(this: This, color: &[u64], depth: u64) {
    with_list(this, |t, l| {
        let views: Vec<_> = color.iter().map(|&h| crate::descriptor::rtv_record(h)).collect();
        let depth_key = crate::descriptor::dsv_record(depth).map(|r| r.resource as usize);
        let depth = depth_key.and_then(|k| t.texture_of(k));
        l.target_keys = views.iter().flatten().map(|r| r.resource as usize).chain(depth_key).collect();
        // A view the host cannot make keeps its slot: binding the rest would move every later
        // target down one, and `SV_TargetN` would write a surface this pass does not own.
        let made: Option<Vec<_>> = views
            .iter()
            .map(|slot| slot.and_then(|r| t.target_of(r)))
            .collect();
        let Some(made) = made else {
            l.targets_ready = false;
            l.targets = TargetFormats::default();
            l.target_keys.clear();
            l.list.set_render_targets(&[], None);
            l.list.targets_unmade();
            warn_once("a render target the host cannot make; the passes that use it are refused");
            return;
        };
        l.targets_ready = true;
        l.targets = TargetFormats {
            color: made.iter().map(|(_, format)| *format).collect(),
            depth: depth_key.and_then(|k| t.format_of(k)),
        };
        let color: Vec<_> = made.into_iter().map(|(texture, _)| texture).collect();
        // Debugging: no depth attachment at all.
        let drop_depth = env_set!("VICTORY_DEBUG_NO_DEPTH_ATTACH");
        if drop_depth {
            l.targets.depth = None;
        }
        l.list.set_render_targets(&color, depth.as_ref().filter(|_| !drop_depth));
        // A depth view whose texture the host has not made, or a debugging drop, is not "none".
        if depth_key.is_some() && (depth.is_none() || drop_depth) {
            l.list.targets_unmade();
        }
    });
}

/// `ClearRenderTargetView` against the attachment named by the descriptor.
pub(crate) fn clear_rtv(this: This, handle: u64, color: [f32; 4], rects: &[crate::list::Rect]) {
    with_list(this, |t, l| {
        if let Some(record) = crate::descriptor::rtv_record(handle)
            && let Some((texture, _)) = t.target_of(record)
        {
            trace_bump(record.resource as usize, 1);
            if rects.is_empty() {
                l.list.clear_render_target(&texture, color);
            } else {
                l.list.clear_render_target_rects(&texture, color, rects);
            }
        }
    });
}

#[inline(never)]
fn trace_clear_dsv(flags: u32, depth: f32) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 6 || (n % 40 == 0 && n < 3000) {
        tracing::info!(flags, depth, n, "ClearDepthStencilView");
    }
}

/// `ClearDepthStencilView`: depth (flag 1) and stencil (flag 2) are independent.
pub(crate) fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32) {
    if tracing_targets() {
        trace_clear_dsv(flags, depth);
    }
    // Neither rectangle bounds nor attachment mip/layer selection are represented by
    // NativeList's clear command. Do not widen an unsupported clear to the base texture.
    if count != 0 || flags & 3 == 0 {
        return;
    }
    let Some(record) = crate::descriptor::dsv_record(handle).filter(|r| r.native_dsv_base_view()) else {
        return;
    };
    if !crate::resource::native_dsv_clear_supported(record.resource) {
        return;
    }
    with_list(this, |t, l| {
        if let Some(tex) = t.texture_of(record.resource as usize) {
            l.list.clear_depth_stencil(
                &tex,
                (flags & 1 != 0).then_some(depth),
                (flags & 2 != 0).then_some(stencil),
            );
        }
    });
}

/// Shader-visible descriptor heaps by address range: start, end, sampler heap, count. The host
/// heap is made when a list first names the heap, from what the title wrote by then.
static HEAPS: Mutex<Vec<(u64, u64, bool, usize)>> = Mutex::new(Vec::new());

pub(crate) fn heap_created(start: u64, samplers: bool, count: usize) {
    let step = if samplers { 16 } else { 32 };
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((start, start + step * count as u64, samplers, count));
}

pub(crate) fn heap_released(start: u64) {
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|h| h.0 != start);
    with_title(|t| t.host.drop_heap(start));
}

/// The host heap the descriptor at `handle` is in (made now if it was not) and its index.
fn heap_of(t: &mut MetalTitle, handle: u64) -> Option<(Arc<super::list::NativeHeap<Metal>>, usize)> {
    if let Some(found) = t.host.heap_at(handle) {
        return Some(found);
    }
    let (start, _, samplers, count) = HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|h| (h.0..h.1).contains(&handle))?;
    let kind = if samplers {
        HeapKind::Sampler
    } else {
        HeapKind::Resource
    };
    let step = if samplers { 16 } else { 32 };
    match t.host.heap(kind, start, count) {
        Ok(heap) => {
            // What the title wrote before the heap was made.
            for i in 0..count as u64 {
                let _ = t.host.mirror(start + i * step);
            }
            t.host.heap_at(handle).or(Some((heap, 0)))
        }
        Err(e) => {
            tracing::warn!(error = %e, "no host descriptor heap");
            None
        }
    }
}

/// `VICTORY_DEFER_MIRRORS` (default on; `0` mirrors each view at its call, under the lock): a
/// view the title writes is queued, and mirrored by the next holder of `TITLE` before it does
/// anything else ([`with_title`]). Every reader of the host's heaps holds `TITLE`, so each sees
/// every view written before it took the lock, as before; the title's threads no longer wait for
/// the lock at each of the 15,000 views a second they write in the world.
fn defer_mirrors() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    record_no_title() || *ON.get_or_init(|| std::env::var_os("VICTORY_DEFER_MIRRORS").is_none_or(|v| v != "0"))
}

/// Views written and not mirrored yet, in the order written ([`defer_mirrors`]).
static MIRRORS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static MIRRORS_QUEUED: AtomicBool = AtomicBool::new(false);

/// Mirrors the views queued so far, each once (a view mirrors what its record says when it is
/// mirrored, so a second mirror of the same entry writes the same thing again), in the order they
/// were first written. Under `TITLE`.
fn mirror_queued(t: &mut MetalTitle) {
    if !MIRRORS_QUEUED.swap(false, Ordering::AcqRel) {
        return;
    }
    let _s = victory_platform::section!("mirror.queued");
    let queued = std::mem::take(&mut *MIRRORS.lock().unwrap_or_else(|e| e.into_inner()));
    let mut seen = std::collections::HashSet::with_capacity(queued.len());
    for handle in queued {
        if seen.insert(handle) {
            mirror_now(t, handle);
        }
    }
}

/// Mirrors the views queued so far now, if any: before a descriptor heap's memory is freed, as
/// the queued views read their records there.
pub(crate) fn mirror_queued_now() {
    if MIRRORS_QUEUED.load(Ordering::Acquire) {
        with_title(|_| ());
    }
}

/// The title wrote a view at `handle` (the call `descriptor::mirror` is on Windows).
pub(crate) fn mirror(handle: u64) {
    if defer_mirrors() {
        if FAILED.load(Ordering::Relaxed) {
            return;
        }
        MIRRORS.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
        MIRRORS_QUEUED.store(true, Ordering::Release);
        return;
    }
    with_title(|t| mirror_now(t, handle));
}

/// `VICTORY_MIRROR_FAST=1` (default off): [`mirror_now`] first copies the translation kept of the
/// slot's record, before the view's texture is looked at or the record decoded.
fn mirror_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MIRROR_FAST").is_some_and(|v| v == "1"))
}

fn mirror_now(t: &mut MetalTitle, handle: u64) {
    if mirror_fast() {
        match t.host.mirror_try_copy(handle) {
            super::host::FastMirror::Copied => return,
            super::host::FastMirror::Miss(heap, index, record) => {
                realize_view(t, crate::descriptor::view_of_record(record).as_ref());
                if let Err(e) = t.host.mirror_known(&heap, index, handle, record) {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 3000 {
                        tracing::info!(error = %e, handle = format!("{handle:#x}"), "a descriptor was not mirrored");
                    }
                }
                return;
            }
            super::host::FastMirror::NoHeap => {}
        }
    }
    {
        realize_view(t, crate::descriptor::view(handle).as_ref());
        if let Err(e) = t.host.mirror(handle) {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 3000 {
                tracing::info!(error = %e, handle = format!("{handle:#x}"), "a descriptor was not mirrored");
            }
        }
    }
}

/// Makes the host texture of the texture `view` names, if it has none yet; returns its key.
fn realize_view(t: &mut MetalTitle, view: Option<&crate::descriptor::View>) -> Option<usize> {
    {
        match view.cloned() {
            // A texture the title placed in its own memory has no resource object: the host
            // makes one the first time a view names it.
            Some(crate::descriptor::View::Placed(_, res, d)) if res[0] > 1 => {
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                let key = super::textures::placed_key(address, &res);
                if !t.host.knows(key)
                    && let Some(info) = crate::resource::placed_info(address, &res)
                    && let Some((pool, _)) = t.host.memory().resolve(address, 1)
                {
                    t.texture_placed(address, key, pool.id);
                    t.texture_created(key, info);
                    t.realize(key);
                }
                Some(key)
            }
            // A view of a texture object that no list has used yet.
            Some(
                crate::descriptor::View::Shader(r, _) | crate::descriptor::View::Unordered(r, ..),
            ) => {
                t.realize(r);
                Some(r)
            }
            _ => None,
        }
    }
}

/// `ClearUnorderedAccessView*` recorded so far (texture and buffer views), for the frame log.
static UAV_CLEARS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `ClearUnorderedAccessViewUint` (`float` false) or `...Float` of the view the title made at
/// CPU handle `cpu`: a buffer view's range set to the element `values` make, a texture view's mip
/// and slices (inside `rects`, if any) to `values` in the view's format. In order with the list's
/// other work, as the title recorded it.
pub(crate) fn clear_unordered(this: This, cpu: u64, values: [u32; 4], float: bool, rects: &[crate::list::Rect]) {
    use super::descriptors::Decoded;
    use crate::descriptor::View;
    let Some(view) = crate::descriptor::view(cpu) else {
        warn_once("an unordered access clear of a slot without a view");
        return;
    };
    with_list(this, |t, l| {
        let key = realize_view(t, Some(&view));
        let decoded = t.host.decode_view(&view);
        match (decoded, key) {
            (Some(Decoded::Buffer { addr, size, .. }), _) => {
                let (dxgi, stride, flags) = super::descriptors::unordered_buffer_element(&view).unwrap_or((0, 0, 1));
                let Some((pattern, words)) = super::uav_clear::buffer_pattern(dxgi, stride, flags & 1 != 0, values, float) else {
                    warn_once("an unordered access clear of a buffer view of a format the host does not pack");
                    return;
                };
                if !rects.is_empty() {
                    warn_once("an unordered access clear of a buffer view with rectangles (cleared whole)");
                }
                UAV_CLEARS.fetch_add(1, Ordering::Relaxed);
                let len = size as usize / (4 * words) * (4 * words);
                l.list.clear_unordered_buffer(addr, len, pattern, words);
            }
            // A view of a texture (one with no description, too: mip 0, every slice, its own
            // format, as D3D12's null description).
            (decoded @ (Some(Decoded::Image { .. }) | None), Some(key)) => {
                let (mip, slices, format) = match decoded {
                    Some(Decoded::Image { mips, slices, format, .. }) => (mips.map_or(0, |m| m.0), slices, format),
                    _ if matches!(view, View::Unordered(_, _, None)) => (0, None, None),
                    _ => {
                        warn_once("an unordered access clear of a view the host does not decode");
                        return;
                    }
                };
                let (Some(texture), Some(own)) = (t.texture_of(key), t.format_of(key)) else {
                    warn_once("an unordered access clear of a texture with no host texture");
                    return;
                };
                let Some((format, value)) = super::uav_clear::texture_value(format.unwrap_or(own), values, float) else {
                    warn_once("an unordered access clear of a texture format the host cannot write");
                    return;
                };
                let desc = victory_backend::resources::ViewDesc {
                    cube: false,
                    format,
                    mips: (mip as usize, 1),
                    slices: slices.map_or((0, usize::MAX), |(first, count)| (first as usize, count as usize)),
                };
                let texture = match victory_backend::resources::ResourceBackend::create_texture_view(&t.host.backend, &texture, &desc) {
                    Ok(v) => Arc::new(v),
                    Err(e) => {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| tracing::warn!(error = %e, "native host drops an unordered access clear: no view of its texture (first time)"));
                        return;
                    }
                };
                UAV_CLEARS.fetch_add(1, Ordering::Relaxed);
                trace_bump(key, 1);
                // What the GPU wrote there is not to be uploaded over from title memory.
                t.host.note_view_written(key);
                l.list.clear_unordered_texture(&texture, value, rects);
            }
            _ => warn_once("an unordered access clear of a view the host does not decode"),
        }
    });
}

// --- list recording ---

/// `VICTORY_DROP_PROGRAMS=<hash>,<hash>,...` (16-digit shader hashes, as the logs print them; unset:
/// none): every draw and dispatch of a pipeline with one of these programs is dropped, as a
/// refused one is (counted among the dropped work). For measuring what a pass costs, and what the
/// picture loses without it: the title's ray-tracing structure build, say. Off by default.
fn drop_programs() -> Option<&'static std::collections::HashSet<String>> {
    static SET: OnceLock<Option<std::collections::HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| {
        let set = programs_dropped(
            std::env::var("VICTORY_DROP_PROGRAMS").ok().as_deref(),
            std::env::var("VICTORY_SKIP_MOTION_BLUR").ok().as_deref(),
        );
        (!set.is_empty()).then_some(set)
    })
    .as_ref()
}

/// The title's motion blur downsample, four variants of `CS_MotionBlurDownSample*` (names in
/// passmap/names.tsv). Its later passes then find no movement and blur nothing.
const MOTION_BLUR_DOWNSAMPLE: [&str; 4] =
    ["51e19585b4753814", "aaabcd7a8ec90db8", "9f3ecb8d133084bf", "2a00e6082220d9a5"];

/// The programs whose work is dropped: `VICTORY_DROP_PROGRAMS`' hashes, and with
/// `VICTORY_SKIP_MOTION_BLUR` set (anything but empty or `0`) the motion blur's downsample.
///
/// `VICTORY_SKIP_MOTION_BLUR=1` (off by default): at 12-14 frames a second the blur, which is by
/// the movement of one frame, smears twice as long as at the console's 30 and its tiles paste
/// blocks of an older picture on camera turns. Found by mandy 504ea0e41 / voidopcode a0aa988
/// (GPL-3.0); leaving out a later pass instead pastes stale tiles.
fn programs_dropped(list: Option<&str>, motion_blur: Option<&str>) -> std::collections::HashSet<String> {
    let mut set: std::collections::HashSet<String> = list
        .unwrap_or("")
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| h.len() == 16)
        .collect();
    if motion_blur.is_some_and(|v| !matches!(v.trim(), "" | "0")) {
        set.extend(MOTION_BLUR_DOWNSAMPLE.iter().map(|h| (*h).to_owned()));
    }
    set
}

/// `VICTORY_UNLOCKED_ROOT_ARGS` (default on; `0` restores the old path): `SetPipelineState` and
/// the root constants, views and tables take only the list's own lock, not `TITLE`, when what
/// they change is plain data of that list. They are most of the title's calls (some 20,000 a
/// second in the world), each held `TITLE` for under a microsecond and waited some 30 for it.
/// docs/native-host.md, "Fewer waits for `TITLE`".
fn unlocked_root_args() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    record_no_title() || *ON.get_or_init(|| std::env::var_os("VICTORY_UNLOCKED_ROOT_ARGS").is_none_or(|v| v != "0"))
}

/// Runs `f` on a title list's recording under the list's own lock alone. Sound only for an `f`
/// that clones and drops no `Arc` (their counts are shared with what other lists and the host
/// hold, under `TITLE`) and calls nothing of the host: the list's lock already keeps out every
/// other access to the list (`with_list` and `submit` take it too). No lock is taken inside it, so
/// taking it without `TITLE` cannot deadlock with those that take `TITLE` first.
fn with_list_alone<R>(this: This, f: impl FnOnce(&mut MetalList) -> R) -> Option<R> {
    if this.is_null() || FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let list = crate::list::native(this);
    let mut list = list.lock().unwrap_or_else(|e| e.into_inner());
    Some(f(&mut list))
}

/// `ResourceBarrier` (any barrier): the list's next dispatch runs after what it recorded before
/// (`VICTORY_CONCURRENT_DISPATCH`). A flag of the list's own, set under its lock alone.
pub(crate) fn barrier(this: This) {
    with_list_alone(this, |l| l.list.barrier());
}

/// [`barrier`], logged with `what` for a traced list (`VICTORY_TRACE_DISPATCHES`).
pub(crate) fn barrier_with(this: This, what: impl FnOnce() -> String) {
    trace_list_event(this, || format!("barrier {}", what()));
    barrier(this);
}

/// `VICTORY_FLUSH_IS_BARRIER=1` (default off, not measured yet: ignored, as before): the newer lists' 0x470, the
/// title's pipeline flush, orders the list's next dispatch after the ones before it.
pub(crate) fn flush_x(this: This, arg: u64) {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FLUSH_IS_BARRIER").is_some_and(|v| v == "1"));
    trace_list_event(this, || format!("flush 0x470 arg={arg:#x}{}", if on { "" } else { " (ignored)" }));
    if on {
        barrier(this);
    }
}

/// `VICTORY_TRACE_DISPATCHES=<hash>,...`: from `VICTORY_TRACE_DISPATCHES_FROM` seconds (default
/// 240), a list that records a dispatch of one of these programs is traced until its reset: every
/// dispatch it records (program, groups, whether it is ordered after the one before) and every
/// barrier, barrier group and flush between them, as `dispatch trace` lines (20,000 at most).
fn traced_programs() -> Option<&'static std::collections::HashSet<String>> {
    static SET: OnceLock<Option<std::collections::HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| {
        let v = std::env::var("VICTORY_TRACE_DISPATCHES").ok()?;
        let set: std::collections::HashSet<String> =
            v.split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| h.len() == 16).collect();
        (!set.is_empty()).then_some(set)
    })
    .as_ref()
}

static TRACED_LISTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn tracing_window() -> bool {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static FROM: OnceLock<u64> = OnceLock::new();
    static LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let start = START.get_or_init(std::time::Instant::now);
    let from = *FROM.get_or_init(|| {
        std::env::var("VICTORY_TRACE_DISPATCHES_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(240)
    });
    start.elapsed().as_secs() >= from && LINES.fetch_add(1, Ordering::Relaxed) < 20_000
}

fn trace_list_event(this: This, what: impl FnOnce() -> String) {
    if traced_programs().is_none() || !TRACED_LISTS.lock().unwrap_or_else(|e| e.into_inner()).contains(&(this as usize)) {
        return;
    }
    if tracing_window() {
        tracing::info!("dispatch trace list={this:p} {}", what());
    }
}

/// After a dispatch is recorded in `l` (title list `this`): traced as above.
fn trace_dispatch_recorded(l: &MetalList, this: This, how: &str) {
    let Some(set) = traced_programs() else { return };
    let hash = crate::pipeline::native_stages(l.pipeline as This)
        .and_then(|(stages, _)| stages.first().map(|(_, s)| s.hash.clone()))
        .unwrap_or_else(|| format!("{:#x}", l.pipeline));
    {
        let mut marked = TRACED_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        if set.contains(&hash) && !marked.contains(&(this as usize)) {
            marked.push(this as usize);
        }
    }
    let barrier = match l.list.cmds.last() {
        Some(super::list::Cmd::Dispatch { barrier, .. }) => *barrier,
        _ => false,
    };
    let traced = if set.contains(&hash) { " TRACED" } else { "" };
    trace_list_event(this, || format!("dispatch {hash}{traced} {how} ordered_after_previous={barrier}"));
}

pub(crate) fn set_pipeline(this: This, pipeline: This) {
    // A number: no `Arc` (the pipeline is looked up at the next draw, under the lock).
    if unlocked_root_args() {
        with_list_alone(this, |l| l.pipeline = pipeline as usize);
        return;
    }
    with_list_nt(this, |l| l.pipeline = pipeline as usize);
}

/// The host pipeline of title pipeline `key` for a draw into `targets`, made at first use. A
/// console pipeline's state names no target formats, so it is made again for each set of targets.
fn pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats) -> Pipe<Metal> {
    let made = pipe_made(t, key, targets);
    if record_no_title() {
        // What the title now caches, for the recording calls that do not take `TITLE`.
        let cached = t.pipelines.contains_key(&key);
        let fast = match &made {
            Pipe::Compute(pso) => Some(Fast::Compute(pso.clone())),
            Pipe::Render(pso, binding) => Some(Fast::Render(pso.clone(), binding.clone())),
            _ => None,
        };
        if let Some(fast) = fast
            && (cached || t.console_pipes.contains_key(&(key, targets.clone())))
        {
            let mut g = PIPES.write().unwrap_or_else(|e| e.into_inner());
            let s = g.get_or_insert_default();
            if cached {
                s.plain.insert(key, fast);
            } else {
                s.console.insert((key, targets.clone()), fast);
            }
        }
    }
    made
}

fn pipe_made(t: &mut MetalTitle, key: usize, targets: &TargetFormats) -> Pipe<Metal> {
    let lookup = victory_platform::section!("pipeline.lookup");
    if let Some(p) = t.pipelines.get(&key) {
        return p.clone();
    }
    let console_key = (key, targets.clone());
    if let Some(p) = t.console_pipes.get(&console_key) {
        return p.clone();
    }
    drop(lookup);
    // `VICTORY_DROP_PROGRAMS`: the title's work with these programs is dropped (an experiment).
    if let Some(drop) = drop_programs()
        && let Some((stages, _)) = crate::pipeline::native_stages(key as This)
        && stages.iter().any(|(_, s)| drop.contains(&s.hash))
    {
        t.pipelines.insert(key, Pipe::Skipped);
        return Pipe::Skipped;
    }
    let _make = victory_platform::section!("pipeline.make");
    // A cold first world frame binds ~1,300 pipelines; translating them all here holds the frame
    // past the title's watchdog. Once the frame has spent its budget, a pipeline whose shaders are
    // not translated yet is put off: its work is dropped this time (not cached, so a later draw
    // makes it), and its shaders go to the front of the prewarm pool.
    let frame = crate::frame::current();
    let left = frame_left();
    if left.is_zero()
        && let Some((stages, _)) = crate::pipeline::native_stages(key as This)
        && stages.iter().any(|(_, s)| !s.native_ready())
    {
        for (_, s) in stages.iter().filter(|(_, s)| !s.native_ready()) {
            crate::pipeline::prewarm_next(s);
        }
        PUT_EVENTS.fetch_add(1, Ordering::Relaxed);
        let n = PUT_OFF.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(frame, put_off = n, "pipelines put off for their translations so far");
        }
        return Pipe::Refused;
    }
    // A pipeline Metal is still compiling when the budget ends is put off the same way.
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let counted = (super::paths::logged() || crate::stats::collecting()).then(|| path_of(key)).flatten();
    super::paths::take_reason();
    let (made, console) = make_pipe(t, key, targets);
    t.made.insert(key);
    if t.shaders.put_off != put_off {
        return made;
    }
    if let Some((origin, kind)) = counted {
        let why = match &made {
            Pipe::Refused => Some(super::paths::take_reason().unwrap_or_else(|| "no reason logged".into())),
            Pipe::Skipped => Some("a guessed slot without a vertex stage".into()),
            _ => None,
        };
        super::paths::made(origin, kind, why.as_deref());
    }
    if console {
        t.console_pipes.insert(console_key, made.clone());
    } else {
        t.pipelines.insert(key, made.clone());
    }
    made
}

/// The device method title pipeline `key` came from and its kind, for `native::paths`.
fn path_of(key: usize) -> Option<(super::paths::Origin, super::paths::Kind)> {
    let origin = crate::pipeline::origin(key as This)?;
    let (stages, _) = crate::pipeline::native_stages(key as This)?;
    Some((origin, super::paths::Kind::of(stages.iter().map(|s| s.0))))
}

/// What the current frame has left of its budget for new pipelines (zero: spent).
fn frame_left() -> std::time::Duration {
    if let Some(until) = WAIT_UNTIL.with(|w| w.get()) {
        // `VICTORY_WAIT_PIPELINES=1`: a draw waits for its pipeline; the budget is what is left of its wait.
        return until.saturating_duration_since(std::time::Instant::now());
    }
    BUDGET.lock().unwrap_or_else(|e| e.into_inner()).left(crate::frame::current(), std::time::Instant::now(), crate::prewarm::FIRST_BIND_BUDGET)
}

/// How long a new pipeline may hold the current frame while Metal makes it: what the frame has
/// left of its budget; past it, the few ms a pipeline the disk cache and the archive hold takes
/// (so a warm frame that outlasts its budget puts none off), until one is not made in them; then
/// nothing. A cold world frame asks for some 800 past its budget: 20 ms each would be 16 s.
fn compile_wait(t: &MetalTitle) -> std::time::Duration {
    const ARCHIVED: std::time::Duration = std::time::Duration::from_millis(20);
    /// The frame last past its budget, and the pipelines put off before that.
    static PAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let left = frame_left();
    if !left.is_zero() {
        return left;
    }
    let frame = crate::frame::current();
    let mut past = PAST.lock().unwrap_or_else(|e| e.into_inner());
    if past.0 != frame {
        *past = (frame, t.shaders.put_off);
    }
    if past.1 == t.shaders.put_off { ARCHIVED } else { left }
}

/// When this frame made its first new pipeline, and pipelines put off since ([`pipe`]).
static BUDGET: Mutex<crate::prewarm::FrameBudget> = Mutex::new(crate::prewarm::FrameBudget::new());
static PUT_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Every decision to put a pipeline off, repeats included (`PUT_OFF` counts the first only).
static PUT_EVENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// While a draw waits for its pipeline (`VICTORY_WAIT_PIPELINES=1`): when it stops waiting.
    static WAIT_UNTIL: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAIT_PIPELINES=1` (default off): a draw whose render pipeline is put off (its shaders
/// not translated within the frame's budget, or Metal still compiling) waits for it, up to
/// [`WAIT_PIPELINES_MAX`], instead of being dropped; past that it is dropped and logged.
fn wait_pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_WAIT_PIPELINES"))
}

const WAIT_PIPELINES_MAX: std::time::Duration = std::time::Duration::from_secs(2);
/// Draws that waited, those that got their pipeline, and the time spent waiting (microseconds).
static WAITED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs a translation `what` names on a thread of its own, once at a time per name, for a
/// pipeline put off past the frame's budget ([`guess`]).
fn put_off(what: String, translate: impl FnOnce() + Send + 'static) {
    PUT_EVENTS.fetch_add(1, Ordering::Relaxed);
    static RUNNING: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    if !RUNNING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(what.clone()) {
        return;
    }
    let n = PUT_OFF.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(put_off = n, "pipelines put off for their translations so far");
    }
    let _ = std::thread::Builder::new().name("shader-put-off".into()).spawn(move || {
        crate::prewarm::lower_priority();
        translate();
        if let Some(r) = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            r.remove(&what);
        }
    });
}

/// Work dropped because its pipeline has no host pipeline.
static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A draw into `l`'s targets that the host drops, counted per target for the trace.
fn trace_drop(l: &MetalList) {
    l.target_keys.iter().for_each(|&k| trace_bump(k, 2));
}

/// A dropped draw or execution, by what it was (its shaders and targets), for the frame trace.
pub(crate) fn trace_drop_pipe(key: String) {
    let mut d = DROP_PIPES.lock().unwrap_or_else(|e| e.into_inner());
    match d.iter_mut().find(|(k, _)| *k == key) {
        Some((_, n)) => *n += 1,
        None => d.push((key, 1)),
    }
}

/// Work dropped since the last present, by reason, for the `VICTORY_TRACE_TARGETS` frame line.
pub(crate) fn trace_reason(why: &'static str) {
    crate::stats::dropped(why);
    if tracing_targets() {
        let mut r = DROP_REASONS.lock().unwrap_or_else(|e| e.into_inner());
        match r.iter_mut().find(|(w, _)| *w == why) {
            Some((_, n)) => *n += 1,
            None => r.push((why, 1)),
        }
    }
}

/// Counts a draw or dispatch the host drops, and warns the first time for each `why`.
fn dropped(why: &'static str) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    warn_once(why);
    trace_reason(why);
}

/// A warning logged once per distinct `what` for the run.
pub(crate) fn warn_once(what: &'static str) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        seen.push(what);
        tracing::warn!("native host drops work: {what} (first time; counted in \"native draws so far\")");
    }
}

/// Draws the title recorded, and those that went on to the host list.
static RECORDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ENCODED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Presents whose resource had no host texture.
static NO_TEXTURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(draws recorded, draws handed to the host list, draws dropped for want of a host pipeline,
/// presents that found no host texture)`, for the frame log.
pub(crate) fn draw_counts() -> (u64, u64, u64, u64) {
    (
        RECORDED.load(Ordering::Relaxed),
        ENCODED.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed),
        NO_TEXTURE.load(Ordering::Relaxed),
    )
}

/// The frame log's line of native draw counters, and the commands dropped by kind (kept out of
/// `PresentX`, whose frame it would otherwise enlarge).
#[inline(never)]
pub(crate) fn log_draw_counts(frame: u64) {
    let (recorded, encoded, no_pipeline, no_texture) = draw_counts();
    let (mesh, mesh_indirect, _, copies, _) = crate::list::dropped_kinds();
    let copies_recorded = COPIES[0].load(Ordering::Relaxed);
    let indirect = crate::list::indirect_dropped();
    let (r, heap_cleared, [dropped_unset_root, dropped_unmapped, dropped_failed]) =
        with_title(|t| (t.host.backend.residency_counts(), t.host.cleared(), [t.host.unset_roots(), t.host.unmapped(), t.host.failed()])).unwrap_or_default();
    // Indirect records bounded on the GPU (`victory_metal::indirect`): sanitized, cut, run empty.
    let s = with_title(|t| t.host.backend.indirect_sanitized()).unwrap_or_default();
    let uav_clears = UAV_CLEARS.load(Ordering::Relaxed);
    // The indirect light's estimate (`native::ambient`): passes run after the resolve, the
    // radiance and the air programs.
    let [ambient_resolve, ambient_radiance, ambient_air, ambient_cube, ambient_alpha, ambient_reflect] = with_title(|t| t.host.backend.ambient_encoded()).unwrap_or_default();
    tracing::info!(frame, ambient_resolve, ambient_radiance, ambient_air, ambient_cube, ambient_alpha, ambient_reflect, recorded, encoded, no_pipeline, no_texture, mesh, mesh_indirect, indirect, texture_copies = copies, copies_recorded, use_resource = r.use_resource, heap_resources = r.heap_resources, heap_entries = r.heap_entries, heap_allocations = r.heap_allocations, heap_set_mb = r.heap_set_bytes >> 20, heap_cleared, dropped_unset_root, dropped_unmapped, dropped_failed, indirect_sanitized = s.records, indirect_cut = s.cut, indirect_emptied = s.emptied, uav_clears, "native draws so far");
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var_os("VICTORY_TRACE_SHADER_CACHE").is_some_and(|v| !v.is_empty() && v != "0")) {
        let (shaders_cached, shaders_translated) = crate::shader_cache::counts();
        let (libraries_cached, libraries_converted) = victory_metal::disk::counts();
        tracing::info!(frame, shaders_cached, shaders_translated, libraries_cached, libraries_converted, "native shader cache so far");
    }
    super::descriptor_trace::log(frame);
    super::paths::log(frame);
}

/// A title pipeline object's host pipeline: its shaders translated for the host, then converted.
/// The second result says the pipeline depends on the draw's targets.
pub(crate) fn make_pipe(t: &mut MetalTitle, key: usize, targets: &TargetFormats) -> (Pipe<Metal>, bool) {
    let Some((stages, graphics)) = crate::pipeline::native_stages(key as This) else {
        return (Pipe::Refused, false);
    };
    let graphics = graphics.map(|g| {
        if g.names_targets() {
            (g, false)
        } else {
            (super::console_state::graphics_state_for(&g, targets.color.clone(), targets.depth), true)
        }
    });
    let console = graphics.as_ref().is_some_and(|g| g.1);
    if console && env_set!("VICTORY_TRACE_BIND") {
        tracing::info!(pipeline = key, ?targets, state = ?graphics.as_ref().map(|g| &g.0), "console pipeline state at its draw");
    }
    let graphics = graphics.map(|g| g.0);
    (make_host_pipe(t, stages, graphics), console)
}

/// The host pipeline of compute pipeline `key` for dispatches of thread counts, made at first
/// use: its shader translated for them (`Options::thread_counts`).
fn thread_pipe(t: &mut MetalTitle, key: usize) -> Pipe<Metal> {
    if let Some(p) = t.thread_pipes.get(&key) {
        return p.clone();
    }
    if frame_left().is_zero()
        && let Some(s) = crate::pipeline::compute_shader(key as This)
        && !s.threads_ready()
    {
        put_off(format!("{} threads", s.hash), move || drop(s.native_threads_shader()));
        return Pipe::Refused;
    }
    let (hash, shader) = crate::pipeline::native_threads(key as This);
    let name = format!("compute {hash} by thread counts");
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let made = match shader {
        Ok(cs) => t.compute_pipe(&cs, &name),
        Err(e) => {
            t.refused_translation(&name, e);
            Pipe::Refused
        }
    };
    if t.shaders.put_off == put_off {
        t.thread_pipes.insert(key, made.clone());
    }
    made
}

fn make_host_pipe(
    t: &mut MetalTitle,
    stages: Vec<(&'static str, Arc<crate::pipeline::Shader>)>,
    graphics: Option<super::state::Graphics>,
) -> Pipe<Metal> {
    if stages.is_empty() && graphics.as_ref().is_some_and(|g| g.is_guessed()) {
        return Pipe::Skipped;
    }
    if crate::pipeline::stream_pipelines() && !graphics.as_ref().is_some_and(|g| g.is_guessed()) {
        return described_pipe(t, &stages, graphics);
    }
    let name = stages
        .iter()
        .map(|(stage, s)| format!("{stage} {}", s.hash))
        .collect::<Vec<_>>()
        .join(" ");
    let mut hosts = Vec::new();
    for (stage, shader) in &stages {
        match shader.native() {
            Ok(h) => hosts.push((*stage, h.clone())),
            Err(e) => {
                t.refused_translation(&name, e.to_string());
                return Pipe::Refused;
            }
        }
    }
    let find = |stage: &str| hosts.iter().find(|h| h.0 == stage).map(|h| &*h.1);
    match graphics {
        None => match find("compute") {
            Some(cs) => t.compute_pipe(cs, &name),
            None => Pipe::Refused,
        },
        Some(g) if g.is_guessed() => match hosts.iter().find(|h| h.0 == "vertex") {
            Some((_, vs)) => Pipe::Guess(Arc::new(Guessed {
                vs_source: stages.iter().find(|s| s.0 == "vertex").expect("a vertex stage").1.clone(),
                vs: vs.clone(),
                ps: hosts.iter().find(|h| h.0 == "pixel").map(|h| h.1.clone()),
                name,
                state: g.clone(),
                made: Default::default(),
            })),
            None => Pipe::Refused,
        },
        Some(g) => match find("vertex") {
            Some(vs) => t.render_pipe(vs, find("pixel"), &g, &name),
            None => {
                t.refused_translation(&name, "a graphics pipeline without a vertex shader".into());
                Pipe::Refused
            }
        },
    }
}

/// `VICTORY_REFUSE_HASHES=<hash>[,<hash>...]`: pipelines with any of these shaders (16-hex
/// hashes as logged) are refused as if their translation had failed, their work dropped. For
/// tests that take one program out of a frame (did turning it on change the picture?).
fn refused_by_switch(hash: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let list: Vec<String> = std::env::var("VICTORY_REFUSE_HASHES")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        if !list.is_empty() {
            tracing::warn!(?list, "VICTORY_REFUSE_HASHES: pipelines with these shaders are refused");
        }
        list
    });
    list.iter().any(|h| h == hash)
}

/// With `VICTORY_STREAM_PIPELINES=1`: the host pipeline of a pipeline whose stages are D3D12's
/// (a stream or a compute description of the title's own containers), as `native::paths::plan`
/// says. A compute stage makes a compute pipeline whatever state a stream gave it; a mesh stage
/// takes the vertex stage's place (the backend makes a Metal mesh pipeline of it). The page table
/// is given to these as to guessed ones (`shaders::unsupported`).
fn described_pipe(
    t: &mut MetalTitle,
    stages: &[(&'static str, Arc<crate::pipeline::Shader>)],
    graphics: Option<super::state::Graphics>,
) -> Pipe<Metal> {
    let name = stages.iter().map(|(stage, s)| format!("{stage} {}", s.hash)).collect::<Vec<_>>().join(" ");
    if let Some(h) = stages.iter().find(|(_, s)| refused_by_switch(&s.hash)) {
        t.shaders.refuse_pipeline(&name, "refused by VICTORY_REFUSE_HASHES");
        tracing::debug!(hash = %h.1.hash, "a pipeline refused by VICTORY_REFUSE_HASHES");
        return Pipe::Refused;
    }
    let names: Vec<&str> = stages.iter().map(|s| s.0).collect();
    let plan = match super::paths::plan(&names) {
        Ok(p) => p,
        Err(why) => {
            t.shaders.refuse_pipeline(&name, why);
            return Pipe::Refused;
        }
    };
    let mut hosts = Vec::new();
    for (stage, shader) in stages {
        match shader.native() {
            Ok(h) => hosts.push((*stage, h.clone())),
            Err(e) => {
                t.refused_translation(&name, e.to_string());
                return Pipe::Refused;
            }
        }
    }
    let find = |stage: &str| hosts.iter().find(|h| h.0 == stage).map(|h| &*h.1);
    let (made, record) = match plan {
        super::paths::Plan::Compute => {
            let made = t.compute_pipe(find("compute").expect("planned"), &name);
            if let Pipe::Compute(pso) = &made
                && let Some(role) = stages.iter().find(|s| s.0 == "compute").and_then(|s| s.1.ambient)
            {
                pso.ambient.set(Some(role));
            }
            (made, stages.iter().find(|s| s.0 == "compute").map(|s| super::pipeline_list::Record::Compute(s.1.hash.clone())))
        }
        super::paths::Plan::Render { first } => match graphics {
            Some(g) => {
                let made = t.render_pipe(find(first).expect("planned"), find("pixel"), &g, &name);
                let stages = stages.iter().map(|(s, sh)| (s.to_string(), sh.hash.clone())).collect();
                (made, Some(super::pipeline_list::Record::Render(stages, Box::new(g))))
            }
            None => {
                t.shaders.refuse_pipeline(&name, "a plain graphics description (no state kept)");
                (Pipe::Refused, None)
            }
        },
    };
    if matches!(made, Pipe::Compute(_) | Pipe::Render(..))
        && let Some(r) = record
    {
        super::pipeline_list::made(r);
    }
    made
}

/// The shader path's counters: pipelines made and cached, refusals by reason.
pub fn shader_stats() -> Option<super::shaders::ShaderStats> {
    with_title(|t| t.shaders.clone())
}

/// Makes title pipeline `key` the compute pipeline of a pre-translated DXIL container with the
/// given group size (what a translated shader's pipeline is made of); for diagnostics and tests.
pub fn install_compute_pipeline(key: usize, dxil: &[u8], threads: [usize; 3]) -> Result<(), String> {
    with_title(|t| {
        let pso = t.host.compute_pipeline(dxil, threads)?;
        t.pipelines.insert(key, Pipe::Compute(pso));
        Ok(())
    })
    .unwrap_or_else(|| Err("no native host GPU".into()))
}

#[cfg(test)]
pub(crate) fn install_test_render_pipeline(
    key: usize,
    pso: Arc<<Metal as victory_backend::resources::GraphicsBackend>::RenderPipeline>,
) {
    with_title(|t| {
        t.pipelines.insert(key, Pipe::Render(pso, None));
    });
}

pub(crate) fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if record_no_title()
        && !tracing_record_writers()
        && with_list_nt(this, |l| {
            let Some(Fast::Compute(pso)) = snapshot_pipe(l.pipeline, &TargetFormats::default()) else { return false };
            l.list.set_compute_pipeline(&pso);
            if let Err(e) = l.list.dispatch(x, y, z) {
                tracing::warn!(error = %e, "dispatch");
            }
            trace_dispatch_recorded(l, this, &format!("{x}x{y}x{z}"));
            true
        }) == Some(true)
    {
        return;
    }
    with_list(this, |t, l| match compute_pipe(t, l.pipeline) {
        Compute::Made(pso) => {
            trace_record_dispatch(t, l, "ran");
            l.list.set_compute_pipeline(&pso);
            if let Err(e) = l.list.dispatch(x, y, z) {
                tracing::warn!(error = %e, "dispatch");
            }
            trace_dispatch_recorded(l, this, &format!("{x}x{y}x{z}"));
        }
        Compute::Later(later) => {
            trace_record_dispatch(t, l, "held");
            l.list.dispatch_later(&later, [x, y, z], None, None);
            trace_dispatch_recorded(l, this, &format!("{x}x{y}x{z} held"));
        }
        Compute::None => {
            // A frame capture keeps it, marked refused (`capture`): the oracle runs it from there.
            if super::capture::armed() {
                l.list.note_refused(l.pipeline, [x, y, z], None, None);
            }
            dropped_dispatch(t, l, &format!("groups [{x}, {y}, {z}]"))
        }
    });
}

/// Makes the pipelines earlier runs made (`super::pipeline_list`) on background threads: half
/// the cores, at the utility QoS class; their builders share this backend's archive.
fn start_pipeline_list() {
    let _ = std::thread::Builder::new().name("pipeline-list-start".into()).spawn(|| {
        let n = victory_platform::cpu::parallelism().map_or(4, |n| n / 2).max(1);
        let builders = with_title(|t| (0..n).filter_map(|_| t.host.backend.pipeline_builder().ok()).collect::<Vec<_>>());
        if let Some(b) = builders.filter(|b| !b.is_empty()) {
            super::pipeline_list::rebuild_in_run(b);
        }
    });
}

/// A dispatch's host pipeline ([`compute_pipe`]).
enum Compute {
    Made(Arc<super::list::ComputePso<Metal>>),
    /// Put off past the frame's budget: the dispatch is recorded with it and held until it is
    /// made ([`super::list::LaterCompute`]).
    Later(Arc<super::list::LaterCompute<Metal>>),
    /// Refused, or not a compute pipeline: the dispatch is dropped.
    None,
}

/// The host pipeline of title compute pipeline `key` for a dispatch ([`pipe`]); one put off is
/// [`Compute::Later`] unless `VICTORY_PUT_OFF_DROPS=1` ([`hold_put_off`]).
fn compute_pipe(t: &mut MetalTitle, key: usize) -> Compute {
    let before = (t.shaders.put_off, PUT_OFF.load(Ordering::Relaxed));
    match pipe(t, key, &TargetFormats::default()) {
        Pipe::Compute(pso) => Compute::Made(pso),
        _ if t.settle_later.is_some() && before != (t.shaders.put_off, PUT_OFF.load(Ordering::Relaxed)) => {
            t.stats.later += 1;
            Compute::Later(Arc::new(super::list::LaterCompute::new(key)))
        }
        _ => Compute::None,
    }
}

/// `VICTORY_PUT_OFF_DROPS=1` drops a dispatch whose pipeline the frame's budget put off, as
/// before. By default it is recorded and its list segment held until the pipeline is made
/// ([`super::list::LaterCompute`]): dropping it lost what it writes, and a cold world entry
/// stopped for good (docs/native-host.md, "Put-off dispatches are held, not dropped").
fn hold_put_off() -> bool {
    !env_set!("VICTORY_PUT_OFF_DROPS")
}

/// [`super::title::Title::settle_later`]: title compute pipeline `key` as a held dispatch's
/// pipeline, if it is made by now. Waits for nothing: a pipeline Metal is still compiling, or
/// whose shader is not translated yet, is `None` (asked again at the next pump), and a retry is
/// not counted as another put-off.
fn settle_later(t: &mut MetalTitle, key: usize) -> Option<Option<Arc<super::list::ComputePso<Metal>>>> {
    let compute = |p: &Pipe<Metal>| match p {
        Pipe::Compute(c) => Some(c.clone()),
        _ => None,
    };
    if let Some(p) = t.pipelines.get(&key) {
        return Some(compute(p));
    }
    if let Some((stages, _)) = crate::pipeline::native_stages(key as This)
        && stages.iter().any(|(_, s)| !s.native_ready())
    {
        for (_, s) in stages.iter().filter(|(_, s)| !s.native_ready()) {
            crate::pipeline::prewarm_next(s);
        }
        return None;
    }
    let (wait, put_off) = (t.compile_wait, t.shaders.put_off);
    t.compile_wait = std::time::Duration::ZERO;
    let (made, console) = make_pipe(t, key, &TargetFormats::default());
    let still = t.shaders.put_off != put_off;
    (t.compile_wait, t.shaders.put_off) = (wait, put_off);
    if still {
        return None;
    }
    t.made.insert(key);
    if !console {
        t.pipelines.insert(key, made.clone());
    }
    Some(compute(&made))
}

/// A dispatch dropped for want of a host compute pipeline; with `VICTORY_TRACE_TARGETS`, counted
/// by its shader, `how` (group counts, or indirect) and the textures its tables hold as
/// unordered-access views (what it may have written) for the frame line.
fn dropped_dispatch(t: &MetalTitle, l: &MetalList, how: &str) {
    dropped("a dispatch without a host compute pipeline");
    trace_record_dispatch(t, l, "dropped");
    if tracing_targets() {
        let uavs: Vec<String> = t
            .host
            .table_uav_textures(l.list.compute_args())
            .into_iter()
            .map(|r| {
                let i = crate::resource::texture_info(r as This);
                let (f, w, h) = i.map_or((0, 0, 0), |i| (i.format, i.width, i.height));
                format!("{r:#x} fmt {f} {w}x{h}")
            })
            .collect();
        trace_drop_pipe(format!("{:?} {how} uavs {uavs:?}", stage_hashes(l.pipeline)));
    }
}

/// The stages of title pipeline `pipeline` with their shader hashes (for traces).
fn stage_hashes(pipeline: usize) -> Vec<String> {
    crate::pipeline::native_stages(pipeline as This)
        .map(|(stages, _)| stages.iter().map(|(s, sh)| format!("{s} {}", sh.hash)).collect())
        .unwrap_or_default()
}

/// `DispatchX` with thread counts (`crate::list::dispatch_x`). Without the translation for
/// them it is dropped: run as group counts, its lanes past the counts would write over memory
/// that is not theirs.
pub(crate) fn dispatch_threads(this: This, threads: [u32; 3]) {
    with_list(this, |t, l| match thread_pipe(t, l.pipeline) {
        Pipe::Compute(pso) => {
            l.list.set_compute_pipeline(&pso);
            if let Err(e) = l.list.dispatch_threads(threads) {
                tracing::warn!(error = %e, "dispatch of thread counts");
            }
            trace_dispatch_recorded(l, this, &format!("threads {threads:?}"));
        }
        _ => dropped("a dispatch of thread counts without a host compute pipeline"),
    });
}

/// `IASetPrimitiveTopology`.
pub(crate) fn topology(this: This, topology: u32) {
    with_list_nt(this, |l| l.topology = topology);
}

/// `RSSetViewports`: the first one.
pub(crate) fn viewports(this: This, first: Option<[f32; 6]>) {
    if tracing_targets() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(?first, "viewport set");
        }
    }
    with_list_nt(this, |l| {
        l.list.set_viewport(first.map(|v| victory_backend::resources::Viewport {
            x: v[0],
            y: v[1],
            width: v[2],
            height: v[3],
            min_depth: v[4],
            max_depth: v[5],
        }))
    });
}

/// `RSSetScissorRects`: the first one (left, top, right, bottom).
pub(crate) fn scissors(this: This, first: Option<[i32; 4]>) {
    with_list_nt(this, |l| l.list.set_scissor(first));
}

pub(crate) fn blend_factor(this: This, factor: Option<[f32; 4]>) {
    with_list_nt(this, |l| l.list.set_blend_factor(factor.unwrap_or([1.0; 4])));
}

pub(crate) fn stencil_ref(this: This, reference: u32) {
    with_list_nt(this, |l| l.list.set_stencil_ref(reference));
}

/// `IASetIndexBuffer`: the buffer's address, the view's size in bytes and whether its indices are
/// 32 bits.
pub(crate) fn index_buffer(this: This, view: Option<(u64, u32, bool)>) {
    with_list_nt(this, |l| match view {
        Some((address, size, wide)) => l.list.set_index_buffer_view(address, size, wide),
        None => l.list.clear_index_buffer(),
    });
}

/// Title ABI for `D3D12_VERTEX_BUFFER_VIEW`.
#[repr(C)]
pub(crate) struct VertexBufferView {
    address: u64,
    size: u32,
    stride: u32,
}

#[cfg(test)]
impl VertexBufferView {
    pub(crate) fn new(address: u64, size: u32, stride: u32) -> Self {
        VertexBufferView { address, size, stride }
    }
}

pub(crate) fn vertex_buffers(this: This, start: u32, count: u32, views: &[VertexBufferView]) {
    with_list_nt(this, |l| {
        for i in 0..count as usize {
            let slot = start as usize + i;
            let (address, stride) = match views.get(i) {
                Some(v) if v.address != 0 && v.size != 0 => (v.address, v.stride),
                _ => (0, 0),
            };
            l.list.set_vertex_buffer(slot, address);
            if l.strides.len() <= slot {
                l.strides.resize(slot + 1, 0);
            }
            l.strides[slot] = stride;
        }
    });
}

/// The host pipeline of a guessed pipeline for the targets and vertex buffers the list has bound.
pub(crate) fn guess(t: &mut MetalTitle, l: &MetalList, g: &Guessed<Metal>, rect: bool) -> Pipe<Metal> {
    let key = format!("{:?}{rect}", l.strides);
    if let Some(p) = g.made.borrow().get(&key) {
        return p.clone();
    }
    // As in `pipe`: past the frame's budget, a translation not made yet goes to a worker and the
    // draw is dropped this time (nothing is cached; the worker's result is, on disk or in the
    // shader).
    let spent = frame_left().is_zero();
    if spent && rect && !g.vs_source.rect_ready() {
        let s = g.vs_source.clone();
        put_off(format!("{} rect", s.hash), move || drop(s.native_rect()));
        return Pipe::Refused;
    }
    let rect_vs = if rect {
        match g.vs_source.native_rect() {
            Ok(h) => Some(h.clone()),
            Err(e) => {
                t.refused_translation(&g.name, format!("rectangle list: {e}"));
                return Pipe::Refused;
            }
        }
    } else {
        None
    };
    // Parameters the pixel shader reads and the vertex shader does not write: written (undefined)
    // too, as the converter refuses a pipeline whose fragment inputs the vertex stage lacks.
    let base_vs = rect_vs.as_deref().unwrap_or(&g.vs);
    let extra = g.ps.as_ref().map_or(0, |ps| {
        super::state::texcoords(&ps.dxil, victory_shader::FourCC::ISG1)
            & !super::state::texcoords(&base_vs.dxil, victory_shader::FourCC::OSG1)
    });
    let widened = if extra != 0 {
        let mut copy = [0u8; 32];
        for &(orig, new) in g.ps.as_ref().map_or(&[][..], |ps| &ps.splits[..]) {
            if orig < 32 && new < 32 {
                copy[new as usize] = orig as u8 + 1;
            }
        }
        if spent && !g.vs_source.extra_cached(rect, extra, copy) {
            let s = g.vs_source.clone();
            put_off(format!("{} {rect} {extra} {copy:?}", s.hash), move || drop(s.translate_extra(rect, extra, copy)));
            return Pipe::Refused;
        }
        match g.vs_source.translate_extra(rect, extra, copy) {
            Ok(h) => Some(h),
            Err(e) => {
                t.refused_translation(&g.name, format!("extra outputs: {e}"));
                return Pipe::Refused;
            }
        }
    } else {
        None
    };
    let vs = widened.as_deref().unwrap_or(base_vs);
    let reads = super::state::vertex_inputs(&vs.dxil).unwrap_or_default();
    let state = g.state.for_draw(l.targets.color.clone(), l.targets.depth, l.strides.clone(), &reads, rect);
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let made = t.render_pipe(vs, g.ps.as_deref(), &state, &g.name);
    // Put off, it is asked for again at every draw until Metal has made it: logged once made.
    if t.shaders.put_off == put_off {
        tracing::info!(name = %g.name, ?reads, targets = ?l.targets, strides = ?l.strides, "guessed pipeline");
        if tracing_targets() {
            tracing::info!(name = %g.name, ?state, depth_test = ?state.depth_test(), stencil = ?state.stencil(), cull = ?state.cull(), color = ?state.color_state(), "guessed pipeline state");
        }
        g.made.borrow_mut().insert(key, made.clone());
    }
    made
}

/// The host pipeline of described (not guessed) pipeline `key` for a rectangle-list draw into the
/// list's targets with its vertex buffers: its vertex shader translated with `Options::rect_list`
/// (`victory-shader`'s `lower::RectOut`: the body runs for the three corners and the fourth
/// completes their outputs), its input layout read for three corners of each rectangle
/// ([`super::state::Graphics::for_rect`]). Put off past the frame's budget as [`guess`] puts its
/// translations off. `None`: `key` is not a title pipeline the host made (a test's).
pub(crate) fn described_rects(t: &mut MetalTitle, l: &MetalList, key: usize) -> Option<Pipe<Metal>> {
    if !t.made.contains(&key) {
        return None;
    }
    let cache = (key, l.targets.clone(), l.strides.clone());
    if let Some(p) = t.rect_pipes.get(&cache) {
        return Some(p.clone());
    }
    let (stages, graphics) = crate::pipeline::native_stages(key as This)?;
    let vs = stages.iter().find(|s| s.0 == "vertex")?.1.clone();
    let graphics = graphics?;
    let graphics = if graphics.names_targets() {
        graphics
    } else {
        super::console_state::graphics_state_for(&graphics, l.targets.color.clone(), l.targets.depth)
    };
    let name = stages.iter().map(|(stage, s)| format!("{stage} {}", s.hash)).collect::<Vec<_>>().join(" ") + " rect";
    let spent = frame_left().is_zero();
    if spent && (!vs.rect_ready() || stages.iter().any(|(_, s)| !s.native_ready())) {
        for (_, s) in stages.iter().filter(|(_, s)| !s.native_ready()) {
            crate::pipeline::prewarm_next(s);
        }
        put_off(format!("{} rect", vs.hash), move || {
            let _ = vs.native_rect();
        });
        return Some(Pipe::Refused);
    }
    let rect_vs = match vs.native_rect() {
        Ok(h) => h.clone(),
        Err(e) => {
            let e = e.to_owned();
            t.refused_translation(&name, format!("rectangle list: {e}"));
            t.rect_pipes.insert(cache, Pipe::Refused);
            return Some(Pipe::Refused);
        }
    };
    let ps = match stages.iter().find(|s| s.0 == "pixel").map(|s| s.1.native()) {
        None => None,
        Some(Ok(h)) => Some(h.clone()),
        Some(Err(e)) => {
            let e = e.to_owned();
            t.refused_translation(&name, e);
            t.rect_pipes.insert(cache, Pipe::Refused);
            return Some(Pipe::Refused);
        }
    };
    let reads = super::state::vertex_inputs(&rect_vs.dxil).unwrap_or_default();
    let state = graphics.for_rect(&l.strides, &reads);
    t.compile_wait = compile_wait(t);
    let put_off = t.shaders.put_off;
    let made = t.render_pipe(&rect_vs, ps.as_deref(), &state, &name);
    if t.shaders.put_off == put_off {
        t.rect_pipes.insert(cache, made.clone());
    }
    Some(made)
}

/// Sets the draw pipeline, topology and bindings. Returns rectangle mode for a drawable pipeline.
/// `mesh`: the call is a mesh dispatch, which only a mesh pipeline runs (and a draw only a vertex
/// pipeline).
/// [`graphics`] for the common draw, without `TITLE` (`VICTORY_RECORD_NO_TITLE`): a render pipeline
/// the title already made for these targets, not a rectangle list, nothing traced. `Err`: take the
/// full path.
fn graphics_fast(l: &mut MetalList) -> Result<(), ()> {
    if !record_no_title() || tracing_targets() || present_every().is_some() || !l.targets_ready || l.topology == 17 {
        return Err(());
    }
    let Some(Fast::Render(pso, binding)) = snapshot_pipe(l.pipeline, &l.targets) else { return Err(()) };
    if pso.mesh_threads().is_some() {
        return Err(());
    }
    let Some(topology) = (if l.topology == 17 { None } else { super::state::topology(l.topology) }) else { return Err(()) };
    l.rect_ids = false;
    l.list.set_graphics_pipeline(&pso, topology);
    l.list.set_graphics_binding(binding);
    Ok(())
}

fn graphics(t: &mut MetalTitle, l: &mut MetalList, mesh: bool) -> Option<bool> {
    if !l.targets_ready {
        dropped("a draw of a pass whose render targets the host cannot make");
        trace_drop(l);
        return None;
    }
    // A rectangle list (topology 17) is drawn as instances of four vertices, a triangle strip,
    // each instance a rectangle (`Options::rect_list`): a guessed pipeline's vertex shader picks
    // a corner of its fetched attributes by the strip vertex; a described pipeline's runs its
    // body for the three corners and completes the fourth from their outputs, and reads the
    // vertex id (`rect_ids`). A pipeline the host did not make from the title's stages (a test's)
    // has no container to translate again: its three vertices are drawn as a triangle.
    let rect = l.topology == 17;
    let targets = l.targets.clone();
    l.rect_ids = false;
    let mut waited: Option<std::time::Instant> = None;
    struct ClearWait;
    impl Drop for ClearWait {
        fn drop(&mut self) {
            WAIT_UNTIL.with(|w| w.set(None));
        }
    }
    let _clear = ClearWait;
    let (made, rect) = loop {
    let events = (t.shaders.put_off, PUT_EVENTS.load(Ordering::Relaxed));
    let made = pipe(t, l.pipeline, &targets);
    let described = match made {
        Pipe::Render(..) if rect && !mesh => described_rects(t, l, l.pipeline),
        _ => None,
    };
    let (made, rect) = match (made, described) {
        (_, Some(p)) => {
            if env_set!("VICTORY_TRACE_RECTS") {
                tracing::info!(pipeline = ?l.pipeline, made = matches!(p, Pipe::Render(..)), "rect draw of a described pipeline");
            }
            l.rect_ids = true;
            (p, true)
        }
        (Pipe::Guess(g), _) => (guess(t, l, &g, rect), rect),
        (p @ Pipe::Render(..), _) if rect => {
            warn_once("a rectangle-list draw of a pipeline without the title's stages, drawn as one triangle");
            (p, false)
        }
        (Pipe::Skipped, _) => {
            warn_once("a draw of a guessed pipeline without a vertex stage (a mesh pipeline)");
            trace_reason("a mesh pipeline");
            trace_drop(l);
            return None;
        }
        (p, _) => (p, false),
    };
    if wait_pipelines() && matches!(made, Pipe::Refused) && events != (t.shaders.put_off, PUT_EVENTS.load(Ordering::Relaxed)) {
        match waited {
            None => {
                // Put off: asked again, now allowed to wait for the translation and for Metal.
                let began = std::time::Instant::now();
                waited = Some(began);
                WAIT_UNTIL.with(|w| w.set(Some(began + WAIT_PIPELINES_MAX)));
                WAITED[0].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            Some(began) => {
                WAIT_UNTIL.with(|w| w.set(None));
                let us = began.elapsed().as_micros() as u64;
                WAITED[2].fetch_add(us, Ordering::Relaxed);
                tracing::warn!(waited_ms = us / 1000, pipeline = ?l.pipeline, "a draw waited for its pipeline and it is still not made: dropped");
                break (made, rect);
            }
        }
    }
    if let Some(began) = waited.take() {
        WAIT_UNTIL.with(|w| w.set(None));
        let us = began.elapsed().as_micros() as u64;
        WAITED[2].fetch_add(us, Ordering::Relaxed);
        if matches!(made, Pipe::Render(..)) {
            let n = WAITED[1].fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(waited_draws = WAITED[0].load(Ordering::Relaxed), got = n, waited_ms_total = WAITED[2].load(Ordering::Relaxed) / 1000, last_ms = us / 1000, "draws waited for their pipelines (VICTORY_WAIT_PIPELINES)");
            }
        }
    }
    break (made, rect);
    };
    let Pipe::Render(pso, binding) = made else {
        dropped("a draw without a host render pipeline (refused or not translated)");
        trace_drop(l);
        if tracing_targets() {
            trace_drop_pipe(format!("{:?} into {:?}", stage_hashes(l.pipeline), l.targets));
        }
        return None;
    };
    if pso.mesh_threads().is_some() != mesh {
        dropped(if mesh { "a mesh dispatch of a vertex pipeline" } else { "a draw of a mesh pipeline" });
        trace_drop(l);
        return None;
    }
    let topology = if rect {
        Some(victory_backend::resources::Topology::TriangleStrip)
    } else if l.topology == 17 || mesh {
        // A rectangle list of a pipeline without the title's stages draws each rectangle's three
        // vertices as a triangle; a mesh shader declares its own topology and ignores the list's.
        Some(victory_backend::resources::Topology::Triangles)
    } else {
        super::state::topology(l.topology)
    };
    let Some(topology) = topology else {
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if l.topology < 64 && SEEN.fetch_or(1 << l.topology, Ordering::Relaxed) >> l.topology & 1 == 0 {
            tracing::warn!(topology = l.topology, "a draw dropped for its primitive topology");
        }
        dropped("a draw of a primitive topology the host does not draw");
        trace_drop(l);
        return None;
    };
    l.list.set_graphics_pipeline(&pso, topology);
    l.list.set_graphics_binding(binding);
    Some(rect)
}

pub(crate) fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    RECORDED.fetch_add(1, Ordering::Relaxed);
    if tracing_targets() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        let late = START.get_or_init(std::time::Instant::now).elapsed().as_secs() >= 26;
        let n = N.fetch_add(1, Ordering::Relaxed);
        if n < 8 || (late && n % 7 == 0 && n < 4000) {
            with_list_nt(this, |l| {
                let mut head = [0u8; 72];
                let at = l.list.vertex_buffer_address(0);
                let ok = at.is_some_and(|a| super::safe_read(a as *const u8, &mut head));
                tracing::info!(vertices, instances, first, topology = l.topology, vb0 = ?at, ok, head = ?head, strides = ?l.strides, formats = ?l.targets, "draw");
            });
        }
    }
    // Debugging: only indexed draws (the content), not the boot passes.
    if env_set!("VICTORY_DEBUG_ONLY_INDEXED") {
        return;
    }
    if with_list_nt(this, |l| {
        graphics_fast(l).is_ok_and(|()| {
            match l.list.draw_instanced(vertices, instances, first, first_instance) {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => tracing::warn!(error = %e, "draw"),
            }
            true
        })
    }) == Some(true)
    {
        return;
    }
    with_list(this, |t, l| {
        if let Some(rect) = graphics(t, l, false) {
            if rect && env_set!("VICTORY_TRACE_RECTS") {
                static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap();
                if seen.iter().filter(|&&p| p == l.pipeline as usize).count() < 3 {
                    seen.push(l.pipeline as usize);
                    let stride = l.strides.first().copied().unwrap_or(0) as usize;
                    let mut head = vec![0u8; (stride * 3).clamp(12, 192)];
                    let at = l.list.vertex_buffer_address(0).map(|a| a + (first as u64) * stride as u64);
                    let ok = at.is_some_and(|a| super::safe_read(a as *const u8, &mut head));
                    let floats: Vec<f32> = head.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    tracing::info!(pipeline = ?l.pipeline, vertices, first, strides = ?l.strides, ok, ?floats, "rect draw");
                }
            }
            let call = if rect {
                l.list.draw_rects(vertices, instances, first, l.rect_ids)
            } else {
                l.list.draw_instanced(vertices, instances, first, first_instance)
            };
            match call {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                    trace_present_draw(t, l);
                    l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                }
                Err(e) => tracing::warn!(error = %e, "draw"),
            }
        }
    });
}

pub(crate) fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    RECORDED.fetch_add(1, Ordering::Relaxed);
    if with_list_nt(this, |l| {
        graphics_fast(l).is_ok_and(|()| {
            match l.list.draw_indexed_instanced(indices, instances, first, base, first_instance) {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                    crate::loading::content_drawn();
                }
                Err(e) => tracing::warn!(error = %e, "indexed draw"),
            }
            true
        })
    }) == Some(true)
    {
        return;
    }
    with_list(this, |t, l| {
        if let Some(rect) = graphics(t, l, false) {
            if rect {
                // shortcut: indexed rectangle lists are not drawn.
                dropped("an indexed rectangle-list draw");
                trace_drop(l);
                return;
            }
            match l.list.draw_indexed_instanced(indices, instances, first, base, first_instance) {
                Ok(()) => {
                    ENCODED.fetch_add(1, Ordering::Relaxed);
                    crate::loading::content_drawn();
                    trace_present_draw(t, l);
                    l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                }
                Err(e) => tracing::warn!(error = %e, "indexed draw"),
            }
        }
    });
}

/// `DispatchMesh(x, y, z)` of the bound mesh pipeline (`VICTORY_STREAM_PIPELINES=1`: stream mesh
/// pipelines; the console's own mesh work comes through `ExecuteIndirect`).
pub(crate) fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    RECORDED.fetch_add(1, Ordering::Relaxed);
    with_list(this, |t, l| {
        if graphics(t, l, true).is_none() {
            return;
        }
        match l.list.dispatch_mesh(x, y, z) {
            Ok(()) => {
                ENCODED.fetch_add(1, Ordering::Relaxed);
                crate::loading::content_drawn();
                trace_present_draw(t, l);
                l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
            }
            Err(e) => tracing::warn!(error = %e, "mesh dispatch"),
        }
    });
}

/// `ExecuteIndirect` of a single-command signature: `max` draws or dispatches, record `i` at title
/// address `records + i * stride`, each read on the GPU; with a count buffer at title address
/// `count`, record `i` runs only if `i` is below the count, also read on the GPU (D3D12 runs
/// min(count, max) records). False when the host cannot run it; the caller logs
/// that.
pub(crate) fn execute_indirect(
    this: This,
    command: crate::signature::Command,
    stride: u32,
    max: u32,
    records: u64,
    count: Option<u64>,
) -> bool {
    use crate::signature::Command;
    // `VICTORY_PROFILE_CALLS=1`: what no section below takes is `indirect.other`.
    let _other = victory_platform::section!("indirect.other");
    let at = |i: u32| records + u64::from(i) * u64::from(stride);
    match command {
        Command::DispatchMesh => {
            RECORDED.fetch_add(u64::from(max), Ordering::Relaxed);
            with_list(this, |t, l| {
                if graphics(t, l, true).is_none() {
                    return;
                }
                if tracing_record_writers() {
                    let _s = victory_platform::section!("indirect.read_title");
                    let zero = (0..max)
                        .filter(|&i| super::textures::read_memory(at(i) as *const u8, 4).iter().all(|&b| b == 0))
                        .count() as u64;
                    let mut trace = RECORD_TRACE.lock().unwrap_or_else(|e| e.into_inner());
                    let n = trace.get_or_insert_default().executions.entry(at(0)).or_default();
                    n[0] += u64::from(max);
                    n[1] += zero;
                }
                let _s = victory_platform::section!("indirect.record.mesh");
                for i in 0..max {
                    match l.list.dispatch_mesh_indirect(at(i), count.map(|c| (c, i))) {
                        Ok(()) => {
                            ENCODED.fetch_add(1, Ordering::Relaxed);
                            crate::loading::content_drawn();
                            l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                        }
                        Err(e) => tracing::warn!(error = %e, "indirect mesh dispatch"),
                    }
                }
                trace_present_draw(t, l);
            });
            true
        }
        Command::Dispatch => {
            with_list(this, |t, l| match compute_pipe(t, l.pipeline) {
                Compute::Made(pso) => {
                    trace_record_dispatch(t, l, "ran");
                    l.list.set_compute_pipeline(&pso);
                    let _s = victory_platform::section!("indirect.record.dispatch");
                    for i in 0..max {
                        let r = match count {
                            Some(c) => l.list.dispatch_indirect_counted(at(i), c, i),
                            None => l.list.dispatch_indirect(at(i)),
                        };
                        if let Err(e) = r {
                            tracing::warn!(error = %e, "indirect dispatch");
                        }
                        trace_dispatch_recorded(l, this, &format!("indirect {i}/{max}"));
                    }
                }
                Compute::Later(later) => {
                    trace_record_dispatch(t, l, "held");
                    for i in 0..max {
                        l.list.dispatch_later(&later, [0; 3], Some(at(i)), count.map(|c| (c, i)));
                    }
                }
                Compute::None => {
                    if super::capture::armed() {
                        for i in 0..max {
                            l.list.note_refused(l.pipeline, [0; 3], Some(at(i)), count.map(|c| (c, i)));
                        }
                    }
                    dropped_dispatch(t, l, "indirect")
                }
            });
            true
        }
        Command::Draw | Command::DrawIndexed => {
            RECORDED.fetch_add(u64::from(max), Ordering::Relaxed);
            with_list(this, |t, l| match graphics(t, l, false) {
                // A rectangle list's records count vertices of three-corner rectangles: each is
                // rewritten on the GPU, before the pass, into the host's record of four-vertex
                // instances (`NativeList::draw_rects_indirect`); an indexed one's vertices are
                // gathered through its index buffer.
                Some(true) => {
                    let indexed = command == Command::DrawIndexed;
                    let _s = victory_platform::section!("indirect.record.rects");
                    for i in 0..max {
                        match l.list.draw_rects_indirect(at(i), indexed, count.map(|c| (c, i)), &l.strides, l.rect_ids) {
                            Ok(()) => {
                                ENCODED.fetch_add(1, Ordering::Relaxed);
                                crate::loading::content_drawn();
                                l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                            }
                            Err(e) => {
                                tracing::debug!(error = %e, "indirect rectangle-list draw");
                                dropped("an indirect rectangle-list draw the host cannot rewrite");
                                trace_drop(l);
                            }
                        }
                    }
                    true
                }
                Some(false) => {
                    let _s = victory_platform::section!("indirect.record.draw");
                    for i in 0..max {
                        let indexed = command == Command::DrawIndexed;
                        let r = match count {
                            Some(c) => l.list.draw_indirect_counted(at(i), indexed, c, i),
                            None => l.list.draw_indirect(at(i), indexed),
                        };
                        match r {
                            Ok(()) => {
                                ENCODED.fetch_add(1, Ordering::Relaxed);
                                crate::loading::content_drawn();
                                l.target_keys.iter().for_each(|&k| trace_bump(k, 0));
                            }
                            Err(e) => tracing::warn!(error = %e, "indirect draw"),
                        }
                    }
                    true
                }
                None => true,
            })
            .unwrap_or(true)
        }
    }
}

pub(crate) fn root_constants(this: This, compute: bool, slot: u32, offset: u32, words: &[u32]) {
    let set = |l: &mut MetalList| {
        l.list
            .set_root_constants_at(compute, slot as usize, offset as usize, words)
    };
    // Words replace words or a view: plain data. A table there holds a heap's `Arc`, which only the
    // lock may drop.
    if unlocked_root_args()
        && with_list_alone(this, |l| {
            let alone = !l.list.root_holds_table(compute, slot as usize);
            if alone {
                set(l);
            }
            alone
        }) == Some(true)
    {
        return;
    }
    with_list_nt(this, |l| set(l));
}

pub(crate) fn root_view(this: This, compute: bool, slot: u32, address: u64) {
    let set = |l: &mut MetalList| {
        if compute {
            l.list.set_compute_root_view(slot as usize, address)
        } else {
            l.list.set_graphics_root_view(slot as usize, address)
        }
    };
    if unlocked_root_args()
        && with_list_alone(this, |l| {
            let alone = !l.list.root_holds_table(compute, slot as usize);
            if alone {
                set(l);
            }
            alone
        }) == Some(true)
    {
        return;
    }
    with_list_nt(this, |l| set(l));
}

pub(crate) fn root_table(this: This, compute: bool, slot: u32, handle: u64) {
    let side = usize::from(compute);
    // Another entry of the heap the slot already names, set under the lock while no heap was made
    // or dropped since and no other heap overlaps it: what `heap_of` would give (`heap_at` finds
    // that heap, the only one there), with no `Arc` cloned or dropped.
    if unlocked_root_args()
        && with_list_alone(this, |l| {
            l.table_heaps[side].get(slot as usize) == Some(&super::host::heap_changes())
                && l.list.retarget_root_table(compute, slot as usize, handle)
        }) == Some(true)
    {
        return;
    }
    // Without `TITLE`: the heap the host already has for `handle`. The count is read before the
    // lookup, so a change in between leaves a stamp older than it, which only costs a look again.
    if record_no_title()
        && let Some(host) = HOST.get()
    {
        let seen = super::host::heap_changes();
        if let Some((heap, index)) = host.heap_at(handle) {
            let seen = if host.heap_alone(&heap) { seen } else { 0 };
            let set = with_list_alone(this, |l| {
                let gens = &mut l.table_heaps[side];
                if gens.len() <= slot as usize {
                    gens.resize(slot as usize + 1, 0);
                }
                gens[slot as usize] = seen;
                if compute {
                    l.list.set_compute_root_table(slot as usize, &heap, index)
                } else {
                    l.list.set_graphics_root_table(slot as usize, &heap, index)
                }
            });
            if set.is_some() {
                return;
            }
        }
    }
    with_list(this, |t, l| {
        let Some((heap, index)) = heap_of(t, handle) else {
            return;
        };
        // This host's heaps change only under `TITLE`, which is held, so the count read now is
        // one they stay as checked for (a change to another host's only moves it on).
        let seen = if t.host.heap_alone(&heap) { super::host::heap_changes() } else { 0 };
        let gens = &mut l.table_heaps[side];
        if gens.len() <= slot as usize {
            gens.resize(slot as usize + 1, 0);
        }
        gens[slot as usize] = seen;
        if compute {
            l.list.set_compute_root_table(slot as usize, &heap, index)
        } else {
            l.list.set_graphics_root_table(slot as usize, &heap, index)
        }
    });
}

/// `SetDescriptorHeaps`: the title's heap objects.
pub(crate) fn set_heaps(this: This, heaps: &[This]) {
    if record_no_title()
        && let Some(host) = HOST.get()
    {
        let (mut views, mut samplers, mut all) = (None, None, true);
        for &h in heaps {
            let Some((start, sampler, _)) = crate::descriptor::span(h) else { continue };
            let Some((heap, _)) = host.heap_at(start) else {
                all = false;
                break;
            };
            if sampler {
                samplers = Some(heap);
            } else {
                views = Some(heap);
            }
        }
        if all && with_list_alone(this, |l| l.list.set_heaps(views.as_ref(), samplers.as_ref())).is_some() {
            return;
        }
    }
    with_list(this, |t, l| {
        let (mut views, mut samplers) = (None, None);
        for &h in heaps {
            let Some((start, sampler, _)) = crate::descriptor::span(h) else {
                continue;
            };
            let Some((heap, _)) = heap_of(t, start) else {
                continue;
            };
            if sampler {
                samplers = Some(heap);
            } else {
                views = Some(heap);
            }
        }
        l.list.set_heaps(views.as_ref(), samplers.as_ref());
    });
}

/// `CopyBufferRegion` between title buffers.
pub(crate) fn copy_buffer(this: This, dst: (This, u64), src: (This, u64), len: u64) {
    let (Some((to, to_size)), Some((from, from_size))) = (
        crate::resource::buffer_bytes(dst.0),
        crate::resource::buffer_bytes(src.0),
    ) else {
        return;
    };
    if dst.1.saturating_add(len) > to_size || src.1.saturating_add(len) > from_size {
        tracing::warn!(len, "copy outside its buffer");
        return;
    }
    // SAFETY: inside the buffers, checked above.
    let (to, from) = unsafe { (to.add(dst.1 as usize), from.add(src.1 as usize)) };
    copy_memory(this, to as u64, from as u64, len);
}

/// `CopyMemoryToMemoryX` and buffer copies: title addresses.
pub(crate) fn copy_memory(this: This, dst: u64, src: u64, len: u64) {
    with_list_nt(this, |l| {
        l.list.copy_buffer_region(dst, src, len as usize);
    });
}

fn subresource_mip_slice(info: &super::textures::TextureInfo, subresource: u32) -> Option<(usize, usize)> {
    let mips = info.layout.mips.len().max(1);
    let slices = if info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        info.layout.slices.max(1) as usize
    };
    let sub = subresource as usize;
    (sub < mips * slices).then(|| (sub % mips, sub / mips))
}

fn mip_dims(info: &super::textures::TextureInfo, mip: usize) -> [usize; 3] {
    [
        (info.width as usize >> mip).max(1),
        (info.height.max(1) as usize >> mip).max(1),
        info.layout.subresource_depth(mip as u32).max(1) as usize,
    ]
}

fn copy_box(
    info: &super::textures::TextureInfo,
    mip: usize,
    source_box: Option<[u32; 6]>,
) -> Option<([usize; 3], [usize; 3])> {
    let dims = mip_dims(info, mip);
    let Some([l, t, f, r, b, back]) = source_box else {
        return Some(([0, 0, 0], dims));
    };
    if r < l || b < t || back < f {
        return None;
    }
    let origin = [l as usize, t as usize, f as usize];
    let size = [(r - l) as usize, (b - t) as usize, (back - f) as usize];
    (0..3).all(|i| origin[i].saturating_add(size[i]) <= dims[i]).then_some((origin, size))
}

fn footprint_span(
    res: This,
    fp: &crate::resource::PlacedFootprint,
    at: [u32; 3],
    size: [u32; 3],
) -> Option<(u64, usize, usize, usize)> {
    // 115 (B4G4R4A4_UNORM) needs CPU nibble rotation; depth formats need plane-separated copies.
    if fp.format == 115 {
        return None;
    }
    let fmt = super::descriptors::format(fp.format)?;
    // A depth and stencil footprint names both planes in one element; the host copies the depth
    // plane alone (as a 4-byte format: `R32_TYPELESS` and the like).
    if fmt == victory_backend::resources::Format::D32FloatS8 {
        return None;
    }
    let (_, block) = crate::resource::element(fp.format)?;
    let (base, buf_size) = crate::resource::buffer_bytes(res)?;
    let (start, end) = fp.span(at, size)?;
    let byte_end = fp.offset.checked_add(end)?;
    if byte_end > buf_size {
        return None;
    }
    let addr = (base as u64).checked_add(fp.offset + start)?;
    let len = usize::try_from(end - start).ok()?;
    let row_pitch = fp.row_pitch as usize;
    let slice_pitch = row_pitch.checked_mul((fp.height as usize).div_ceil(block as usize))?;
    Some((addr, len, row_pitch, slice_pitch))
}

/// Texture copies recorded so far, and since the last present (the `VICTORY_TRACE_TARGETS` frame
/// line).
static COPIES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A texture copy was recorded: counted, logged once per kind with `VICTORY_TRACE_TARGETS`, and its
/// destination texture (if any) is the GPU's from now on ([`Title::gpu_written`]).
fn copied(t: &mut MetalTitle, what: &str, src: This, dst: Option<This>) {
    COPIES[0].fetch_add(1, Ordering::Relaxed);
    COPIES[1].fetch_add(1, Ordering::Relaxed);
    if let Some(d) = dst {
        t.gpu_written(d as usize);
        trace_bump(d as usize, 0);
    }
    if tracing_targets() {
        static KINDS: Mutex<Vec<(String, Option<victory_backend::resources::Format>, Option<victory_backend::resources::Format>)>> = Mutex::new(Vec::new());
        let kind = (what.to_owned(), t.format_of(src as usize), dst.and_then(|d| t.format_of(d as usize)));
        let mut kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
        if !kinds.contains(&kind) {
            tracing::info!(what, src = ?kind.1, dst = ?kind.2, "a texture copy (first of its kind)");
            kinds.push(kind);
        }
    }
}

/// Whether texels of `src` copy into `dst` on the host: one blit (the same format, or plain
/// formats of one size through a view), or through a buffer, formats of one block size where one
/// is block-compressed or depth (plain texels into a GPU encoder's compressed blocks, a depth
/// plane into a 4-byte float), as D3D12 copies them.
fn copy_formats(src: victory_backend::resources::Format, dst: victory_backend::resources::Format) -> bool {
    use victory_backend::resources::Format;
    let bytes = |f: Format| if f == Format::D32FloatS8 { 4 } else { f.block().1 };
    let special = |f: Format| f.block().0 > 1 || f.is_depth();
    victory_metal::gfx::direct_copy(src, dst) || ((special(src) || special(dst)) && bytes(src) == bytes(dst))
}

/// `size` source texels in the destination's texels: a plain texel is a whole compressed block
/// (cut at the destination's edge, from `at`), and a block one texel.
fn dest_size(src: victory_backend::resources::Format, dst: victory_backend::resources::Format, size: [usize; 3], at: [usize; 3], dims: [usize; 3]) -> [usize; 3] {
    let (sw, dw) = (src.block().0, dst.block().0);
    std::array::from_fn(|i| match i {
        2 => size[2],
        _ if dw > sw => (size[i] * dw).min(dims[i].saturating_sub(at[i])),
        _ if sw > dw => size[i].div_ceil(sw),
        _ => size[i],
    })
}

/// Whether a footprint's rows hold the texels of a texture (a depth and stencil texture's: its
/// 4-byte depth plane).
fn rows_match(fp: &crate::resource::PlacedFootprint, info: &super::textures::TextureInfo) -> bool {
    match (super::descriptors::format(fp.format), info.desc()) {
        (Some(f), Some(d)) => copy_formats(f, d.format),
        _ => false,
    }
}

/// `ResolveSubresource`: host textures have one sample, so a resolve copies what both
/// subresources hold (the console clips a larger source to the destination, as the D3D12 host
/// does); the format argument names a view the copy makes when it needs one.
pub(crate) fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32) -> bool {
    let (Some(si), Some(di)) = (crate::resource::texture_info(src), crate::resource::texture_info(dst)) else {
        return false;
    };
    let (Some((sm, _)), Some((dm, _))) = (subresource_mip_slice(&si, src_sub), subresource_mip_slice(&di, dst_sub)) else {
        return false;
    };
    let (a, b) = (mip_dims(&si, sm), mip_dims(&di, dm));
    let region = [0, 0, 0, a[0].min(b[0]) as u32, a[1].min(b[1]) as u32, a[2].min(b[2]) as u32];
    copy_texture_region(this, crate::list::CopyLocation::sub(dst, dst_sub), [0; 3], crate::list::CopyLocation::sub(src, src_sub), Some(region))
}

/// `CopyResource` between two title textures. Returns `false` if the host cannot copy them.
pub(crate) fn copy_texture_resource(this: This, dst: This, src: This) -> bool {
    let (Some(src_info), Some(dst_info)) = (
        crate::resource::texture_info(src),
        crate::resource::texture_info(dst),
    ) else {
        return false;
    };
    let mips = src_info.layout.mips.len().max(1).min(dst_info.layout.mips.len().max(1));
    let src_slices = if src_info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        src_info.layout.slices.max(1) as usize
    };
    let dst_slices = if dst_info.dimension == victory_formats::texture::Dimension::Tex3d {
        1
    } else {
        dst_info.layout.slices.max(1) as usize
    };
    let slices = src_slices.min(dst_slices);
    with_list(this, |t, l| {
        let (Some(src_tex), Some(dst_tex)) = (t.texture_of(src as usize), t.texture_of(dst as usize)) else {
            return false;
        };
        let (Some(sf), Some(df)) = (t.format_of(src as usize), t.format_of(dst as usize)) else {
            return false;
        };
        if !copy_formats(sf, df) {
            return false;
        }
        for slice in 0..slices {
            for mip in 0..mips {
                let s = mip_dims(&src_info, mip);
                let d = mip_dims(&dst_info, mip);
                let size = [s[0].min(d[0]), s[1].min(d[1]), s[2].min(d[2])];
                l.list.copy_texture_region(
                    &src_tex,
                    mip,
                    slice,
                    [0, 0, 0],
                    size,
                    &dst_tex,
                    mip,
                    slice,
                    [0, 0, 0],
                );
            }
        }
        copied(t, "CopyResource", src, Some(dst));
        true
    })
    .unwrap_or(false)
}

/// `CopyTextureRegion` on macOS: texture-to-texture and placed footprint <-> texture.
pub(crate) fn copy_texture_region(
    this: This,
    dst: crate::list::CopyLocation,
    origin: [u32; 3],
    src: crate::list::CopyLocation,
    source_box: Option<[u32; 6]>,
) -> bool {
    const SUBRESOURCE: u32 = 0;
    const FOOTPRINT: u32 = 1;
    let dst_origin = [origin[0] as usize, origin[1] as usize, origin[2] as usize];
    match (dst.kind, src.kind) {
        (SUBRESOURCE, SUBRESOURCE) => {
            let (Some(src_info), Some(dst_info)) = (
                crate::resource::texture_info(src.resource),
                crate::resource::texture_info(dst.resource),
            ) else {
                return false;
            };
            let Some((src_mip, src_slice)) = subresource_mip_slice(&src_info, src.footprint.offset as u32) else {
                return false;
            };
            let Some((dst_mip, dst_slice)) = subresource_mip_slice(&dst_info, dst.footprint.offset as u32) else {
                return false;
            };
            let Some((src_origin, size)) = copy_box(&src_info, src_mip, source_box) else {
                return false;
            };
            let (Some(sf), Some(df)) = (src_info.desc().map(|d| d.format), dst_info.desc().map(|d| d.format)) else {
                return false;
            };
            if !copy_formats(sf, df) {
                return false;
            }
            let dst_dims = mip_dims(&dst_info, dst_mip);
            let to = dest_size(sf, df, size, dst_origin, dst_dims);
            if (0..3).any(|i| dst_origin[i].saturating_add(to[i]) > dst_dims[i]) {
                return false;
            }
            if size.contains(&0) {
                return true;
            }
            with_list(this, |t, l| {
                let (Some(src_tex), Some(dst_tex)) =
                    (t.texture_of(src.resource as usize), t.texture_of(dst.resource as usize))
                else {
                    return false;
                };
                l.list.copy_texture_region(
                    &src_tex,
                    src_mip,
                    src_slice,
                    src_origin,
                    size,
                    &dst_tex,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                );
                copied(t, "CopyTextureRegion", src.resource, Some(dst.resource));
                true
            })
            .unwrap_or(false)
        }
        (SUBRESOURCE, FOOTPRINT) => {
            let Some(dst_info) = crate::resource::texture_info(dst.resource).filter(|i| rows_match(&src.footprint, i)) else {
                return false;
            };
            let Some((dst_mip, dst_slice)) = subresource_mip_slice(&dst_info, dst.footprint.offset as u32) else {
                return false;
            };
            let (src_at, size_u32) = match source_box {
                Some([l, t, f, r, b, back]) if r >= l && b >= t && back >= f => {
                    ([l, t, f], [r - l, b - t, back - f])
                }
                Some(_) => return false,
                None => (
                    [0, 0, 0],
                    [src.footprint.width, src.footprint.height, src.footprint.depth],
                ),
            };
            let size = size_u32.map(|v| v as usize);
            if size.contains(&0) {
                return true;
            }
            let dst_dims = mip_dims(&dst_info, dst_mip);
            if (0..3).any(|i| dst_origin[i].saturating_add(size[i]) > dst_dims[i]) {
                return false;
            }
            let Some((src_addr, len, row_pitch, slice_pitch)) =
                footprint_span(src.resource, &src.footprint, src_at, size_u32)
            else {
                return false;
            };
            with_list(this, |t, l| {
                let Some(dst_tex) = t.texture_of(dst.resource as usize) else {
                    return false;
                };
                l.list.copy_buffer_to_texture(
                    src_addr,
                    len,
                    row_pitch,
                    slice_pitch,
                    size,
                    &dst_tex,
                    dst_mip,
                    dst_slice,
                    dst_origin,
                );
                copied(t, "CopyTextureRegion", src.resource, Some(dst.resource));
                true
            })
            .unwrap_or(false)
        }
        (FOOTPRINT, SUBRESOURCE) => {
            let Some(src_info) = crate::resource::texture_info(src.resource).filter(|i| rows_match(&dst.footprint, i)) else {
                return false;
            };
            let Some((src_mip, src_slice)) = subresource_mip_slice(&src_info, src.footprint.offset as u32) else {
                return false;
            };
            let Some((src_origin, size)) = copy_box(&src_info, src_mip, source_box) else {
                return false;
            };
            if size.contains(&0) {
                return true;
            }
            let size_u32 = size.map(|v| v as u32);
            let Some((dst_addr, len, row_pitch, slice_pitch)) =
                footprint_span(dst.resource, &dst.footprint, origin, size_u32)
            else {
                return false;
            };
            with_list(this, |t, l| {
                let Some(src_tex) = t.texture_of(src.resource as usize) else {
                    return false;
                };
                l.list.copy_texture_to_buffer(
                    &src_tex,
                    src_mip,
                    src_slice,
                    src_origin,
                    size,
                    dst_addr,
                    len,
                    row_pitch,
                    slice_pitch,
                );
                copied(t, "CopyTextureRegion", src.resource, None);
                true
            })
            .unwrap_or(false)
        }
        _ => false,
    }
}

/// A bottom-of-pipe value write of `value`, `bytes` long.
pub(crate) fn write_value(this: This, address: u64, value: u64, bytes: usize) -> bool {
    if env_set!("VICTORY_TRACE_WRITES") {
        let inside = pools().resolve(address, bytes as u64).is_some();
        tracing::warn!("list write {value:#x} ({bytes} bytes) at {address:#x}, in a pool: {inside}, list {this:p}");
    }
    with_list_nt(this, |l| l.list.write_value(address, value, bytes)).is_some()
}

/// A wait for a memory value, recorded at the current position of the list.
pub(crate) fn wait_value(this: This, w: Wait) {
    if env_set!("VICTORY_TRACE_WRITES") {
        tracing::warn!("list wait at {:#x} cmp {} ref {:#x}, list {this:p}", w.address, w.comparison, w.reference);
    }
    with_list_nt(this, |l| l.wait(w));
}

/// Keeps `what` until the GPU is past all work queues were given so far ([`Title::retire`]);
/// without a GPU it goes at once.
pub(crate) fn retire(what: Box<dyn std::any::Any>) {
    // Behind the submissions still queued, which may use it (`VICTORY_SUBMIT_THREAD`).
    if submit_thread() {
        send(Job::Retire(what));
        return;
    }
    let mut what = Some(what);
    with_title(|t| t.retire(what.take().expect("once")));
}

/// `VICTORY_SUBMIT_THREAD=1` (default off while it is measured): `ExecuteCommandLists` takes the
/// lists' commands as they are and returns; a "victory submit" thread brings the textures in step,
/// prepares, encodes and commits them. A queue's Signal and Wait, `PresentX` and the retiring of a
/// list's upload memory go through the same line, in the order the title made them. Each
/// submission held the calling title thread for about 18 ms in the world (texture sync, then the
/// lists' preparation and encoding under `TITLE`). Sound as on the console: a title releases,
/// rewrites or reuses what submitted work reads only after a fence says the GPU is past it, and
/// fence values reach the title only from the GPU; a list may be reset and recorded again at once,
/// so its commands are copied at the call. Releasing a queue or a fence waits for the line first.
fn submit_thread() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_THREAD").is_some_and(|v| v == "1"))
}

/// The lists' segments as recorded now. Under `TITLE` (it clones their `Arc`s).
fn snapshot(lists: &[This]) -> Vec<(MetalNativeList, Vec<Wait>)> {
    let mut segments = Vec::new();
    for &l in lists.iter().filter(|l| !l.is_null()) {
        let list = crate::list::native(l);
        let made = list.lock().unwrap_or_else(|e| e.into_inner()).segments();
        if victory_platform::frame::enabled() {
            use victory_platform::frame::{Call, count, count_n};
            let commands: usize = made.iter().map(|(s, _)| s.cmds.len()).sum();
            count(Call::ListsExecuted);
            count_n(Call::ListCommands, commands as u64);
            if commands == 0 {
                count(Call::ListsEmpty);
                // One empty list per frame: the first 256 bytes of its object, once (VICTORY_PROFILE=1).
                static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
                let frame = crate::queue::presented();
                if LAST.swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
                    // SAFETY: a live list object, at least 256 bytes (its record).
                    let head = unsafe { std::slice::from_raw_parts(l as *const u8, 256) };
                    let hex: String = head.iter().map(|b| format!("{b:02x}")).collect();
                    tracing::info!(frame, list = l as usize, "profile empty list header: {hex}");
                }
            }
        }
        segments.extend(made);
    }
    segments
}

type MetalNativeList = super::list::NativeList<Metal>;

/// Work for the submit thread, in the title's order.
enum Job {
    Submit(usize, Vec<(MetalNativeList, Vec<Wait>)>),
    Signal(usize, usize, u64, u64),
    Wait(usize, usize, u64, u64),
    Present(usize, usize),
    Retire(Box<dyn std::any::Any>),
}

struct Queued(Job);
// SAFETY: the `Arc`s in a job are only moved between threads; they are cloned, used and dropped
// under `TITLE` (`run_job`), as everywhere.
unsafe impl Send for Queued {}

/// The line (jobs, and whether one is being run), what the thread waits on, and what senders and
/// drainers wait on.
static LINE: (Mutex<(std::collections::VecDeque<Queued>, bool)>, std::sync::Condvar, std::sync::Condvar) =
    (Mutex::new((std::collections::VecDeque::new(), false)), std::sync::Condvar::new(), std::sync::Condvar::new());
/// The submit line as an object of the frame profiler's wait chain.
const LINE_OBJ: u64 = 0x5375_626d_6974;
/// Jobs queued at most: a sender waits beyond that.
const LINE_ROOM: usize = 64;

fn send(job: Job) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory submit".into()).spawn(serve);
    });
    let mut line = LINE.0.lock().unwrap_or_else(|e| e.into_inner());
    if line.0.len() >= LINE_ROOM {
        let _w = victory_platform::frame::Span::wait(victory_platform::frame::Col::HostWait, LINE_OBJ);
        while line.0.len() >= LINE_ROOM {
            line = LINE.2.wait(line).unwrap_or_else(|e| e.into_inner());
        }
    }
    line.0.push_back(Queued(job));
    LINE.1.notify_one();
}

/// The textures a submission reads (`Title::sync_jobs`). With the probe thread
/// (`textures::PROBE_THREAD`), the hot and blank textures are not probed here, under `TITLE`:
/// this asks the thread for a sweep and waits for it while its sweeps are short ([`PROBE_FENCE`]:
/// a few textures, as at boot, where a movie plane decoded just before the submission must be in
/// it), then takes what the sweeps found. Never under `TITLE`.
fn texture_jobs() -> Vec<super::textures::Job> {
    if !super::textures::PROBE_THREAD.on() {
        return with_title(|t| {
            let _s = victory_platform::section!("submit.texture.jobs");
            t.sync_jobs()
        })
        .unwrap_or_default();
    }
    probe_fence();
    with_title(|t| {
        let _s = victory_platform::section!("submit.texture.jobs");
        t.sync_jobs_probed()
    })
    .unwrap_or_default()
}

/// The probe thread's sweeps: asked for, started (the last request a sweep covers), done, and how
/// long the last one took.
struct ProbeLine {
    asked: u64,
    started: u64,
    done: u64,
    last: std::time::Duration,
}

static PROBES: (Mutex<ProbeLine>, std::sync::Condvar) =
    (Mutex::new(ProbeLine { asked: 0, started: 0, done: 0, last: std::time::Duration::ZERO }), std::sync::Condvar::new());
/// A submission waits this long at most for a sweep begun after it asked, and only while the last
/// sweep took no longer (in the world a sweep is tens of milliseconds: there it takes what the
/// sweeps so far found, as the round-robin probes at submission reached a texture only every few
/// dozen submissions).
const PROBE_FENCE: std::time::Duration = std::time::Duration::from_micros(500);
/// Time a sweep spends on each of the two lists (hot, blank), resuming where the last one stopped.
const PROBE_SWEEP: std::time::Duration = std::time::Duration::from_millis(20);
/// A sweep starts at the latest this long after the last one when no submission asks.
const PROBE_IDLE: std::time::Duration = std::time::Duration::from_millis(2);

fn probe_fence() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory texture probe".into()).spawn(probe_serve);
    });
    let _s = victory_platform::section!("submit.texture.fence");
    let mut line = PROBES.0.lock().unwrap_or_else(|e| e.into_inner());
    line.asked += 1;
    let want = line.asked;
    PROBES.1.notify_all();
    if line.last > PROBE_FENCE {
        return;
    }
    let until = std::time::Instant::now() + PROBE_FENCE;
    while line.done < want {
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }
        line = PROBES.1.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The probe thread: sweeps of the hot and blank textures' probes, copied under `TITLE`, probed
/// without it, taken back under it; paced to at most a third of a core.
fn probe_serve() {
    let mut scratch = Vec::new();
    loop {
        let sweep = {
            let mut line = PROBES.0.lock().unwrap_or_else(|e| e.into_inner());
            let until = std::time::Instant::now() + PROBE_IDLE;
            while line.asked == line.started {
                let left = until.saturating_duration_since(std::time::Instant::now());
                if left.is_zero() {
                    break;
                }
                line = PROBES.1.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
            }
            line.started = line.asked;
            line.started
        };
        let began = std::time::Instant::now();
        victory_metal::metal::autoreleased(|| {
            if let Some(mut plan) = with_title(|t| t.probe_plan()).flatten() {
                plan.run(PROBE_SWEEP, &mut scratch);
                with_title(|t| t.probe_apply(plan));
            }
        });
        let took = began.elapsed();
        {
            let mut line = PROBES.0.lock().unwrap_or_else(|e| e.into_inner());
            (line.done, line.last) = (sweep, took);
            PROBES.1.notify_all();
        }
        std::thread::sleep(took * 2);
    }
}

/// Waits until every job sent so far has run (`VICTORY_SUBMIT_THREAD`; nothing to wait for
/// otherwise). Never under `TITLE`.
pub(crate) fn drain() {
    if !submit_thread() {
        return;
    }
    let mut line = LINE.0.lock().unwrap_or_else(|e| e.into_inner());
    if !line.0.is_empty() || line.1 {
        let _w = victory_platform::frame::Span::wait(victory_platform::frame::Col::HostWait, LINE_OBJ);
        while !line.0.is_empty() || line.1 {
            line = LINE.2.wait(line).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn serve() {
    loop {
        let job = {
            let mut line = LINE.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = line.0.pop_front() {
                    line.1 = true;
                    LINE.2.notify_all();
                    break job;
                }
                let _idle = victory_platform::frame::Span::wait(victory_platform::frame::Col::HostIdle, 0);
                line = LINE.1.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        victory_metal::metal::autoreleased(|| run_job(job.0));
        victory_platform::frame::chain::signalled(LINE_OBJ);
        let mut line = LINE.0.lock().unwrap_or_else(|e| e.into_inner());
        line.1 = false;
        LINE.2.notify_all();
    }
}

/// `VICTORY_UPLOAD_OFF_TITLE=1` (default off while it is measured): the submit thread copies the
/// detiled texels into the Metal textures after it let go of `TITLE`; under it only the
/// bookkeeping of `sync_apply` stays. The uploads still finish before the submission's own
/// `with_title` (same thread, in order), so the lists encoded after them see the new content.
fn upload_off_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_set!("VICTORY_UPLOAD_OFF_TITLE"))
}

fn run_job(job: Job) {
    match job {
        Job::Submit(queue, segments) => {
            let _other = victory_platform::section!("submit.other");
            let jobs = texture_jobs();
            for batch in super::textures::batches(jobs) {
                let prepared = {
                    let _s = victory_platform::section!("submit.texture.prepare");
                    super::textures::prepare(&batch)
                };
                if upload_off_title() {
                    // The bookkeeping under `TITLE`, the copies into the Metal textures after it.
                    let mut uploads = Vec::new();
                    let mut backend: Option<*const Metal> = None;
                    with_title(|t| {
                        let _s = victory_platform::section!("submit.texture.upload");
                        t.sync_apply_with(prepared, Some(&mut uploads));
                        backend = Some(&t.host.backend as *const Metal);
                    });
                    if let Some(b) = backend.filter(|_| !uploads.is_empty()) {
                        let _s = victory_platform::section!("submit.texture.upload.off");
                        // SAFETY: the title's host lives in a static for the rest of the process
                        // and is never replaced once made; `upload_texture` takes `&self`, and
                        // Metal takes `replaceRegion` from any thread.
                        super::textures::upload_deferred(unsafe { &*b }, uploads);
                    }
                } else {
                    with_title(|t| {
                        let _s = victory_platform::section!("submit.texture.upload");
                        t.sync_apply(prepared)
                    });
                }
            }
            let mut segments = Some(segments);
            with_title(|t| {
                if t.ensure_queue(queue).is_ok() {
                    t.submit_synced(queue, segments.take().expect("once"));
                }
                // Dropped here, under the lock, if the queue could not be made.
                drop(segments.take());
            });
        }
        Job::Signal(queue, fence, initial, value) => {
            with_title(|t| {
                let _ = t.ensure_queue(queue);
                t.signal_queue(queue, fence, initial, value);
            });
        }
        Job::Wait(queue, fence, initial, value) => {
            with_title(|t| {
                let _ = t.ensure_queue(queue);
                t.wait_queue(queue, fence, initial, value);
            });
        }
        Job::Present(queue, resource) => present_now(queue, resource),
        Job::Retire(what) => {
            let mut what = Some(what);
            with_title(|t| t.retire(what.take().expect("once")));
        }
    }
}

/// `VICTORY_DEFER_LIST_RESETS` (default on; `0` resets under `TITLE`): `Reset` swaps the list's
/// recording for an empty one under the list's own lock and queues the old one, which the next
/// holder of `TITLE` drops ([`with_title`]). Moving the recording moves its `Arc`s without
/// touching their counts, and their drop is still under the lock. A list's reset waited about
/// 1.7 ms for `TITLE` (behind a submission's hold), at the start of each recording.
fn defer_list_resets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DEFER_LIST_RESETS").is_none_or(|v| v != "0"))
}

/// A recording a reset let go, to be dropped under `TITLE`.
struct Recorded(MetalList);
// SAFETY: only moved between threads; its `Arc`s are dropped under `TITLE` ([`drop_queued`]).
unsafe impl Send for Recorded {}

static RESETS: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());
static RESETS_QUEUED: AtomicBool = AtomicBool::new(false);

/// Drops the recordings resets let go of so far. Under `TITLE`.
fn drop_queued() {
    if !RESETS_QUEUED.swap(false, Ordering::AcqRel) {
        return;
    }
    let _s = victory_platform::section!("reset.queued");
    drop(std::mem::take(&mut *RESETS.lock().unwrap_or_else(|e| e.into_inner())));
}

/// `Reset`: forgets what was recorded (the host objects it named go with it, under the lock).
pub(crate) fn reset_list(this: This) {
    if traced_programs().is_some() {
        trace_list_event(this, || "reset".to_string());
        TRACED_LISTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&l| l != this as usize);
    }
    if defer_list_resets() {
        // `take` moves the recording out and leaves the default one, which holds no `Arc`.
        let reset = with_list_alone(this, |l| {
            let old = std::mem::take(l);
            RESETS.lock().unwrap_or_else(|e| e.into_inner()).push(Recorded(old));
            RESETS_QUEUED.store(true, Ordering::Release);
        });
        if reset.is_some() {
            return;
        }
    }
    with_list_nt(this, |l| l.reset());
}

/// Drops a list object, whose `Arc`s must be dropped under the lock: `f` gets the host, if there
/// is one, so that it can retire what the list owned without locking again.
pub(crate) fn locked<R>(f: impl FnOnce(Option<&mut MetalTitle>) -> R) -> R {
    let mut f = Some(f);
    match with_title(|t| (f.take().expect("once"))(Some(t))) {
        Some(r) => r,
        None => (f.take().expect("not run"))(None),
    }
}

/// Counters of the host for tests and the frame line.
pub fn stats() -> Option<super::title::Stats> {
    with_title(|t| t.stats.clone())
}

#[cfg(test)]
mod wait_tests {
    use super::*;

    /// A draw that waits for its pipeline is given what is left of its wait as the frame's budget
    /// (so budget put-offs translate inline and Metal's compile wait is that long); outside the
    /// wait the budget is the frame's own.
    #[test]
    fn a_waiting_draw_sees_the_time_left_of_its_wait_as_the_budget() {
        WAIT_UNTIL.with(|w| w.set(Some(std::time::Instant::now() + WAIT_PIPELINES_MAX)));
        let left = frame_left();
        assert!(left > std::time::Duration::from_secs(1) && left <= WAIT_PIPELINES_MAX, "{left:?}");
        WAIT_UNTIL.with(|w| w.set(Some(std::time::Instant::now() - std::time::Duration::from_millis(1))));
        assert!(frame_left().is_zero(), "a spent wait leaves no budget: the draw is dropped");
        WAIT_UNTIL.with(|w| w.set(None));
    }

    /// `PUT_EVENTS` counts repeats too, which `PUT_OFF` does not (a translation already running is
    /// not counted again), so a repeated draw of a pipeline still being translated waits.
    #[test]
    fn a_repeated_put_off_is_an_event() {
        let before = PUT_EVENTS.load(Ordering::Relaxed);
        put_off("wait-test".into(), || std::thread::sleep(std::time::Duration::from_millis(50)));
        put_off("wait-test".into(), || {});
        assert!(PUT_EVENTS.load(Ordering::Relaxed) - before >= 2);
    }

    /// Objects autoreleased inside `autoreleased` are drained when it returns, on any thread.
    #[test]
    fn autoreleased_runs_its_body_and_returns_its_value() {
        let v = std::thread::spawn(|| victory_metal::metal::autoreleased(|| 7)).join().unwrap();
        assert_eq!(v, 7);
    }
}

#[cfg(test)]
mod picture_switch_tests {
    use super::*;

    /// `VICTORY_SKIP_MOTION_BLUR` adds the four downsample variants to the dropped programs, and
    /// nothing else; unset, empty and `0` add nothing.
    #[test]
    fn motion_blur_skip_is_off_unless_asked() {
        assert!(programs_dropped(None, None).is_empty());
        assert!(programs_dropped(Some(""), Some("0")).is_empty());
        assert!(programs_dropped(Some(""), Some("")).is_empty());
        let on = programs_dropped(None, Some("1"));
        assert_eq!(on.len(), 4);
        assert!(on.contains("9f3ecb8d133084bf"));
        let both = programs_dropped(Some("AAAAAAAAAAAAAAAA, bad"), Some("1"));
        assert_eq!(both.len(), 5);
        assert!(both.contains("aaaaaaaaaaaaaaaa"));
        assert_eq!(programs_dropped(Some("aaaaaaaaaaaaaaaa"), None).len(), 1);
    }
}
