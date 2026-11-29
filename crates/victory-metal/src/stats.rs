//! Figures the backend keeps for the host's statistics overlay (`victory_gpu::stats`): GPU busy
//! time, command buffers the GPU failed, and the sizes of the last present. Everything is atomics;
//! the GPU time is summed only while [`collect`] is on.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};

static COLLECT: AtomicBool = AtomicBool::new(false);
/// Command buffers Metal reported failed.
static FAILED: AtomicU64 = AtomicU64::new(0);
/// The last present's source and drawable sizes, each as `width << 32 | height`.
static SIZES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// GPU time: the end of the latest interval counted, and the busy seconds since the last take.
static GPU: Mutex<(f64, f64)> = Mutex::new((0.0, 0.0));

/// Turns the GPU time accounting on or off.
pub fn collect(on: bool) {
    COLLECT.store(on, Relaxed);
}

/// A command buffer finished on the GPU from `start` to `end` (`GPUStartTime`, `GPUEndTime`:
/// seconds on one clock). Time already counted for another buffer is not counted again, so
/// buffers that overlap (on several queues) add up to at most the time the GPU was busy.
pub(crate) fn gpu_ran(start: f64, end: f64) {
    if !COLLECT.load(Relaxed) || end <= start {
        return;
    }
    let mut g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let (last, busy) = &mut *g;
    *busy += busy_part(*last, start, end);
    *last = last.max(end);
}

/// The part of `start..end` after `last`.
fn busy_part(last: f64, start: f64, end: f64) -> f64 {
    (end - start.max(last)).max(0.0)
}

/// GPU busy seconds since the last call.
pub fn take_gpu_busy() -> f64 {
    std::mem::take(&mut GPU.lock().unwrap_or_else(|e| e.into_inner()).1)
}

pub(crate) fn failed() {
    FAILED.fetch_add(1, Relaxed);
}

/// Command buffers the GPU failed so far.
pub fn failures() -> u64 {
    FAILED.load(Relaxed)
}

pub(crate) fn presented(source: (usize, usize), drawable: (usize, usize)) {
    let pack = |(w, h): (usize, usize)| (w as u64) << 32 | h as u64;
    SIZES[0].store(pack(source), Relaxed);
    SIZES[1].store(pack(drawable), Relaxed);
}

/// The last present's (source, drawable) sizes in pixels; zeros before the first.
pub fn present_sizes() -> ((u32, u32), (u32, u32)) {
    let unpack = |v: u64| ((v >> 32) as u32, v as u32);
    (unpack(SIZES[0].load(Relaxed)), unpack(SIZES[1].load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_gpu_intervals_count_once() {
        assert_eq!(busy_part(0.0, 1.0, 2.0), 1.0);
        assert_eq!(busy_part(2.0, 1.5, 3.0), 1.0);
        assert_eq!(busy_part(3.0, 1.0, 2.5), 0.0);
    }
}

/// Command buffers completed so far (every completion handler), and the [`victory_platform::
/// profile::ticks`] of the last one: what the native host's timer thread waits on and measures
/// from (`victory_gpu::native::glue`).
static COMPLETIONS: AtomicU64 = AtomicU64::new(0);
static LAST_COMPLETION: AtomicU64 = AtomicU64::new(0);
static WOKEN: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

/// A command buffer completed: counted, and whoever waits in [`wait_completion`] is woken.
/// `committed`: the ticks at its commit, under `VICTORY_PROFILE_CALLS` (the time from commit to
/// completion, and the GPU's own time, are reported as sections).
pub(crate) fn completed(committed: Option<u64>, gpu: (f64, f64)) {
    if let Some(c) = committed {
        let now = victory_platform::profile::ticks();
        LAST_COMPLETION.store(now, Relaxed);
        victory_platform::section_span!("gpu.commit_to_completed", now.saturating_sub(c));
        if gpu.1 > gpu.0 {
            victory_platform::section_duration!("gpu.run", std::time::Duration::from_secs_f64(gpu.1 - gpu.0));
        }
    }
    COMPLETIONS.fetch_add(1, Ordering::Release);
    let _g = WOKEN.0.lock().unwrap_or_else(|e| e.into_inner());
    WOKEN.1.notify_all();
}

/// The count of completed command buffers.
pub fn completions() -> u64 {
    COMPLETIONS.load(Ordering::Acquire)
}

/// The ticks of the last completion handler (0 if none, or not profiling).
pub fn last_completion_ticks() -> u64 {
    LAST_COMPLETION.load(Relaxed)
}

/// Waits until a command buffer completes after the count was `seen`, or `timeout` passes.
pub fn wait_completion(seen: u64, timeout: std::time::Duration) {
    let g = WOKEN.0.lock().unwrap_or_else(|e| e.into_inner());
    let _ = WOKEN.1.wait_timeout_while(g, timeout, |_| completions() == seen);
}

/// The ticks to put in a command buffer's completion handler as its commit time, when profiling.
pub(crate) fn commit_ticks() -> Option<u64> {
    victory_platform::profile::enabled().then(victory_platform::profile::ticks)
}

/// The passes of a command buffer by kind: render passes that draw, compute passes, the rest
/// (clears, blits, rectangle clears).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shape {
    pub(crate) render: u32,
    pub(crate) compute: u32,
    pub(crate) other: u32,
}

/// Under `VICTORY_PROFILE_CALLS`: a command buffer's GPU time by what it holds
/// (`gpu.run.with_render`, `gpu.run.compute_only`, `gpu.run.other_only`), and one call of
/// `gpu.passes.render`, `.compute` and `.other` per pass of each kind.
pub(crate) fn shaped(shape: Option<Shape>, gpu: (f64, f64)) {
    let Some(s) = shape else { return };
    let d = std::time::Duration::from_secs_f64((gpu.1 - gpu.0).max(0.0));
    if s.render > 0 {
        victory_platform::section_duration!("gpu.run.with_render", d);
    } else if s.compute > 0 {
        victory_platform::section_duration!("gpu.run.compute_only", d);
    } else {
        victory_platform::section_duration!("gpu.run.other_only", d);
    }
    for _ in 0..s.render {
        victory_platform::section_span!("gpu.passes.render", 0);
    }
    for _ in 0..s.compute {
        victory_platform::section_span!("gpu.passes.compute", 0);
    }
    for _ in 0..s.other {
        victory_platform::section_span!("gpu.passes.other", 0);
    }
}

/// `VICTORY_TRACE_TIMELINE=1`: every command buffer's commit, GPU start and GPU end, and (from the
/// native host) every submission's arrival, on one clock (seconds of host uptime, the clock of
/// `GPUStartTime`), as `timeline` lines for an offline look at where the GPU waits.
pub fn timeline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_TIMELINE").is_some())
}

/// Now, in the clock of a command buffer's `GPUStartTime` (`CACurrentMediaTime`: host uptime).
pub fn media_now() -> f64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    const CLOCK_UPTIME_RAW: u32 = 8;
    // SAFETY: a plain clock read.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) as f64 * 1e-9 }
}
