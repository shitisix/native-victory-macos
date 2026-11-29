//! The host's loading indicator: while the title presents frames that hold nothing, the window
//! shows "LOADING", a bar and one status line over them instead of a black picture that looks hung.
//!
//! It is drawn by the backend's present pass on the drawable only ([`LoadingFrame`],
//! `PresentBackend::set_loading`), never into a title texture. The app turns it on for a window
//! ([`enable`]); headless runs and tests never see it. `VICTORY_NO_LOADING=1` keeps it off.
//!
//! When: from the first presented frame until the host first encodes an indexed draw, a mesh
//! dispatch or an indirect execution ([`content_drawn`]), or more than [`BOOT_DRAWS`] draws in one
//! title frame ([`title_frame`]), then never again in the run. The boot's
//! own passes are three non-indexed draws a frame (they sample a cleared target); the first
//! content (the title's loading stars, after its base archives load) is indexed UI geometry
//! (`docs/native-host.md`, "The content draws"). A fade to black or a cutscene later does not
//! bring it back.
//!
//! Progress: a mean of what is known, held so it never goes back, and at most 99% until it
//! hides: game-file reads against [`EXPECTED_READS`], and shaders the prewarm pool has translated
//! against the most the title has registered or [`EXPECTED_SHADERS`]. With neither, the bar has
//! no estimate and moves a segment instead. Everything here is atomics: no lock the title waits on.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;
use victory_backend::resources::LoadingFrame;

/// DirectStorage read requests the title finishes before its first content: about 4,000 from
/// 3 to 24 s of a boot on a quiet machine (Series build, 2026-11, the `dstorage: last N s
/// requests=...` lines summed). Past it the reads fraction stays at its cap.
pub const EXPECTED_READS: u64 = 4_000;
/// Shaders the title registers in all: about 21,600 (cold run on an M5 Pro, 2026-11-27,
/// `shaders prewarmed n=<n> pending=<queued>`). Until it has registered that many, a fraction
/// of the registered ones alone would claim too much.
pub const EXPECTED_SHADERS: u64 = 21_600;
/// The most the bar claims before it hides.
pub const CAP: f32 = 0.99;

/// What the estimate reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sources {
    /// Game-file reads finished.
    pub files: u64,
    /// Shaders the prewarm pool translated.
    pub shaders_done: u64,
    /// Shaders handed to the prewarm pool (0: no pool, or nothing registered yet).
    pub shaders_queued: u64,
}

/// The estimate from `s` alone, 0 to [`CAP`]; `None` when no source has started.
pub fn estimate(s: &Sources) -> Option<f32> {
    let mut parts = Vec::with_capacity(2);
    if s.files > 0 {
        parts.push((s.files as f64 / EXPECTED_READS as f64).min(1.0));
    }
    if s.shaders_queued > 0 {
        let of = s.shaders_queued.max(EXPECTED_SHADERS);
        parts.push((s.shaders_done.min(of) as f64 / of as f64).min(1.0));
    }
    if parts.is_empty() {
        return None;
    }
    let mean = parts.iter().sum::<f64>() / parts.len() as f64;
    Some((mean as f32).clamp(0.0, CAP))
}

/// The estimate held at its best so far: it never moves backwards (a source that starts late
/// lowers the mean).
#[derive(Default)]
pub struct Progress {
    /// The best estimate in millionths, plus one (0: none yet).
    best: AtomicU32,
}

impl Progress {
    pub const fn new() -> Self {
        Progress { best: AtomicU32::new(0) }
    }

    /// The bar's fill for `s`: `None` while there has never been an estimate.
    pub fn next(&self, s: &Sources) -> Option<f32> {
        let now = estimate(s).map_or(0, |p| (p * 1e6) as u32 + 1);
        let best = self.best.fetch_max(now, Relaxed).max(now);
        (best > 0).then(|| ((best - 1) as f32 / 1e6).min(CAP))
    }
}

/// Draws the host may encode in one title frame and still be in the boot: its passes are three
/// a frame (`docs/native-host.md`, "What the boot waits on"); the first content frames have
/// about 21.
pub const BOOT_DRAWS: u64 = 12;

/// Whether the indicator shows: until content is drawn, then never again.
#[derive(Default)]
pub struct Gate {
    content: AtomicBool,
    hidden: AtomicBool,
    /// Draws encoded so far at the title's last present, plus one (0: none yet).
    encoded: AtomicU64,
}

impl Gate {
    pub const fn new() -> Self {
        Gate { content: AtomicBool::new(false), hidden: AtomicBool::new(false), encoded: AtomicU64::new(0) }
    }

    /// The title's content was encoded.
    pub fn content(&self) {
        self.content.store(true, Relaxed);
    }

    /// The title presented a frame, with `encoded` draws encoded so far in the run: a frame of
    /// more than [`BOOT_DRAWS`] is content too (in case the first content is not indexed).
    pub fn title_frame(&self, encoded: u64) {
        let last = self.encoded.swap(encoded.saturating_add(1), Relaxed);
        if last > 0 && encoded.saturating_sub(last - 1) > BOOT_DRAWS {
            self.content();
        }
    }

    /// Whether the frame presented now gets the indicator.
    pub fn shows(&self) -> bool {
        if self.hidden.load(Relaxed) {
            return false;
        }
        if self.content.load(Relaxed) {
            self.hidden.store(true, Relaxed);
            return false;
        }
        true
    }
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static GATE: Gate = Gate::new();
static PROGRESS: Progress = Progress::new();
static FILES: AtomicU64 = AtomicU64::new(0);
static SHADERS_QUEUED: AtomicU64 = AtomicU64::new(0);
static SHADERS_DONE: AtomicU64 = AtomicU64::new(0);

/// Turns the indicator on for this run (a window shows the frames), unless `VICTORY_NO_LOADING`
/// is set to anything but empty or 0. Whether it is on.
pub fn enable() -> bool {
    let off = std::env::var_os("VICTORY_NO_LOADING").is_some_and(|v| !v.is_empty() && v != "0");
    ENABLED.store(!off, Relaxed);
    !off
}

/// The host encoded title content (an indexed draw, a mesh dispatch, an indirect execution).
pub fn content_drawn() {
    GATE.content();
}

/// `PresentX`: the title ends a frame, with `encoded` draws encoded so far in the run.
pub fn title_frame(encoded: u64) {
    GATE.title_frame(encoded);
}

/// A DirectStorage read request finished.
pub fn file_read() {
    FILES.fetch_add(1, Relaxed);
}

/// A shader was handed to the prewarm pool; the number handed so far.
pub fn shader_queued() -> u64 {
    SHADERS_QUEUED.fetch_add(1, Relaxed) + 1
}

/// Shaders handed to the prewarm pool so far.
pub fn shaders_queued() -> u64 {
    SHADERS_QUEUED.load(Relaxed)
}

/// Shaders the prewarm pool translated so far.
pub fn shaders_prewarmed() -> u64 {
    SHADERS_DONE.load(Relaxed)
}

/// The prewarm pool translated a shader; the number translated so far.
pub fn shader_prewarmed() -> u64 {
    SHADERS_DONE.fetch_add(1, Relaxed) + 1
}

/// What to draw over the frame presented now, if anything.
#[inline(never)]
pub fn frame() -> Option<LoadingFrame> {
    if !ENABLED.load(Relaxed) || !GATE.shows() {
        return None;
    }
    static START: OnceLock<Instant> = OnceLock::new();
    let seconds = START.get_or_init(Instant::now).elapsed().as_secs_f32();
    let s = Sources {
        files: FILES.load(Relaxed),
        shaders_done: SHADERS_DONE.load(Relaxed),
        shaders_queued: SHADERS_QUEUED.load(Relaxed),
    };
    Some(LoadingFrame {
        progress: PROGRESS.next(&s),
        seconds,
        files: s.files,
        shaders: (s.shaders_done.min(s.shaders_queued), s.shaders_queued),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(files: u64, shaders_done: u64, shaders_queued: u64) -> Sources {
        Sources { files, shaders_done, shaders_queued }
    }

    #[test]
    fn no_source_means_no_estimate() {
        assert_eq!(estimate(&s(0, 0, 0)), None);
        assert_eq!(Progress::new().next(&s(0, 0, 0)), None);
        // Translated with nothing queued (cannot happen) is no source either.
        assert_eq!(estimate(&s(0, 5, 0)), None);
    }

    #[test]
    fn the_estimate_is_bounded_and_never_full() {
        assert_eq!(estimate(&s(EXPECTED_READS * 3, 0, 0)), Some(CAP));
        assert_eq!(estimate(&s(EXPECTED_READS, 50_000, 50_000)), Some(CAP));
        assert_eq!(estimate(&s(0, 0, 10)), Some(0.0));
        let half = estimate(&s(EXPECTED_READS / 2, 0, 0)).unwrap();
        assert!((half - 0.5).abs() < 1e-3, "{half}");
        // A few shaders registered and all translated is not most of the way.
        assert!(estimate(&s(0, 100, 100)).unwrap() < 0.01);
        // Both: their mean.
        let both = estimate(&s(EXPECTED_READS, 0, EXPECTED_SHADERS)).unwrap();
        assert!((both - 0.5).abs() < 1e-3, "{both}");
    }

    #[test]
    fn progress_never_moves_back() {
        let p = Progress::new();
        let mut last = 0.0f32;
        // Reads first, then the shader source starts at zero and lowers the mean.
        let steps = [s(400, 0, 0), s(2_000, 0, 0), s(2_100, 0, 5_000), s(2_200, 100, 9_000), s(3_900, 9_000, 21_000), s(9_000, 21_600, 21_600)];
        for step in steps {
            let v = p.next(&step).unwrap();
            assert!(v >= last, "{v} after {last} at {step:?}");
            assert!((0.0..=CAP).contains(&v));
            last = v;
        }
        assert!((last - CAP).abs() < 1e-6, "{last}");
        // Held when a later reading is lower.
        assert_eq!(p.next(&s(1, 0, 0)), Some(last));
        // An indeterminate reading after an estimate keeps the estimate.
        let q = Progress::new();
        let v = q.next(&s(1_000, 0, 0)).unwrap();
        assert_eq!(q.next(&s(0, 0, 0)), Some(v));
    }

    #[test]
    fn shown_until_content_then_never_again() {
        let g = Gate::new();
        assert!(g.shows());
        assert!(g.shows());
        g.content();
        assert!(!g.shows());
        // Fades to black and frames without content later do not bring it back.
        for _ in 0..10 {
            assert!(!g.shows());
        }
    }

    #[test]
    fn a_frame_of_more_draws_than_the_boots_is_content() {
        let g = Gate::new();
        // Whatever came before the first frame does not count.
        g.title_frame(500);
        assert!(g.shows());
        // The boot's three draws a frame, and a frame at the threshold.
        for n in (503..=530).step_by(3) {
            g.title_frame(n);
            assert!(g.shows());
        }
        g.title_frame(530 + BOOT_DRAWS);
        assert!(g.shows());
        // About 21: content, hidden from then on, even when frames go back to three.
        g.title_frame(530 + BOOT_DRAWS + 21);
        assert!(!g.shows());
        g.title_frame(530 + BOOT_DRAWS + 24);
        assert!(!g.shows());
    }
}
