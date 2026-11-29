//! The host's statistics: once a second, what the run is doing (frame rate, draws, shaders,
//! texture uploads, memory, CPU by thread, the GPU), as lines of text drawn over the window
//! (the HUD, on the drawable only: dumps and tests never see it) and, with `VICTORY_STATS_LOG=1`,
//! as one `key=value` line in the log.
//!
//! Off by default. `VICTORY_STATS=1` shows the basic page from the start, `VICTORY_STATS=2` the
//! detailed one; the backquote key (or the key left of 1 on ISO keyboards) cycles off, basic,
//! detailed in the window.
//!
//! Gathering runs on a thread of its own at utility priority ("victory stats"), once a second:
//! it reads counters the host keeps anyway (atomics), the process's threads and memory through
//! Mach, and what lives under the title's lock (the shader path's counts, Metal's allocation)
//! from a copy the host's timer thread makes when asked, so this thread never takes that lock.
//! The present path reads only the prepared text ([`hud_update`]: two atomic loads a frame while
//! nothing changed) and counts presents ([`presented`]: a clock read and three atomics, only while
//! statistics are on). The texture-sync accounting is collected only while statistics are on.
//!
//! The gathering is macOS's (Mach, Metal); elsewhere statistics stay off.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use victory_backend::resources::HudText;

/// The HUD page: 0 none, 1 basic, 2 detailed.
static MODE: AtomicU8 = AtomicU8::new(0);
/// A window shows the frames (the HUD can be drawn).
static WINDOW: AtomicBool = AtomicBool::new(false);
static LOG: AtomicBool = AtomicBool::new(false);
static COLLECTING: AtomicBool = AtomicBool::new(false);
/// The page changed: the sampler redraws at once from its last figures.
static CHANGED: AtomicBool = AtomicBool::new(false);
static COMMIT: OnceLock<&'static str> = OnceLock::new();

/// Whether a value of `VICTORY_*` turns something on: set, not empty, not 0.
fn on(v: Option<std::ffi::OsString>) -> bool {
    v.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Sets statistics up for this run: `window` when frames are shown in a window (the HUD can be
/// drawn), `commit` the build's commit if known. Reads `VICTORY_STATS` (1 basic page, 2 detailed)
/// and `VICTORY_STATS_LOG`.
pub fn init(window: bool, commit: Option<&'static str>) {
    if let Some(c) = commit {
        let _ = COMMIT.set(c);
    }
    WINDOW.store(window, Relaxed);
    let mode = std::env::var("VICTORY_STATS").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0).min(2);
    MODE.store(if window { mode } else { 0 }, Relaxed);
    LOG.store(on(std::env::var_os("VICTORY_STATS_LOG")), Relaxed);
    update();
}

/// The toggle key: off, basic page, detailed page, off. The page now.
pub fn toggle() -> u8 {
    if !WINDOW.load(Relaxed) {
        return 0;
    }
    let next = (MODE.load(Relaxed) + 1) % 3;
    MODE.store(next, Relaxed);
    CHANGED.store(true, Relaxed);
    update();
    next
}

/// Whether statistics are gathered (a page is shown or the log line is on).
#[inline]
pub fn collecting() -> bool {
    COLLECTING.load(Relaxed)
}

fn update() {
    // The host-call profiler (`VICTORY_PROFILE_CALLS`) reports from the sampler too.
    let on = MODE.load(Relaxed) > 0 || LOG.load(Relaxed) || victory_platform::profile::enabled();
    COLLECTING.store(on, Relaxed);
    #[cfg(target_os = "macos")]
    victory_metal::stats::collect(on);
    #[cfg(target_os = "macos")]
    if on {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new().name("victory stats".into()).spawn(sampler);
        });
    }
}

// --- What the present path does.

/// Presents to the window so far, the clock at the last (ns since [`epoch`]), and the longest
/// gap between two since the sampler last took it.
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
static SLOWEST: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

/// A frame went to the window.
#[inline]
pub(crate) fn presented() {
    if !collecting() {
        return;
    }
    let now = epoch().elapsed().as_nanos() as u64;
    let last = LAST_PRESENT.swap(now, Relaxed);
    if last > 0 {
        SLOWEST.fetch_max(now.saturating_sub(last), Relaxed);
    }
    PRESENTS.fetch_add(1, Relaxed);
}

/// The text the sampler prepared, and its version (0: never).
static HUD: Mutex<Option<Arc<HudText>>> = Mutex::new(None);
static HUD_VERSION: AtomicU64 = AtomicU64::new(0);
/// The version the present path took last.
static HUD_TAKEN: AtomicU64 = AtomicU64::new(0);

/// For the present path: `Some(text)` when the HUD's text changed since the last call (`None`
/// inside: draw none), `None` when it did not. Never waits: a text being replaced is taken at the
/// next frame.
#[inline]
pub(crate) fn hud_update() -> Option<Option<Arc<HudText>>> {
    let version = HUD_VERSION.load(Relaxed);
    if version == HUD_TAKEN.load(Relaxed) {
        return None;
    }
    let text = HUD.try_lock().ok()?.clone();
    HUD_TAKEN.store(version, Relaxed);
    Some(text)
}

fn publish_hud(lines: Option<Vec<String>>) {
    let mut hud = HUD.lock().unwrap_or_else(|e| e.into_inner());
    let version = HUD_VERSION.load(Relaxed) + 1;
    *hud = lines.map(|lines| Arc::new(HudText { version, lines }));
    HUD_VERSION.store(version, Relaxed);
}

// --- Counters other parts of the host feed.

static TEXTURE_SYNC: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DSTORAGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HELD_WARNINGS: AtomicU64 = AtomicU64::new(0);
/// Work the host dropped since the sampler last took it, by reason.
static DROPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// A texture-sync step read `read` bytes of title memory whole, uploaded `uploaded` bytes, and
/// took the submitting thread `spent` (probing and uploading under the host's lock, reading off it).
pub(crate) fn texture_sync(read: u64, uploaded: u64, spent: Duration) {
    TEXTURE_SYNC[0].fetch_add(read, Relaxed);
    TEXTURE_SYNC[1].fetch_add(uploaded, Relaxed);
    TEXTURE_SYNC[2].fetch_add(spent.as_nanos() as u64, Relaxed);
}

/// The texture-upload record's figures of its last second (`native::texture_churn`).
static TEXTURE_CHURN: Mutex<crate::native::texture_churn::Shares> = Mutex::new(crate::native::texture_churn::Shares { top10: 0.0, top100: 0.0, returned: 0.0, gpu: 0.0 });

pub(crate) fn texture_churn(shares: crate::native::texture_churn::Shares) {
    *TEXTURE_CHURN.lock().unwrap_or_else(|e| e.into_inner()) = shares;
}

/// Destination ranges DirectStorage wrote (start -> length), kept under `VICTORY_PROFILE=1` only:
/// the textures the host later realizes inside one came through DirectStorage (`ds_covers`).
static DS_RANGES: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

pub fn ds_dest(addr: usize, len: usize) {
    if victory_platform::frame::enabled() {
        DS_RANGES.lock().unwrap_or_else(|e| e.into_inner()).insert(addr, len);
    }
}

/// Whether `addr` lies in a destination DirectStorage wrote.
pub fn ds_covers(addr: usize) -> bool {
    let m = DS_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    m.range(..=addr).next_back().is_some_and(|(&s, &l)| addr < s + l)
}

/// A DirectStorage request finished, `bytes` long.
pub fn file_read(bytes: u64) {
    DSTORAGE[0].fetch_add(1, Relaxed);
    DSTORAGE[1].fetch_add(bytes, Relaxed);
}

/// The host warned that work is held for a wait that does not hold.
pub(crate) fn held_warning() {
    HELD_WARNINGS.fetch_add(1, Relaxed);
}

/// The host dropped a draw or dispatch for `why` (counted while statistics are on).
pub(crate) fn dropped(why: &'static str) {
    if !collecting() {
        return;
    }
    let mut d = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    match d.iter_mut().find(|(w, _)| *w == why) {
        Some((_, n)) => *n += 1,
        None => d.push((why, 1)),
    }
}

/// What lives under the title's lock, copied by the host's timer thread when the sampler asks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TitleFigures {
    /// The shader path: pipelines made, of those from the library cache, put off, refused.
    pub pipelines: u64,
    pub cached: u64,
    pub put_off: u64,
    pub refused: u64,
    /// Segments that waited for a memory value before they ran, and pieces of work refused.
    pub waited: u64,
    pub pieces_refused: u64,
    /// Metal: allocated, and the recommended working set, in bytes.
    pub allocated: u64,
    pub recommended: u64,
}

static WANT_TITLE: AtomicBool = AtomicBool::new(false);
static TITLE: Mutex<Option<TitleFigures>> = Mutex::new(None);

/// For the host's timer thread, under the title's lock: whether the sampler wants a copy.
#[inline]
pub(crate) fn wants_title() -> bool {
    WANT_TITLE.load(Relaxed) && WANT_TITLE.swap(false, Relaxed)
}

/// The timer thread's copy (see [`wants_title`]).
#[cfg(target_os = "macos")]
pub(crate) fn publish_title(t: &crate::native::glue::MetalTitle) {
    let f = TitleFigures {
        pipelines: t.shaders.pipelines,
        cached: t.shaders.cached,
        put_off: t.shaders.put_off,
        refused: t.shaders.refusals(),
        waited: t.stats.waited,
        pieces_refused: t.stats.refused,
        allocated: t.host.backend.allocated(),
        recommended: t.host.backend.recommended_working_set(),
    };
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
}

// --- One second's figures.

/// A thread's share of the second: its label, and the CPU it used in % of one core.
#[derive(Clone, Debug, PartialEq)]
pub struct ThreadShare {
    pub name: String,
    pub percent: f64,
}

/// What the pages and the log line show: the figures of one second, or totals so far where
/// named so. Plain numbers, so the formatting is tested without a host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Seconds since statistics started, and the length of the interval.
    pub at: f64,
    pub seconds: f64,
    /// Frames shown in the window, the longest gap between two (ms); the title's frame number
    /// (`PresentX` calls so far) and its frames in the interval.
    pub presents: u64,
    pub slowest_ms: f64,
    pub title_frame: u64,
    pub title_frames: u64,
    /// In the interval: draws and compute dispatches the title recorded, draws (and mesh
    /// dispatches) the host encoded, draws and dispatches it dropped; the most frequent reason.
    pub draws: u64,
    pub dispatches: u64,
    pub encoded: u64,
    pub dropped: u64,
    pub top_drop: Option<(String, u64)>,
    /// Totals so far: the title's lock's figures, when copied once.
    pub title: Option<TitleFigures>,
    /// Totals so far: prewarm pool done and handed; translations from the cache and made;
    /// Metal libraries from the disk cache and converted.
    pub prewarm_done: u64,
    pub prewarm_queued: u64,
    pub translations_cached: u64,
    pub translations_made: u64,
    pub libraries_cached: u64,
    pub libraries_converted: u64,
    /// In the interval: texture sync bytes read whole and uploaded, and its time on the
    /// submitting threads.
    pub tex_read: u64,
    pub tex_uploaded: u64,
    pub tex_ms: f64,
    /// In the interval: texture uploads, and bytes the scanner thread read; the upload record's
    /// shares of its last second (`native::texture_churn`).
    pub tex_uploads: u64,
    pub tex_scanned: u64,
    pub tex_churn: crate::native::texture_churn::Shares,
    /// Bytes: the process's footprint and resident size; the console's title memory.
    pub footprint: u64,
    pub resident: u64,
    pub console_memory: u64,
    /// In the interval: GPU busy seconds.
    pub gpu_busy: f64,
    /// In the interval, CPU seconds: the process, the title's threads, the host's; threads now.
    pub cpu: f64,
    pub title_cpu: f64,
    pub host_cpu: f64,
    pub threads: usize,
    /// The busiest threads, busiest first (at most 5).
    pub top_threads: Vec<ThreadShare>,
    /// The configuration: console, the presented image's size and the drawable's, stream
    /// pipelines, the build's commit.
    pub console: &'static str,
    pub source: (u32, u32),
    pub drawable: (u32, u32),
    pub stream: bool,
    pub commit: Option<&'static str>,
    /// Detailed page: refusal reasons (most frequent first, at most 5), pipelines by path.
    pub refusals: Vec<(String, u64)>,
    pub paths: String,
    /// In the interval: DirectStorage requests and bytes; held waits (from the title's figures).
    pub dstorage_requests: u64,
    pub dstorage_bytes: u64,
    pub held_waits: u64,
    /// Totals so far: command buffers the GPU failed, "work held" warnings.
    pub gpu_failures: u64,
    pub held_warnings: u64,
    /// Totals so far: command buffers made, and those still alive (not deallocated).
    pub cb_made: u64,
    pub cb_live: u64,
    /// What gathering the previous sample took.
    pub gather_us: u64,
    /// `VICTORY_PROFILE_CALLS`: the detailed page's line on the busiest title thread, and the
    /// interval's `profile` log lines.
    pub profile_busiest: Option<String>,
    pub profile_lines: Vec<String>,
}

/// `n` with commas between thousands.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

const MIB: f64 = (1u64 << 20) as f64;
const GIB: f64 = (1u64 << 30) as f64;

fn gib(b: u64) -> String {
    format!("{:.1}", b as f64 / GIB)
}

impl Sample {
    fn per_second(&self, n: u64) -> f64 {
        if self.seconds > 0.0 { n as f64 / self.seconds } else { 0.0 }
    }

    fn fps(&self) -> f64 {
        self.per_second(self.presents)
    }

    /// The mean time between frames shown, in ms (0 with none).
    fn frame_ms(&self) -> f64 {
        if self.presents > 0 { self.seconds * 1e3 / self.presents as f64 } else { 0.0 }
    }

    /// `n` of the interval per title frame, rounded; `-` without title frames.
    fn per_frame(&self, n: u64) -> String {
        if self.title_frames == 0 { "-".into() } else { thousands((n as f64 / self.title_frames as f64).round() as u64) }
    }

    /// CPU seconds of the interval in cores.
    fn cores(&self, cpu: f64) -> f64 {
        if self.seconds > 0.0 { cpu / self.seconds } else { 0.0 }
    }

    fn gpu_percent(&self) -> f64 {
        if self.seconds > 0.0 { (self.gpu_busy / self.seconds * 100.0).min(100.0) } else { 0.0 }
    }

    fn size((w, h): (u32, u32)) -> String {
        format!("{w}X{h}")
    }
}

/// The basic page.
pub fn basic_lines(s: &Sample) -> Vec<String> {
    let mut out = vec![
        format!("FPS {:.1}  {:.1} MS  SLOWEST {:.1} MS  FRAME {}", s.fps(), s.frame_ms(), s.slowest_ms, thousands(s.title_frame)),
        format!(
            "PER FRAME: {} DRAWS  {} DISPATCHES  {} ENCODED  {} DROPPED",
            s.per_frame(s.draws),
            s.per_frame(s.dispatches),
            s.per_frame(s.encoded),
            s.per_frame(s.dropped)
        ),
    ];
    if let Some((why, n)) = &s.top_drop {
        let why: String = why.chars().take(40).collect();
        out.push(format!("  MOST DROPPED: {} ({}/S)", why.to_uppercase(), thousands(s.per_second(*n).round() as u64)));
    }
    let t = s.title.clone().unwrap_or_default();
    let known = |n: u64| if s.title.is_some() { thousands(n) } else { "-".into() };
    out.push(format!(
        "SHADERS REFUSED {}  PREWARMED {} OF {}",
        known(t.refused),
        thousands(s.prewarm_done.min(s.prewarm_queued)),
        thousands(s.prewarm_queued)
    ));
    out.push(format!("PIPELINES {} ({} FROM CACHE)  {} PUT OFF", known(t.pipelines), known(t.cached), known(t.put_off)));
    out.push(format!("TRANSLATIONS {} FROM CACHE  {} MADE", thousands(s.translations_cached), thousands(s.translations_made)));
    out.push(format!(
        "TEXTURES/S {:.0} MIB READ  {:.0} MIB UPLOADED  {:.0} MS",
        s.per_second(s.tex_read) / MIB,
        s.per_second(s.tex_uploaded) / MIB,
        if s.seconds > 0.0 { s.tex_ms / s.seconds } else { 0.0 }
    ));
    out.push(format!("MEMORY {} GIB FOOTPRINT  {} GIB RESIDENT", gib(s.footprint), gib(s.resident)));
    out.push(match &s.title {
        Some(t) => format!("METAL {} OF {} GIB  CONSOLE MEMORY {} GIB", gib(t.allocated), gib(t.recommended), gib(s.console_memory)),
        None => format!("METAL -  CONSOLE MEMORY {} GIB", gib(s.console_memory)),
    });
    let busiest = s.top_threads.first().map_or(0.0, |t| t.percent);
    out.push(format!(
        "CPU {:.1} CORES (TITLE {:.1} HOST {:.1})  {} THREADS",
        s.cores(s.cpu),
        s.cores(s.title_cpu),
        s.cores(s.host_cpu),
        s.threads
    ));
    out.push(format!("BUSIEST THREAD {:.0}%  GPU BUSY {:.0}%", busiest, s.gpu_percent()));
    let mut config = format!(
        "{}  {} IN {}  STREAM {}",
        s.console,
        Sample::size(s.source),
        Sample::size(s.drawable),
        if s.stream { "ON" } else { "OFF" }
    );
    if let Some(c) = s.commit {
        config.push_str("  ");
        config.push_str(&c.to_uppercase());
    }
    out.push(config);
    out
}

/// The detailed page: the basic one, then the busiest threads, refusals, pipelines by path,
/// DirectStorage, caches and GPU health.
pub fn detailed_lines(s: &Sample) -> Vec<String> {
    let mut out = basic_lines(s);
    out.push("THREADS BY CPU (% OF A CORE)".into());
    for t in &s.top_threads {
        let name: String = t.name.chars().take(44).collect();
        out.push(format!("  {:>3.0}%  {}", t.percent, name.to_uppercase()));
    }
    if let Some(line) = &s.profile_busiest {
        out.push(line.clone());
    }
    if !s.refusals.is_empty() {
        out.push("REFUSALS SO FAR".into());
        for (why, n) in &s.refusals {
            let why: String = why.chars().take(48).collect();
            out.push(format!("  {}  {}", thousands(*n), why.to_uppercase()));
        }
    }
    if !s.paths.is_empty() {
        out.push("PIPELINES BY PATH (TITLE/HOST/REFUSED)".into());
        let mut line = String::from(" ");
        for part in s.paths.split(' ') {
            if line.len() + part.len() > 54 && line.len() > 1 {
                out.push(std::mem::replace(&mut line, String::from(" ")));
            }
            line.push(' ');
            line.push_str(&part.to_uppercase());
        }
        if line.len() > 1 {
            out.push(line);
        }
    }
    out.push(format!(
        "DSTORAGE {} REQUESTS/S  {:.1} MIB/S",
        thousands(s.per_second(s.dstorage_requests).round() as u64),
        s.per_second(s.dstorage_bytes) / MIB
    ));
    out.push(format!("LIBRARIES {} FROM CACHE  {} CONVERTED", thousands(s.libraries_cached), thousands(s.libraries_converted)));
    out.push(format!(
        "GPU FAILED BUFFERS {}  HELD WARNINGS {}  WAITS {}/S",
        thousands(s.gpu_failures),
        thousands(s.held_warnings),
        thousands(s.per_second(s.held_waits).round() as u64)
    ));
    out.push(format!("COMMAND BUFFERS ALIVE {} OF {} MADE", thousands(s.cb_live), thousands(s.cb_made)));
    if let Some(t) = &s.title {
        out.push(format!("TITLE WORK REFUSED {}", thousands(t.pieces_refused)));
    }
    out.push(format!("STATS GATHER {:.2} MS/S", s.gather_us as f64 / 1e3));
    out
}

/// A name for a log value: no spaces, commas or colons.
fn log_name(s: &str) -> String {
    s.chars().map(|c| if c.is_whitespace() || c == ',' || c == ':' || c == '"' { '_' } else { c }).collect()
}

/// The log line: `stats` and `key=value` pairs, the same keys every second.
pub fn log_line(s: &Sample) -> String {
    let t = s.title.clone().unwrap_or_default();
    let mib = |b: u64| b >> 20;
    let threads: Vec<String> = s.top_threads.iter().map(|t| format!("{}:{:.0}", log_name(&t.name), t.percent)).collect();
    let fields: Vec<(&str, String)> = vec![
        ("t", format!("{:.1}", s.at)),
        ("fps", format!("{:.1}", s.fps())),
        ("frame_ms", format!("{:.1}", s.frame_ms())),
        ("slowest_ms", format!("{:.1}", s.slowest_ms)),
        ("title_frame", s.title_frame.to_string()),
        ("title_frames", s.title_frames.to_string()),
        ("draws", s.draws.to_string()),
        ("dispatches", s.dispatches.to_string()),
        ("encoded", s.encoded.to_string()),
        ("dropped", s.dropped.to_string()),
        ("top_drop", s.top_drop.as_ref().map_or("none".into(), |(w, n)| format!("{}:{n}", log_name(w)))),
        ("shaders_refused", t.refused.to_string()),
        ("pipelines", t.pipelines.to_string()),
        ("pipelines_cached", t.cached.to_string()),
        ("put_off", t.put_off.to_string()),
        ("prewarm_done", s.prewarm_done.to_string()),
        ("prewarm_queued", s.prewarm_queued.to_string()),
        ("translations_cached", s.translations_cached.to_string()),
        ("translations_made", s.translations_made.to_string()),
        ("libraries_cached", s.libraries_cached.to_string()),
        ("libraries_converted", s.libraries_converted.to_string()),
        ("tex_read_mib", mib(s.tex_read).to_string()),
        ("tex_uploaded_mib", mib(s.tex_uploaded).to_string()),
        ("tex_ms", format!("{:.0}", s.tex_ms)),
        ("tex_uploads", s.tex_uploads.to_string()),
        ("tex_scan_mib", mib(s.tex_scanned).to_string()),
        ("tex_returned_pct", format!("{:.0}", s.tex_churn.returned)),
        ("tex_gpu_pct", format!("{:.0}", s.tex_churn.gpu)),
        ("tex_top10_pct", format!("{:.0}", s.tex_churn.top10)),
        ("tex_top100_pct", format!("{:.0}", s.tex_churn.top100)),
        ("footprint_mib", mib(s.footprint).to_string()),
        ("resident_mib", mib(s.resident).to_string()),
        ("console_mib", mib(s.console_memory).to_string()),
        ("metal_mib", mib(t.allocated).to_string()),
        ("metal_recommended_mib", mib(t.recommended).to_string()),
        ("gpu_busy_pct", format!("{:.0}", s.gpu_percent())),
        ("cpu_cores", format!("{:.2}", s.cores(s.cpu))),
        ("title_cores", format!("{:.2}", s.cores(s.title_cpu))),
        ("host_cores", format!("{:.2}", s.cores(s.host_cpu))),
        ("threads", s.threads.to_string()),
        ("top_threads", if threads.is_empty() { "none".into() } else { threads.join(",") }),
        ("dstorage_requests", s.dstorage_requests.to_string()),
        ("dstorage_mib", format!("{:.1}", s.dstorage_bytes as f64 / MIB)),
        ("held_waits", s.held_waits.to_string()),
        ("gpu_failures", s.gpu_failures.to_string()),
        ("held_warnings", s.held_warnings.to_string()),
        ("cb_made", s.cb_made.to_string()),
        ("cb_live", s.cb_live.to_string()),
        ("console", log_name(&s.console.to_lowercase())),
        ("source", format!("{}x{}", s.source.0, s.source.1)),
        ("drawable", format!("{}x{}", s.drawable.0, s.drawable.1)),
        ("stream", u8::from(s.stream).to_string()),
        ("commit", s.commit.unwrap_or("unknown").to_string()),
        ("gather_us", s.gather_us.to_string()),
    ];
    let mut out = String::from("stats");
    for (k, v) in fields {
        out.push(' ');
        out.push_str(k);
        out.push('=');
        out.push_str(&v);
    }
    out
}

// --- The sampler.

/// Running totals the sampler subtracts between two samples.
#[cfg(target_os = "macos")]
#[derive(Default)]
struct Totals {
    at: Option<Instant>,
    title_frame: u64,
    presents: u64,
    draws: u64,
    dispatches: u64,
    encoded: u64,
    dropped: u64,
    tex: [u64; 3],
    tex_churn: [u64; 2],
    dstorage: [u64; 2],
    cpu: Duration,
    waited: u64,
    /// CPU time of each thread by id.
    threads: std::collections::HashMap<u64, Duration>,
}

/// Whether a thread is the title's: one the loader started (it has a label), or named so.
fn is_title(name: &str, labelled: bool) -> bool {
    labelled || name.starts_with("title-")
}

/// Gathers a sample over the time since `prev` was, and makes `prev` the totals now.
#[cfg(target_os = "macos")]
fn gather(prev: &mut Totals) -> Sample {
    let started = Instant::now();
    let seconds = prev.at.map_or(0.0, |at| (started - at).as_secs_f64());
    let mut s = Sample { at: epoch().elapsed().as_secs_f64(), seconds, ..Default::default() };
    let since = |last: &mut u64, now: u64| now.saturating_sub(std::mem::replace(last, now));
    s.title_frame = crate::queue::presented();
    s.title_frames = since(&mut prev.title_frame, s.title_frame);
    s.presents = since(&mut prev.presents, PRESENTS.load(Relaxed));
    s.slowest_ms = SLOWEST.swap(0, Relaxed) as f64 / 1e6;
    let (_, encoded, dropped, _) = crate::native::glue::draw_counts();
    let (draws, dispatches) = crate::list::totals();
    s.draws = since(&mut prev.draws, draws);
    s.dispatches = since(&mut prev.dispatches, dispatches);
    s.encoded = since(&mut prev.encoded, encoded);
    s.dropped = since(&mut prev.dropped, dropped);
    s.top_drop = std::mem::take(&mut *DROPS.lock().unwrap_or_else(|e| e.into_inner()))
        .into_iter()
        .max_by_key(|d| d.1)
        .map(|(w, n)| (w.to_string(), n));
    s.title = TITLE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    WANT_TITLE.store(true, Relaxed);
    if let Some(t) = &s.title {
        s.held_waits = since(&mut prev.waited, t.waited);
    }
    s.prewarm_done = crate::loading::shaders_prewarmed();
    s.prewarm_queued = crate::loading::shaders_queued();
    (s.translations_cached, s.translations_made) = crate::shader_cache::counts();
    (s.libraries_cached, s.libraries_converted) = victory_metal::disk::counts();
    let tex = TEXTURE_SYNC.each_ref().map(|a| a.load(Relaxed));
    s.tex_read = since(&mut prev.tex[0], tex[0]);
    s.tex_uploaded = since(&mut prev.tex[1], tex[1]);
    s.tex_ms = since(&mut prev.tex[2], tex[2]) as f64 / 1e6;
    s.tex_uploads = since(&mut prev.tex_churn[0], crate::native::texture_churn::UPLOADS.load(Relaxed));
    s.tex_scanned = since(&mut prev.tex_churn[1], crate::native::texture_churn::SCANNED.load(Relaxed));
    s.tex_churn = *TEXTURE_CHURN.lock().unwrap_or_else(|e| e.into_inner());
    (s.resident, s.footprint) = victory_platform::process::memory();
    let console = crate::console::current();
    let (fast, standard) = console.title_memory();
    s.console_memory = (fast + standard) as u64;
    s.console = match console {
        crate::console::Console::SeriesX => "SERIES-X",
        crate::console::Console::SeriesS => "SERIES-S",
    };
    s.gpu_busy = victory_metal::stats::take_gpu_busy();
    let cpu = victory_platform::process::cpu_time();
    s.cpu = cpu.saturating_sub(std::mem::replace(&mut prev.cpu, cpu)).as_secs_f64();
    let labels = victory_platform::thread::all_labels();
    let threads = victory_platform::process::threads();
    s.threads = threads.len();
    let mut shares = Vec::with_capacity(threads.len());
    let profiling = victory_platform::profile::enabled();
    let mut inputs = Vec::new();
    let mut now = std::collections::HashMap::with_capacity(threads.len());
    for t in threads {
        let label = labels.iter().find(|(id, _)| u64::from(*id) == t.id).map(|(_, l)| l.clone());
        // A thread new since the last sample started in the interval: all its time is in it.
        let used = match prev.threads.get(&t.id) {
            Some(&last) => t.cpu.saturating_sub(last),
            None if seconds > 0.0 => t.cpu,
            None => Duration::ZERO,
        }
        .as_secs_f64();
        if is_title(&t.name, label.is_some()) {
            s.title_cpu += used;
        } else {
            s.host_cpu += used;
        }
        let title = is_title(&t.name, label.is_some());
        let name = label.unwrap_or_else(|| if t.name.is_empty() { format!("thread {}", t.id) } else { t.name.clone() });
        if profiling {
            inputs.push(victory_platform::profile::ThreadInput { tid: t.id, name: name.clone(), cpu_seconds: used, title });
        }
        shares.push(ThreadShare { name, percent: if seconds > 0.0 { used / seconds * 100.0 } else { 0.0 } });
        now.insert(t.id, t.cpu);
    }
    prev.threads = now;
    shares.sort_by(|a, b| b.percent.total_cmp(&a.percent));
    shares.truncate(5);
    s.top_threads = shares;
    if profiling {
        // Taken on the first sample too, so the first report covers one interval.
        let r = victory_platform::profile::report(&inputs, seconds, s.at);
        s.profile_lines = r.log_lines(&victory_platform::profile::Options::default());
        s.profile_busiest = r.busiest_line();
    }
    let (source, drawable) = victory_metal::stats::present_sizes();
    (s.source, s.drawable) = (source, drawable);
    s.stream = crate::pipeline::stream_pipelines();
    s.commit = COMMIT.get().copied();
    s.refusals = crate::native::paths::top_reason_counts(5);
    s.paths = crate::native::paths::summary();
    crate::native::descriptors::unmapped::log_totals();
    crate::native::descriptors::drops::log_totals();
    let ds = DSTORAGE.each_ref().map(|a| a.load(Relaxed));
    s.dstorage_requests = since(&mut prev.dstorage[0], ds[0]);
    s.dstorage_bytes = since(&mut prev.dstorage[1], ds[1]);
    s.gpu_failures = victory_metal::stats::failures();
    s.held_warnings = HELD_WARNINGS.load(Relaxed);
    (s.cb_made, s.cb_live) = victory_metal::stats::command_buffers();
    prev.at = Some(started);
    s
}

#[cfg(target_os = "macos")]
fn lower_priority() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
    }
    const QOS_CLASS_UTILITY: u32 = 0x11;
    // SAFETY: changes the calling thread's own QoS class.
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
}

/// The page for the mode now, from `s` (`None`: no page).
fn page(s: Option<&Sample>) -> Option<Vec<String>> {
    let mode = MODE.load(Relaxed);
    if mode == 0 {
        return None;
    }
    Some(match s {
        None => vec!["STATS: GATHERING...".into()],
        Some(s) if mode == 1 => basic_lines(s),
        Some(s) => detailed_lines(s),
    })
}

#[cfg(target_os = "macos")]
fn sampler() {
    lower_priority();
    let mut prev = Totals::default();
    let mut last: Option<Sample> = None;
    let mut gather_us = 0;
    let mut next = Instant::now();
    loop {
        if CHANGED.swap(false, Relaxed) {
            publish_hud(page(last.as_ref()));
        }
        if Instant::now() < next {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }
        next += Duration::from_secs(1);
        if next < Instant::now() {
            next = Instant::now() + Duration::from_secs(1);
        }
        if !collecting() {
            // Off: start afresh when turned on again.
            prev = Totals::default();
            last = None;
            continue;
        }
        let started = Instant::now();
        let mut s = gather(&mut prev);
        s.gather_us = gather_us;
        // The first sample has no interval to measure.
        if s.seconds > 0.0 {
            if LOG.load(Relaxed) {
                tracing::info!("{}", log_line(&s));
            }
            for line in &s.profile_lines {
                tracing::info!("{line}");
            }
            last = Some(s);
            if MODE.load(Relaxed) > 0 {
                publish_hud(page(last.as_ref()));
            }
        } else if MODE.load(Relaxed) > 0 {
            publish_hud(page(None));
        }
        gather_us = started.elapsed().as_micros() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Sample {
        Sample {
            at: 12.0,
            seconds: 1.0,
            presents: 30,
            slowest_ms: 48.12,
            title_frame: 12_345,
            title_frames: 30,
            draws: 24_360,
            dispatches: 1_200,
            encoded: 23_700,
            dropped: 660,
            top_drop: Some(("no host pipeline".into(), 480)),
            title: Some(TitleFigures {
                pipelines: 3_410,
                cached: 2_950,
                put_off: 9,
                refused: 12,
                waited: 120,
                pieces_refused: 0,
                allocated: 5 << 30,
                recommended: 21 << 30,
            }),
            prewarm_done: 21_000,
            prewarm_queued: 21_600,
            translations_cached: 20_100,
            translations_made: 120,
            libraries_cached: 2_950,
            libraries_converted: 12,
            tex_read: 120 << 20,
            tex_uploaded: 80 << 20,
            tex_ms: 14.0,
            tex_uploads: 300,
            tex_scanned: 900 << 20,
            tex_churn: Default::default(),
            footprint: 9 << 30,
            resident: 8 << 30,
            console_memory: 27 << 29,
            gpu_busy: 0.18,
            cpu: 4.1,
            title_cpu: 2.9,
            host_cpu: 1.2,
            threads: 87,
            top_threads: vec![
                ThreadShare { name: "title-thread +0x1a2b30".into(), percent: 96.0 },
                ThreadShare { name: "victory native host".into(), percent: 68.0 },
                ThreadShare { name: "dstorage 3".into(), percent: 12.0 },
            ],
            console: "SERIES-X",
            source: (1920, 1080),
            drawable: (1920, 1080),
            stream: false,
            commit: Some("fa80bb6e"),
            refusals: vec![("stream/graphics x3: translation: an op".into(), 3)],
            paths: "stream/graphics=10/9/1 compute/compute=5/5/0".into(),
            dstorage_requests: 120,
            dstorage_bytes: 85 << 20,
            held_waits: 120,
            gpu_failures: 0,
            held_warnings: 1,
            cb_made: 5000,
            cb_live: 40,
            gather_us: 300,
            profile_busiest: None,
            profile_lines: Vec::new(),
        }
    }

    #[test]
    fn the_basic_page_from_synthetic_counters() {
        let lines = basic_lines(&sample());
        let want = [
            "FPS 30.0  33.3 MS  SLOWEST 48.1 MS  FRAME 12,345",
            "PER FRAME: 812 DRAWS  40 DISPATCHES  790 ENCODED  22 DROPPED",
            "  MOST DROPPED: NO HOST PIPELINE (480/S)",
            "SHADERS REFUSED 12  PREWARMED 21,000 OF 21,600",
            "PIPELINES 3,410 (2,950 FROM CACHE)  9 PUT OFF",
            "TRANSLATIONS 20,100 FROM CACHE  120 MADE",
            "TEXTURES/S 120 MIB READ  80 MIB UPLOADED  14 MS",
            "MEMORY 9.0 GIB FOOTPRINT  8.0 GIB RESIDENT",
            "METAL 5.0 OF 21.0 GIB  CONSOLE MEMORY 13.5 GIB",
            "CPU 4.1 CORES (TITLE 2.9 HOST 1.2)  87 THREADS",
            "BUSIEST THREAD 96%  GPU BUSY 18%",
            "SERIES-X  1920X1080 IN 1920X1080  STREAM OFF  FA80BB6E",
        ];
        assert_eq!(lines, want);
        // Every line fits 64 characters (the HUD's width at 1280 pixels is 101).
        assert!(lines.iter().all(|l| l.len() <= 64), "{lines:?}");
    }

    #[test]
    fn unknown_figures_show_as_dashes_not_zeros() {
        let s = Sample { title: None, title_frames: 0, top_drop: None, commit: None, ..sample() };
        let lines = basic_lines(&s);
        assert_eq!(lines[1], "PER FRAME: - DRAWS  - DISPATCHES  - ENCODED  - DROPPED");
        assert_eq!(lines[2], "SHADERS REFUSED -  PREWARMED 21,000 OF 21,600");
        assert_eq!(lines[3], "PIPELINES - (- FROM CACHE)  - PUT OFF");
        assert_eq!(lines[7], "METAL -  CONSOLE MEMORY 13.5 GIB");
        assert_eq!(lines.last().unwrap(), "SERIES-X  1920X1080 IN 1920X1080  STREAM OFF");
        // No frames shown: no frame time.
        let idle = Sample { presents: 0, slowest_ms: 0.0, ..s };
        assert_eq!(basic_lines(&idle)[0], "FPS 0.0  0.0 MS  SLOWEST 0.0 MS  FRAME 12,345");
    }

    #[test]
    fn the_detailed_page_adds_threads_refusals_paths_and_health() {
        let s = sample();
        let lines = detailed_lines(&s);
        let basic = basic_lines(&s).len();
        assert_eq!(&lines[..basic], basic_lines(&s).as_slice());
        let rest: Vec<&str> = lines[basic..].iter().map(|l| l.as_str()).collect();
        assert_eq!(
            rest,
            [
                "THREADS BY CPU (% OF A CORE)",
                "   96%  TITLE-THREAD +0X1A2B30",
                "   68%  VICTORY NATIVE HOST",
                "   12%  DSTORAGE 3",
                "REFUSALS SO FAR",
                "  3  STREAM/GRAPHICS X3: TRANSLATION: AN OP",
                "PIPELINES BY PATH (TITLE/HOST/REFUSED)",
                "  STREAM/GRAPHICS=10/9/1 COMPUTE/COMPUTE=5/5/0",
                "DSTORAGE 120 REQUESTS/S  85.0 MIB/S",
                "LIBRARIES 2,950 FROM CACHE  12 CONVERTED",
                "GPU FAILED BUFFERS 0  HELD WARNINGS 1  WAITS 120/S",
                "COMMAND BUFFERS ALIVE 40 OF 5,000 MADE",
                "TITLE WORK REFUSED 0",
                "STATS GATHER 0.30 MS/S",
            ]
        );
        // The host-call profiler's line follows the threads.
        let busiest = "BUSIEST THREAD: 62% HOST (TOP: DRAW_INDEXED 31%  EXECUTE 12%)  33% TITLE  5% WAIT";
        let profiled = detailed_lines(&Sample { profile_busiest: Some(busiest.into()), ..s.clone() });
        assert_eq!(profiled[basic + 4], busiest);
        assert_eq!(profiled.len(), lines.len() + 1);
        // Long path lists wrap.
        let paths = (0..12).map(|i| format!("stream/graphics{i}=1/1/0")).collect::<Vec<_>>().join(" ");
        let wrapped = detailed_lines(&Sample { paths, ..s });
        assert!(wrapped.iter().all(|l| l.len() <= 64), "{wrapped:?}");
    }

    #[test]
    fn the_log_line_has_stable_keys_and_no_spaces_in_values() {
        let line = log_line(&sample());
        assert!(line.starts_with("stats t=12.0 fps=30.0 frame_ms=33.3 slowest_ms=48.1 title_frame=12345 "), "{line}");
        for kv in ["footprint_mib=9216", "cpu_cores=4.10", "gpu_busy_pct=18", "top_drop=no_host_pipeline:480", "console=series-x", "source=1920x1080", "commit=fa80bb6e"] {
            assert!(line.contains(kv), "{kv} in {line}");
        }
        assert!(line.contains("top_threads=title-thread_+0x1a2b30:96,victory_native_host:68,dstorage_3:12"), "{line}");
        let keys: Vec<&str> = line.split(' ').skip(1).map(|kv| kv.split_once('=').expect(kv).0).collect();
        let empty = log_line(&Sample::default());
        let empty_keys: Vec<&str> = empty.split(' ').skip(1).map(|kv| kv.split_once('=').expect(kv).0).collect();
        assert_eq!(keys, empty_keys);
    }

    #[test]
    fn title_threads_are_told_from_the_hosts() {
        assert!(is_title("title-thread", false));
        assert!(is_title("title-main", false));
        assert!(is_title("", true));
        assert!(!is_title("victory native host", false));
        assert!(!is_title("dstorage 3", false));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gathering_twice_measures_a_busy_thread_and_is_cheap() {
        let mut prev = Totals::default();
        let first = gather(&mut prev);
        assert_eq!(first.seconds, 0.0);
        let worker = std::thread::Builder::new()
            .name("stats-test busy".into())
            .spawn(|| {
                let start = Instant::now();
                let mut x = 0u64;
                while start.elapsed() < Duration::from_millis(400) {
                    x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(7));
                }
                std::thread::sleep(Duration::from_millis(200));
                x
            })
            .unwrap();
        // About as many threads as the game has (90 to 100), idle.
        let (stop, idle) = std::sync::mpsc::channel::<()>();
        let idle = Arc::new(Mutex::new(idle));
        let idlers: Vec<_> = (0..100)
            .map(|_| {
                let idle = idle.clone();
                std::thread::spawn(move || {
                    let _ = idle.lock().unwrap().recv();
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(450));
        let started = Instant::now();
        let s = gather(&mut prev);
        let took = started.elapsed();
        worker.join().unwrap();
        drop(stop);
        idlers.into_iter().for_each(|t| t.join().unwrap());
        assert!(s.threads > 100, "{}", s.threads);
        eprintln!("statistics gather: {took:?} for {} threads", s.threads);
        assert!(s.seconds > 0.4, "{}", s.seconds);
        let busy = s.top_threads.iter().find(|t| t.name == "stats-test busy").expect("the busy thread among the top 5");
        // It spun for 400 ms of the ~450 (less CPU on a loaded machine): the process at least that.
        assert!(busy.percent > 20.0 && busy.percent <= 105.0, "{busy:?}");
        assert!(s.cpu * 100.0 / s.seconds >= busy.percent * 0.95, "{} after {busy:?}", s.cpu);
        assert!(s.footprint > 0 && s.resident > 0);
        assert!(took < Duration::from_millis(20), "{took:?}");
    }
}
