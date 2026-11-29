//! Which title textures are uploaded again and again, and why (`VICTORY_TRACE_TEXTURE_CHURN=1`;
//! a few of its figures go to the statistics while they are on).
//!
//! In the world the host uploaded about a gigabyte of texels a second for minutes, in a cutscene
//! that advanced two frames a second: far more than new content. Every upload is recorded here by
//! texture (its key, an object's address or a placement): how many and how many bytes, which path
//! asked for the read that led to it ([`Why`]), and the digests of its last [`RING`] uploads. A
//! texture whose uploads return to a digest it had before (two contents in turn) is told from one
//! whose every upload is new (streaming, or memory written all the time). Each upload also says
//! whether the texture's memory overlaps a range GPU work wrote through a buffer (copies, fills,
//! unordered-access buffer views: [`gpu_wrote`]), whether a dispatch bound it for unordered
//! access, and whether it is a render target, a placed view or a GPU copy's destination.
//!
//! Once a second, with the trace switch: one summary line, then the textures that took the most
//! bytes in that second and since the start (at most [`SHOWN`] lines in all).
//!
//! Also here: the switches of the texture-sync fixes that came with it ([`Switch`]), so a run can
//! put each back as it was.

use super::digest::Digest;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// A switch read from the environment once: unset is its default, `0` (or empty) off, anything
/// else on. Tests set it directly.
pub(super) struct Switch {
    name: &'static str,
    default: bool,
    /// On only when the variable holds this value ([`Switch::when`]), whatever `default` says.
    value: Option<&'static str>,
    /// 0 not read yet, 1 off, 2 on.
    state: AtomicU8,
}

impl Switch {
    pub(super) const fn new(name: &'static str, default: bool) -> Switch {
        Switch { name, default, value: None, state: AtomicU8::new(0) }
    }

    /// A switch that is on only when the variable is set to `value` (`VICTORY_X=legacy`).
    pub(super) const fn when(name: &'static str, value: &'static str) -> Switch {
        Switch { name, default: false, value: Some(value), state: AtomicU8::new(0) }
    }

    pub(super) fn on(&self) -> bool {
        match self.state.load(Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let var = std::env::var_os(self.name);
                let on = match self.value {
                    Some(value) => var.is_some_and(|v| v == value),
                    None => var.map_or(self.default, |v| !v.is_empty() && v != "0"),
                };
                self.state.store(1 + u8::from(on), Relaxed);
                on
            }
        }
    }

    /// For a test: on, off, or back to the environment's (`None`).
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn set(&self, on: Option<bool>) {
        self.state.store(on.map_or(0, |on| 1 + u8::from(on)), Relaxed);
    }
}

/// The trace switch.
pub(super) static TRACE: Switch = Switch::new("VICTORY_TRACE_TEXTURE_CHURN", false);

/// Whether uploads are recorded: the trace, the statistics, and the unit tests (which read the
/// counts back).
pub(super) fn counting() -> bool {
    cfg!(test) || TRACE.on() || crate::stats::collecting()
}

/// Which path asked for the whole read that led to an upload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) enum Why {
    /// Never uploaded: realized since the last submission (or taken back from the parked ones).
    #[default]
    First,
    /// The scanner thread's round found its memory changed.
    Scanner,
    /// A hot texture's sampled probe changed.
    HotSample,
    /// A hot texture's periodic whole check (`WHOLE_EVERY`).
    HotWhole,
    /// A blank texture's middle is no longer zero.
    Blank,
    /// `Title::sync_textures` (every sampled texture; tests and tools).
    All,
}

const WHYS: usize = 6;

impl Why {
    fn index(self) -> usize {
        self as usize
    }

    fn name(i: usize) -> &'static str {
        ["first", "scanner", "hot-sample", "hot-whole", "blank", "all"][i]
    }
}

/// What kind of texture an upload went into (bits of [`Upload::kind`]).
pub(super) const RENDER_TARGET: u8 = 1;
pub(super) const UNORDERED: u8 = 2;
pub(super) const PLACED: u8 = 4;
/// A dispatch bound it for unordered access (only seen while ranges are tracked).
pub(super) const VIEW_WRITTEN: u8 = 8;
/// Its memory overlaps a range GPU work wrote through a buffer.
pub(super) const GPU_RANGE: u8 = 16;
/// Its last whole read met memory that could not be read.
pub(super) const PARTIAL: u8 = 32;

/// One upload, as [`Churn::record`] takes it.
pub(super) struct Upload {
    pub key: usize,
    pub serial: u64,
    pub at: usize,
    pub size: usize,
    pub format: u32,
    pub mode: u32,
    pub width: u32,
    pub height: u32,
    pub kind: u8,
    pub why: Why,
    pub digest: Digest,
    /// Linear bytes uploaded.
    pub bytes: u64,
}

/// Digests of a texture's last uploads kept to tell returns from new content.
pub(super) const RING: usize = 8;
/// Texture lines a second, both lists together.
const SHOWN: usize = 10;
/// Textures remembered at most; past it those uploaded once are forgotten.
const REMEMBERED: usize = 200_000;

#[derive(Default)]
struct Entry {
    serial: u64,
    /// Textures made under this key after the first (a placement released and placed again).
    remade: u32,
    at: usize,
    size: usize,
    format: u32,
    mode: u32,
    width: u32,
    height: u32,
    /// [`Upload::kind`] bits seen at any of its uploads.
    kind: u8,
    uploads: u64,
    bytes: u64,
    second_uploads: u64,
    second_bytes: u64,
    /// Uploads whose digest was one of the ring's: the content came back.
    returns: u64,
    whys: [u64; WHYS],
    ring: [Option<Digest>; RING],
    ring_at: usize,
}

impl Entry {
    /// Distinct digests among the last uploads, and how many uploads the ring holds.
    fn distinct(&self) -> (usize, usize) {
        let held: Vec<Digest> = self.ring.iter().flatten().copied().collect();
        let mut d = held.clone();
        d.sort_unstable_by_key(|d| d.0);
        d.dedup();
        (d.len(), held.len())
    }
}

/// The upload record. One per process (the host has one title).
#[derive(Default)]
pub(super) struct Churn {
    entries: HashMap<usize, Entry>,
    uploads: u64,
    bytes: u64,
    second: Second,
    since: Option<std::time::Instant>,
}

/// One second's sums.
#[derive(Default, Clone, Copy)]
struct Second {
    uploads: u64,
    bytes: u64,
    /// Of the bytes: uploads that returned to an earlier digest; into textures whose memory GPU
    /// work wrote or that it renders into or writes (render targets, unordered access).
    returned: u64,
    gpu: u64,
    by_why: [u64; WHYS],
}

/// What the statistics take each second (percentages).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shares {
    pub top10: f64,
    pub top100: f64,
    pub returned: f64,
    pub gpu: f64,
}

impl Churn {
    pub(super) fn record(&mut self, u: &Upload) {
        let e = self.entries.entry(u.key).or_default();
        if e.uploads > 0 && e.serial != u.serial {
            e.remade += 1;
            e.ring = [None; RING];
        }
        let returned = e.ring.contains(&Some(u.digest));
        (e.serial, e.at, e.size, e.format, e.mode, e.width, e.height) = (u.serial, u.at, u.size, u.format, u.mode, u.width, u.height);
        e.kind |= u.kind;
        e.uploads += 1;
        e.bytes += u.bytes;
        e.second_uploads += 1;
        e.second_bytes += u.bytes;
        e.returns += u64::from(returned);
        e.whys[u.why.index()] += 1;
        e.ring[e.ring_at] = Some(u.digest);
        e.ring_at = (e.ring_at + 1) % RING;
        self.uploads += 1;
        self.bytes += u.bytes;
        let s = &mut self.second;
        s.uploads += 1;
        s.bytes += u.bytes;
        s.by_why[u.why.index()] += u.bytes;
        if returned {
            s.returned += u.bytes;
        }
        if u.kind & (GPU_RANGE | RENDER_TARGET | VIEW_WRITTEN) != 0 {
            s.gpu += u.bytes;
        }
        if self.entries.len() > REMEMBERED {
            self.entries.retain(|_, e| e.uploads > 1);
        }
    }

    /// Uploads recorded for `key` since the start, across the textures made under it.
    #[cfg(test)]
    pub(super) fn uploads_of(&self, key: usize) -> u64 {
        self.entries.get(&key).map_or(0, |e| e.uploads)
    }

    /// Of all bytes uploaded since the start, the share of the `n` textures that took the most.
    fn top_share(&self, n: usize) -> f64 {
        if self.bytes == 0 {
            return 0.0;
        }
        let mut b: Vec<u64> = self.entries.values().map(|e| e.bytes).collect();
        let n = n.min(b.len());
        if n < b.len() {
            b.select_nth_unstable_by(n, |x, y| y.cmp(x));
        }
        100.0 * b[..n].iter().sum::<u64>() as f64 / self.bytes as f64
    }

    pub(super) fn shares(&self) -> Shares {
        let pct = |part: u64| if self.second.bytes == 0 { 0.0 } else { 100.0 * part as f64 / self.second.bytes as f64 };
        Shares { top10: self.top_share(10), top100: self.top_share(100), returned: pct(self.second.returned), gpu: pct(self.second.gpu) }
    }

    /// The second's lines (`scanned`: bytes the scanner read in it), and starts the next second.
    pub(super) fn lines(&mut self, seconds: f32, scanned: u64) -> Vec<String> {
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let s = self.second;
        let shares = self.shares();
        let paths: Vec<String> =
            (0..WHYS).filter(|&i| s.by_why[i] > 0).map(|i| format!("{} {:.0}", Why::name(i), mib(s.by_why[i]))).collect();
        let repeated = self.entries.values().filter(|e| e.uploads > 1).count();
        let mut out = vec![format!(
            "texture churn in the last {seconds:.1} s: {} uploads, {:.0} MiB ({:.0}% to a digest the texture had before, {:.0}% into render targets, unordered-access views or GPU-written memory); MiB by path: {}; scanner read {:.0} MiB; since the start: {} uploads, {:.0} MiB into {} textures ({} of them more than once), top 10 textures {:.0}%, top 100 {:.0}%",
            s.uploads,
            mib(s.bytes),
            shares.returned,
            shares.gpu,
            if paths.is_empty() { "none".into() } else { paths.join(", ") },
            mib(scanned),
            self.uploads,
            mib(self.bytes),
            self.entries.len(),
            repeated,
            shares.top10,
            shares.top100,
        )];
        // The second's largest, then the run's largest not shown already.
        let mut now: Vec<(&usize, &Entry)> = self.entries.iter().filter(|(_, e)| e.second_bytes > 0).collect();
        now.sort_by_key(|(_, e)| std::cmp::Reverse(e.second_bytes));
        let mut shown: HashSet<usize> = HashSet::new();
        for &(&k, e) in now.iter().take(SHOWN / 2) {
            shown.insert(k);
            out.push(line("now", k, e));
        }
        let mut all: Vec<(&usize, &Entry)> = self.entries.iter().filter(|(k, e)| e.uploads > 1 && !shown.contains(k)).collect();
        all.sort_by_key(|(_, e)| std::cmp::Reverse(e.bytes));
        for &(&k, e) in all.iter().take(SHOWN - shown.len()) {
            out.push(line("run", k, e));
        }
        for e in self.entries.values_mut() {
            (e.second_uploads, e.second_bytes) = (0, 0);
        }
        self.second = Second::default();
        out
    }
}

/// One texture's line.
fn line(list: &str, key: usize, e: &Entry) -> String {
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    let (distinct, held) = e.distinct();
    let kind: Vec<&str> = [(RENDER_TARGET, "target"), (UNORDERED, "uav"), (PLACED, "placed"), (VIEW_WRITTEN, "view-written"), (GPU_RANGE, "gpu-range"), (PARTIAL, "partial")]
        .iter()
        .filter(|(b, _)| e.kind & b != 0)
        .map(|&(_, n)| n)
        .collect();
    let whys: Vec<String> = (0..WHYS).filter(|&i| e.whys[i] > 0).map(|i| format!("{} {}", Why::name(i), e.whys[i])).collect();
    format!(
        "texture churn {list}: key {key:#x} at {:#x} {:.2} MiB format {} {}x{} {} [{}]: {} uploads {:.1} MiB this second, {} uploads {:.0} MiB since the start, {distinct} distinct digests in the last {held}, {} returns, made {} times; by path {}",
        e.at,
        mib(e.size as u64),
        e.format,
        e.width,
        e.height,
        super::textures::mode_name(e.mode as usize),
        if kind.is_empty() { "sampled".into() } else { kind.join(",") },
        e.second_uploads,
        mib(e.second_bytes),
        e.uploads,
        mib(e.bytes),
        e.returns,
        e.remade + 1,
        whys.join(", "),
    )
}

static CHURN: Mutex<Option<Churn>> = Mutex::new(None);

pub(super) fn with<R>(f: impl FnOnce(&mut Churn) -> R) -> R {
    f(CHURN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// Bytes the scanner thread read whole, and uploads recorded, since the start (the statistics
/// take them per second).
pub(crate) static SCANNED: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPLOADS: AtomicU64 = AtomicU64::new(0);

/// Records one upload; once a second, logs (with the trace) and hands the statistics their figures.
pub(super) fn uploaded(u: &Upload) {
    UPLOADS.fetch_add(1, Relaxed);
    let now = std::time::Instant::now();
    with(|c| {
        c.record(u);
        let since = *c.since.get_or_insert(now);
        if now.duration_since(since).as_secs() < 1 {
            return;
        }
        c.since = Some(now);
        crate::stats::texture_churn(c.shares());
        static SCANNED_BEFORE: AtomicU64 = AtomicU64::new(0);
        let scanned = SCANNED.load(Relaxed);
        let scanned = scanned - SCANNED_BEFORE.swap(scanned, Relaxed).min(scanned);
        let lines = c.lines(now.duration_since(since).as_secs_f32(), scanned);
        if TRACE.on() {
            for l in lines {
                tracing::info!("{l}");
            }
        }
    });
}

// --- What GPU work writes in title memory.

/// Whether the ranges GPU work writes are collected: for the trace, and for
/// `VICTORY_TEXTURE_SKIP_GPU_WRITTEN=1`.
pub(super) fn tracking_gpu_writes() -> bool {
    TRACE.on() || super::textures::SKIP_GPU_WRITTEN.on()
}

/// Title memory GPU work wrote through buffers: disjoint ranges by start, each with the serial
/// of its latest write (merged ranges keep the latest of theirs).
#[derive(Default)]
pub(super) struct Ranges {
    map: BTreeMap<usize, (usize, u64)>,
    serial: u64,
}

/// Ranges kept at most; past it they are all forgotten (then only later writes are known).
const RANGES: usize = 1 << 16;

impl Ranges {
    pub(super) fn wrote(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        self.serial += 1;
        let (mut s, mut e) = (at, at.saturating_add(len));
        if let Some((&ps, &(pe, _))) = self.map.range(..=s).next_back()
            && pe >= s
        {
            s = ps;
            e = e.max(pe);
            self.map.remove(&ps);
        }
        while let Some((&ns, &(ne, _))) = self.map.range(s..).next() {
            if ns > e {
                break;
            }
            e = e.max(ne);
            self.map.remove(&ns);
        }
        if self.map.len() >= RANGES {
            self.map.clear();
        }
        self.map.insert(s, (e, self.serial));
    }

    /// The serial the next write will have: what [`Self::written_since`] compares with.
    pub(super) fn now(&self) -> u64 {
        self.serial
    }

    /// Whether GPU work wrote any of `[at, at + len)` after serial `since`.
    pub(super) fn written_since(&self, at: usize, len: usize, since: u64) -> bool {
        let end = at.saturating_add(len);
        self.map.range(..end).rev().take_while(|(_, (e, _))| *e > at).any(|(_, (_, serial))| *serial > since)
    }
}

static RANGES_WRITTEN: Mutex<Option<Ranges>> = Mutex::new(None);
/// Textures a dispatch bound for unordered access.
static VIEWS_WRITTEN: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(super) fn ranges<R>(f: impl FnOnce(&mut Ranges) -> R) -> R {
    f(RANGES_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// GPU work writes `len` bytes of title memory at `at` (a copy's or a fill's destination).
pub fn gpu_wrote(at: u64, len: u64) {
    super::write_ledger::wrote("copy/fill/clear dst", at, len);
    if tracking_gpu_writes() {
        ranges(|r| r.wrote(at as usize, len as usize));
    }
}

/// A dispatch binds resource `key` for unordered access: a buffer (its memory is written) or a
/// texture (its host texture is written, not its memory). Placement keys (the top bit set) are
/// textures; other keys are objects.
pub fn unordered_view(key: usize) {
    if !tracking_gpu_writes() {
        return;
    }
    if key >> 63 == 0
        && let Some((at, len)) = crate::resource::buffer_bytes(key as crate::object::This)
    {
        ranges(|r| r.wrote(at as usize, len as usize));
        return;
    }
    VIEWS_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(key);
}

pub(super) fn view_written(key: usize) -> bool {
    VIEWS_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.contains(&key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn up(key: usize, serial: u64, digest: u128, bytes: u64, why: Why, kind: u8) -> Upload {
        Upload { key, serial, at: key, size: bytes as usize, format: 71, mode: 5, width: 64, height: 64, kind, why, digest: Digest(digest), bytes }
    }

    /// A texture alternating between two contents shows 2 distinct digests and returns; one whose
    /// every upload is new shows as many digests as uploads and no return.
    #[test]
    fn the_churn_record_tells_returning_contents_from_new_ones() {
        let mut c = Churn::default();
        for i in 0..10u128 {
            c.record(&up(1, 0, i % 2, 1 << 20, Why::Scanner, 0));
            c.record(&up(2, 0, 100 + i, 1 << 20, Why::HotSample, GPU_RANGE));
        }
        assert_eq!(c.entries[&1].distinct(), (2, RING));
        assert_eq!(c.entries[&1].returns, 8);
        assert_eq!(c.entries[&2].distinct(), (RING, RING));
        assert_eq!(c.entries[&2].returns, 0);
        let s = c.shares();
        assert_eq!((s.returned, s.gpu), (40.0, 50.0));
        assert_eq!(c.uploads_of(1), 10);
    }

    /// A key made again (a placement placed anew) counts as the same texture, remade; its ring
    /// starts over.
    #[test]
    fn a_texture_made_again_under_its_key_is_counted_as_remade() {
        let mut c = Churn::default();
        c.record(&up(1, 0, 7, 4096, Why::First, PLACED));
        c.record(&up(1, 1, 7, 4096, Why::First, PLACED));
        c.record(&up(1, 2, 7, 4096, Why::First, PLACED));
        let e = &c.entries[&1];
        assert_eq!((e.uploads, e.remade, e.returns, e.whys[Why::First.index()]), (3, 2, 0, 3));
    }

    /// The top-10 and top-100 shares are of all bytes since the start; the lines are bounded.
    #[test]
    fn the_churn_shares_and_lines_are_bounded() {
        let mut c = Churn::default();
        // 10 textures take 90 MiB in 9 uploads each, 900 take 10 MiB once each.
        for k in 0..10 {
            for d in 0..9 {
                c.record(&up(k, 0, d, 1 << 20, Why::Scanner, 0));
            }
        }
        for k in 1000..1900 {
            c.record(&up(k, 0, 0, (10 << 20) / 900, Why::First, 0));
        }
        let s = c.shares();
        assert!((s.top10 - 90.0).abs() < 0.1, "{s:?}");
        assert!(s.top100 > s.top10 && s.top100 < 92.0, "{s:?}");
        let lines = c.lines(1.0, 3 << 20);
        assert!(lines.len() <= 1 + SHOWN, "{}", lines.len());
        assert!(lines[0].contains("scanner read 3 MiB") && lines[0].contains("10 of them more than once"), "{}", lines[0]);
        assert!(lines[1].contains("9 distinct digests in the last 8") || lines[1].contains("8 distinct digests in the last 8"), "{}", lines[1]);
        // The second's sums start over; the run's stay.
        assert_eq!(c.second.bytes, 0);
        assert!(c.lines(1.0, 0).len() <= 1 + SHOWN);
        assert_eq!(c.uploads, 90 + 900);
    }

    /// Writes merge into disjoint ranges; a texture overlaps one if any byte is shared, and only
    /// writes after the serial it was uploaded at count.
    #[test]
    fn gpu_written_ranges_merge_and_answer_by_serial() {
        let mut r = Ranges::default();
        r.wrote(100, 50);
        let after_first = r.now();
        r.wrote(300, 10);
        r.wrote(140, 20);
        assert_eq!(r.map.len(), 2, "{:?}", r.map);
        assert!(r.written_since(0, 101, 0));
        assert!(!r.written_since(0, 100, 0), "ends exactly where the range starts");
        assert!(!r.written_since(160, 140, 0), "between the ranges");
        assert!(r.written_since(305, 1, after_first), "written after");
        assert!(r.written_since(120, 1, after_first), "the merged range keeps its latest write");
        assert!(!r.written_since(305, 1, r.now()), "nothing written since now");
    }
}
