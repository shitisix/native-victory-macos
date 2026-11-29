//! The frame timeline: one TSV row per frame (`profile-frames.tsv` in `VICTORY_PROFILE_DIR`, else
//! the current folder), and `profile-summary.txt` beside it, rewritten every 32 frames and at
//! [`finish`]: each column's median and p95, and the critical path (which lane bounds the frame).
//!
//! A row is finished two frames after its mark, so that the command buffers that ran in it have
//! reported their GPU times.

use super::{CALLS, COLS, Call, Col, MAX_LOCKS, PRESENTER, SUBMITTERS, TABLES, lock_names};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex};

struct Inbox {
    world: u64,
    marks: VecDeque<u64>,
    gpu: Vec<(u64, u64)>,
    finish: bool,
}

static INBOX: Mutex<Inbox> = Mutex::new(Inbox { world: 0, marks: VecDeque::new(), gpu: Vec::new(), finish: false });
static WAKE: Condvar = Condvar::new();
static DONE: Condvar = Condvar::new();
static FINISHED: Mutex<bool> = Mutex::new(false);

pub(crate) fn mark(now: u64) {
    INBOX.lock().unwrap_or_else(|e| e.into_inner()).marks.push_back(now);
    WAKE.notify_one();
}

pub(crate) fn world(now: u64) {
    INBOX.lock().unwrap_or_else(|e| e.into_inner()).world = now;
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

pub(crate) fn gpu(start: u64, end: u64) {
    INBOX.lock().unwrap_or_else(|e| e.into_inner()).gpu.push((start, end));
}

pub(crate) fn finish() {
    INBOX.lock().unwrap_or_else(|e| e.into_inner()).finish = true;
    WAKE.notify_one();
    let done = FINISHED.lock().unwrap_or_else(|e| e.into_inner());
    let _ = DONE.wait_timeout_while(done, std::time::Duration::from_secs(2), |d| !*d);
}

fn out_dir() -> std::path::PathBuf {
    std::env::var_os("VICTORY_PROFILE_DIR").map_or_else(|| std::path::PathBuf::from("."), std::path::PathBuf::from)
}

pub(crate) fn start() {
    let _ = std::thread::Builder::new().name("victory profile".into()).spawn(run);
}

/// The lanes that can bound a frame (each a serial resource), as TSV column names.
const LANES: [&str; 6] = ["cpu_render_ms", "cpu_main_ms", "cpu_jobs_max_ms", "cpu_submit_ms", "cpu_lists_max_ms", "gpu_busy_ms"];

/// Every numeric column, in order.
pub(crate) fn header() -> Vec<String> {
    let mut h: Vec<String> = ["frame", "t_s", "frame_ms"].map(String::from).to_vec();
    for c in [
        "cpu_render", "cpu_main", "cpu_jobs", "cpu_jobs_max", "cpu_submit", "cpu_lists", "cpu_lists_max", "cpu_host_other",
    ] {
        h.push(format!("{c}_ms"));
    }
    for c in Col::ALL {
        h.push(format!("{}_ms", c.name()));
    }
    for c in ["lock_wait_title_ms", "lock_wait_host_ms", "render_wait_ms", "gpu_busy_ms", "gpu_cb_ms", "gpu_cb_max_ms", "gpu_cbs"] {
        h.push(c.into());
    }
    for c in ["gpu_util_pct", "gpu_alloc_mb", "gpu_in_use_mb", "gpu_not_in_use_mb", "metal_allocated_mb", "sys_wired_mb", "rss_mb"] {
        h.push(c.into());
    }
    for c in Call::ALL {
        h.push(format!("n_{}", c.name()));
    }
    h
}

#[derive(Default, Clone)]
struct Totals {
    cols: [u64; COLS],
    calls: [u64; CALLS],
    locks: [u64; MAX_LOCKS],
    held: [u64; MAX_LOCKS],
}

/// One frame before its GPU times are in.
struct Pending {
    t0: u64,
    t1: u64,
    values: Vec<f64>,
    locks: String,
    render_waits: String,
    /// The busiest title thread but the presenter: its label, CPU and columns; the busiest other
    /// host threads.
    busiest: String,
    host_top: String,
    /// The presenting thread's wait-for chain (`chain::follow`).
    chain: String,
    /// The submit thread's and the list pool's CPU and columns.
    host_threads: String,
    /// The index of `gpu_busy_ms` and the three after it in `values`.
    gpu_at: usize,
}

#[derive(Default)]
struct State {
    prev_tables: HashMap<u64, Totals>,
    prev_cpu: HashMap<u64, std::time::Duration>,
    last_mark: Option<u64>,
    first_mark: u64,
    frames: u64,
    pending: VecDeque<Pending>,
    gpu: Vec<(u64, u64)>,
    rows: Vec<Vec<f64>>,
    lanes: Vec<String>,
    /// The first row of the world (summaries start there plus `VICTORY_PROFILE_SKIP`).
    world_row: Option<usize>,
    /// End times of the rows, for the world's start.
    ends: Vec<u64>,
    /// Each thread's column deltas of the last snapshot.
    by_tid: HashMap<u64, Totals>,
    /// `busiest` and `host_top` of the frame being made.
    threads_note: (String, String),
    /// Each thread's CPU ms and name in the last snapshot.
    cpu_by_tid: HashMap<u64, f64>,
    names: HashMap<u64, String>,
}

/// `name#tid:cpu=ms:col=ms,col=ms;...` for the submit thread and the list pool's threads.
fn host_threads_text(s: &State) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut tids: Vec<&u64> = s.names.keys().filter(|t| s.names[*t].starts_with("victory submit") || s.names[*t].starts_with("victory lists")).collect();
    tids.sort();
    for &tid in tids {
        let cpu = s.cpu_by_tid.get(&tid).copied().unwrap_or(0.0);
        let cols = s.by_tid.get(&tid).map_or(String::from("-"), |d| join_ms(Col::ALL.iter().map(|&c| (c.name().to_string(), d.cols[c as usize]))));
        out.push(format!("{}#{tid}:cpu={cpu:.1}:{cols}", s.names[&tid].replace([' ', '\t', ',', ':', ';', '#'], "_")));
    }
    if out.is_empty() { "-".into() } else { out.join(";") }
}

/// `thread[cpu ms]>column@object=ms>thread[cpu ms]>...`: the presenting thread's chain.
fn chain_text(s: &mut State, frame_ms: f64) -> String {
    let f = super::chain::take();
    let presenter = PRESENTER.load(Relaxed);
    if presenter == 0 {
        return "-".into();
    }
    // A lock leads to the thread that held it longest in the frame.
    let mut holders: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    for (&tid, d) in &s.by_tid {
        for (i, &ns) in d.held.iter().enumerate() {
            if ns > 0 {
                holders.entry(super::chain::LOCK_OBJ | i as u64).or_default().push((tid, ns));
            }
        }
    }
    let links = super::chain::follow(&f, presenter, &s.cpu_by_tid, &holders, (frame_ms * 0.1).max(1.0));
    let name = |t: u64| {
        let n = s.names.get(&t).cloned().unwrap_or_else(|| "thread".into()).replace([' ', '\t', ',', '>', '[', '=', '#'], "_");
        format!("{n}#{t}")
    };
    let mut out = String::new();
    for l in &links {
        out += &format!("{}[{:.1}]", name(l.tid), l.cpu_ms);
        if let Some((col, obj, ms, by)) = l.wait {
            let o = if obj & super::chain::LOCK_OBJ != 0 {
                format!("lock:{}", lock_names().get((obj & !super::chain::LOCK_OBJ) as usize).copied().unwrap_or("?").replace([' ', '>', '='], "_"))
            } else {
                format!("{obj:#x}")
            };
            let held = holders.get(&obj).and_then(|h| h.iter().find(|(t, _)| *t == by)).map_or(String::new(), |(_, ns)| format!("(held {:.0})", *ns as f64 / 1e6));
            out += &format!(">{}@{o}{held}={ms:.1}>", col.name());
            if by == 0 {
                out += "unknown";
            }
        }
    }
    out
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn run() {
    let dir = out_dir();
    let _ = std::fs::create_dir_all(&dir);
    let tsv_path = dir.join("profile-frames.tsv");
    let summary_path = dir.join("profile-summary.txt");
    let sites_path = dir.join("lock-table.tsv");
    let Ok(file) = std::fs::File::create(&tsv_path) else {
        eprintln!("VICTORY_PROFILE: cannot write {}", tsv_path.display());
        return;
    };
    eprintln!("VICTORY_PROFILE: frame timeline in {}", tsv_path.display());
    let mut tsv = std::io::BufWriter::new(file);
    let head = header();
    let _ = writeln!(tsv, "{}\tcritical\tlocks\trender_waits\tbusiest_title\thost_other_top\tchain\thost_threads", head.join("\t"));
    let mut s = State::default();
    loop {
        let (marks, gpu, mut finishing, world) = {
            let mut inbox = INBOX.lock().unwrap_or_else(|e| e.into_inner());
            while inbox.marks.is_empty() && !inbox.finish {
                inbox = WAKE.wait_timeout(inbox, std::time::Duration::from_millis(500)).unwrap_or_else(|e| e.into_inner()).0;
            }
            (std::mem::take(&mut inbox.marks), std::mem::take(&mut inbox.gpu), inbox.finish, inbox.world)
        };
        if world != 0 && s.world_row.is_none() {
            s.world_row = Some(s.ends.iter().filter(|&&e| e < world).count());
            eprintln!("VICTORY_PROFILE: the world began at row {:?}; the summary starts there", s.world_row);
        }
        let stop = world != 0 && env_u64("VICTORY_PROFILE_WORLD_SECONDS").is_some_and(|secs| super::now_ns().saturating_sub(world) > secs * 1_000_000_000);
        finishing |= stop;
        s.gpu.extend(gpu);
        for (i, &t1) in marks.iter().enumerate() {
            // Several marks at once (the writer was late): the totals go to the last.
            let snapshot = i + 1 == marks.len();
            take_frame(&mut s, t1, snapshot);
        }
        let keep = if finishing { 0 } else { 2 };
        while s.pending.len() > keep {
            let p = s.pending.pop_front().expect("pending");
            let row = finish_row(&mut s, p);
            let _ = writeln!(tsv, "{row}");
            if s.rows.len() % 32 == 0 {
                write_summary(&summary_path, &head, &s);
            }
            if s.rows.len() % 128 == 0 {
                dump_sites(&sites_path, s.rows.len());
            }
        }
        let _ = tsv.flush();
        if let Some(oldest) = s.pending.front().map(|p| p.t0) {
            s.gpu.retain(|&(_, end)| end >= oldest);
        }
        if finishing {
            write_summary(&summary_path, &head, &s);
            dump_sites(&sites_path, s.rows.len());
            *FINISHED.lock().unwrap_or_else(|e| e.into_inner()) = true;
            DONE.notify_all();
            if stop {
                eprintln!("VICTORY_PROFILE_WORLD_SECONDS: the profiled time is over; ending the process");
                std::process::exit(0);
            }
            return;
        }
    }
}

fn take_frame(s: &mut State, t1: u64, snapshot: bool) {
    s.frames += 1;
    let Some(t0) = s.last_mark.replace(t1) else {
        s.first_mark = t1;
        if snapshot {
            let _ = totals(s);
            let _ = cpu(s);
        }
        return;
    };
    let mut v = vec![s.frames as f64 - 1.0, (t1 - s.first_mark) as f64 / 1e9, ms(t1 - t0)];
    let (all, title_locks, host_locks, render) = if snapshot { totals(s) } else { Default::default() };
    let c = if snapshot { cpu(s) } else { [0.0; 8] };
    let (busiest, host_top) = if snapshot { std::mem::take(&mut s.threads_note) } else { ("-".into(), "-".into()) };
    let chain = if snapshot { chain_text(s, ms(t1 - t0)) } else { "-".into() };
    let host_threads = if snapshot { host_threads_text(s) } else { "-".into() };
    v.extend(c);
    for i in 0..COLS {
        v.push(ms(all.cols[i]));
    }
    v.push(ms(title_locks));
    v.push(ms(host_locks));
    let render_wait: u64 = Col::ALL.iter().filter(|c| c.waits()).map(|&c| render.cols[c as usize]).sum();
    v.push(ms(render_wait));
    let gpu_at = v.len();
    v.extend([0.0; 4]);
    #[cfg(target_os = "macos")]
    {
        let m = super::gpu_mem::read();
        let mb = |b: u64| b as f64 / 1048576.0;
        v.extend([
            m.utilization as f64,
            mb(m.alloc),
            mb(m.in_use),
            mb(m.alloc.saturating_sub(m.in_use)),
            mb(super::gpu_allocated()),
            mb(m.sys_wired),
            mb(crate::process::memory().0),
        ]);
    }
    #[cfg(not(target_os = "macos"))]
    v.extend([0.0; 7]);
    for i in 0..CALLS {
        v.push(all.calls[i] as f64);
    }
    let names = lock_names();
    let locks = join_ms(names.iter().enumerate().map(|(i, n)| (n.to_string(), all.locks[i])));
    let mut waits: Vec<(String, u64)> =
        Col::ALL.iter().filter(|c| c.waits()).map(|&c| (c.name().to_string(), render.cols[c as usize])).collect();
    waits.extend(names.iter().enumerate().map(|(i, n)| (format!("lock:{n}"), render.locks[i])));
    let render_waits = join_ms(waits.into_iter());
    s.pending.push_back(Pending { t0, t1, values: v, locks, render_waits, busiest, host_top, chain, host_threads, gpu_at });
}

/// `name=ms` pairs, largest first, the ones under 0.05 ms left out.
fn join_ms(items: impl Iterator<Item = (String, u64)>) -> String {
    let mut v: Vec<_> = items.filter(|(_, ns)| *ns >= 50_000).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let s: Vec<String> = v.iter().map(|(n, ns)| format!("{}={:.2}", n.replace([' ', '\t', ','], "_"), ms(*ns))).collect();
    if s.is_empty() { "-".into() } else { s.join(",") }
}

/// The totals since the last call: all threads, lock waits of title and host threads, and the
/// presenting thread's own.
fn totals(s: &mut State) -> (Totals, u64, u64, Totals) {
    let tables: Vec<_> = {
        let mut all = TABLES.lock().unwrap_or_else(|e| e.into_inner());
        let now = all.clone();
        all.retain(|t| !t.ended.load(Relaxed));
        now
    };
    let presenter = PRESENTER.load(Relaxed);
    s.by_tid.clear();
    let (mut all, mut render) = (Totals::default(), Totals::default());
    let (mut title_locks, mut host_locks) = (0, 0);
    for t in &tables {
        let mut now = Totals::default();
        for i in 0..COLS {
            now.cols[i] = t.cols[i].load(Relaxed);
        }
        for i in 0..CALLS {
            now.calls[i] = t.calls[i].load(Relaxed);
        }
        for i in 0..MAX_LOCKS {
            now.locks[i] = t.locks[i].load(Relaxed);
            now.held[i] = t.held[i].load(Relaxed);
        }
        let last = s.prev_tables.insert(t.tid, now.clone()).unwrap_or_default();
        let mut d = Totals::default();
        for i in 0..COLS {
            d.cols[i] = now.cols[i].wrapping_sub(last.cols[i]);
            all.cols[i] += d.cols[i];
        }
        for i in 0..CALLS {
            d.calls[i] = now.calls[i].wrapping_sub(last.calls[i]);
            all.calls[i] += d.calls[i];
        }
        for i in 0..MAX_LOCKS {
            d.locks[i] = now.locks[i].wrapping_sub(last.locks[i]);
            all.locks[i] += d.locks[i];
            d.held[i] = now.held[i].wrapping_sub(last.held[i]);
        }
        let lock = d.cols[Col::LockWait as usize];
        if t.title { title_locks += lock } else { host_locks += lock }
        if t.tid == presenter {
            render = d.clone();
        }
        s.by_tid.insert(t.tid, d);
        if t.ended.load(Relaxed) {
            s.prev_tables.remove(&t.tid);
        }
    }
    (all, title_locks, host_locks, render)
}

/// CPU ms by thread class since the last call: render, main, jobs (sum, max), the submit thread,
/// the list pool (sum, max), other host threads.
#[cfg(target_os = "macos")]
fn cpu(s: &mut State) -> [f64; 8] {
    let labels = crate::thread::all_labels();
    let presenter = PRESENTER.load(Relaxed);
    let submitters: Vec<u64> = SUBMITTERS.iter().map(|a| a.load(Relaxed)).filter(|&t| t != 0).collect();
    let mut c = [0.0f64; 8];
    let mut now = HashMap::new();
    let mut busiest: Option<(u64, String, f64)> = None;
    let mut others: Vec<(String, f64)> = Vec::new();
    for t in crate::process::threads() {
        let used = t.cpu.saturating_sub(s.prev_cpu.get(&t.id).copied().unwrap_or(t.cpu));
        now.insert(t.id, t.cpu);
        let used = used.as_secs_f64() * 1e3;
        s.cpu_by_tid.insert(t.id, used);
        if !s.names.contains_key(&t.id) {
            let label = labels.iter().find(|(id, _)| u64::from(*id) == t.id).map_or(t.name.clone(), |l| l.1.clone());
            s.names.insert(t.id, if label.is_empty() { format!("thread {}", t.id) } else { label });
        }
        let title = labels.iter().any(|(id, _)| u64::from(*id) == t.id) || t.name.starts_with("title-");
        if t.id == presenter {
            c[0] += used;
        } else if t.name == "title-main" {
            c[1] += used;
        } else if title {
            c[2] += used;
            c[3] = c[3].max(used);
            if busiest.as_ref().is_none_or(|b| used > b.2) {
                let label = labels.iter().find(|(id, _)| u64::from(*id) == t.id).map_or(t.name.clone(), |l| l.1.clone());
                busiest = Some((t.id, label, used));
            }
        } else if t.name == "victory submit" || (submitters.contains(&t.id) && !title) {
            c[4] += used;
        } else if t.name.starts_with("victory lists") {
            c[5] += used;
            c[6] = c[6].max(used);
        } else {
            c[7] += used;
            others.push((if t.name.is_empty() { format!("thread {}", t.id) } else { t.name.clone() }, used));
        }
    }
    s.prev_cpu = now;
    let busy = busiest.map_or("-".to_string(), |(tid, label, ms)| {
        let cols = s.by_tid.get(&tid).map_or(String::from("-"), |d| {
            join_ms(Col::ALL.iter().map(|&c| (c.name().to_string(), d.cols[c as usize])))
        });
        format!("{}:cpu={ms:.1}:{cols}", label.replace([' ', '\t', ',', ':'], "_"))
    });
    // Threads of one name (pools) summed.
    let mut by_name: HashMap<String, f64> = HashMap::new();
    for (n, ms) in others {
        *by_name.entry(n).or_default() += ms;
    }
    let mut top: Vec<_> = by_name.into_iter().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let host_top: Vec<String> = top.iter().take(4).map(|(n, ms)| format!("{}={ms:.1}", n.replace([' ', '\t', ',', '='], "_"))).collect();
    s.threads_note = (busy, if host_top.is_empty() { "-".into() } else { host_top.join(",") });
    c
}

#[cfg(not(target_os = "macos"))]
fn cpu(_: &mut State) -> [f64; 8] {
    [0.0; 8]
}

/// The GPU's busy time in the frame (the union of the command buffers' intervals inside it), and
/// the command buffers that ended in it: their summed and longest GPU time and their count.
pub(crate) fn gpu_in(intervals: &[(u64, u64)], t0: u64, t1: u64) -> [f64; 4] {
    let mut inside: Vec<(u64, u64)> =
        intervals.iter().filter(|&&(a, b)| b > t0 && a < t1).map(|&(a, b)| (a.max(t0), b.min(t1))).collect();
    inside.sort_unstable();
    let (mut busy, mut reach) = (0u64, t0);
    for (a, b) in inside {
        let a = a.max(reach);
        if b > a {
            busy += b - a;
            reach = b;
        }
    }
    let ended: Vec<u64> = intervals.iter().filter(|&&(_, b)| b > t0 && b <= t1).map(|&(a, b)| b - a).collect();
    [ms(busy), ms(ended.iter().sum()), ms(ended.iter().copied().max().unwrap_or(0)), ended.len() as f64]
}

/// Which lane bounds a frame: the busiest serial lane; when even that is under half the frame,
/// the presenting thread was mostly waiting: on what it waited longest.
pub(crate) fn critical(head: &[String], row: &[f64], render_waits: &str) -> String {
    let at = |name: &str| head.iter().position(|h| h == name).map_or(0.0, |i| row[i]);
    let frame = at("frame_ms");
    let (lane, busy) = LANES.iter().map(|&l| (l, at(l))).fold(("none", 0.0), |m, x| if x.1 > m.1 { x } else { m });
    if busy >= frame * 0.5 || render_waits == "-" {
        return lane.trim_end_matches("_ms").to_string();
    }
    let top = render_waits.split(',').next().and_then(|p| p.split('=').next()).unwrap_or("?");
    format!("render_waits:{top}")
}

fn finish_row(s: &mut State, mut p: Pending) -> String {
    let g = gpu_in(&s.gpu, p.t0, p.t1);
    p.values[p.gpu_at..p.gpu_at + 4].copy_from_slice(&g);
    let head = header();
    let lane = critical(&head, &p.values, &p.render_waits);
    let cells: Vec<String> = p
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| if i == 0 || head[i].starts_with("n_") || head[i] == "gpu_cbs" { format!("{v:.0}") } else { format!("{v:.3}") })
        .collect();
    let row = format!("{}\t{lane}\t{}\t{}\t{}\t{}\t{}\t{}", cells.join("\t"), p.locks, p.render_waits, p.busiest, p.host_top, p.chain, p.host_threads);
    s.rows.push(p.values);
    s.ends.push(p.t1);
    s.lanes.push(lane);
    row
}

/// The summary of a run: per column median and p95 (frames from the 2nd on), and how often each
/// lane bounded the frame.
pub struct Summary {
    pub frames: usize,
    /// Name, median, p95, sum over the frames.
    pub columns: Vec<(String, f64, f64, f64)>,
    pub critical: Vec<(String, usize)>,
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

pub fn summarize(head: &[String], rows: &[Vec<f64>], lanes: &[String]) -> Summary {
    let mut columns = Vec::new();
    for (i, h) in head.iter().enumerate().skip(2) {
        let mut v: Vec<f64> = rows.iter().filter_map(|r| r.get(i).copied()).collect();
        v.sort_by(f64::total_cmp);
        columns.push((h.clone(), quantile(&v, 0.5), quantile(&v, 0.95), v.iter().sum()));
    }
    let mut count: HashMap<&str, usize> = HashMap::new();
    for l in lanes {
        *count.entry(l).or_default() += 1;
    }
    let mut critical: Vec<(String, usize)> = count.into_iter().map(|(k, n)| (k.to_string(), n)).collect();
    critical.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    Summary { frames: rows.len(), columns, critical }
}

impl Summary {
    pub fn text(&self) -> String {
        let mut out = format!("frames {}\n\ncolumn\tmedian\tp95\ttotal\n", self.frames);
        for (name, med, p95, sum) in &self.columns {
            if *sum != 0.0 {
                out += &format!("{name}\t{med:.2}\t{p95:.2}\t{sum:.0}\n");
            }
        }
        out += "\ncritical path (frames bound by each lane)\n";
        for (lane, n) in &self.critical {
            out += &format!("{lane}\t{n}\t{:.0}%\n", *n as f64 * 100.0 / self.frames.max(1) as f64);
        }
        out
    }
}

fn write_summary(path: &std::path::Path, head: &[String], s: &State) {
    let from = s.world_row.map_or(0, |w| (w + env_u64("VICTORY_PROFILE_SKIP").unwrap_or(0) as usize).min(s.rows.len()));
    let scope = match s.world_row {
        Some(_) => format!("world frames from row {from}\n"),
        None => "all frames (no world yet)\n".to_string(),
    };
    let text = scope + &summarize(head, &s.rows[from..], &s.lanes[from..]).text() + "\n" + &super::report();
    let tmp = path.with_extension("txt.part");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Appends the named locks' totals since the start to `lock-table.tsv` (one block a call):
/// `rows kind lock thread site ms n`. Kinds: `W` a lock's whole wait; `w` waits behind a holder
/// (its thread, and the site it took the lock at); `h` holds by thread and site; `T` waits by the waiting thread.
fn dump_sites(path: &std::path::Path, rows: usize) {
    use std::collections::HashMap;
    let labels: HashMap<u64, String> = crate::thread::all_labels().into_iter().map(|(i, l)| (u64::from(i), l)).collect();
    let names = lock_names();
    let name = |i: u32| names.get(i as usize).copied().unwrap_or("?");
    let who = |t: u64| if t == 0 { "-".to_string() } else { labels.get(&t).cloned().unwrap_or_else(|| format!("thread_{t}")) };
    let site = |at: usize| {
        if at == 0 {
            return "-".to_string();
        }
        // SAFETY: `held` stores the address of a `&'static Location`.
        let l = unsafe { &*(at as *const std::panic::Location<'static>) };
        format!("{}:{}", l.file().rsplit(['/', '\\']).next().unwrap_or(l.file()), l.line())
    };
    let mut agg: HashMap<(u8, u32, String, String), (u64, u64)> = HashMap::new();
    let mut whole: HashMap<u32, (u64, u64)> = HashMap::new();
    for t in TABLES.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let me = who(t.tid);
        for (&(kind, lock, tid, at), &(ns, n)) in t.sites.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let (th, st) = if kind == 0 { (who(tid), site(at)) } else { (me.clone(), site(at)) };
            let e = agg.entry((kind, lock, th, st)).or_default();
            e.0 += ns;
            e.1 += n;
            if kind == 0 {
                let t = agg.entry((2, lock, me.clone(), "-".to_string())).or_default();
                t.0 += ns;
                t.1 += n;
                let w = whole.entry(lock).or_default();
                w.0 += ns;
                w.1 += n;
            }
        }
    }
    let mut out = String::new();
    for (lock, (ns, n)) in &whole {
        out += &format!("{rows}\tW\t{}\t-\t-\t{:.2}\t{n}\n", name(*lock), *ns as f64 / 1e6);
    }
    for ((kind, lock, th, st), (ns, n)) in &agg {
        if *ns < 200_000 {
            continue;
        }
        out += &format!("{rows}\t{}\t{}\t{th}\t{st}\t{:.2}\t{n}\n", match *kind { 0 => 'w', 1 => 'h', _ => 'T' }, name(*lock), *ns as f64 / 1e6);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(out.as_bytes());
    }
}
