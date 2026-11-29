//! The host's CPU cost of a frame, without the title (`victory replay <capture or snapshot>
//! --bench N`): after the replay ran the frame (or a snapshot its range) once, its executions go
//! through `NativeHost::execute` (descriptor preparation, residency, encoding, commit) N more
//! times, each time with every heap entry forgotten as mirrored (the title copies fresh records
//! for each draw; the replay's stay put, so without that the tables would find nothing to
//! mirror). `--no-gpu`: the command buffers are encoded and dropped, not committed.
//!
//! Reported (rows `bench` in `result.tsv` and `bench.tsv`): the host's microseconds an
//! iteration (median, spread), per draw and dispatch, per descriptor entry mirrored, and the
//! profile sections (`VICTORY_PROFILE_CALLS`'s) an iteration, from a second set of iterations
//! with the profiler on (it costs a clock read per section, so the headline figures are taken
//! with it off).
//!
//! `--bench-threads K` (rows `lists-K`): the frame as the title runs it: K threads record the
//! lists of each execution, then the execution is submitted in order and the host prepares and
//! encodes its lists with K workers (in parallel with `VICTORY_PARALLEL_LISTS=1`; else one after
//! another, as behind the single host lock). Executions stay in order. `lock_wait_us`: what the
//! recording threads waited for the recording lock. `--bench-share k/K` takes only those lists, for K
//! processes run side by side (`tools/macos/bench.sh`): K hosts with no lock between them, the
//! upper bound of encoding by title thread without a shared lock.

use super::rec::CmdRec;
use super::replay::State;
use crate::native::glue::MetalTitle;
use crate::native::list::NativeList;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use victory_backend::backend::ComputeBackend;
use victory_metal::metal::Metal;

#[derive(Clone, Debug, Default)]
pub struct Bench {
    pub iterations: u32,
    pub gpu: bool,
    /// `(k, K)`: only lists whose place among an execution's lists is k modulo K.
    pub share: Option<(u32, u32)>,
    /// Thread counts to share the host behind one lock (each measured after the one-thread
    /// figures; 1 or empty: only those).
    pub threads: Vec<u32>,
    /// A folder where K processes meet before they start (`ready.<pid>` files); then only the
    /// one-thread figures without the GPU are taken.
    pub sync: Option<(PathBuf, u32)>,
}

/// An execution as the bench runs it: its queue and lists.
pub type Exec = (u64, Vec<Vec<CmdRec>>);

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

/// What one pass over the executions cost: host time (in `execute`), the replay's own list
/// building, and wall time.
#[derive(Default, Clone, Copy)]
struct Pass {
    host: Duration,
    build: Duration,
    wall: Duration,
    wait: Duration,
}

fn one_pass(t: &mut MetalTitle, st: &mut State, execs: &[Exec], gpu: bool) -> Result<Pass, String> {
    let mut p = Pass::default();
    let began = Instant::now();
    t.host.forget_mirrors();
    let mut last = None;
    for (queue, lists) in execs {
        let b = Instant::now();
        let built: Vec<NativeList<Metal>> = lists.iter().map(|l| super::replay::list(t, st, l)).collect();
        p.build += b.elapsed();
        if built.iter().all(|l| l.cmds.is_empty()) {
            continue;
        }
        let q = super::replay::queue_of(t, st, *queue)?;
        let refs: Vec<&NativeList<Metal>> = built.iter().collect();
        let (f, v) = st.fence_next();
        let h = Instant::now();
        t.host.execute(&q, &refs, &[], &[(&*f, v)])?;
        p.host += h.elapsed();
        last = Some((f, v));
        drop(built);
    }
    if gpu && let Some((f, v)) = last {
        let w = Instant::now();
        let _w = victory_platform::frame::Span::wait(victory_platform::frame::Col::GpuWait, v);
        if !t.host.backend.wait(&f, v, 120_000) {
            return Err("the GPU did not finish an iteration in 120 s".into());
        }
        p.wait = w.elapsed();
    }
    p.wall = began.elapsed();
    // `VICTORY_PROFILE=1`: an iteration is a frame.
    victory_platform::frame::mark_frame();
    Ok(p)
}

/// The host and the replay's state, handed between the threads of the contention model one at a
/// time (behind a lock, as the title's threads hand the host around).
struct Shared(*mut MetalTitle, *mut State);
// SAFETY: only ever touched by the thread that holds the lock around it.
unsafe impl Send for Shared {}

/// A list recorded on one bench thread, handed to the thread that executes it once every
/// recording thread of the execution has finished.
struct Recorded(usize, NativeList<Metal>);
// SAFETY: made behind the recording lock; read only after the recording threads are joined.
unsafe impl Send for Recorded {}

/// The title's model of a frame: K threads record the lists of each execution (list i on thread
/// i mod K, behind one lock: the replay's recording state is not thread-safe, as `TITLE` in a
/// run), then the execution is submitted in list order and the host prepares and encodes its
/// lists with K workers ([`crate::native::host::NativeHost::execute_lists`]: in parallel with
/// `VICTORY_PARALLEL_LISTS=1`, else one after another as before). Executions stay in order.
fn lists_pass(t: &mut MetalTitle, st: &mut State, execs: &[Exec], threads: u32) -> Result<(Pass, Duration), String> {
    let began = Instant::now();
    t.host.forget_mirrors();
    let (mut host, mut build, mut wait) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    for (queue, lists) in execs {
        if lists.iter().all(|l| l.is_empty()) {
            continue;
        }
        let b = Instant::now();
        let shared = std::sync::Mutex::new(Shared(t as *mut _, st as *mut _));
        let recorded = std::sync::Mutex::new((Vec::<Recorded>::new(), Duration::ZERO));
        std::thread::scope(|s| {
            for k in 0..threads {
                let (shared, recorded) = (&shared, &recorded);
                s.spawn(move || {
                    let mut mine = Vec::new();
                    let mut waited = Duration::ZERO;
                    for (i, l) in lists.iter().enumerate().filter(|(i, _)| *i as u32 % threads == k) {
                        let w = Instant::now();
                        let g = shared.lock().unwrap_or_else(|e| e.into_inner());
                        waited += w.elapsed();
                        // SAFETY: the lock is held; nothing else touches the replay meanwhile.
                        let (pt, ps) = (g.0, g.1);
                        let (t, st) = unsafe { (&mut *pt, &mut *ps) };
                        mine.push(Recorded(i, super::replay::list(t, st, l)));
                        drop(g);
                    }
                    let mut r = recorded.lock().unwrap_or_else(|e| e.into_inner());
                    r.0.extend(mine);
                    r.1 += waited;
                });
            }
        });
        let (mut built, waited) = recorded.into_inner().unwrap_or_else(|e| e.into_inner());
        built.sort_by_key(|r| r.0);
        build += b.elapsed();
        wait += waited;
        let built: Vec<NativeList<Metal>> = built.into_iter().map(|r| r.1).collect();
        let q = super::replay::queue_of(t, st, *queue)?;
        let refs: Vec<&NativeList<Metal>> = built.iter().collect();
        let (f, v) = st.fence_next();
        let h = Instant::now();
        t.host.execute_lists(&q, &refs, &[], &[(&*f, v)], threads as usize)?;
        host += h.elapsed();
    }
    victory_platform::frame::mark_frame();
    Ok((Pass { host, build, wall: began.elapsed(), wait: Duration::ZERO }, wait))
}

/// Section self time and calls of every thread since the last call, by section name.
fn sections() -> BTreeMap<String, (f64, u64)> {
    let snap = victory_platform::profile::take();
    let per_us = 1e6 / snap.ticks_per_second.max(1.0);
    let mut out: BTreeMap<String, (f64, u64)> = BTreeMap::new();
    for th in &snap.threads {
        for (site, d) in &th.sites {
            let name = victory_platform::profile::site(*site).name;
            let Some(name) = name.strip_prefix("section ") else { continue };
            let e = out.entry(name.to_owned()).or_default();
            e.0 += d.self_ticks as f64 * per_us * (d.calls as f64 / d.timed.max(1) as f64);
            e.1 += d.calls;
        }
    }
    out
}

/// One measured configuration: `n` passes with the profiler off (the headline figures), then
/// (with `split`) a few with it on (the sections). Rows prefixed with `label`.
#[allow(clippy::too_many_arguments)]
fn measure(t: &mut MetalTitle, st: &mut State, execs: &[Exec], n: u32, gpu: bool, threads: u32, split: bool, label: &str, cmds: (u64, u64)) -> Result<Vec<String>, String> {
    eprintln!("bench: measuring {label}");
    victory_metal::gfx::set_discard(!gpu);
    victory_platform::profile::set_enabled(false);
    let run = |t: &mut MetalTitle, st: &mut State| -> Result<(Pass, Duration), String> { if threads > 1 { lists_pass(t, st, execs, threads) } else { one_pass(t, st, execs, gpu).map(|p| (p, Duration::ZERO)) } };
    // Two passes to warm caches (views, pipelines' first encodes), unmeasured.
    for _ in 0..2 {
        run(t, st)?;
    }
    let (mut host, mut wall, mut build, mut lockwait) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let began = Instant::now();
    for _ in 0..n.max(1) {
        let (p, w) = run(t, st)?;
        host.push(p.host.as_secs_f64() * 1e6);
        wall.push((p.wall - p.wait).as_secs_f64() * 1e6);
        build.push(p.build.as_secs_f64() * 1e6);
        lockwait.push(w.as_secs_f64() * 1e6);
    }
    let measured = began.elapsed().as_secs_f64();
    let (draws, dispatches) = cmds;
    let all = (draws + dispatches).max(1) as f64;
    let (lo, hi) = (host.iter().copied().fold(f64::MAX, f64::min), host.iter().copied().fold(0f64, f64::max));
    let med = median(&mut host.clone());
    let wmed = median(&mut wall);
    let mut rows = vec![
        format!("bench\t{label}\thost_us\tmedian {med:.0}\tmin {lo:.0}\tmax {hi:.0}\tspread {:.1}%\titerations {n}\tthreads {threads}\t{}", if med > 0.0 { (hi - lo) / med * 100.0 } else { 0.0 }, if gpu { "gpu" } else { "no-gpu" }),
        format!("bench\t{label}\tper_command_us\t{:.2}\tcommands_per_s {:.0}\twall_us {wmed:.0}\twall_commands_per_s {:.0}\tlock_wait_us {:.0}\treplay_build_us {:.0}\tmeasured_s {measured:.2}", med / all, all / (med / 1e6).max(1e-9), all / (wmed / 1e6).max(1e-9), median(&mut lockwait), median(&mut build)),
    ];
    if split {
        victory_platform::profile::set_enabled(true);
        let _ = sections();
        let prof_n = n.clamp(2, 6);
        let mut prof_host = Vec::new();
        for _ in 0..prof_n {
            let (p, _) = run(t, st)?;
            prof_host.push(p.host.as_secs_f64() * 1e6);
        }
        let secs = sections();
        victory_platform::profile::set_enabled(false);
        let per = |name: &str| secs.iter().filter(|(k, _)| k.as_str() == name || k.starts_with(&format!("{name}."))).map(|(_, v)| v.0).sum::<f64>() / f64::from(prof_n);
        let calls = |name: &str| secs.get(name).map_or(0, |v| v.1) as f64 / f64::from(prof_n);
        let mirrored = calls("submit.prep.descriptors.mirror");
        let pm = median(&mut prof_host);
        rows.push(format!("bench\t{label}\tper_draw_us\t{:.2}\tencode.render*", per("submit.encode.render") / draws.max(1) as f64));
        rows.push(format!("bench\t{label}\tper_dispatch_us\t{:.2}\tencode.compute", per("submit.encode.compute") / dispatches.max(1) as f64));
        rows.push(format!("bench\t{label}\tprep_per_command_us\t{:.2}\tsubmit.prep* (descriptors, root args, residency) over draws and dispatches", per("submit.prep") / all));
        // A mirrored entry: the section around it and the sections inside `mirror()` (self times).
        let entry_us = per("submit.prep.descriptors.mirror") + per("mirror");
        rows.push(format!("bench\t{label}\tper_entry_us\t{:.3}\tentries {mirrored:.0}\tentries_per_command {:.2}\tdescriptors.mirror + mirror.*", entry_us / mirrored.max(1.0), mirrored / all));
        rows.push(format!("bench\t{label}\tprofiled_host_us\t{pm:.0}\tprofiler on: {:+.1}%", (pm / med.max(1.0) - 1.0) * 100.0));
        let mut by: Vec<(&String, &(f64, u64))> = secs.iter().collect();
        by.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        for (k, (us, c)) in by {
            rows.push(format!("bench\t{label}\tsection\t{k}\t{:.0}\tcalls {:.0}", us / f64::from(prof_n), *c as f64 / f64::from(prof_n)));
        }
    }
    victory_metal::gfx::set_discard(false);
    Ok(rows)
}

/// Runs the bench; the rows for `result.tsv` (also written to `bench.tsv` in `out`).
pub(super) fn run(t: &mut MetalTitle, st: &mut State, all: &[Exec], b: &Bench, out: &Path) -> Result<Vec<String>, String> {
    let execs: Vec<Exec> = all
        .iter()
        .map(|(q, lists)| {
            let lists = lists.iter().enumerate().map(|(i, l)| if b.share.is_none_or(|(k, n)| i as u32 % n == k) { l.clone() } else { Vec::new() }).collect();
            (*q, lists)
        })
        .collect();
    let (mut draws, mut dispatches, mut other, mut lists_n) = (0u64, 0u64, 0u64, 0u64);
    for (_, lists) in &execs {
        for l in lists {
            lists_n += u64::from(!l.is_empty());
            for c in l {
                match c {
                    CmdRec::Draw { .. } => draws += 1,
                    CmdRec::Dispatch { .. } => dispatches += 1,
                    CmdRec::Refused { .. } => {}
                    _ => other += 1,
                }
            }
        }
    }
    let p_cores = std::process::Command::new("sysctl").args(["-n", "hw.perflevel0.physicalcpu"]).output().ok().and_then(|o| String::from_utf8(o.stdout).ok()).and_then(|s| s.trim().parse::<u32>().ok()).unwrap_or(0);
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mut rows = vec![
        format!("bench\tcommands\tdraws {draws}\tdispatches {dispatches}\tother {other}\tlists {lists_n}\texecutions {}\tshare {}", execs.len(), b.share.map_or("all".into(), |(k, m)| format!("{k}/{m}"))),
        format!("bench\tmachine\tperformance cores {p_cores}\tlogical cores {logical}"),
    ];
    let n = b.iterations.max(1);
    let c = (draws, dispatches);
    if let Some((dir, k)) = &b.sync {
        // K processes start their measured passes together.
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("ready.{}", std::process::id())), b"").map_err(|e| e.to_string())?;
        let deadline = Instant::now() + Duration::from_secs(600);
        while std::fs::read_dir(dir).map_or(0, |d| d.flatten().filter(|e| e.file_name().to_string_lossy().starts_with("ready.")).count()) < *k as usize && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    rows.extend(measure(t, st, &execs, n, false, 1, b.sync.is_none(), "no-gpu", c)?);
    if b.gpu && b.sync.is_none() {
        rows.extend(measure(t, st, &execs, n, true, 1, true, "gpu", c)?);
    }
    for &k in b.threads.iter().filter(|k| **k > 1) {
        rows.extend(measure(t, st, &execs, n, false, k, false, &format!("lists-{k}"), c)?);
    }
    let _ = std::fs::write(out.join("bench.tsv"), rows.join("\n") + "\n");
    Ok(rows)
}
