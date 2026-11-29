//! The profiler's report: per thread, the time in host calls (work), blocked in them (waits and
//! lock waits) and outside them (for a title thread, the title's own code: its CPU time less the
//! host's work), the top sites by own time; per lock call site, the waits and holds. As
//! `key=value` log lines and one line of the statistics page. Plain numbers in, text out, so the
//! format is tested without a run.

use super::{Kind, SiteMeta, Snapshot};
use std::collections::HashMap;

/// A thread as the statistics sampler sees it: its id, its label, the CPU it used in the
/// interval, and whether it is the title's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThreadInput {
    pub tid: u64,
    pub name: String,
    pub cpu_seconds: f64,
    pub title: bool,
}

/// How much the log shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Sites per thread.
    pub top: usize,
    /// Threads below this share of a core (CPU and host calls both) are left out.
    pub min_percent: f64,
    /// Lock call sites.
    pub locks: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options { top: std::env::var("VICTORY_PROFILE_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(12), min_percent: 20.0, locks: 12 }
    }
}

/// One site on one thread. Times are estimates when only some calls were timed (scaled by calls
/// over timed calls).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FnRow {
    pub name: String,
    pub kind: Kind,
    pub calls: u64,
    pub timed: u64,
    pub self_seconds: f64,
    pub total_seconds: f64,
    pub max_us: f64,
}

impl FnRow {
    /// Mean time in a call, its children included, in µs.
    pub fn mean_us(&self) -> f64 {
        if self.calls > 0 { self.total_seconds / self.calls as f64 * 1e6 } else { 0.0 }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThreadReport {
    pub tid: u64,
    pub name: String,
    pub title: bool,
    pub cpu_seconds: f64,
    /// Own time of host calls that work, and of those that block.
    pub host_seconds: f64,
    pub wait_seconds: f64,
    /// Calls (lock acquisitions not counted), and of those the calls through the bridge, and the
    /// time those crossings took by the measured cost of one.
    pub calls: u64,
    pub crossings: u64,
    pub crossing_seconds: f64,
    /// Work, wait and lock-wait sites, most own time first.
    pub rows: Vec<FnRow>,
}

impl ThreadReport {
    /// CPU time outside host calls: the thread's CPU less the host's work in it and the
    /// crossings (for a title thread, the title's own code under Rosetta). Host work is wall
    /// time, so a thread that was descheduled inside host calls shows less here than it ran.
    pub fn outside_seconds(&self) -> f64 {
        (self.cpu_seconds - self.host_seconds - self.crossing_seconds).max(0.0)
    }
}

/// One call site of a lock, over every thread.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LockRow {
    pub name: String,
    pub acquisitions: u64,
    pub wait_seconds: f64,
    pub held_seconds: f64,
    pub max_wait_us: f64,
    pub max_held_us: f64,
}

/// The prefix of a section's site name ([`crate::section!`]).
pub const SECTION: &str = "section ";

/// One section over every thread: its own time (sections nested in it left out), calls, and its
/// longest call (nested sections included).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SectionRow {
    pub name: String,
    pub calls: u64,
    pub self_seconds: f64,
    pub max_us: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub at: f64,
    pub seconds: f64,
    pub every: u32,
    /// The measured cost of one crossing of the bridge, ns (0: not measured).
    pub crossing_ns: f64,
    /// Threads with host calls in the interval, most CPU first.
    pub threads: Vec<ThreadReport>,
    /// Lock call sites, longest held first.
    pub locks: Vec<LockRow>,
    /// Sections, by name.
    pub sections: Vec<SectionRow>,
}

/// Builds the report of `snap`, an interval of `seconds` ending `at` seconds into the run;
/// `name` gives a site by index, `threads` the CPU time of each thread; `crossing_ns` is what
/// one crossing of the bridge costs.
pub fn build(
    snap: &Snapshot,
    name: &dyn Fn(u32) -> SiteMeta,
    threads: &[ThreadInput],
    seconds: f64,
    at: f64,
    every: u32,
    crossing_ns: f64,
) -> Report {
    let tps = if snap.ticks_per_second > 0.0 { snap.ticks_per_second } else { 1e9 };
    let mut names: HashMap<u32, SiteMeta> = HashMap::new();
    let mut locks: HashMap<String, LockRow> = HashMap::new();
    let mut sections: HashMap<String, SectionRow> = HashMap::new();
    let mut out = Vec::new();
    for t in &snap.threads {
        let input = threads.iter().find(|i| i.tid == t.tid);
        let mut r = ThreadReport {
            tid: t.tid,
            name: input.map_or_else(|| format!("thread {}", t.tid), |i| i.name.clone()),
            title: input.is_some_and(|i| i.title),
            cpu_seconds: input.map_or(0.0, |i| i.cpu_seconds),
            ..Default::default()
        };
        for (index, d) in &t.sites {
            let SiteMeta { name: site, kind, crossing } = names.entry(*index).or_insert_with(|| name(*index)).clone();
            if crossing {
                r.crossings += d.calls;
            }
            let scale = if d.timed > 0 { d.calls as f64 / d.timed as f64 } else { 0.0 };
            let secs = |ticks: u64| ticks as f64 * scale / tps;
            let row = FnRow {
                name: site,
                kind,
                calls: d.calls,
                timed: d.timed,
                self_seconds: secs(d.self_ticks),
                total_seconds: secs(d.total_ticks),
                max_us: d.max_ticks as f64 / tps * 1e6,
            };
            if let Some(section) = row.name.strip_prefix(SECTION) {
                let s = sections.entry(section.to_string()).or_insert_with(|| SectionRow { name: section.to_string(), ..Default::default() });
                s.calls += row.calls;
                s.self_seconds += row.self_seconds;
                s.max_us = s.max_us.max(row.max_us);
            }
            if matches!(kind, Kind::LockWait | Kind::LockHeld) {
                let l = locks.entry(row.name.clone()).or_insert_with(|| LockRow { name: row.name.clone(), ..Default::default() });
                if kind == Kind::LockWait {
                    l.acquisitions += row.calls;
                    l.wait_seconds += row.self_seconds;
                    l.max_wait_us = l.max_wait_us.max(row.max_us);
                } else {
                    l.held_seconds += row.self_seconds;
                    l.max_held_us = l.max_held_us.max(row.max_us);
                }
            }
            match kind {
                Kind::LockHeld => continue,
                Kind::Work => {
                    r.host_seconds += row.self_seconds;
                    r.calls += row.calls;
                }
                Kind::Wait => {
                    r.wait_seconds += row.self_seconds;
                    r.calls += row.calls;
                }
                Kind::LockWait => r.wait_seconds += row.self_seconds,
            }
            r.rows.push(row);
        }
        r.crossing_seconds = r.crossings as f64 * crossing_ns * 1e-9;
        r.rows.sort_by(|a, b| b.self_seconds.total_cmp(&a.self_seconds).then(b.calls.cmp(&a.calls)));
        out.push(r);
    }
    out.sort_by(|a, b| b.cpu_seconds.total_cmp(&a.cpu_seconds).then(b.host_seconds.total_cmp(&a.host_seconds)));
    let mut locks: Vec<LockRow> = locks.into_values().collect();
    locks.sort_by(|a, b| (b.held_seconds + b.wait_seconds).total_cmp(&(a.held_seconds + a.wait_seconds)).then(a.name.cmp(&b.name)));
    let mut sections: Vec<SectionRow> = sections.into_values().collect();
    sections.sort_by(|a, b| a.name.cmp(&b.name));
    Report { at, seconds, every, crossing_ns, threads: out, locks, sections }
}

/// A name for a log value: no spaces, commas or quotes.
fn value(s: &str) -> String {
    s.chars().map(|c| if c.is_whitespace() || c == ',' || c == '"' { '_' } else { c }).collect()
}

/// A site's short name for the statistics page: an import's symbol, a method's function, or
/// the name; upper case, at most 20 characters.
fn short(name: &str) -> String {
    let base = if let Some((_, sym)) = name.split_once('!') {
        sym
    } else if name.contains("::") {
        let plain = name.split("::<").next().unwrap_or(name);
        plain.rsplit("::").next().unwrap_or(plain)
    } else {
        name
    };
    base.chars().take(20).collect::<String>().to_uppercase()
}

impl Report {
    fn pct(&self, secs: f64) -> f64 {
        if self.seconds > 0.0 { secs / self.seconds * 100.0 } else { 0.0 }
    }

    /// Host calls in the interval, every thread.
    pub fn calls(&self) -> u64 {
        self.threads.iter().map(|t| t.calls).sum()
    }

    fn sum(&self, f: impl Fn(&ThreadReport) -> f64) -> f64 {
        self.threads.iter().map(f).sum()
    }

    /// The log lines: `profile` (the process), then per thread above `min_percent` a
    /// `profile_thread` and its `profile_fn` lines, then `profile_lock` lines, then one
    /// `profile_section` line per section (by name; `ms` is its own time per second of the
    /// interval) and per lock call site (`lock_wait.<site>`, `lock_held.<site>`). None for an
    /// interval of no length.
    pub fn log_lines(&self, o: &Options) -> Vec<String> {
        if self.seconds <= 0.0 {
            return Vec::new();
        }
        let cores = |s: f64| s / self.seconds;
        let mut out = vec![format!(
            "profile t={:.1} seconds={:.2} every={} crossing_ns={:.0} threads={} calls={} host_cores={:.2} bridge_cores={:.2} wait_cores={:.2} title_code_cores={:.2} lock_wait_ms={:.1} lock_held_ms={:.1}",
            self.at,
            self.seconds,
            self.every,
            self.crossing_ns,
            self.threads.len(),
            self.calls(),
            cores(self.sum(|t| t.host_seconds)),
            cores(self.sum(|t| t.crossing_seconds)),
            cores(self.sum(|t| t.wait_seconds)),
            cores(self.sum(|t| if t.title { t.outside_seconds() } else { 0.0 })),
            self.locks.iter().map(|l| l.wait_seconds).sum::<f64>() * 1e3,
            self.locks.iter().map(|l| l.held_seconds).sum::<f64>() * 1e3,
        )];
        for t in &self.threads {
            if self.pct(t.cpu_seconds.max(t.host_seconds)) < o.min_percent {
                continue;
            }
            out.push(format!(
                "profile_thread tid={} name={} title={} cpu_pct={:.1} host_pct={:.1} bridge_pct={:.1} outside_pct={:.1} wait_pct={:.1} calls={}",
                t.tid,
                value(&t.name),
                u8::from(t.title),
                self.pct(t.cpu_seconds),
                self.pct(t.host_seconds),
                self.pct(t.crossing_seconds),
                self.pct(t.outside_seconds()),
                self.pct(t.wait_seconds),
                t.calls
            ));
            for (rank, r) in t.rows.iter().take(o.top).enumerate() {
                out.push(format!(
                    "profile_fn tid={} rank={} kind={} fn={} calls={} timed={} self_pct={:.1} self_ms={:.2} total_ms={:.2} mean_us={:.2} max_us={:.1}",
                    t.tid,
                    rank + 1,
                    r.kind.label(),
                    value(&r.name),
                    r.calls,
                    r.timed,
                    self.pct(r.self_seconds),
                    r.self_seconds * 1e3,
                    r.total_seconds * 1e3,
                    r.mean_us(),
                    r.max_us
                ));
            }
        }
        for (rank, l) in self.locks.iter().take(o.locks).enumerate() {
            out.push(format!(
                "profile_lock rank={} site={} acquisitions={} wait_ms={:.2} held_ms={:.2} max_wait_us={:.1} max_held_us={:.1}",
                rank + 1,
                value(&l.name),
                l.acquisitions,
                l.wait_seconds * 1e3,
                l.held_seconds * 1e3,
                l.max_wait_us,
                l.max_held_us
            ));
        }
        let per_second = |secs: f64| secs / self.seconds * 1e3;
        for s in &self.sections {
            out.push(format!("profile_section name={} ms={:.2} calls={} max_us={:.1}", value(&s.name), per_second(s.self_seconds), s.calls, s.max_us));
        }
        let mut by_site: Vec<&LockRow> = self.locks.iter().collect();
        by_site.sort_by(|a, b| a.name.cmp(&b.name));
        for l in by_site {
            out.push(format!("profile_section name=lock_wait.{} ms={:.2} calls={} max_us={:.1}", value(&l.name), per_second(l.wait_seconds), l.acquisitions, l.max_wait_us));
            out.push(format!("profile_section name=lock_held.{} ms={:.2} calls={} max_us={:.1}", value(&l.name), per_second(l.held_seconds), l.acquisitions, l.max_held_us));
        }
        out
    }

    /// The statistics page's line for the busiest title thread (the busiest thread if no title
    /// thread called the host): `BUSIEST THREAD: 62% HOST (TOP: DRAW 31%  WAIT 12%)  33% TITLE
    /// 5% WAIT`, in % of the interval, with `8% BRIDGE` before the title's share when the cost of
    /// a crossing is known.
    pub fn busiest_line(&self) -> Option<String> {
        if self.seconds <= 0.0 {
            return None;
        }
        let busiest = |title: bool| self.threads.iter().filter(|t| t.title || !title).max_by(|a, b| a.cpu_seconds.total_cmp(&b.cpu_seconds));
        let t = busiest(true).or_else(|| busiest(false))?;
        let top: Vec<String> = t
            .rows
            .iter()
            .filter(|r| r.kind == Kind::Work)
            .take(2)
            .map(|r| format!("{} {:.0}%", short(&r.name), self.pct(r.self_seconds)))
            .collect();
        let bridge = if self.crossing_ns > 0.0 { format!("  {:.0}% BRIDGE", self.pct(t.crossing_seconds)) } else { String::new() };
        Some(format!(
            "BUSIEST THREAD: {:.0}% HOST (TOP: {}){bridge}  {:.0}% {}  {:.0}% WAIT",
            self.pct(t.host_seconds),
            if top.is_empty() { "-".into() } else { top.join("  ") },
            self.pct(t.outside_seconds()),
            if t.title { "TITLE" } else { "OUTSIDE" },
            self.pct(t.wait_seconds)
        ))
    }
}
