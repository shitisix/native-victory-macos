//! Waits longer than `VICTORY_PROFILE_WAIT_MS` (default 200): who waits, on what, for how long,
//! who holds it (named locks), and the title code that called the host. A thread looks at every
//! thread's wait in progress every 50 ms; at most 20 lines every 10 s.

use super::{Col, HOLDERS, Table, TABLES, lock_names, now_ns};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

pub(crate) fn threshold_ns() -> u64 {
    static NS: OnceLock<u64> = OnceLock::new();
    *NS.get_or_init(|| {
        std::env::var("VICTORY_PROFILE_WAIT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(200).max(1) * 1_000_000
    })
}

/// Lines logged in the current 10 s window, and the window.
static WINDOW: Mutex<(u64, u32, u32)> = Mutex::new((0, 0, 0));

/// The same thread waiting on the same thing again (an idle worker on its event) is logged once
/// every 30 s.
static LAST: Mutex<Option<HashMap<(u64, u8, u64), u64>>> = Mutex::new(None);

fn allowed(t: &Table, col: Col) -> bool {
    let now = now_ns();
    let key = (t.tid, col as u8, t.wait_detail.load(Relaxed) ^ u64::from(t.wait_lock.load(Relaxed)));
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let m = last.get_or_insert_default();
        if m.get(&key).is_some_and(|&at| now.saturating_sub(at) < 30_000_000_000) {
            return false;
        }
        m.insert(key, now);
    }
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if now.saturating_sub(w.0) > 10_000_000_000 {
        if w.2 > 0 {
            eprintln!("profile wait: {} more long waits not logged in the last 10 s", w.2);
        }
        *w = (now, 0, 0);
    }
    if w.1 < 20 {
        w.1 += 1;
        true
    } else {
        w.2 += 1;
        false
    }
}

pub(crate) fn thread_name(tid: u64) -> String {
    #[cfg(any(windows, target_os = "macos"))]
    if let Some((_, l)) = crate::thread::all_labels().into_iter().find(|(id, _)| u64::from(*id) == tid) {
        return l;
    }
    #[cfg(target_os = "macos")]
    if let Some(t) = crate::process::threads().into_iter().find(|t| t.id == tid)
        && !t.name.is_empty()
    {
        return t.name;
    }
    format!("thread {tid}")
}

fn what(t: &Table, col: Col) -> String {
    let lock = t.wait_lock.load(Relaxed);
    let detail = t.wait_detail.load(Relaxed);
    if col == Col::LockWait && lock != u32::MAX {
        let i = lock as usize;
        let name = lock_names().get(i).copied().unwrap_or("?");
        let h = &HOLDERS[i];
        let tid = h.tid.load(Relaxed);
        let at = h.at.load(Relaxed);
        let holder = if tid == 0 {
            "holder unknown".to_string()
        } else {
            // SAFETY: `held` stores `&'static Location`s only.
            let loc = (at != 0).then(|| unsafe { &*(at as *const std::panic::Location<'static>) });
            let place = loc.map(|l| format!(" at {}:{}", l.file().rsplit(['/', '\\']).next().unwrap_or(l.file()), l.line())).unwrap_or_default();
            format!("held by \"{}\" ({tid}){place}", thread_name(tid))
        };
        format!("lock {name}, {holder}")
    } else if t.wait_owner.load(Relaxed) != 0 {
        // SAFETY: the owner word of what the thread waits for, alive while it waits (it is
        // read only while `wait_since` says the wait goes on; a late read is a stale id).
        let tid = unsafe { &*(t.wait_owner.load(Relaxed) as *const AtomicU64) }.load(Relaxed);
        format!("{} {detail:#x}, held by \"{}\" ({tid})", col.name(), thread_name(tid))
    } else if detail != 0 {
        format!("{} {detail:#x}", col.name())
    } else {
        col.name().to_string()
    }
}

fn describe(t: &Table, col: Col, ms: f64, state: &str) -> String {
    let rva = t.wait_rva.load(Relaxed);
    let caller = if rva != 0 { format!("; title caller +{rva:#x}") } else { String::new() };
    format!("profile wait: \"{}\" ({}) {state} {ms:.0} ms on {}{caller}", thread_name(t.tid), t.tid, what(t, col))
}

/// Waits reported while in progress, by thread: the start of the wait reported.
static REPORTED: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

pub(crate) fn ended(t: &Table, col: Col, since: u64, total: u64) {
    if total < threshold_ns() || matches!(col, Col::HostIdle | Col::TitleSleep) {
        return;
    }
    let was = REPORTED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().remove(&t.tid) == Some(since);
    if allowed(t, col) {
        eprintln!("{}", describe(t, col, total as f64 / 1e6, if was { "waited" } else { "waited (ended before the watch)" }));
    }
}

pub(crate) fn start() {
    static STARTED: AtomicU64 = AtomicU64::new(0);
    if STARTED.swap(1, Relaxed) != 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("victory profile watchdog".into()).spawn(|| {
        let limit = threshold_ns();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let tables: Vec<_> = TABLES.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let now = now_ns();
            for t in tables {
                let since = t.wait_since.load(Relaxed);
                if since == 0 || now.saturating_sub(since) < limit {
                    continue;
                }
                let col = Col::ALL.get(t.wait_col.load(Relaxed) as usize).copied().unwrap_or(Col::LockWait);
                if matches!(col, Col::HostIdle | Col::TitleSleep) {
                    continue;
                }
                let mut reported = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
                let r = reported.get_or_insert_default();
                if r.get(&t.tid) == Some(&since) {
                    continue;
                }
                r.insert(t.tid, since);
                drop(reported);
                if allowed(&t, col) {
                    eprintln!("{}", describe(&t, col, now.saturating_sub(since) as f64 / 1e6, "waits"));
                }
            }
        }
    });
}
