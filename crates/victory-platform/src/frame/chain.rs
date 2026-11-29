//! Who waits on whom, per frame: every finished wait by (thread, column, object) and who
//! signalled each object (`signalled`: `SetEvent`, `ReleaseSemaphore`, `WakeConditionVariable`;
//! a lock's or critical section's holder when the wait began). The writer follows the presenting
//! thread's longest wait to its signaller, that thread's longest wait to its signaller, and so on
//! to a thread that mostly works ([`follow`]).

use super::{Col, enabled};
use std::collections::HashMap;
use std::sync::Mutex;

/// Objects of named locks: `LOCK_OBJ | index`.
pub const LOCK_OBJ: u64 = 1 << 63;

#[derive(Default)]
pub(crate) struct Frame {
    /// (thread, column, object) -> waited ns.
    pub waits: HashMap<(u64, u8, u64), u64>,
    /// object -> signaller thread -> signals (holders count once a wait).
    pub signals: HashMap<u64, HashMap<u64, u32>>,
}

static NOW: Mutex<Option<Frame>> = Mutex::new(None);
/// The last thread that signalled each object, across frames.
static LAST: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

pub(crate) fn waited(tid: u64, col: Col, obj: u64, ns: u64, holder: u64) {
    let mut f = NOW.lock().unwrap_or_else(|e| e.into_inner());
    let f = f.get_or_insert_default();
    *f.waits.entry((tid, col as u8, obj)).or_default() += ns;
    if holder != 0 && holder != tid {
        *f.signals.entry(obj).or_default().entry(holder).or_default() += 1;
    }
}

/// The calling thread signalled `obj` (a handle or an address).
#[inline]
pub fn signalled(obj: u64) {
    if !enabled() || obj == 0 {
        return;
    }
    let tid = super::local(|l| l.table.tid).unwrap_or(0);
    {
        let mut f = NOW.lock().unwrap_or_else(|e| e.into_inner());
        *f.get_or_insert_default().signals.entry(obj).or_default().entry(tid).or_default() += 1;
    }
    LAST.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(obj, tid);
}

pub(crate) fn take() -> Frame {
    NOW.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

/// One link: a thread, its CPU in the frame, and its longest wait (column, object, ms) with the
/// thread that signalled it.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub tid: u64,
    pub cpu_ms: f64,
    pub wait: Option<(Col, u64, f64, u64)>,
}

/// The chain from `start`: each thread's longest wait, if it is at least `min_ms`, leads to the
/// thread that signalled what it waited on (for a named lock: the thread that held it longest in
/// the frame; else the most signals in the frame, else the last signaller ever).
pub(crate) fn follow(f: &Frame, start: u64, cpu: &HashMap<u64, f64>, holders: &HashMap<u64, Vec<(u64, u64)>>, min_ms: f64) -> Vec<Link> {
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let mut links = Vec::new();
    let mut cur = start;
    let mut seen = std::collections::HashSet::new();
    while seen.insert(cur) && links.len() < 8 {
        let top = f
            .waits
            .iter()
            .filter(|((t, _, _), _)| *t == cur)
            .max_by_key(|(_, ns)| **ns)
            .map(|((_, c, o), ns)| (Col::ALL[*c as usize], *o, *ns as f64 / 1e6));
        let cpu_ms = cpu.get(&cur).copied().unwrap_or(0.0);
        let Some((col, obj, ms)) = top.filter(|t| t.2 >= min_ms) else {
            links.push(Link { tid: cur, cpu_ms, wait: None });
            break;
        };
        let longest_holder = holders.get(&obj).and_then(|h| h.iter().filter(|(t, _)| *t != cur).max_by_key(|(_, ns)| *ns).map(|(t, _)| *t));
        let by = longest_holder
            .or_else(|| f.signals.get(&obj)
            .and_then(|m| m.iter().filter(|(t, _)| **t != cur).max_by_key(|(_, n)| **n).map(|(t, _)| *t)))
            .or_else(|| last.as_ref().and_then(|l| l.get(&obj).copied()))
            .unwrap_or(0);
        links.push(Link { tid: cur, cpu_ms, wait: Some((col, obj, ms, by)) });
        if by == 0 {
            break;
        }
        cur = by;
    }
    links
}
