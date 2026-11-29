//! A ledger of what GPU work may write in title memory (`VICTORY_WRITE_LEDGER=1`), read by the crash
//! report: for an address in a pool, the writable bindings (buffer unordered views, root unordered
//! views, copy/fill/clear destinations) that cover it, with the shader (or command), the frame and
//! the command list that wrote through them.
//!
//! Textures are not here: a render target or a texture unordered view is a host texture, and its
//! memory is not written. A shader with raw memory access (`Binding::memory`) may write anywhere in
//! the pools: noted as one entry that covers every pool. A root unordered view is a view of its
//! whole pool: it covers the pool.
//!
//! Entries are kept as (pool, offset), so two title mappings of one pool are the same bytes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static ON: AtomicBool = AtomicBool::new(false);
static SEQ: AtomicU64 = AtomicU64::new(0);
const KEEP: usize = 1 << 16;

#[derive(Clone)]
enum Cover {
    /// Bytes `[at, at + len)` of pool `pool`.
    Range { pool: u32, at: usize, len: usize },
    /// The whole of pool `pool` (a root unordered view).
    Pool(u32),
    /// Every pool (a shader with raw memory access).
    All,
}

struct Entry {
    seq: u64,
    frame: u64,
    cmd: usize,
    how: &'static str,
    label: Arc<str>,
    cover: Cover,
}

struct Registered {
    seq: u64,
    frame: u64,
    list: usize,
    first: usize,
    last: usize,
}

static ENTRIES: Mutex<VecDeque<Entry>> = Mutex::new(VecDeque::new());
static LISTS: Mutex<VecDeque<Registered>> = Mutex::new(VecDeque::new());

thread_local! {
    static CTX: std::cell::RefCell<(usize, Arc<str>)> = std::cell::RefCell::new((0, Arc::from("")));
}

pub fn on() -> bool {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| ON.store(std::env::var("VICTORY_WRITE_LEDGER").is_ok_and(|v| v != "0"), Ordering::Relaxed));
    ON.load(Ordering::Relaxed)
}

/// The command being prepared on this thread: its address (to find its list) and what runs.
pub fn set_context(cmd: usize, label: &str) {
    if on() {
        CTX.with_borrow_mut(|c| *c = (cmd, Arc::from(label)));
    }
}

/// The commands of the lists an `ExecuteCommandLists` submits.
pub fn submitted<T>(lists: impl IntoIterator<Item = (usize, *const T, usize)>) {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    let mut g = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    for (list, first, len) in lists {
        let first = first as usize;
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        g.push_back(Registered { seq, frame, list, first, last: first + len * std::mem::size_of::<T>() });
        if g.len() > 4096 {
            g.pop_front();
        }
    }
}

fn push(how: &'static str, cover: Cover) {
    let (cmd, label) = CTX.with_borrow(|c| c.clone());
    let e = Entry { seq: SEQ.fetch_add(1, Ordering::Relaxed), frame: crate::frame::current(), cmd, how, label, cover };
    let mut g = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    g.push_back(e);
    if g.len() > KEEP {
        g.pop_front();
    }
}

fn locate(at: u64, len: u64) -> Option<(u32, usize)> {
    let (pool, ptr) = super::glue::pools().resolve(at, len.max(1))?;
    Some((pool.id as u32, ptr as usize - pool.base))
}

/// Title bytes `[at, at + len)` are written by the command being prepared.
pub fn wrote(how: &'static str, at: u64, len: u64) {
    if !on() {
        return;
    }
    // A range over two mappings is refused by `resolve`: the first byte's pool and the length stand.
    let found = locate(at, len).or_else(|| locate(at, 1));
    if let Some((pool, off)) = found {
        push(how, Cover::Range { pool, at: off, len: len as usize });
    }
}

/// A root unordered view at `at`: the whole pool of that address.
pub fn wrote_pool(how: &'static str, at: u64) {
    if !on() {
        return;
    }
    if let Some((pool, _)) = locate(at, 1) {
        push(how, Cover::Pool(pool));
    }
}

/// A shader with raw memory access: any pool.
pub fn wrote_all(how: &'static str) {
    if on() {
        push(how, Cover::All);
    }
}

fn overlaps(c: &Cover, pool: u32, lo: usize, hi: usize) -> bool {
    match c {
        Cover::Range { pool: p, at, len } => *p == pool && *at < hi && lo < at + len,
        Cover::Pool(p) => *p == pool,
        Cover::All => true,
    }
}

/// For the crash report: the writable bindings covering `at` (and, marked, those covering only
/// the 64 bytes around it), newest first, at most `limit`.
pub fn report(at: u64, limit: usize) -> Vec<String> {
    if !on() {
        return vec![];
    }
    let Some((pool, off)) = locate(at, 1) else { return vec![] };
    let (lo, hi) = (off.saturating_sub(32), off + 32);
    let now = crate::frame::current();
    let entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
    let lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = vec![];
    let mut seen = std::collections::HashSet::new();
    let mut covering = 0usize;
    let mut window = 0usize;
    for e in entries.iter().rev() {
        let exact = overlaps(&e.cover, pool, off, off + 1);
        if !exact && !overlaps(&e.cover, pool, lo, hi) {
            continue;
        }
        if exact {
            covering += 1;
        } else {
            window += 1;
        }
        let kind = match &e.cover {
            Cover::Range { at, len, .. } => format!("range pool+{at:#x}+{len:#x}"),
            Cover::Pool(_) => "whole pool (root view)".to_string(),
            Cover::All => "every pool (raw memory shader)".to_string(),
        };
        if out.len() >= limit || !seen.insert((e.how, e.label.clone(), kind.clone())) {
            continue;
        }
        let list = lists
            .iter()
            .rev()
            .find(|r| r.seq < e.seq && (r.first..r.last).contains(&e.cmd))
            .map_or_else(|| "list ?".to_string(), |r| format!("list {:#x} (submitted frame {})", r.list, r.frame));
        out.push(format!(
            "{} {} [{}] {} {}, {} frames ago (frame {}), {}",
            if exact { "COVERS" } else { "window-only" },
            e.how,
            e.label,
            kind,
            if exact { "" } else { "(not the byte itself)" },
            now.saturating_sub(e.frame),
            e.frame,
            list
        ));
    }
    out.push(format!("ledger: {covering} entries cover the byte, {window} only its 64 B window, of {} kept", entries.len()));
    out
}
