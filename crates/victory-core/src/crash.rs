//! Crash-time help from crates the loader does not depend on.

use std::sync::OnceLock;

/// Describes a title address at a crash: whether GPU memory holds it and which buffer views
/// name it (set by the app from the GPU crate). Must not block.
pub static DESCRIBE_ADDRESS: OnceLock<fn(u64) -> Option<String>> = OnceLock::new();

/// The GPU writes that may have written the bytes at an address and around it (the GPU crate's
/// ledger, `VICTORY_WRITE_LEDGER=1`): one line each; empty without the ledger.
pub static DESCRIBE_WRITERS: OnceLock<fn(u64) -> Vec<String>> = OnceLock::new();

/// [`DESCRIBE_WRITERS`]'s lines for `at`.
pub fn writers(at: u64) -> Vec<String> {
    DESCRIBE_WRITERS.get().map(|f| f(at)).unwrap_or_default()
}

/// [`DESCRIBE_ADDRESS`]'s text for `at`, if it is set and has something to say.
pub fn describe(at: u64) -> Option<String> {
    DESCRIBE_ADDRESS.get().and_then(|f| f(at))
}

/// Reads `out.len()` bytes at `at`, false if they cannot be read (the kernel checks; nothing
/// faults).
pub fn read(at: u64, out: &mut [u8]) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
        }
        let mut got = 0u64;
        // SAFETY: the kernel copies at most `out.len()` bytes into `out`.
        let kr = unsafe {
            mach_vm_read_overwrite(mach_task_self_, at, out.len() as u64, out.as_mut_ptr() as u64, &mut got)
        };
        kr == 0 && got == out.len() as u64
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, out);
        false
    }
}

/// A ring of the writes the HLE makes into title memory (`VICTORY_WRITE_LEDGER=1`): `memcpy` and
/// its kin, `ReadFile`, DirectStorage destinations, and the blocks the title frees. Read at a
/// crash, to say which of them touched the bytes around a bad object. Entries are four plain
/// atomics each, written without a lock: an entry may be torn by a racing writer, never unsafe.
pub mod hle {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
    use std::time::Instant;

    pub const MEMCPY: u32 = 1;
    pub const MEMMOVE: u32 = 2;
    pub const MEMSET: u32 = 3;
    pub const MEMCPY_S: u32 = 4;
    pub const MEMMOVE_S: u32 = 5;
    pub const READ_FILE: u32 = 6;
    pub const DSTORAGE_RAW: u32 = 7;
    pub const DSTORAGE_WINDOW: u32 = 8;
    pub const DSTORAGE_PAGES: u32 = 9;
    pub const FREE: u32 = 10;
    pub const REALLOC_OLD: u32 = 11;
    pub const VIRTUAL_FREE: u32 = 12;
    pub const READ_FILE_MODULE: u32 = 13;
    const NAMES: [&str; 14] = [
        "?", "memcpy dst", "memmove dst", "memset dst", "memcpy_s dst", "memmove_s dst", "ReadFile buffer",
        "dstorage raw destination", "dstorage page window", "dstorage physical pages (title views)",
        "free (block freed)", "realloc (old block)", "VirtualFree (released)", "ReadFile buffer (modules)",
    ];

    const N: usize = 1 << 20;
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static RING: [[AtomicU64; 4]; N] = [ZERO; N];
    static HEAD: AtomicU64 = AtomicU64::new(0);
    static STATE: AtomicU8 = AtomicU8::new(0);
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_TID: AtomicU32 = AtomicU32::new(1);
    static THREADS: std::sync::Mutex<Vec<(u32, String)>> = std::sync::Mutex::new(Vec::new());

    thread_local! {
        static TID: u32 = {
            let id = NEXT_TID.fetch_add(1, Ordering::Relaxed);
            let t = std::thread::current();
            THREADS.lock().unwrap_or_else(|e| e.into_inner()).push((id, t.name().unwrap_or("?").to_string()));
            id
        };
    }

    #[inline]
    pub fn on() -> bool {
        match STATE.load(Ordering::Relaxed) {
            0 => {
                let on = std::env::var("VICTORY_WRITE_LEDGER").is_ok_and(|v| v != "0");
                START.get_or_init(Instant::now);
                STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
                on
            }
            s => s == 2,
        }
    }

    /// The HLE `who` wrote (or freed) title bytes `[at, at + len)`.
    #[inline]
    pub fn wrote(who: u32, at: u64, len: u64) {
        if !on() || len == 0 {
            return;
        }
        let micros = START.get().map_or(0, |s| s.elapsed().as_micros() as u64) + 1;
        let tid = TID.try_with(|t| *t).unwrap_or(0);
        let slot = &RING[(HEAD.fetch_add(1, Ordering::Relaxed) as usize) % N];
        slot[3].store(0, Ordering::Relaxed);
        slot[0].store(at, Ordering::Relaxed);
        slot[1].store(len, Ordering::Relaxed);
        slot[2].store(u64::from(who) | u64::from(tid) << 32, Ordering::Relaxed);
        slot[3].store(micros, Ordering::Release);
    }

    /// The newest entries overlapping `[at - around, at + around)`, newest first, one line each.
    pub fn report(at: u64, around: u64, limit: usize) -> Vec<String> {
        if !on() {
            return vec![];
        }
        let now = START.get().map_or(0, |s| s.elapsed().as_micros() as u64) + 1;
        let head = HEAD.load(Ordering::Relaxed);
        let kept = head.min(N as u64);
        let (lo, hi) = (at.saturating_sub(around), at.saturating_add(around));
        let threads = THREADS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut out = vec![];
        for k in 1..=kept {
            let slot = &RING[((head - k) as usize) % N];
            let micros = slot[3].load(Ordering::Acquire);
            if micros == 0 {
                continue;
            }
            let (a, n) = (slot[0].load(Ordering::Relaxed), slot[1].load(Ordering::Relaxed));
            if a >= hi || a.saturating_add(n) <= lo {
                continue;
            }
            let w = slot[2].load(Ordering::Relaxed);
            let (who, tid) = ((w & 0xffff_ffff) as usize, (w >> 32) as u32);
            let name = threads.iter().find(|t| t.0 == tid).map_or("?", |t| t.1.as_str());
            out.push(format!(
                "{} {a:#x}+{n:#x} {} by thread {tid} \"{name}\", {:.1} ms ago",
                NAMES.get(who).copied().unwrap_or("?"),
                if a <= at && at < a.saturating_add(n) { "COVERS the byte" } else { "within the window" },
                now.saturating_sub(micros) as f64 / 1000.0,
            ));
            if out.len() >= limit {
                break;
            }
        }
        out.push(format!("hle ring: {} of {N} entries kept", kept));
        out
    }
}
