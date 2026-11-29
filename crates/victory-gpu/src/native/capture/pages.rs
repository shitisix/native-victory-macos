//! Title memory for a capture: every pool, 16 KiB page by page, as its own mapping holds it.
//!
//! Which memory a frame's GPU work reads cannot be bounded: translated shaders that find title
//! memory through the page table (`Binding::memory`) read and write any mapped pool page through
//! addresses they load from memory, and heap views are bindless. So a capture keeps every page of
//! every pool that is resident and not zero at the frame's start (a base), and then, at each
//! execution, the pages that changed: before it (what the CPU wrote while the GPU was idle) and
//! after it (what changed while it ran). A page is known by a 128-bit digest
//! ([`crate::native::digest`]); one whose digest did not change is not read again. Pages are
//! named by pool and offset, not by title address, so pages the title maps at several addresses
//! are kept once and stay aliases.
//!
//! Each block of 64 pages becomes one record of `bulk.bin` (see [`page_record`]), deflated on the
//! scanning threads.

use super::wire::Wire;
use crate::native::digest::digest;
use crate::native::memory::{PoolInfo, PoolTable};
use std::collections::BTreeMap;

/// The unit of comparison: Apple silicon's page (Rosetta's 4 KiB pages divide it).
pub const PAGE: usize = 16 << 10;
/// Pages per record.
pub const BLOCK_PAGES: usize = 64;
const BLOCK: usize = PAGE * BLOCK_PAGES;

/// The digest of a page of zeros, which stands for a page not kept (never touched, or zero).
fn zero_digest() -> u128 {
    static ZERO: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
    *ZERO.get_or_init(|| digest(&[0u8; PAGE]).0)
}

/// What a scan is for (the record's phase byte).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The frame's start: every resident page that is not zero.
    Base,
    /// Before execution `n`: what changed since the last scan, with the GPU idle.
    Pre(u32),
    /// After execution `n` (the GPU idle again): what changed while it ran.
    Post(u32),
    /// The frame's end.
    End,
}

impl Phase {
    pub fn code(self) -> (u8, u32) {
        match self {
            Phase::Base => (0, 0),
            Phase::Pre(n) => (1, n),
            Phase::Post(n) => (2, n),
            Phase::End => (3, 0),
        }
    }

    pub fn from_code(code: u8, n: u32) -> Option<Phase> {
        Some(match code {
            0 => Phase::Base,
            1 => Phase::Pre(n),
            2 => Phase::Post(n),
            3 => Phase::End,
            _ => return None,
        })
    }
}

/// The digest of each page of one pool as last scanned (`zero_digest` for those not kept).
struct Pool {
    base: usize,
    len: usize,
    pages: Vec<u128>,
}

/// What the capture knows of every pool's pages.
#[derive(Default)]
pub struct Pages {
    pools: BTreeMap<usize, Pool>,
    /// Read every page, resident or not (`VICTORY_CAPTURE_FRAME=...,all`).
    pub all: bool,
}

/// What one scan found.
#[derive(Default, Debug, Clone, Copy)]
pub struct Scan {
    pub pools: usize,
    pub bytes: u64,
    pub resident: u64,
    pub changed: u64,
    /// Changed pages that are zero now (no bytes kept for them).
    pub zeroed: u64,
    pub raw: u64,
    pub stored: u64,
    pub seconds: f64,
}

impl Scan {
    pub fn add(&mut self, o: &Scan) {
        self.pools = self.pools.max(o.pools);
        self.bytes = self.bytes.max(o.bytes);
        self.resident = self.resident.max(o.resident);
        self.changed += o.changed;
        self.zeroed += o.zeroed;
        self.raw += o.raw;
        self.stored += o.stored;
        self.seconds += o.seconds;
    }
}

/// A `bulk.bin` record of pages: kind 1, then `phase, n, pool, offset of the block, pages in it,
/// changed (one bit a page), zero (of the changed, those now zero)`, then the changed pages that
/// are not zero, one after the other, packed.
pub fn page_record(phase: Phase, pool: u64, offset: u64, pages: u32, changed: u64, zero: u64, raw: &[u8]) -> Vec<u8> {
    let (code, n) = phase.code();
    let mut head = Vec::with_capacity(40);
    code.put(&mut head);
    n.put(&mut head);
    pool.put(&mut head);
    offset.put(&mut head);
    pages.put(&mut head);
    changed.put(&mut head);
    zero.put(&mut head);
    super::bulk_record(super::REC_PAGES, &head, raw)
}

/// Which 4 KiB host pages of `[at, at + len)` are resident (or were and are compressed or paged
/// out): one flag a page of `unit` bytes. Without `mincore` (another host), all of them.
fn resident(at: usize, len: usize) -> Vec<bool> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn mincore(addr: *const std::ffi::c_void, len: usize, vec: *mut std::ffi::c_char) -> i32;
            fn getpagesize() -> i32;
        }
        // SAFETY: plain query.
        let unit = (unsafe { getpagesize() }).max(4096) as usize;
        let mut v = vec![0 as std::ffi::c_char; len.div_ceil(unit)];
        // SAFETY: `[at, at + len)` lies in a pool's own mapping, kept mapped by the caller; `v`
        // has a byte per page.
        let r = unsafe { mincore(at as *const _, len, v.as_mut_ptr()) };
        if r != 0 {
            return vec![true; len.div_ceil(PAGE)];
        }
        // Any flag at all: in core, referenced, modified, paged out (compressed), copied.
        let per = (PAGE / unit).max(1);
        v.chunks(per).map(|c| c.iter().any(|&f| f != 0)).collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = at;
        vec![true; len.div_ceil(PAGE)]
    }
}

/// What a block's scan gives back: its counts, and a record when a page changed.
struct Block {
    scan: Scan,
    record: Option<Vec<u8>>,
}

/// Scans one block of `pages.len()` pages at `base + offset` against their last digests (updated
/// in place): `zero` digests and new ones are compared, changed pages copied, digested again
/// from the copy (so the digest kept is of the bytes kept), and packed into one record.
fn scan_block(base: usize, offset: usize, pages: &mut [u128], phase: Phase, pool: u64, all: bool) -> Block {
    let len = pages.len() * PAGE;
    let live = if all { vec![true; pages.len()] } else { resident(base + offset, len) };
    let zero = zero_digest();
    let (mut changed, mut zeroed) = (0u64, 0u64);
    let mut raw = Vec::new();
    let mut scan = Scan::default();
    for (i, d) in pages.iter_mut().enumerate() {
        let at = base + offset + i * PAGE;
        let now = if live.get(i).copied().unwrap_or(true) {
            scan.resident += 1;
            // SAFETY: inside the pool's own mapping, which the caller keeps mapped.
            let page = unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) };
            digest(page).0
        } else {
            zero
        };
        if now == *d {
            continue;
        }
        changed |= 1 << i;
        if now == zero {
            zeroed |= 1 << i;
            *d = zero;
            continue;
        }
        // The bytes kept and their digest are of one read (a title thread may write meanwhile).
        let start = raw.len();
        // SAFETY: as above.
        raw.extend_from_slice(unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) });
        let kept = digest(&raw[start..]).0;
        if kept == zero {
            raw.truncate(start);
            zeroed |= 1 << i;
        }
        *d = kept;
    }
    scan.changed = u64::from(changed.count_ones());
    scan.zeroed = u64::from(zeroed.count_ones());
    let record = (changed != 0).then(|| {
        scan.raw = raw.len() as u64;
        let r = page_record(phase, pool, offset as u64, pages.len() as u32, changed, zeroed, &raw);
        scan.stored = r.len() as u64;
        r
    });
    Block { scan, record }
}

impl Pages {
    /// Pages of no pool yet; with `all`, every page is read, resident or not.
    pub fn new(all: bool) -> Pages {
        Pages { pools: BTreeMap::new(), all }
    }

    /// Scans every pool the table lists now on `threads` threads, sending a record of each block
    /// with a changed page to `sink`. A pool not seen before starts as all zero (so the base is
    /// every page that is not), one gone is forgotten. The table's pools stay mapped for the
    /// whole scan: `pool_released` waits for it.
    ///
    /// Lock order: the caller may hold the host's lock (`glue::TITLE`); this takes the pool
    /// table's lifetime lock shared and nothing else. It must not call `PoolTable::read`, which
    /// takes that lock again (a writer waiting between the two would stop both).
    pub fn scan(&mut self, table: &PoolTable, phase: Phase, threads: usize, sink: &(dyn Fn(Vec<u8>) + Sync)) -> (Scan, Vec<PoolInfo>) {
        let started = std::time::Instant::now();
        let (live, pools) = table.pools_held();
        self.pools.retain(|id, p| pools.iter().any(|q| q.id == *id && q.base == p.base && q.len == p.len));
        let mut total = Scan { pools: pools.len(), ..Scan::default() };
        let zero = zero_digest();
        let all = self.all;
        for info in &pools {
            self.pools.entry(info.id).or_insert_with(|| Pool { base: info.base, len: info.len, pages: vec![zero; info.len / PAGE] });
        }
        // One list of blocks over every pool (a title makes hundreds of pools), one set of threads.
        let mut blocks: Vec<(u64, usize, usize, &mut [u128])> = Vec::new();
        for (&id, p) in self.pools.iter_mut() {
            total.bytes += (p.pages.len() * PAGE) as u64;
            let base = p.base;
            blocks.extend(p.pages.chunks_mut(BLOCK_PAGES).enumerate().map(|(b, pages)| (id as u64, base, b * BLOCK, pages)));
        }
        let work = std::sync::Mutex::new(blocks.into_iter());
        let results = std::sync::Mutex::new(Scan::default());
        std::thread::scope(|s| {
            for _ in 0..threads.max(1) {
                s.spawn(|| {
                    let mut mine = Scan::default();
                    loop {
                        let Some((id, base, offset, pages)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else { break };
                        let block = scan_block(base, offset, pages, phase, id, all);
                        mine.resident += block.scan.resident;
                        mine.changed += block.scan.changed;
                        mine.zeroed += block.scan.zeroed;
                        mine.raw += block.scan.raw;
                        mine.stored += block.scan.stored;
                        if let Some(r) = block.record {
                            sink(r);
                        }
                    }
                    let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                    r.resident += mine.resident;
                    r.changed += mine.changed;
                    r.zeroed += mine.zeroed;
                    r.raw += mine.raw;
                    r.stored += mine.stored;
                });
            }
        });
        let r = results.into_inner().unwrap_or_else(|e| e.into_inner());
        total.resident = r.resident;
        total.changed = r.changed;
        total.zeroed = r.zeroed;
        total.raw = r.raw;
        total.stored = r.stored;
        drop(live);
        total.seconds = started.elapsed().as_secs_f64();
        (total, pools)
    }
}

/// Threads for a scan: the machine's cores but two (the title's threads mostly wait on the
/// host's lock meanwhile).
pub fn threads() -> usize {
    victory_platform::cpu::parallelism().map_or(4, |n| n.saturating_sub(2).max(1))
}

/// A pages record of `bulk.bin` read back ([`page_record`]): its phase, pool, and each changed
/// page's pool offset with its bytes (`None`: zero now).
pub struct PagesRead {
    pub phase: Phase,
    pub pool: u64,
    pub pages: Vec<(u64, Option<Vec<u8>>)>,
}

impl PagesRead {
    pub fn parse(head: &[u8], raw: &[u8]) -> Result<PagesRead, super::wire::Bad> {
        use super::wire::{Bad, Dec};
        let mut d = Dec::new(head);
        let (code, n) = (u8::get(&mut d)?, u32::get(&mut d)?);
        let phase = Phase::from_code(code, n).ok_or(Bad("a page phase"))?;
        let (pool, offset, count) = (u64::get(&mut d)?, u64::get(&mut d)?, u32::get(&mut d)?);
        let (changed, zero) = (u64::get(&mut d)?, u64::get(&mut d)?);
        if count as usize > BLOCK_PAGES {
            return Err(Bad("a block of too many pages"));
        }
        let mut pages = Vec::new();
        let mut at = 0;
        for i in 0..count as usize {
            if changed >> i & 1 == 0 {
                continue;
            }
            let page = offset + (i * PAGE) as u64;
            if zero >> i & 1 != 0 {
                pages.push((page, None));
                continue;
            }
            let bytes = raw.get(at..at + PAGE).ok_or(Bad("a page record shorter than its pages"))?;
            pages.push((page, Some(bytes.to_vec())));
            at += PAGE;
        }
        if at != raw.len() {
            return Err(Bad("a page record longer than its pages"));
        }
        Ok(PagesRead { phase, pool, pages })
    }
}
