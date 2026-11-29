//! Console memory as the program sees it: one 48-bit GPU virtual address space, read and
//! written through [`Memory`], and the stores the program made ([`StoreLog`]).

use std::collections::BTreeMap;

/// GPU virtual memory. Reads and writes are byte ranges; an access outside what is mapped
/// gives the first unmapped address.
pub trait Memory {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64>;
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64>;
}

const PAGE: u64 = 1 << 12;

/// Sparse memory in 4 KiB pages; only mapped ranges may be accessed.
#[derive(Debug, Clone, Default)]
pub struct FlatMemory {
    pages: BTreeMap<u64, Box<[u8]>>,
    /// Mapped ranges: start to end (exclusive), merged.
    ranges: BTreeMap<u64, u64>,
}

impl FlatMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps `[addr, addr + len)`, filled with zeros where not mapped before.
    pub fn map(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let (mut start, mut end) = (addr, addr + len);
        let overlapping: Vec<(u64, u64)> = self
            .ranges
            .range(..=end)
            .filter(|&(&s, &e)| e >= start && s <= end)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in overlapping {
            self.ranges.remove(&s);
            start = start.min(s);
            end = end.max(e);
        }
        self.ranges.insert(start, end);
    }

    /// Maps `[addr, addr + data.len())` and fills it with `data`.
    pub fn put(&mut self, addr: u64, data: &[u8]) {
        self.map(addr, data.len() as u64);
        self.write(addr, data).expect("just mapped");
    }

    pub fn put_u32s(&mut self, addr: u64, data: &[u32]) {
        let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.put(addr, &bytes);
    }

    pub fn get_u32s(&mut self, addr: u64, n: usize) -> Vec<u32> {
        let mut b = vec![0; 4 * n];
        self.read(addr, &mut b).expect("mapped");
        b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The mapped ranges, in address order.
    pub fn ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.ranges.iter().map(|(&s, &e)| (s, e))
    }

    fn mapped(&self, addr: u64, len: u64) -> Result<(), u64> {
        match self.ranges.range(..=addr).next_back() {
            Some((_, &e)) if e >= addr + len => Ok(()),
            Some((_, &e)) if e > addr => Err(e),
            _ => Err(addr),
        }
    }
}

impl Memory for FlatMemory {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        self.mapped(addr, out.len() as u64)?;
        let mut done = 0usize;
        while done < out.len() {
            let a = addr + done as u64;
            let (page, at) = (a / PAGE, (a % PAGE) as usize);
            let n = (PAGE as usize - at).min(out.len() - done);
            match self.pages.get(&page) {
                Some(p) => out[done..done + n].copy_from_slice(&p[at..at + n]),
                None => out[done..done + n].fill(0),
            }
            done += n;
        }
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        self.mapped(addr, data.len() as u64)?;
        let mut done = 0usize;
        while done < data.len() {
            let a = addr + done as u64;
            let (page, at) = (a / PAGE, (a % PAGE) as usize);
            let n = (PAGE as usize - at).min(data.len() - done);
            let p = self.pages.entry(page).or_insert_with(|| vec![0; PAGE as usize].into_boxed_slice());
            p[at..at + n].copy_from_slice(&data[done..done + n]);
            done += n;
        }
        Ok(())
    }
}

/// What kind of memory access a store was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreKind {
    /// `global_*`, `flat_*` and `scratch_*` stores.
    Flat,
    /// MUBUF and MTBUF stores through a buffer descriptor.
    Buffer,
    /// Image stores through an image descriptor.
    Image,
    /// An atomic's write.
    Atomic,
}

/// One store a lane made, in program order of the schedule that ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    pub group: [u32; 3],
    pub wave: u32,
    pub lane: u32,
    /// Byte offset of the instruction in the program.
    pub pc: usize,
    pub addr: u64,
    pub bytes: Vec<u8>,
    pub kind: StoreKind,
    /// Derived from an approximate operation (a transcendental, a reciprocal): compared with
    /// a tolerance ([`crate::taint`]).
    pub approximate: bool,
}

/// Every store, and the reads that found no memory.
#[derive(Debug, Clone, Default)]
pub struct StoreLog {
    pub stores: Vec<Store>,
    /// (pc, address) of loads outside mapped memory: they read zeros.
    pub missed: Vec<(usize, u64)>,
    /// (pc, address) of loads of four bytes or more that read only the scrub byte 0xab: memory
    /// the capture never held (the first 64).
    pub filled: Vec<(usize, u64)>,
    /// (pc, address) of stores outside mapped memory: dropped.
    pub dropped: Vec<(usize, u64)>,
    /// Whether stores are logged (a sweep may only need the final memory).
    pub keep: bool,
    /// (descriptor base address, opcode) of every buffer and image access, once each: what a
    /// harness reads to learn how a program uses each resource.
    pub uses: std::collections::BTreeSet<(u64, &'static str)>,
    /// The most channels an image instruction moved at each image base (its dmask's count).
    pub channels: std::collections::BTreeMap<u64, u32>,
    /// Offsets of the instructions some wave executed: the coverage of a run.
    pub pcs: std::collections::BTreeSet<usize>,
}
