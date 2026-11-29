//! Probe (judge tree only, from fx/exact32-oracle): the SortRayTiles snapshot's inputs, and the judge on it with the
//! count of group 0 set (`VICTORY_A1BF_COUNT`).
use super::addr_tests::title;
use crate::native::capture::snapshot::{self, Entry};

#[test]
#[ignore]
fn a1bf_probe() {
    let Ok(path) = std::env::var("VICTORY_A1BF_SNAP") else { return };
    let mut snap = snapshot::load(std::path::Path::new(&path)).unwrap();
    let word = |snap: &snapshot::Snapshot, addr: u64| -> Option<u32> {
        let (at, b) = snap.memory.iter().find(|(a, b)| *a <= addr && addr + 4 <= a + b.0.len() as u64)?;
        let o = (addr - at) as usize;
        Some(u32::from_le_bytes(b.0[o..o + 4].try_into().unwrap()))
    };
    let mut addr_of = std::collections::HashMap::new();
    for (slot, _, entries) in &snap.tables {
        for (e, entry) in entries {
            if let Entry::Buffer { addr, size, stride, typed, unordered } = entry {
                println!("t{slot}[{e}] addr {addr:#x} size {size:#x} stride {stride} {typed:?} rw {unordered}");
                addr_of.insert((*slot, *e), *addr);
            }
        }
    }
    println!("groups {:?} constants {:?} views {:x?}", snap.groups, snap.constants, snap.views);
    let counts = addr_of[&(1, 0)];
    let c: Vec<_> = (0..32).map(|g| word(&snap, counts + 32 * g).unwrap_or(u32::MAX)).collect();
    println!("counts per group (dword 8g of t1[0]): {c:?}");
    let all: Vec<_> = (0..256).map(|g| word(&snap, counts + 4 * g).unwrap_or(u32::MAX)).collect();
    println!("t1[0] dwords: {all:x?}");
    for k in [1u32, 2] {
        let a = addr_of[&(1, k)];
        let v: Vec<_> = (0..12).map(|i| word(&snap, a + 4 * i).map_or("-".into(), |w| format!("{w:x}"))).collect();
        println!("t1[{k}] first dwords {v:?}");
    }
    for (a, b) in &snap.memory {
        println!("memory {a:#x}+{:#x}", b.0.len());
    }
    let cb = addr_of[&(0, 101)];
    println!("cb 0x970: {:?} {:?}", word(&snap, cb + 0x970), word(&snap, cb + 0x974));
    if let Ok(n) = std::env::var("VICTORY_A1BF_COUNT") {
        let n: u32 = n.parse().unwrap();
        let (at, b) = snap.memory.iter_mut().find(|(a, b)| *a <= counts && counts + 4 <= *a + b.0.len() as u64).unwrap();
        let o = (counts - *at) as usize;
        b.0[o..o + 4].copy_from_slice(&n.to_le_bytes());
        if let Ok(seed) = std::env::var("VICTORY_A1BF_KEYS") {
            let mut x: u64 = seed.parse().unwrap();
            let keys = addr_of[&(1, 2)];
            let (at, b) = snap.memory.iter_mut().find(|(a, b)| *a <= keys && keys + 4 * u64::from(n) <= *a + b.0.len() as u64).unwrap();
            let o = (keys - *at) as usize;
            for i in 0..n as usize {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let k = (x >> 32) as u32;
                b.0[o + 4 * i..o + 4 * i + 4].copy_from_slice(&k.to_le_bytes());
            }
        }
        if std::env::var_os("VICTORY_A1BF_RAW").is_some() {
            for (_, _, entries) in &mut snap.tables {
                for (_, entry) in entries.iter_mut() {
                    if let Entry::Buffer { stride, typed, .. } = entry {
                        if typed.is_some() {
                            *typed = None;
                            *stride = 4;
                        }
                    }
                }
            }
        }
        let Some(mut t) = title() else { return };
        for l in snapshot::judge(&snap, &mut t) {
            println!("{l}");
        }
    }
}
