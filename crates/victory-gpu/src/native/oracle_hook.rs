//! The GFX10 reference interpreter (`victory-gfx10-interp`) beside the GPU tests of
//! hand-assembled programs (`addr_tests`, `split_wave_tests`, `wave_mode_tests`).
//!
//! `VICTORY_ORACLE` chooses what a test's dispatch runs:
//! - unset: the GPU, as before;
//! - `interp`: the interpreter alone, on a copy of the title memory the test set up, written
//!   back where the GPU would have written; the test's own assertions (the console's result)
//!   then check the interpreter. Every schedule of [`oracle::Schedule::CHECK`] must agree.
//! - `diff`: both; after the GPU, every byte of title memory must equal the interpreter's
//!   (bit for bit; a dword derived from an approximate operation within [`ULPS`]), then the
//!   test's assertions check the GPU.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::native::memory::PoolTable;
use victory_gfx10_interp as oracle;
use victory_shader::emit::HostShader;
use victory_shader::native::{NativeProgram, StageIo};

pub(super) use victory_gfx10_interp::compare::ULPS;

#[derive(Clone)]
struct Recorded {
    code: Vec<u8>,
    wave64: bool,
    rsrc2: u32,
    threads: [u32; 3],
    vgprs: usize,
    /// Translated in an approximate wave mode on purpose (`wave64_as_wave32`): the test states
    /// the host's result, which the console's need not be.
    unaware: bool,
}

thread_local! {
    static PROGRAMS: RefCell<HashMap<[u8; 32], Recorded>> = RefCell::new(HashMap::new());
}

fn key(shader: &HostShader) -> [u8; 32] {
    *blake3::hash(&shader.dxil).as_bytes()
}

/// Remembers the console program `shader` was translated from.
pub(super) fn record(shader: &HostShader, native: &NativeProgram, unaware: bool) {
    let StageIo::Cs(cs) = &native.io else { return };
    let r = Recorded {
        code: native.code.clone(),
        wave64: native.wave64,
        rsrc2: cs.rsrc2,
        threads: cs.threads,
        vgprs: usize::from(native.vgprs).max(16),
        unaware,
    };
    PROGRAMS.with(|p| p.borrow_mut().insert(key(shader), r));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Engine {
    Gpu,
    Interp,
    Diff,
}

pub(super) fn engine() -> Engine {
    match std::env::var("VICTORY_ORACLE").as_deref() {
        Ok("interp") => Engine::Interp,
        Ok("diff") => Engine::Diff,
        _ => Engine::Gpu,
    }
}

/// The interpreter's run of a dispatch, waiting for the GPU's (in `diff`).
pub(super) struct Pending {
    unaware: bool,
    mem: oracle::FlatMemory,
    outcome: oracle::Outcome,
}

/// Title memory as the interpreter's: every mapping of the pool table, copied.
fn snapshot(table: &PoolTable) -> oracle::FlatMemory {
    let mut m = oracle::FlatMemory::new();
    for (at, len, pool, offset) in table.mappings().1 {
        // SAFETY: inside the pool's own mapping; the GPU is idle.
        let bytes = unsafe { std::slice::from_raw_parts((pool.base + offset) as *const u8, len) };
        m.put(at as u64, bytes);
    }
    m
}

/// Writes the interpreter's memory back to the pools.
fn write_back(table: &PoolTable, m: &mut oracle::FlatMemory) {
    use oracle::Memory;
    for (at, len, pool, offset) in table.mappings().1 {
        let mut bytes = vec![0u8; len];
        m.read(at as u64, &mut bytes).expect("mapped");
        // SAFETY: inside the pool's own mapping; the GPU is idle.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (pool.base + offset) as *mut u8, len) };
    }
}

/// Runs the interpreter for a dispatch of `shader` with `root` as its user SGPRs, before the
/// GPU would. `None` in `Gpu` mode (or for a program not recorded).
pub(super) fn before(
    table: &PoolTable,
    shader: &HostShader,
    root: &[u32],
    groups: [u32; 3],
    thread_limit: Option<[u32; 3]>,
) -> Option<Pending> {
    let engine = engine();
    if engine == Engine::Gpu {
        return None;
    }
    let r = PROGRAMS.with(|p| p.borrow().get(&key(shader)).cloned()).expect("the test's program was recorded");
    let program = oracle::Program::new(&r.code, r.wave64).expect("decodes");
    let d = oracle::Dispatch {
        program,
        user_sgprs: root.to_vec(),
        rsrc2: r.rsrc2,
        threads: r.threads,
        groups,
        thread_limit,
        vgprs: r.vgprs,
        mode: oracle::Mode::CONSOLE,
        lds_bytes: None,
    };
    let mem = snapshot(table);
    let runs = oracle::races(&d, &mem, &mut oracle::NoImages, &oracle::Schedule::CHECK, oracle::Limits::default());
    let mut first: Option<(oracle::FlatMemory, oracle::Outcome)> = None;
    for ran in runs {
        let (mut m, o) = match ran.result {
            Ok(x) => x,
            Err(e) => panic!("oracle: {e} (schedule {:?})", ran.schedule),
        };
        match &mut first {
            None => first = Some((m, o)),
            Some((f, _)) => {
                if let Some(at) = oracle::first_difference(f, &mut m) {
                    panic!("oracle: the result depends on the order of the waves: {:?} differs from lockstep at {at:#x}", ran.schedule);
                }
            }
        }
    }
    let (mem, outcome) = first.expect("a schedule ran");
    Some(Pending { unaware: r.unaware, mem, outcome })
}

/// In `interp`, writes the interpreter's result in place of the GPU's and returns `true`: the
/// GPU does not run. In `diff`, returns `false`.
pub(super) fn instead(table: &PoolTable, p: &mut Option<Pending>) -> bool {
    match (engine(), p) {
        (Engine::Interp, Some(p)) if !p.unaware => {
            write_back(table, &mut p.mem);
            true
        }
        _ => false,
    }
}

pub(super) use victory_gfx10_interp::compare::{close, denormal_only, ulps};

/// In `diff`, after the GPU: every byte of title memory against the interpreter's.
pub(super) fn after(table: &PoolTable, p: Option<Pending>) {
    let Some(mut p) = p else { return };
    if engine() != Engine::Diff {
        return;
    }
    let mut gpu = snapshot(table);
    let mut at_start = 0u64;
    loop {
        let Some(at) = first_from(&mut p.mem, &mut gpu, at_start) else { return };
        let dw = at & !3;
        let (want, got) = (p.mem.get_u32s(dw, 1)[0], gpu.get_u32s(dw, 1)[0]);
        if p.outcome.taint.contains(&(dw / 4)) && close(want, got) {
            at_start = dw + 4;
            continue;
        }
        let store = p.outcome.log.stores.iter().rev().find(|s| s.addr <= dw && dw < s.addr + s.bytes.len() as u64);
        let message = format!(
            "oracle MISMATCH at {dw:#x}: console {want:#010x}, GPU {got:#010x}; last store there: {}",
            store.map_or("none (the GPU wrote memory the console does not)".into(), |s| format!(
                "wave {} lane {} at pc {:#x}",
                s.wave, s.lane, s.pc
            ))
        );
        if p.unaware {
            // By design (an approximate mode): reported, not failed.
            eprintln!("{message} (the program runs in an approximate wave mode on purpose)");
            return;
        }
        panic!("{message}");
    }
}

fn first_from(a: &mut oracle::FlatMemory, b: &mut oracle::FlatMemory, from: u64) -> Option<u64> {
    use oracle::Memory;
    let ranges: Vec<(u64, u64)> = a.ranges().collect();
    for (s, e) in ranges {
        let mut at = s.max(from);
        while at < e {
            let n = (e - at).min(1 << 16) as usize;
            let (mut x, mut y) = (vec![0u8; n], vec![0u8; n]);
            let _ = a.read(at, &mut x);
            let _ = b.read(at, &mut y);
            if let Some(i) = x.iter().zip(&y).position(|(p, q)| p != q) {
                return Some(at + i as u64);
            }
            at += n as u64;
        }
    }
    None
}
