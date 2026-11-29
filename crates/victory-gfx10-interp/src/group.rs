//! A dispatch: thread groups run one after another, the waves of a group under a schedule.
//!
//! The console runs a group's waves concurrently; nothing orders them between barriers.
//! [`Schedule`] picks one legal interleaving: running several and comparing ([`races`])
//! tells a program whose result depends on the order (a race on the console too) from one
//! that does not.

use std::collections::HashSet;

use crate::exec::{Ctx, Event, Program, Stop, step};
use crate::float::Mode;
use crate::image::Images;
use crate::memory::{FlatMemory, Memory, StoreLog};
use crate::wave::{State, Wave};

/// A compute dispatch as the console's command processor launches it.
#[derive(Debug, Clone)]
pub struct Dispatch {
    pub program: Program,
    /// The user SGPRs, `s0` on.
    pub user_sgprs: Vec<u32>,
    /// `COMPUTE_PGM_RSRC2`: user SGPR count, the system SGPRs and thread id VGPRs enabled, LDS.
    pub rsrc2: u32,
    /// Threads in a group.
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    /// A dispatch of thread counts: threads at or past these (counted over the whole
    /// dispatch) do not run.
    pub thread_limit: Option<[u32; 3]>,
    pub vgprs: usize,
    pub mode: Mode,
    /// LDS bytes when `rsrc2` gives none (a mesh program's).
    pub lds_bytes: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// One instruction of each wave in turn.
    Lockstep,
    /// Each wave until it waits at a barrier or ends, first to last.
    InOrder,
    /// The same, last to first.
    Reverse,
    /// A random wave runs a random number of instructions (1 to 16), from a seed.
    Random(u64),
}

impl Schedule {
    /// The schedules a race check runs.
    pub const CHECK: [Schedule; 5] =
        [Schedule::Lockstep, Schedule::InOrder, Schedule::Reverse, Schedule::Random(1), Schedule::Random(2)];
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Instructions a wave may execute: a bound on loops that never end.
    pub steps: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { steps: 20_000_000 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub log: StoreLog,
    /// Approximate dwords of memory at the end (address / 4).
    pub taint: HashSet<u64>,
    /// A read of LDS no instruction had written: the program depends on undefined memory.
    pub lds_undefined: bool,
    /// Waves run.
    pub waves: u64,
    /// A compare of an approximate value had its operands within 2 ULP: the console and Metal may
    /// legitimately decide it differently.
    pub near_compare: bool,
    /// Dwords whose last store was by a lane that had a near compare: only these are excused by it.
    pub near_dw: HashSet<u64>,
    /// Instructions executed.
    pub steps: u64,
}

/// The lane count of `rsrc2`'s user SGPRs and system values, set up as the hardware does
/// ([ISA] 3.4 "Initial wave state" for compute; [LLVM] `AMDGPUUsage`, "Initial kernel
/// execution state"): user SGPRs, then the group id x, y, z (each if enabled, bits 7-9),
/// then the group info (bit 10: wave count in bits 5:0 and the wave's index in 11:6, the
/// layout the repo's `the_thread_group_info_sgpr_numbers_the_console_waves` states); VGPRs
/// v0, v1, v2 the thread id components (bits 12:11 + 1 of them).
fn launch(d: &Dispatch, group: [u32; 3], lanes: usize) -> Vec<Wave> {
    let [tx, ty, tz] = d.threads;
    let total = (tx * ty * tz) as usize;
    let count = total.div_ceil(lanes).max(1);
    let user = (d.rsrc2 >> 1 & 0x1F) as usize;
    let ids = (d.rsrc2 >> 11 & 3) + 1;
    let mut waves = Vec::with_capacity(count);
    for wi in 0..count {
        let mut w = Wave::new(lanes, d.vgprs.max(3), d.mode, wi as u32);
        for (i, &x) in d.user_sgprs.iter().take(user).enumerate() {
            w.s[i] = x;
        }
        let mut next = user;
        for (k, bit) in [7, 8, 9].into_iter().enumerate() {
            if d.rsrc2 >> bit & 1 != 0 {
                w.s[next] = group[k];
                next += 1;
            }
        }
        if d.rsrc2 >> 10 & 1 != 0 {
            w.s[next] = (wi as u32) << 6 | count as u32 & 0x3F;
            next += 1;
        }
        if d.rsrc2 & 1 != 0 {
            // The scratch wave offset: no scratch here.
            w.s[next] = 0;
        }
        let mut exec = 0u64;
        for lane in 0..lanes {
            let t = wi * lanes + lane;
            if t >= total {
                continue;
            }
            let t = t as u32;
            let (x, y, z) = (t % tx, t / tx % ty, t / (tx * ty));
            if let Some(lim) = d.thread_limit {
                let global = [group[0] * tx + x, group[1] * ty + y, group[2] * tz + z];
                if (0..3).any(|k| global[k] >= lim[k]) {
                    continue;
                }
            }
            exec |= 1 << lane;
            for (k, v) in [x, y, z].into_iter().enumerate().take(ids as usize) {
                w.v[k][lane] = v;
            }
        }
        w.set_mask_at(crate::wave::EXEC, exec);
        if exec == 0 {
            w.state = State::Done;
        }
        waves.push(w);
    }
    waves
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Runs every group of `d` in order under `schedule`.
pub fn run(
    d: &Dispatch,
    mem: &mut dyn Memory,
    images: &mut dyn Images,
    schedule: Schedule,
    limits: Limits,
    keep_stores: bool,
) -> Result<Outcome, Stop> {
    let lanes = if d.program.wave64 { 64 } else { 32 };
    let lds_bytes = d.lds_bytes.unwrap_or((d.rsrc2 >> 15 & 0x1FF) * 512) as usize;
    crate::float::take_near();
    crate::float::take_near_dw();
    let mut out = Outcome { log: StoreLog { keep: keep_stores, ..Default::default() }, ..Default::default() };
    let mut rng = Rng(match schedule {
        Schedule::Random(s) => s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        _ => 1,
    });
    for gz in 0..d.groups[2] {
        for gy in 0..d.groups[1] {
            for gx in 0..d.groups[0] {
                let group = [gx, gy, gz];
                let mut waves = launch(d, group, lanes);
                out.waves += waves.len() as u64;
                let mut lds = vec![0u8; lds_bytes];
                let mut lds_taint = HashSet::new();
                let mut lds_written = vec![false; lds_bytes];
                let mut cx = Ctx {
                    program: &d.program,
                    mem: &mut *mem,
                    images: &mut *images,
                    lds: &mut lds,
                    lds_taint: &mut lds_taint,
                    lds_written: &mut lds_written,
                    lds_undefined: &mut out.lds_undefined,
                    log: &mut out.log,
                    taint: &mut out.taint,
                    group,
                    ps: None,
                };
                run_group(&mut waves, &mut cx, schedule, limits, &mut rng)?;
                out.steps += waves.iter().map(|w| w.steps).sum::<u64>();
            }
        }
    }
    out.near_compare = crate::float::take_near();
    out.near_dw = crate::float::take_near_dw();
    Ok(out)
}

fn run_one(w: &mut Wave, cx: &mut Ctx, limits: Limits) -> Result<(), Stop> {
    if w.steps >= limits.steps {
        return Err(Stop::Fault { pc: w.pc, what: format!("more than {} instructions in a wave", limits.steps) });
    }
    match step(w, cx)? {
        Event::Next => {}
        Event::Barrier => w.state = State::Barrier,
        Event::End => w.state = State::Done,
    }
    Ok(())
}

fn run_group(waves: &mut [Wave], cx: &mut Ctx, schedule: Schedule, limits: Limits, rng: &mut Rng) -> Result<(), Stop> {
    loop {
        let running: Vec<usize> = (0..waves.len()).filter(|&i| waves[i].state == State::Running).collect();
        if running.is_empty() {
            // Every wave at a barrier or done: the barrier opens (waves that ended do not
            // take part, [ISA] S_BARRIER).
            let mut any = false;
            for w in waves.iter_mut().filter(|w| w.state == State::Barrier) {
                w.state = State::Running;
                any = true;
            }
            if !any {
                return Ok(());
            }
            continue;
        }
        match schedule {
            Schedule::Lockstep => {
                for i in running {
                    run_one(&mut waves[i], cx, limits)?;
                }
            }
            Schedule::InOrder | Schedule::Reverse => {
                let i = if schedule == Schedule::InOrder { running[0] } else { *running.last().unwrap() };
                while waves[i].state == State::Running {
                    run_one(&mut waves[i], cx, limits)?;
                }
            }
            Schedule::Random(_) => {
                let i = running[(rng.next() % running.len() as u64) as usize];
                let n = 1 + rng.next() % 16;
                for _ in 0..n {
                    if waves[i].state != State::Running {
                        break;
                    }
                    run_one(&mut waves[i], cx, limits)?;
                }
            }
        }
    }
}

/// The result of one schedule: the memory after it.
#[derive(Debug, Clone)]
pub struct Ran {
    pub schedule: Schedule,
    pub result: Result<(FlatMemory, Outcome), Stop>,
}

/// Runs `d` from `mem` under each of `schedules`; the first's memory is the reference.
pub fn races(d: &Dispatch, mem: &FlatMemory, images: &mut dyn Images, schedules: &[Schedule], limits: Limits) -> Vec<Ran> {
    schedules
        .iter()
        .map(|&s| {
            let mut m = mem.clone();
            let r = run(d, &mut m, images, s, limits, true).map(|o| (m, o));
            Ran { schedule: s, result: r }
        })
        .collect()
}

/// The first byte where two memories differ, over `a`'s mapped ranges.
pub fn first_difference(a: &mut FlatMemory, b: &mut FlatMemory) -> Option<u64> {
    let ranges: Vec<(u64, u64)> = a.ranges().collect();
    for (s, e) in ranges {
        let mut at = s;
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
