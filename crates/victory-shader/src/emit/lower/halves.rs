//! Wave64 on a 32-lane host ([`Options::wave32_host`](crate::emit::Options)):
//! Apple's Metal Shader Converter takes `WaveSize(32)` only, and Apple GPUs
//! run 32-lane SIMD groups.
//!
//! One thread stays one console lane. A console wave of 64 lanes is two host
//! waves of the group (flat ids `64n..64n+31` and `64n+32..64n+63`), and a
//! thread's console lane is its group index modulo 64 (`console_flat`, which
//! also makes the host lane the console's). What stays inside 32 lanes is
//! the host's own: DPP rows and quads, `ds_swizzle` (its masks keep bit 5),
//! `ds_bpermute_b32`, `v_mbcnt`, `v_writelane`, lane-bit tests of masks held as numbers and
//! `v_readfirstlane` of a value the same in every lane of the console wave
//! ([`Lower::wave_uniform`]). Any other `v_readfirstlane` reads the first lane of
//! the console's 64-lane EXEC across the halves, or is refused (#254,
//! [`Lower::split_first_lane`]).
//!
//! What reaches across the two halves goes through group-shared memory (the
//! `xchg` array, one dword per thread) between two group barriers: a ballot
//! of a mask read as data, `v_readlane_b32`, `v_readfirstlane_b32` of a value
//! that differs between lanes, and the reductions and prefixes
//! of whole-wave sections. A ballot is each
//! half's 32 bits, joined; a lane read is a load at the source lane's slot;
//! a reduction is each half's result, combined; a prefix combines the lower
//! half's total with each upper lane's prefix. Lanes the group lacks (a group
//! whose lanes are not a multiple of 64) write no slot: their ballot bits are
//! 0, a missing upper half adds nothing to a reduction, and a lane read of
//! one gives 0.
//!
//! Group barriers need every thread of the group. Such an operation is
//! therefore lowered only in a block each thread runs exactly once
//! ([`once_blocks`](super::once_blocks)), or, in a group that is one console
//! wave, in one reached by uniform (SCC) branches alone and outside any loop
//! ([`wave_blocks`](super::wave_blocks)): both halves then arrive together.
//! A block outside any loop that holds one of the title's own `s_barrier`s
//! counts too ([`barrier_blocks`](super::barrier_blocks)): the console's
//! barrier waits for every wave that has not ended, so the title brings every
//! live wave there together, and the host's group barrier for it already
//! relies on that.
//! An SCC computed from a `v_readfirstlane` is not uniform here: each half
//! reads its own first lane. Elsewhere (in a branch of EXEC, a
//! per-lane loop) the translation is refused. Cost: two barriers and a
//! shared-memory round trip per such operation, 4 bytes per thread of
//! group-shared memory in all, and `WaveSize(32)` in place of 64.
//!
//! LDS that lanes of one console wave share without a barrier (the console
//! runs the wave in lockstep) gets the group barriers `narrow_waves` adds
//! ([`split_wave_barriers`](super::split_wave_barriers)), or is refused.

use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Rmw, V, Wait, pred};
use crate::emit::shader::flags;
use crate::emit::wave::Op;

/// The EXEC a scalar instruction read (its low dword).
fn inst_exec(d: &crate::ir::Inst) -> Option<crate::ir::Value> {
    d.read(crate::ir::Reg::S(crate::ir::EXEC))
}

/// Why a first lane read that would need the two halves of a console wave where they cannot
/// meet is refused.
pub(crate) const FIRST_LANE: Why =
    "a first lane read across the two host waves of a console wave, in divergent code";

impl Lower<'_> {
    /// A group barrier with a shared-memory fence in DXIL block `at`.
    fn xchg_barrier(&mut self, at: usize) {
        let mode = self.s.m.i32(1 | 8);
        let void = self.s.t.void;
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Whether every thread of the group (both halves of a console wave)
    /// reaches IR block `ir` together.
    fn exchange_site(&self, ir: usize) -> Result<(), Why> {
        // In lockstep every thread reaches every block together (`lockstep.rs`).
        if self.once[ir] || self.x.st.lockstep {
            return Ok(());
        }
        Err(super::DIVERGENT_EXCHANGE)
    }

    /// The group-shared slot `index` (in a site of [`Self::pair_waves`], of its buffer).
    fn xchg_slot(&mut self, at: usize, index: V) -> V {
        let g = self.s.xchg();
        let index = match self.pair_base {
            Some(base) => self.s.m.bin(at, Bin::Add, index, base),
            None => index,
        };
        self.s.m.element(at, g, index)
    }

    /// In lockstep over a group of several console waves (`lockstep::fits_waves`): each console
    /// wave runs in lockstep on its own, its two host waves taking the same branches, but the
    /// console waves of the group take theirs apart, so no group barrier can serve an exchange.
    /// The two host waves of a console wave meet each other alone instead ([`Self::pair_open`],
    /// [`Self::pair_wait`]).
    pub(super) fn pair_waves(&self) -> bool {
        self.x.st.lockstep && self.s.threads.is_some_and(|t| t.iter().product::<u32>() > 64)
    }

    /// The group-shared dwords of [`Self::pair_waves`] for a group of `lanes` (a multiple of
    /// 64): two buffers of one slot per thread (`[0, 2 lanes)`), each thread's count of the
    /// sites it ran (`[2 lanes, 3 lanes)`), and each host wave's count of its threads' arrivals
    /// (`3 lanes` on, one per host wave).
    pub(super) fn pair_dwords(lanes: u32) -> u32 {
        3 * lanes + lanes / 32
    }

    /// Zeroes this thread's site count and, in the first threads, the host waves' arrival
    /// counts, before a group barrier (group-shared memory starts undefined). In the entry
    /// block, which every thread runs.
    pub(super) fn pair_prologue(&mut self) {
        if !(self.halves && self.pair_waves()) {
            return;
        }
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let c = self.cur;
        let f = self.console_flat();
        let g = self.s.xchg();
        let zero = self.s.m.i32(0);
        let k = self.s.m.i32(2 * lanes);
        let at = self.s.m.bin(c, Bin::Add, f, k);
        let p = self.s.m.element(c, g, at);
        self.s.m.store(c, p, zero);
        // Thread n < lanes / 32 zeroes host wave n's count (the index clamped: every thread stores).
        let waves = self.s.m.i32(lanes / 32 - 1);
        let first = self.s.m.cmp(c, pred::IULT, f, waves);
        let n = self.s.m.select(c, first, f, waves);
        let k = self.s.m.i32(3 * lanes);
        let at = self.s.m.bin(c, Bin::Add, n, k);
        let p = self.s.m.element(c, g, at);
        self.s.m.store(c, p, zero);
        self.group_barrier();
    }

    /// Opens a site where the two host waves of a console wave meet ([`Self::pair_waves`]):
    /// this thread's count of sites so far, `s`, is bumped, and the site's slots are buffer
    /// `s & 1` ([`Self::xchg_slot`]). Both host waves run the same sites in the same order (the
    /// same branches), so their counts agree site by site. `None` outside `pair_waves`.
    fn pair_open(&mut self, at: usize) -> Option<V> {
        if !self.pair_waves() {
            return None;
        }
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let f = self.console_flat();
        let g = self.s.xchg();
        let k = self.s.m.i32(2 * lanes);
        let i = self.s.m.bin(at, Bin::Add, f, k);
        let p = self.s.m.element(at, g, i);
        let s = self.s.m.load(at, p);
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(at, Bin::Add, s, one);
        self.s.m.store(at, p, next);
        let odd = self.s.m.bin(at, Bin::And, s, one);
        let n = self.s.m.i32(lanes);
        self.pair_base = Some(self.s.m.bin(at, Bin::Mul, odd, n));
        Some(s)
    }

    /// After this thread wrote its slot of the site `s` opened: a fence, its arrival counted in
    /// its host wave's word, then a wait until both host waves of its console wave have all 32
    /// threads arrived `s + 1` times ([`Module::wait_here`](crate::emit::bitcode::Module)), then
    /// a fence before the reads. A host wave can thus be one site ahead of the other at most: it
    /// writes the other buffer then, never the one the other may still read. Waiting for its
    /// own host wave too: what it reads of its own half went through memory as well. (Every
    /// thread of the host wave arrives before any waits, in straight code: lockstep keeps them
    /// together.) Outside `pair_waves`: the group barrier.
    fn pair_wait(&mut self, at: usize, s: Option<V>) {
        let Some(s) = s else {
            self.xchg_barrier(at);
            return;
        };
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        self.pair_fence(at);
        let f = self.console_flat();
        let g = self.s.xchg();
        let (k5, one) = (self.s.m.i32(5), self.s.m.i32(1));
        let wave = self.s.m.bin(at, Bin::LShr, f, k5);
        let other = self.s.m.bin(at, Bin::Xor, wave, one);
        let k = self.s.m.i32(3 * lanes);
        let (mine, theirs) = (self.s.m.bin(at, Bin::Add, wave, k), self.s.m.bin(at, Bin::Add, other, k));
        let (mine, theirs) = (self.s.m.element(at, g, mine), self.s.m.element(at, g, theirs));
        self.s.m.atomic(at, Rmw::Add, mine, one);
        let next = self.s.m.bin(at, Bin::Add, s, one);
        let target = self.s.m.bin(at, Bin::Shl, next, k5);
        self.s.m.wait_here(at, Wait { counters: [mine, theirs], target, bound: super::meet::MEET_SPINS });
        self.pair_fence(at);
    }

    /// The end of a site: the group barrier, or nothing in [`Self::pair_waves`] (the other buffer
    /// serves the next site).
    fn pair_close(&mut self, at: usize, s: Option<V>) {
        if s.is_none() {
            self.xchg_barrier(at);
        }
        self.pair_base = None;
    }

    /// A group-shared memory fence with no sync.
    fn pair_fence(&mut self, at: usize) {
        let mode = self.s.m.i32(8);
        let void = self.s.t.void;
        self.s.op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Where lockstep LDS takes a group barrier (`lockstep::lds_barriers`): in
    /// [`Self::pair_waves`] a site with no data instead, the two host waves of a console wave
    /// alone (the console wave's lanes share LDS in lockstep; other console waves only past the
    /// title's barriers).
    pub(super) fn split_sync(&mut self) {
        if !self.pair_waves() {
            self.group_barrier();
            return;
        }
        let at = self.cur;
        let s = self.pair_open(at);
        self.pair_wait(at, s);
        self.pair_close(at, s);
    }

    /// Whether exchange slot `index`, which holds lanes `index << shift` on, is a thread's, where
    /// the group's lanes are not a multiple of 64 (its last console wave lacks lanes, or a whole
    /// host wave, and no thread writes their slots). `None`: every slot is a thread's.
    fn xchg_written(&mut self, at: usize, index: V, shift: u32) -> Option<V> {
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        if lanes.is_multiple_of(64) {
            return None;
        }
        let k = self.s.m.i32(shift);
        let first = self.s.m.bin(at, Bin::Shl, index, k);
        let n = self.s.m.i32(lanes);
        Some(self.s.m.cmp(at, pred::IULT, first, n))
    }

    /// The low and high words of the current host wave's active ballot.
    pub(super) fn host_ballot(&mut self, at: usize, on: V) -> (V, V) {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        self.s.flags |= flags::WAVE_OPS;
        (
            self.s.m.extract(at, ballot, 0),
            self.s.m.extract(at, ballot, 1),
        )
    }

    /// The console's ballot of `on` in DXIL block `at` (IR block `ir`): the
    /// low and high dwords.
    pub(super) fn wide_ballot(&mut self, at: usize, ir: usize, on: V) -> Result<(V, V), Why> {
        let (x, y) = self.host_ballot(at, on);
        if !self.halves {
            return Ok((x, y));
        }
        self.exchange_site(ir)?;
        let f = self.console_flat();
        let s = self.pair_open(at);
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let mine = self.s.m.bin(at, Bin::LShr, f, five);
        let slot = self.xchg_slot(at, mine);
        self.s.m.store(at, slot, x);
        self.pair_wait(at, s);
        let pair = self.s.m.bin(at, Bin::LShr, f, six);
        let lo_at = self.s.m.bin(at, Bin::Shl, pair, one);
        let hi_at = self.s.m.bin(at, Bin::Add, lo_at, one);
        let (lo_p, hi_p) = (self.xchg_slot(at, lo_at), self.xchg_slot(at, hi_at));
        let (lo, hi) = (self.s.m.load(at, lo_p), self.s.m.load(at, hi_p));
        self.pair_close(at, s);
        // A missing upper half has no lanes on.
        let hi = match self.xchg_written(at, hi_at, 5) {
            Some(there) => {
                let z = self.s.m.i32(0);
                self.s.m.select(at, there, hi, z)
            }
            None => hi,
        };
        Ok((lo, hi))
    }

    /// `x` of console lane `lane` (the low six bits count).
    pub(super) fn wide_read_lane(&mut self, x: V, lane: V) -> Result<V, Why> {
        if !self.host32 {
            return Ok(self.read_lane(x, lane));
        }
        let c = self.cur;
        let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        if !self.halves {
            // A group of 32 lanes or fewer: no thread holds a lane above 31.
            self.s.flags |= flags::WAVE_OPS;
            let low = self.s.m.bin(c, Bin::And, lane, k31);
            let r = self.read_lane(x, low);
            let there = self.s.m.cmp(c, pred::IULT, lane, k32);
            return Ok(self.s.m.select(c, there, r, z));
        }
        self.exchange_site(self.cur_ir)?;
        self.s.flags |= flags::WAVE_OPS;
        let f = self.console_flat();
        let s = self.pair_open(c);
        let slot = self.xchg_slot(c, f);
        self.s.m.store(c, slot, x);
        self.pair_wait(c, s);
        let (k63, not63) = (self.s.m.i32(63), self.s.m.i32(!63));
        let wave = self.s.m.bin(c, Bin::And, f, not63);
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let src = self.s.m.bin(c, Bin::Or, wave, lane);
        let p = self.xchg_slot(c, src);
        let r = self.s.m.load(c, p);
        self.pair_close(c, s);
        // Guess: a lane the group lacks reads as 0 (the console reads whatever its VGPR holds).
        Ok(match self.xchg_written(c, src, 0) {
            Some(there) => self.s.m.select(c, there, r, z),
            None => r,
        })
    }

    /// `v_readfirstlane_b32` of a console wave split into two host waves (#254). The console reads
    /// the first lane of its 64-lane EXEC, and every lane sees that value; `waveReadLaneFirst`
    /// reads the first lane of each host wave, its own half.
    ///
    /// - A value the same in every lane of the console wave ([`Self::wave_uniform`]) is read per
    ///   half as before: each half's first lane holds it.
    /// - Otherwise, where both halves arrive together ([`Self::exchange_site`]), the lane is the
    ///   lowest bit of EXEC as `inst` reads it, read across the halves ([`Self::wide_read_lane`]).
    /// - Otherwise the program is refused; a group of one console wave is then tried in lockstep,
    ///   which reads it exactly.
    pub(super) fn split_first_lane(&mut self, inst: &crate::ir::Inst, a: V) -> Result<Option<V>, Why> {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::Reg;
        if !self.host32 || !self.halves {
            return Ok(None);
        }
        let source = match &inst.fields {
            Fields::Valu(f) => match f.src.first() {
                Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).map(|v| (Reg::V(reg), v)),
                Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)).map(|v| (Reg::S(code), v)),
                // A constant is the same in every lane.
                Some(Operand::Const(_) | Operand::Literal(_)) => return Ok(None),
                _ => None,
            },
            _ => None,
        };
        // Whether lanes outside EXEC run the read too (an EXEC narrowed with no branch).
        let guarded = self.x.p.blocks[self.cur_ir]
            .insts
            .iter()
            .position(|i| std::ptr::eq(i, inst))
            .is_none_or(|i| self.x.st.guards[self.cur_ir][i].is_some());
        if let Some((reg, v)) = source
            && self.wave_uniform(inst, reg, v, guarded)
        {
            return Ok(None);
        }
        if self.exchange_site(self.cur_ir).is_err() {
            if (self.x.meet_past_barriers || self.x.p.meet_halves) && !guarded && self.at_most_one_lane(inst, true) {
                return Ok(None);
            }
            if self.defer_first_lane(inst, guarded) {
                return Ok(None);
            }
            // Where the halves can meet in divergent code (`lower::meet`).
            if !guarded
                && self.meet.is_some()
                && let Some(dst) = inst.writes.first().map(|w| w.1)
                && let Some(r) = self.meet_first_lane(dst, a)?
            {
                return Ok(Some(r));
            }
            return Err(FIRST_LANE);
        }
        let lane = self.lockstep_first_lane(inst)?;
        Ok(Some(self.wide_read_lane(a, lane)?))
    }

    /// Whether EXEC as `inst` reads it holds at most one lane of the group: it is made of a
    /// compare for equality between a value distinct in every lane of the group (the thread id
    /// of a group of one row, or `y << k | x` of a group `1 << k` wide and one deep) and a
    /// scalar or a constant, or (with `flags`) for equality between a constant and a value that
    /// holds it in at most one lane ([`Self::one_lane_value`]), ANDed with anything. Where `inst` is not guarded (only its lanes
    /// run it), a first lane read then runs in the one thread whose lane that is, in its own
    /// half, and reads that lane as the console does; with no lane, no thread runs it, as no
    /// lane of the console wave did (the console skips such code, or what it read there goes
    /// nowhere a lane reads). The luminance reductions' serial loops, run by one thread, read so.
    fn at_most_one_lane(&self, inst: &crate::ir::Inst, flags: bool) -> bool {
        use crate::ir::{EXEC, Reg};
        let Some(lo) = inst.read(Reg::S(EXEC)) else {
            return false;
        };
        let mut v = lo;
        for _ in 0..16 {
            // A join of paths that leave EXEC alone (scalar branches) has one value on every edge.
            if let Some(phi) = self.def_block.get(&v).and_then(|&b| self.x.p.blocks[b].phis.iter().find(|phi| phi.value == v)) {
                match phi.args.split_first() {
                    Some((&a, rest)) if rest.iter().all(|&r| r == a || r == v) => {
                        v = a;
                        continue;
                    }
                    _ => return false,
                }
            }
            let Some(d) = self.def_inst(v) else {
                return false;
            };
            let name = d.name();
            // The low dword of the source pair `n`.
            let src = |n: usize| match &d.fields {
                crate::gfx10::Fields::Sop { src, .. } => match src.get(n) {
                    Some(&crate::gfx10::Operand::Scalar { code, .. }) => d.read(Reg::S(code)),
                    _ => None,
                },
                _ => None,
            };
            match name {
                "s_mov_b64" => match src(0) {
                    Some(x) => v = x,
                    None => return false,
                },
                // An AND holds no lane its first (or second) operand lacks.
                "s_and_b64" | "s_and_saveexec_b64" => {
                    let a = src(0);
                    if a.is_some_and(|a| self.one_lane_compare(a, flags)) {
                        return true;
                    }
                    match (name, a, src(1)) {
                        ("s_and_b64", _, Some(b)) if self.one_lane_compare(b, flags) => return true,
                        ("s_and_saveexec_b64", _, _) => match inst_exec(d) {
                            Some(x) => v = x,
                            None => return false,
                        },
                        _ => return false,
                    }
                }
                _ => return self.one_lane_compare(v, flags),
            }
        }
        false
    }

    /// Whether `v` (a low dword) is a VALU compare for equality that holds in at most one lane of
    /// the group ([`Self::at_most_one_lane`]); `v_cmpx` ANDs EXEC in, which only drops lanes.
    fn one_lane_compare(&self, v: crate::ir::Value, flags: bool) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::Reg;
        let Some(d) = self.def_inst(v) else {
            return false;
        };
        if !matches!(
            d.name(),
            "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_u32" | "v_cmpx_eq_i32"
        ) {
            return false;
        }
        let Fields::Valu(f) = &d.fields else {
            return false;
        };
        if f.sdwa.is_some() || f.dpp.is_some() || f.src.len() < 2 {
            return false;
        }
        let uniform = |o: &Operand| matches!(o, Operand::Const(_) | Operand::Literal(_))
            || matches!(*o, Operand::Scalar { code, .. } if d.read(Reg::S(code)).is_some_and(|x| self.wave_uniform(d, Reg::S(code), x, false)));
        let distinct = |o: &Operand| match *o {
            Operand::Vector { reg, .. } => d.read(Reg::V(reg)).is_some_and(|x| self.distinct_lanes(x)),
            _ => false,
        };
        if distinct(&f.src[0]) && uniform(&f.src[1]) || distinct(&f.src[1]) && uniform(&f.src[0]) {
            return true;
        }
        // In the retry where the halves meet (`ir::Program::meet_halves`): the console wave's
        // first lane picked by `v_mbcnt` (its lane number, 0 to 63, each once) against
        // `s_ff1_i32_b64` of a mask, whose number is the console wave's in both halves (a wide
        // ballot or a meeting).
        if self.x.p.meet_halves {
            let lane_number = |o: &Operand| match *o {
                Operand::Vector { reg, .. } => d.read(Reg::V(reg)).is_some_and(|x| self.console_lane_number(x)),
                _ => false,
            };
            let first_of_mask = |o: &Operand| match *o {
                Operand::Scalar { code, .. } => d
                    .read(Reg::S(code))
                    .and_then(|x| self.def_inst(x))
                    .is_some_and(|i| i.name() == "s_ff1_i32_b64"),
                _ => false,
            };
            if lane_number(&f.src[0]) && first_of_mask(&f.src[1])
                || lane_number(&f.src[1]) && first_of_mask(&f.src[0])
            {
                return true;
            }
        }
        // A flag that one lane set: `v == c` where `v` holds `c` in at most one lane (`flags`:
        // not inside the check of another flag, so the checks end).
        if !flags {
            return false;
        }
        let konst = |o: &Operand| match *o {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        };
        let flag = |o: &Operand, c: u32| match *o {
            Operand::Vector { reg, .. } => d
                .read(Reg::V(reg))
                .is_some_and(|x| self.one_lane_value(x, c, &mut std::collections::HashSet::new())),
            _ => false,
        };
        konst(&f.src[1]).is_some_and(|c| flag(&f.src[0], c)) || konst(&f.src[0]).is_some_and(|c| flag(&f.src[1], c))
    }

    /// Whether VGPR value `v` holds `c` in at most one lane of the group: every value that
    /// reaches it through phis is a constant other than `c`, or `c` moved in by a `v_mov_b32`
    /// that only the lanes of an EXEC holding at most one lane run ([`Self::at_most_one_lane`]).
    /// Each move must be unguarded: a guarded one leaves the lanes outside its EXEC their old
    /// value, which this does not see. The luminance reductions pick their one thread so:
    /// `v = 0; if (tid == 0) { ...; v = -1 }`, a barrier, then `if (v == -1)`.
    fn one_lane_value(&self, v: crate::ir::Value, c: u32, seen: &mut std::collections::HashSet<crate::ir::Value>) -> bool {
        use crate::gfx10::{Fields, Operand};
        if !seen.insert(v) {
            // A loop phi brings back a value already being checked.
            return true;
        }
        if seen.len() > 32 {
            return false;
        }
        let Some(&b) = self.def_block.get(&v) else {
            // A program input.
            return false;
        };
        let block = &self.x.p.blocks[b];
        if let Some(phi) = block.phis.iter().find(|phi| phi.value == v) {
            return phi.args.iter().all(|&a| self.one_lane_value(a, c, seen));
        }
        let Some(i) = block.insts.iter().position(|i| i.writes.iter().any(|w| w.1 == v)) else {
            return false;
        };
        let d = &block.insts[i];
        let Fields::Valu(f) = &d.fields else {
            return false;
        };
        if d.name() != "v_mov_b32" || f.sdwa.is_some() || f.dpp.is_some() || self.x.st.guards[b][i].is_some() {
            return false;
        }
        let k = match f.src.first() {
            Some(&Operand::Const(x)) => crate::resource::inline(x),
            Some(&Operand::Literal(x)) => Some(x),
            _ => None,
        };
        match k {
            Some(k) if k != c => true,
            Some(_) => self.at_most_one_lane(d, false),
            None => false,
        }
    }

    /// Whether `v` is `v_mbcnt_hi_u32_b32(-1, v_mbcnt_lo_u32_b32(-1, 0))`: the lane's number in its
    /// console wave.
    fn console_lane_number(&self, v: crate::ir::Value) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::Reg;
        let all = |o: Option<&Operand>| matches!(o, Some(&Operand::Const(c)) if c == 193);
        let Some(hi) = self.def_inst(v) else { return false };
        let Fields::Valu(f) = &hi.fields else { return false };
        if hi.name() != "v_mbcnt_hi_u32_b32" || !all(f.src.first()) {
            return false;
        }
        let Some(&Operand::Vector { reg, .. }) = f.src.get(1) else { return false };
        let Some(lo) = hi.read(Reg::V(reg)).and_then(|x| self.def_inst(x)) else { return false };
        let Fields::Valu(g) = &lo.fields else { return false };
        lo.name() == "v_mbcnt_lo_u32_b32"
            && all(g.src.first())
            && matches!(g.src.get(1), Some(&Operand::Const(128)))
    }

    /// Whether `v` is different in every thread of the group: the thread id of a group of one
    /// row, or `(y << k) + x` of a group `1 << k` threads wide and one deep.
    fn distinct_lanes(&self, v: crate::ir::Value) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::io::Input;
        use crate::ir::Reg;
        let Some([w, h, d]) = self.s.threads else {
            return false;
        };
        let input = |x: crate::ir::Value| self.x.io.inputs.iter().find(|i| i.0 == x).map(|i| &i.1);
        match input(v) {
            Some(Input::ThreadIdInGroup(0)) => return h == 1 && d == 1,
            Some(_) => return false,
            None => {}
        }
        let Some(i) = self.def_inst(v) else {
            return false;
        };
        let Fields::Valu(f) = &i.fields else {
            return false;
        };
        if i.name() != "v_lshl_add_u32" || f.sdwa.is_some() || f.dpp.is_some() || f.neg != 0 || f.abs != 0 {
            return false;
        }
        let id = |o: &Operand, c: u8| match *o {
            Operand::Vector { reg, .. } => i
                .read(Reg::V(reg))
                .is_some_and(|x| matches!(input(x), Some(Input::ThreadIdInGroup(k)) if *k == c)),
            _ => false,
        };
        let shift = match f.src.get(1) {
            Some(&Operand::Const(c)) => crate::resource::inline(c),
            Some(&Operand::Literal(x)) => Some(x),
            _ => None,
        };
        d == 1
            && shift.is_some_and(|k| k < 16 && 1u32 << k == w)
            && f.src.len() == 3
            && id(&f.src[0], 1)
            && id(&f.src[2], 0)
    }

    /// Whether first lane read `inst`, where the halves cannot meet, can be read in each half on
    /// its own and settled later (only in the retry that lets the halves meet past their meeting
    /// blocks, [`Parts::meet_past_barriers`](super::Parts)). So it can where the console's first
    /// lane is lane 0: EXEC as `inst` reads it is the program's entry EXEC (lane 0 is always
    /// launched) or a constant with bit 0 set. Lane 0 then runs `inst`, and the lower half's own
    /// first lane read is the console's; the upper half's is not, and what it wrote is marked
    /// [`deferred`](Self::deferred), to be refused where anything but a scalar instruction reads
    /// it, or settled at a join where the halves meet ([`Self::settle_deferred`]).
    fn defer_first_lane(&mut self, inst: &crate::ir::Inst, guarded: bool) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::{EXEC, Reg};
        if !self.x.meet_past_barriers {
            return false;
        }
        let Some(lo) = inst.read(Reg::S(EXEC)) else {
            return false;
        };
        let lane0 = match self.def_inst(lo) {
            None => !self.def_block.contains_key(&lo) && !guarded,
            Some(d) => match &d.fields {
                Fields::Sop { src, .. } if matches!(d.name(), "s_mov_b64" | "s_mov_b32") => {
                    let k = match src.first() {
                        Some(&Operand::Const(c)) => crate::resource::inline(c),
                        Some(&Operand::Literal(x)) => Some(x),
                        _ => None,
                    };
                    k.is_some_and(|k| k & 1 != 0)
                }
                _ => false,
            },
        };
        if !lane0 {
            return false;
        }
        self.deferred.extend(inst.writes.iter().map(|w| w.1));
        true
    }

    /// Before `inst`: a scalar instruction made of [`deferred`](Self::deferred) values is
    /// deferred too; anything else that reads one is refused (the upper half would use a value
    /// that is not the console's).
    pub(super) fn carry_deferred(&mut self, inst: &crate::ir::Inst) -> Result<(), super::Stop> {
        use crate::gfx10::Fields;
        use crate::ir::{EXEC, Reg};
        if !inst.reads.iter().any(|r| self.deferred.contains(&r.1)) {
            return Ok(());
        }
        let name = inst.name();
        let scalar = matches!(inst.fields, Fields::Sop { .. })
            && !name.starts_with("s_cbranch")
            && !name.starts_with("s_setpc")
            && !name.starts_with("s_swappc")
            && !name.starts_with("s_setreg")
            && !inst.writes.iter().any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == crate::ir::M0));
        if !scalar {
            return Err(super::unsupported(inst.machine.offset, FIRST_LANE));
        }
        self.deferred.extend(inst.writes.iter().map(|w| w.1));
        Ok(())
    }

    /// At the entry of IR block `b`, once its phis are made: a phi that a
    /// [`deferred`](Self::deferred) value reaches takes the lower half's value of the console
    /// wave (its lane 0's thread), which is the console's, where the halves meet; elsewhere the
    /// program is refused.
    pub(super) fn settle_deferred(&mut self, b: usize) -> Result<(), super::Stop> {
        use crate::ir::Reg;
        let p = self.x.p;
        // (a phi nothing reads needs nothing)
        let read = |v: crate::ir::Value| {
            p.blocks.iter().any(|blk| {
                blk.insts.iter().any(|i| i.reads.iter().any(|r| r.1 == v))
                    || blk.phis.iter().any(|phi| phi.args.contains(&v))
            })
        };
        let reached: Vec<_> = p.blocks[b]
            .phis
            .iter()
            .filter(|phi| phi.args.iter().any(|a| self.deferred.contains(a)) && read(phi.value))
            .map(|phi| (phi.reg, phi.value))
            .collect();
        if reached.is_empty() {
            return Ok(());
        }
        let offset = p.blocks[b].offset;
        if self.exchange_site(b).is_err() {
            return Err(super::unsupported(offset, FIRST_LANE));
        }
        for (reg, v) in reached {
            let x = match (reg, self.vals.get(&v)) {
                (Reg::S(_), Some(&super::Val::I32(x))) => x,
                _ => return Err(super::unsupported(offset, FIRST_LANE)),
            };
            let lane0 = self.s.m.i32(0);
            let r = self.wide_read_lane(x, lane0).map_err(|w| super::unsupported(offset, w))?;
            self.vals.insert(v, super::Val::I32(r));
        }
        Ok(())
    }

    /// Whether `v`, what `reg` holds where `at` reads it, is provably the same in every host
    /// thread that runs `at`, in both halves of the console wave, and is what the console's first
    /// lane on holds. Conservative: what it cannot show is not uniform. Uniform are constants;
    /// program inputs in SGPRs (user data); scalar instructions of uniform values; first-lane
    /// reads (exact since #254, waterfall reads aside); buffer loads at one address for every lane
    /// ([`Self::uniform_buffer_load`]); values an earlier whole-wave section left
    /// the same in every lane; and VALU instructions of uniform values with no DPP, no lane mask
    /// or carry operand and no register-relative access, made under the program's entry EXEC
    /// (every lane then holds the result), or under `at`'s own EXEC where `at` is not `guarded`
    /// (only lanes in that EXEC run `at`, and each wrote the result; where `at` has a guard, its
    /// EXEC was narrowed with no branch, and the other lanes run it holding the old value).
    /// guess: the entry EXEC of a compute wave holds every lane any later EXEC turns on.
    ///
    /// A scalar joined from paths the lanes took apart is taken as uniform, as the per-lane
    /// translation takes every scalar: where the console's one SGPR differs from what a lane
    /// would have computed alone, the translation is wrong before any first lane read of it.
    pub(super) fn wave_uniform(
        &self,
        at: &crate::ir::Inst,
        reg: crate::ir::Reg,
        v: crate::ir::Value,
        guarded: bool,
    ) -> bool {
        use crate::ir::{EXEC, Reg};
        let execs = (at.read(Reg::S(EXEC)), at.read(Reg::S(EXEC + 1)));
        let mut seen = std::collections::HashSet::new();
        self.uniform_in(execs, guarded, reg, v, &mut seen, 0)
    }

    fn uniform_in(
        &self,
        execs: (Option<crate::ir::Value>, Option<crate::ir::Value>),
        guarded: bool,
        reg: crate::ir::Reg,
        v: crate::ir::Value,
        seen: &mut std::collections::HashSet<crate::ir::Value>,
        depth: u32,
    ) -> bool {
        use crate::gfx10::{Fields, Operand};
        use crate::ir::{EXEC, Reg, VCC};
        if depth > 48 {
            return false;
        }
        if !seen.insert(v) {
            // Only phis close a cycle, and they are uniform below only when every other
            // argument is this one value.
            return true;
        }
        if self.section_uniform(v) {
            return true;
        }
        let mask = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == VCC || c == VCC + 1);
        if mask(reg) {
            // A lane mask read as a number: with the halves on it is the console's 64 bits in
            // both (a ballot through `xchg`), so the same in every lane.
            return self.halves;
        }
        let p = self.x.p;
        let Some(inst) = self.def_inst(v) else {
            let Some(&b) = self.def_block.get(&v) else {
                // A program input: user data in SGPRs is the wave's; VGPR inputs are per lane.
                return matches!(reg, Reg::S(_));
            };
            let Some(phi) = p.blocks[b].phis.iter().find(|ph| ph.value == v) else {
                return false;
            };
            // A scalar join is reached by scalar branches, which the whole console wave takes
            // together (a first lane read is the wave's since #254): uniform when every edge
            // brings a uniform value. A vector join merges lanes from different paths: uniform
            // only when every edge brings the same value.
            let args: Vec<_> = phi.args.iter().copied().filter(|&x| x != v).collect();
            let Some(&first) = args.first() else {
                return false;
            };
            if matches!(phi.reg, Reg::S(_)) {
                return args.iter().all(|&x| self.uniform_in(execs, guarded, phi.reg, x, seen, depth + 1));
            }
            return args.iter().all(|&x| x == first) && self.uniform_in(execs, guarded, phi.reg, first, seen, depth + 1);
        };
        let name = inst.name();
        // `vector`: a VALU instruction, which reads a lane mask per lane (a lane's own bit), so a
        // mask operand is not uniform there; its EXEC is checked apart, and so is its read of its
        // destination's old value, which only the lanes outside EXEC keep (and none of those
        // reads the result at `at`: see the EXEC check below). A destination that is also an
        // operand (`v_add_nc_u32 v3, 1, v3`, the accumulator of `v_mac_f32`) is an operand.
        let within = |r: Reg, o: &Operand| matches!((r, o), (Reg::V(x), &Operand::Vector { reg, dwords }) if x >= reg && u16::from(x) < u16::from(reg) + u16::from(dwords.max(1)));
        let old = |r: Reg| match &inst.fields {
            Fields::Valu(f) => {
                f.dst.as_ref().is_some_and(|d| within(r, d))
                    && !f.src.iter().any(|o| within(r, o))
                    && !name.contains("mac")
            }
            _ => false,
        };
        let st = self.x.st;
        let held_mask = |x: crate::ir::Value| {
            st.masks.contains_key(&x) || st.other.contains_key(&x) || st.highs.contains_key(&x)
        };
        let reads_ok = |l: &Self, seen: &mut std::collections::HashSet<crate::ir::Value>, vector: bool| {
            inst.reads.iter().all(|&(r, x)| {
                if vector && (matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || old(r)) {
                    return true;
                }
                !(vector && (mask(r) || held_mask(x))) && l.uniform_in(execs, guarded, r, x, seen, depth + 1)
            })
        };
        match &inst.fields {
            // A first-lane read is the console wave's first lane since #254 (exact, or refused);
            // a waterfall loop's read is the lane's own.
            Fields::Valu(_) if name == "v_readfirstlane_b32" => {
                !inst.writes.iter().any(|w| self.waterfall_reads.contains(&w.1))
            }
            Fields::Valu(f) => {
                if f.dpp.is_some()
                    || f.carry.is_some()
                    || name.contains("cndmask")
                    || name.contains("_co_ci_")
                    || name.starts_with("v_movrel")
                    || name.starts_with("v_mbcnt")
                    || name.starts_with("v_cmp")
                    || name.starts_with("v_readlane")
                    || name.starts_with("v_writelane")
                    || name.starts_with("v_interp")
                    || f.src.iter().any(|o| matches!(o, Operand::Attr { .. }))
                {
                    return false;
                }
                // Made in every lane that runs `at`: under the entry EXEC, or under `at`'s own
                // where only its lanes run `at`.
                let def = (inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1)));
                let entry = |x: Option<crate::ir::Value>| {
                    x.is_some_and(|x| self.def_inst(x).is_none() && !self.def_block.contains_key(&x))
                };
                if !(def == execs && !guarded || entry(def.0) && entry(def.1)) {
                    return false;
                }
                reads_ok(self, seen, true)
            }
            // Scalar ALU and scalar loads of uniform operands; anything reading a lane mask as a
            // number is per half.
            Fields::Sop { .. } | Fields::Smem { .. } => reads_ok(self, seen, false),
            // A buffer load at one address for every lane ([`Self::uniform_buffer_load`]).
            Fields::Buffer { .. } => {
                let def = (inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1)));
                let entry = |x: Option<crate::ir::Value>| {
                    x.is_some_and(|x| self.def_inst(x).is_none() && !self.def_block.contains_key(&x))
                };
                // In the retry where the halves meet (`ir::Program::meet_halves`), an `offen` or
                // `idxen` load whose address VGPRs are uniform too.
                let Fields::Buffer { offen, idxen, .. } = inst.fields else { unreachable!() };
                let indexed = offen || idxen;
                (def == execs && !guarded || entry(def.0) && entry(def.1))
                    && (!indexed || self.x.p.meet_halves)
                    && self.uniform_buffer_load(inst)
                    && inst.reads.iter().all(|&(r, x)| {
                        // The address VGPR is not read but with `offen` or `idxen`; EXEC is
                        // checked above.
                        matches!(r, Reg::V(_)) && !indexed
                            || matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                            || self.uniform_in(execs, guarded, r, x, seen, depth + 1)
                    })
            }
            _ => false,
        }
    }

    /// Whether buffer load `inst` reads the same bytes in every lane and the two halves of a
    /// console wave, which run it at different times, read the same data there:
    ///
    /// - no `offen` and no `idxen`: the address is the descriptor's base, `soffset` and the
    ///   instruction's offset, none of them per lane (their uniformity is checked by the caller);
    ///   no `lds` (which writes LDS) and no `tfe`;
    /// - no memory write (a buffer, global, flat, scratch or image store or atomic, a scalar
    ///   store, or an instruction the decoder does not name) can run after `inst` without first
    ///   passing one of the title's `s_barrier`s, or before it without passing one after. So no
    ///   write of this console wave falls between the halves' loads; one of another console wave
    ///   is unordered against this wave's load on the console as well (a race in the title).
    fn uniform_buffer_load(&self, inst: &crate::ir::Inst) -> bool {
        use crate::gfx10::Fields;
        let Fields::Buffer { offen, idxen, lds, tfe, .. } = inst.fields else {
            return false;
        };
        let name = inst.name();
        if (offen || idxen) && !self.x.p.meet_halves
            || lds
            || tfe
            || !name.contains("load")
            || name.contains("d16")
        {
            return false;
        }
        let Some(start) = inst.writes.first().and_then(|w| self.def_block.get(&w.1)).copied() else {
            return false;
        };
        let p = self.x.p;
        let n = p.blocks.len();
        let write = |i: &crate::ir::Inst| {
            let m = i.name();
            !m.starts_with("ds_") && (m.contains("store") || m.contains("atomic") || m.is_empty())
        };
        let barrier = |i: &crate::ir::Inst| i.name() == "s_barrier";
        for forward in [true, false] {
            let mut seen = vec![false; n];
            let mut stack = vec![start];
            while let Some(b) = stack.pop() {
                if std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                let insts = &p.blocks[b].insts;
                // Forward, what runs before the block's first barrier; backward, after its last.
                // `inst`'s own block is checked whole, and its barriers do not stop the walk.
                let (part, stops): (Vec<_>, bool) = if b == start {
                    (insts.iter().collect(), false)
                } else if forward {
                    let k = insts.iter().position(barrier);
                    (insts[..k.unwrap_or(insts.len())].iter().collect(), k.is_some())
                } else {
                    let k = insts.iter().rposition(barrier);
                    (insts[k.map_or(0, |k| k + 1)..].iter().collect(), k.is_some())
                };
                // A barrier the host drops (`no_barrier`) orders nothing.
                let stops = stops && !self.no_barrier.contains(&b);
                if part.into_iter().any(write) {
                    return false;
                }
                if stops {
                    continue;
                }
                if forward {
                    stack.extend(p.blocks[b].exit.successors());
                } else {
                    stack.extend(p.blocks[b].preds.iter().copied());
                }
            }
        }
        true
    }

    /// The console lane `v_readfirstlane_b32` reads in lockstep (`lockstep.rs`): the lowest bit of
    /// EXEC as `inst` reads it, as a number (0 when none is set, as the console reads lane 0).
    pub(super) fn lockstep_first_lane(&mut self, inst: &crate::ir::Inst) -> Result<V, Why> {
        use crate::ir::{EXEC, Reg};
        let c = self.cur;
        let word = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(r)).ok_or("EXEC of a first lane read")?;
            let was = std::mem::replace(&mut l.mask_ok, true);
            let x = l.i32_of(v);
            l.mask_ok = was;
            x
        };
        let (lo, hi) = (word(self, EXEC)?, word(self, EXEC + 1)?);
        let i32t = self.s.t.i32;
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let (z, k32, k63) = (self.s.m.i32(0), self.s.m.i32(32), self.s.m.i32(63));
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        // An empty EXEC reads lane 0 (RDNA 2 ISA): `FirstbitLo(0)` is all ones, which plus 32
        // came out as lane 31 (found in review of #254 by evan-kolberg).
        let (low, high) = (self.s.m.cmp(c, pred::NE, lo, z), self.s.m.cmp(c, pred::NE, hi, z));
        let upper = self.s.m.select(c, high, fhi, z);
        let r = self.s.m.select(c, low, flo, upper);
        Ok(self.s.m.bin(c, Bin::And, r, k63))
    }

    /// Extend a host wave's result over the console's 64 lanes. A prefix
    /// also supplies its combining operation and the whole host wave's total.
    pub(super) fn halves_reduce(
        &mut self,
        op: Op,
        r: V,
        prefix: Option<(Bin, V)>,
    ) -> Result<V, Why> {
        let float = matches!(op, Op::AddF | Op::MulF | Op::MinF | Op::MaxF);
        let mine = prefix.map_or(r, |(_, total)| total);
        let bits = if float { self.as_int(mine) } else { mine };
        let met = if self.exchange_site(self.cur_ir).is_err() {
            // In divergent code the halves meet (`lower::meet`), the other's part the identity
            // where it has no lane there (its own for the idempotent operations).
            let k = self.meet_reduces.entry(self.cur_ir).or_default();
            let site = super::MeetSite::Reduce(self.cur_ir, *k);
            *k += 1;
            if self.meet_layout.slots.contains_key(&site) {
                let missing = match op {
                    Op::MulF => self.s.m.i32(0x3F80_0000),
                    Op::And => self.s.m.i32(u32::MAX),
                    Op::MinF | Op::MaxF | Op::MinU | Op::MaxU | Op::MinI | Op::MaxI => bits,
                    _ => self.s.m.i32(0),
                };
                Some(self.meet_halves(site, bits, missing)?)
            } else if self.meet.is_some() && self.meet_later(site, self.cur_ir) {
                return Ok(r);
            } else {
                return Err(super::DIVERGENT_EXCHANGE);
            }
        } else {
            None
        };
        let c = self.cur;
        let f = self.console_flat();
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let half = self.s.m.bin(c, Bin::LShr, f, five);
        let (lo, hi, hi_at) = match met {
            Some((lo, hi)) => (lo, hi, None),
            None => {
                let s = self.pair_open(c);
                let slot = self.xchg_slot(c, half);
                self.s.m.store(c, slot, bits);
                self.pair_wait(c, s);
                let pair = self.s.m.bin(c, Bin::LShr, f, six);
                let lo_at = self.s.m.bin(c, Bin::Shl, pair, one);
                let hi_at = self.s.m.bin(c, Bin::Add, lo_at, one);
                let (lo_p, hi_p) = (self.xchg_slot(c, lo_at), self.xchg_slot(c, hi_at));
                let (lo, hi) = (self.s.m.load(c, lo_p), self.s.m.load(c, hi_p));
                self.pair_close(c, s);
                (lo, hi, Some(hi_at))
            }
        };
        let (lo, hi) = if float {
            (self.as_float(lo), self.as_float(hi))
        } else {
            (lo, hi)
        };
        if let Some((bin, _)) = prefix {
            // The upper half's lanes also have every lane of the lower below.
            let upper = self.s.m.bin(c, Bin::And, half, one);
            let z = self.s.m.i32(0);
            let is_upper = self.s.m.cmp(c, pred::NE, upper, z);
            let combined = self.s.m.bin(c, bin, lo, r);
            return Ok(self.s.m.select(c, is_upper, combined, r));
        }
        let both = match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::MulF => self.s.m.bin(c, Bin::Mul, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            Op::MinF | Op::MaxF => self.max_min_flushed(op == Op::MaxF, lo, hi),
            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI => {
                let p = match op {
                    Op::MinU => pred::IULT,
                    Op::MaxU => pred::IUGT,
                    Op::MinI => pred::SLT,
                    _ => pred::SGT,
                };
                let t = self.s.m.cmp(c, p, lo, hi);
                self.s.m.select(c, t, lo, hi)
            }
            // Each half's f16 sum, added and rounded to f16 (`half_sum_across`).
            Op::AddH => {
                let low = self.s.m.i32(0xFFFF);
                let f32t = self.s.t.f32;
                let lo = self.s.m.bin(c, Bin::And, lo, low);
                let hi = self.s.m.bin(c, Bin::And, hi, low);
                let lf = self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[lo]);
                let hf = self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[hi]);
                let sum = self.s.m.bin(c, Bin::Add, lf, hf);
                self.narrow16(sum)
            }
        };
        // A missing upper half adds nothing: the lower half's result alone.
        let Some(hi_at) = hi_at else {
            // Met: an upper half with no lanes gave the identity.
            return Ok(both);
        };
        Ok(match self.xchg_written(c, hi_at, 5) {
            Some(there) => self.s.m.select(c, there, both, lo),
            None => both,
        })
    }
}
