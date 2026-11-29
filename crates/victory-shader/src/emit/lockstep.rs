//! Lockstep: a console wave of at most 64 lanes whose fast translation is refused, run with every
//! thread of the host group following the wave's one program counter.
//!
//! The fast path (`structure`, decision 0003) runs the program as one lane does: a branch on EXEC
//! becomes a branch on the lane's own bit, and lanes split up. On a 32-lane host a console wave is
//! two host waves, and an operation that reaches across them (`lower/halves.rs`) needs both at a
//! group barrier, which split lanes never reach together: such a program is refused there
//! (`DIVERGENT_EXCHANGE`, `SPLIT_LDS` and others), one proof per shape.
//!
//! Here every branch the console takes on a lane mask (`s_cbranch_execz`, `execnz`, `vccz`,
//! `vccnz`, SCC of a mask operation) becomes a test of the whole mask as a number, which
//! [`branches`] makes explicit (`s_cmp_{eq,lg}_u64 mask, 0` before an SCC branch). The mask's
//! number is the console's ballot (`wide_ballot`), the same in every thread, so every branch is
//! uniform across the group: all threads reach every block, and every group barrier, the same
//! number of times, loops included. EXEC is then only a predicate: what reaching a block no longer
//! proves stays each vector instruction's guard (a per-thread `if` around it, with the old value
//! kept where it is skipped), and every scalar value stays the same in all threads because each
//! lane-to-scalar operation goes through the exchange: ballots, `v_readlane_b32`, and
//! `v_readfirstlane_b32` (the first lane of the wide EXEC). LDS gets a group barrier after each
//! write, outside its guard.
//!
//! Only programs whose group is one console wave (64 lanes or fewer) run this way at first: in a
//! group of several waves, one wave's branches are not the others'.
//!
//! # Several console waves
//!
//! A program still refused after every other form, whose group is several whole console waves,
//! runs in lockstep one console wave at a time ([`fits_waves`], the last retry but one of
//! `emit_with`). Each console wave's branches are uniform across its two host waves as above, so
//! the two take the same branches and run the same exchanges in the same order; other console
//! waves of the group go their own ways. An exchange therefore cannot take a group barrier: the
//! two host waves of a console wave meet each other alone, by counting their threads' arrivals
//! in group-shared words and waiting for both counts (`lower/halves.rs`, `pair_open`,
//! `pair_wait`), with two buffers of slots so that one host wave may run one site ahead. LDS
//! takes such a meeting around each write too (the console wave's lanes share LDS in lockstep;
//! other console waves only past the title's barriers). The title's own `s_barrier` stays a
//! group barrier, and is allowed only where every console wave comes alike
//! ([`wave_split_barrier`]). The meeting relies, as `lower/meet.rs` does, on two host waves of a
//! group progressing while the other spins on group-shared memory; a spin bound is a fuse.
//! (This is what the forks' paired lanes, VIctory #854, get from one host wave per console wave,
//! here with our lockstep instead: no lowering made twice per thread.)

use super::{HostShader, Options, emit_fast};
use crate::dxbc::Container;
use crate::gfx10::{self, Fields};
use crate::io::Io;
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::structure::{self, Atom, LaneExit, Structured};
use crate::ShaderError;
use crate::resource::Resources;

/// A branch the lockstep structuriser could not make uniform.
pub(crate) const NOT_UNIFORM: &str = "a branch not uniform across a console wave run in lockstep";

/// Whether a refused program may run in lockstep: wave64 compute on a 32-lane host whose group is
/// one console wave.
pub(super) fn fits(native: &NativeProgram, st: &Structured, options: &Options) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    options.wave32_host
        && native.stage == HwStage::Cs
        && native.wave64
        && !st.lockstep
        && cs.threads.iter().product::<u32>() <= 64
        // VICTORY_NO_LOCKSTEP=1: refuse as the fast path does (for comparisons).
        && std::env::var_os("VICTORY_NO_LOCKSTEP").is_none()
}

/// Whether a refused program may run in lockstep one console wave at a time: wave64 compute on
/// a 32-lane host whose group is several whole console waves (module notes, "Several console
/// waves").
pub(super) fn fits_waves(native: &NativeProgram, st: &Structured, options: &Options) -> bool {
    let StageIo::Cs(cs) = &native.io else { return false };
    let lanes = cs.threads.iter().product::<u32>();
    options.wave32_host
        && native.stage == HwStage::Cs
        && native.wave64
        && !st.lockstep
        && lanes > 64
        && lanes.is_multiple_of(64)
        // VICTORY_NO_LOCKSTEP_WAVES=1: refuse as before (for comparisons).
        && std::env::var_os("VICTORY_NO_LOCKSTEP").is_none()
        && std::env::var_os("VICTORY_NO_LOCKSTEP_WAVES").is_none()
}

/// The lockstep translation of `p` (see the module).
pub(super) fn retry(
    c: &Container,
    native: &NativeProgram,
    p: &Program,
    io: &Io,
    res: &Resources,
    options: Options,
    meet: bool,
) -> Result<HostShader, ShaderError> {
    let q = branches(p);
    let st = structure::lockstep(&q)?;
    if let Some(offset) = divergent(&q, &st) {
        return Err(ShaderError::Unsupported { offset, what: NOT_UNIFORM });
    }
    // Several console waves: the title's barriers must be where every console wave comes alike,
    // and (unless `Options::lds_order_relax`) no LDS atomic may hand its old value back: the
    // console orders a wave's lanes there, the two host waves of a console wave run theirs apart,
    // in either order (docs/defrag-crosslane.md).
    if let StageIo::Cs(cs) = &native.io
        && cs.threads.iter().product::<u32>() > 64
    {
        if let Some(offset) = wave_split_barrier(&q, &st, io) {
            return Err(ShaderError::Unsupported { offset, what: BARRIER_APART });
        }
        if !options.lds_order_relax
            && let Some(i) = q.blocks.iter().flat_map(|b| &b.insts).find(|i| {
                matches!(i.fields, Fields::Ds { .. }) && (i.name().contains("_rtn") || i.name().starts_with("ds_cmpst"))
            })
        {
            return Err(ShaderError::Unsupported { offset: i.machine.offset, what: LDS_ORDER });
        }
    }
    // The fast path's resources: `q` keeps `p`'s values and sites (it only adds a compare before
    // a branch), and a waterfall loop is proved on `p`'s own `s_cbranch_execnz`.
    if let Some((offset, what)) = split_branch(&q, &st, &res.waterfall.reads) {
        return Err(ShaderError::Unsupported { offset, what });
    }
    emit_fast(c, native, &q, &st, io, res, options, meet)
}

/// The offset of a branch whose condition is not a uniform (SCC) value alone.
fn divergent(p: &Program, st: &Structured) -> Option<usize> {
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        let lanes = st.bools.support(when).iter().any(|a| !matches!(a, Atom::Uniform(_)));
        lanes.then(|| p.blocks[b].insts.last().map_or(0, |i| i.machine.offset))
    })
}

/// An LDS atomic returning its old value, in lockstep one console wave at a time.
pub(crate) const LDS_ORDER: &str =
    "an LDS atomic returning its old value, in lockstep one console wave at a time (the lanes' order)";

/// A title barrier that the console waves of a group may reach apart, in lockstep one console
/// wave at a time.
pub(crate) const BARRIER_APART: &str =
    "a barrier inside code the console waves of a group take apart, in lockstep one console wave at a time";

/// In a group of several console waves run in lockstep one console wave at a time
/// ([`fits_waves`]): the offset of a title `s_barrier` that the console waves may not all reach
/// the same number of times, or `None`. Every branch is then a test of a scalar the two host
/// waves of a console wave agree on, but not every such scalar is the group's: a lane mask's
/// number, a lane read, a first lane read, the wave's index in the group (`TG_SIZE`), and what
/// is made from them, differ between console waves. A branch on one of those splits the
/// console waves until its immediate post-dominator; what is written in between, and the phis
/// there, may differ too (grown to a fixpoint). A barrier between such a branch and its
/// post-dominator (to the end, when the paths do not meet again) is refused: the host's group
/// barrier needs every thread of the group, and a console wave that took the other way, or
/// ended, never comes.
pub(crate) fn wave_split_barrier(p: &Program, st: &Structured, io: &Io) -> Option<usize> {
    use std::collections::HashSet;
    let n = p.blocks.len();
    let exit = n;
    let succs = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            Exit::Jump(t) => vec![t],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            Exit::End | Exit::Indirect => vec![exit],
        }
    };
    // Post-dominators (bit sets over the blocks and the end).
    let words = (n + 1).div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom = vec![full; n + 1];
    pdom[exit] = vec![0; words];
    pdom[exit][exit / 64] |= 1 << (exit % 64);
    loop {
        let mut changed = false;
        for b in (0..n).rev() {
            let mut set = vec![u64::MAX; words];
            for s in succs(b) {
                for (w, x) in set.iter_mut().zip(&pdom[s]) {
                    *w &= x;
                }
            }
            set[b / 64] |= 1 << (b % 64);
            if set != pdom[b] {
                pdom[b] = set;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let count = |s: &[u64]| s.iter().map(|w| w.count_ones()).sum::<u32>();
    let has = |s: &[u64], x: usize| s[x / 64] >> (x % 64) & 1 != 0;
    // The immediate post-dominator: the one whose own set is this one's less `b` (the end when
    // none, as for a block that cannot reach the end).
    let ipdom = |b: usize| -> usize {
        let want = count(&pdom[b]) - 1;
        (0..=n).find(|&d| d != b && has(&pdom[b], d) && count(&pdom[d]) == want).unwrap_or(exit)
    };
    let region = |b: usize| -> Vec<usize> {
        let stop = ipdom(b);
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succs(b);
        let mut out = Vec::new();
        while let Some(x) = stack.pop() {
            if x == exit || x == stop || seen[x] {
                continue;
            }
            seen[x] = true;
            out.push(x);
            stack.extend(succs(x));
        }
        out
    };
    let mut bad: HashSet<Value> = HashSet::new();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::V(_)) {
            bad.insert(v);
        }
    }
    for &(v, input) in &io.inputs {
        if matches!(input, crate::io::Input::GroupInfo | crate::io::Input::ThreadIdInGroup(_)) {
            bad.insert(v);
        }
    }
    let mut regions: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut apart = vec![false; n];
    loop {
        let size = (bad.len(), regions.len());
        for block in &p.blocks {
            for phi in &block.phis {
                if phi.args.iter().any(|a| bad.contains(a)) {
                    bad.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. });
                if !scalar || inst.reads.iter().any(|r| bad.contains(&r.1)) {
                    bad.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        for b in 0..n {
            if apart[b] || !matches!(p.blocks[b].exit, Exit::Branch { .. }) {
                continue;
            }
            let LaneExit::Branch { when, .. } = st.exits[b] else { continue };
            let splits = st.bools.support(when).iter().any(|a| match a {
                Atom::Uniform(v) => bad.contains(v),
                _ => true,
            });
            if !splits {
                continue;
            }
            apart[b] = true;
            let r = region(b);
            let stop = ipdom(b);
            for &x in r.iter().chain((stop < n).then_some(&stop)) {
                bad.extend(p.blocks[x].phis.iter().map(|f| f.value));
            }
            for &x in &r {
                bad.extend(p.blocks[x].insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1)));
            }
            regions.push((b, r));
        }
        if (bad.len(), regions.len()) == size {
            break;
        }
    }
    regions.iter().flat_map(|(_, r)| r).find_map(|&x| {
        p.blocks[x].insts.iter().find(|i| i.name() == "s_barrier").map(|i| i.machine.offset)
    })
}

/// A lockstep branch on a value a vector instruction gives each lane (or each host wave) its own of.
pub(crate) const LANE_SOURCE: &str =
    "a branch in lockstep on a scalar a vector instruction writes per lane";
/// The same, of a waterfall loop's first-lane read (each thread reads its own descriptor dword).
pub(crate) const WATERFALL_SOURCE: &str =
    "a branch in lockstep on a waterfall loop's first-lane read, each lane's own";
/// The same, of a VGPR read on entry.
pub(crate) const VECTOR_INPUT: &str = "a branch in lockstep on a vector input";

/// The first branch whose SCC can differ between the threads of a lockstep group, which would
/// split them at the next barrier, with where that comes from: a value is the same in every thread
/// when it comes from scalar inputs, a lane mask (its number is the ballot), `v_readlane_b32` of a
/// lane that is (the exchange), `v_readfirstlane_b32` outside a waterfall loop (the wide EXEC's
/// first lane), or scalar work on such values. `waterfall` are the first-lane reads a waterfall
/// loop keeps per lane.
pub(crate) fn split_branch(
    p: &Program,
    st: &Structured,
    waterfall: &[Value],
) -> Option<(usize, &'static str)> {
    let mut bad: crate::structure::Map<Value, (usize, &'static str)> = Default::default();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::V(_)) {
            bad.insert(v, (0, VECTOR_INPUT));
        }
    }
    let mask = |v: &Value| st.masks.contains_key(v) || st.highs.contains_key(v);
    // Grows to a fixpoint: a value is split if what it is made from is.
    loop {
        let n = bad.len();
        for block in &p.blocks {
            for phi in &block.phis {
                if !bad.contains_key(&phi.value)
                    && let Some(&why) = phi.args.iter().find_map(|a| bad.get(a))
                {
                    bad.insert(phi.value, why);
                }
            }
            for inst in &block.insts {
                let offset = inst.machine.offset;
                let from_reads = |bad: &crate::structure::Map<Value, (usize, &'static str)>| {
                    inst.reads
                        .iter()
                        .filter(|r| !matches!(r.0, Reg::V(_)))
                        .find_map(|r| bad.get(&r.1).copied())
                };
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. });
                for &(reg, w) in &inst.writes {
                    if matches!(reg, Reg::V(_)) || bad.contains_key(&w) || mask(&w) {
                        continue;
                    }
                    let why = match inst.name() {
                        _ if scalar => from_reads(&bad),
                        "v_readfirstlane_b32" if waterfall.contains(&w) => Some((offset, WATERFALL_SOURCE)),
                        "v_readfirstlane_b32" => None,
                        // The lane is a scalar; the value comes through the exchange.
                        "v_readlane_b32" => from_reads(&bad),
                        _ => Some((offset, LANE_SOURCE)),
                    };
                    if let Some(why) = why {
                        bad.insert(w, why);
                    }
                }
            }
        }
        if bad.len() == n {
            break;
        }
    }
    (0..p.blocks.len()).find_map(|b| {
        let LaneExit::Branch { when, .. } = st.exits[b] else { return None };
        st.bools.support(when).iter().find_map(|a| match a {
            Atom::Uniform(scc) => bad.get(scc).copied(),
            _ => None,
        })
    })
}

/// `p` with each branch on EXEC or VCC (`s_cbranch_execz` and the like) made a 64-bit compare of
/// the mask with 0 and a branch on its SCC.
pub(crate) fn branches(p: &Program) -> Program {
    let mut q = p.clone();
    let mut next = max_value(p).map_or(0, |v| v.0 + 1);
    for block in &mut q.blocks {
        if !matches!(block.exit, Exit::Branch { .. }) {
            continue;
        }
        let Some(last) = block.insts.last() else { continue };
        let (reg, eq) = match last.name() {
            "s_cbranch_execz" => (EXEC, true),
            "s_cbranch_execnz" => (EXEC, false),
            "s_cbranch_vccz" => (VCC, true),
            "s_cbranch_vccnz" => (VCC, false),
            _ => continue,
        };
        let (Some(lo), Some(hi)) = (last.read(Reg::S(reg)), last.read(Reg::S(reg + 1))) else {
            continue;
        };
        let scc = Value(next);
        next += 1;
        // s_cmp_eq_u64 / s_cmp_lg_u64 reg, 0; s_cbranch_scc1, the branch's distance kept.
        let cmp = 0xBF00_8000 | u32::from(0x12 + u8::from(!eq)) << 16 | u32::from(reg);
        let branch = 0xBF85_0000 | last.machine.words[0] & 0xFFFF;
        let offset = last.machine.offset;
        let made = |word: u32, reads: Vec<(Reg, Value)>, writes: Vec<(Reg, Value)>| {
            let mut machine = gfx10::decode(&[word, 0xBF81_0000].map(u32::to_le_bytes).concat())
                .ok()?
                .swap_remove(0);
            machine.offset = offset;
            machine.words[0] = word;
            let fields: Fields = machine.fields(true);
            Some(Inst { machine, fields, reads, writes })
        };
        // The distance decodes from offset 0: made at a distance of 0, then given the branch's.
        let Some(cmp) = made(cmp, vec![(Reg::S(reg), lo), (Reg::S(reg + 1), hi)], vec![(Reg::Scc, scc)])
        else {
            continue;
        };
        let Some(mut br) = made(0xBF85_0000, vec![(Reg::Scc, scc)], vec![]) else { continue };
        br.machine.words[0] = branch;
        br.fields = br.machine.fields(true);
        block.insts.pop();
        block.insts.extend([cmp, br]);
    }
    q
}

/// Where lockstep LDS takes group barriers, by block and instruction (a barrier goes before the
/// instruction; at the block's length, after its last): around each LDS write, so what one host
/// wave writes is seen by the other's next read, and neither writes over what the other has yet to
/// read. Every thread reaches each one, so they sit outside the guards.
pub(crate) fn lds_barriers(p: &Program) -> crate::structure::Set<(usize, usize)> {
    let mut at = crate::structure::Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let n = inst.name();
            let reads = n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute");
            if matches!(inst.fields, Fields::Ds { .. }) && !reads {
                at.extend([(b, i), (b, i + 1)]);
            }
        }
    }
    at
}

fn max_value(p: &Program) -> Option<Value> {
    let insts = p.blocks.iter().flat_map(|b| &b.insts);
    let regs = insts.flat_map(|i| i.reads.iter().chain(&i.writes).map(|r| r.1));
    let phis = p.blocks.iter().flat_map(|b| &b.phis).flat_map(|f| f.args.iter().copied().chain([f.value]));
    regs.chain(phis).chain(p.inputs.iter().map(|r| r.1)).filter(|v| v.0 != u32::MAX).max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{RootParam, RootType};
    use crate::resource::tests::WATERFALL_FETCHED_WAVE64;

    /// The waterfall's structured lockstep form and the first-lane reads it keeps per lane.
    fn check(words: &[u32]) -> Option<(usize, &'static str)> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fast = crate::ir::build(&code, true, 256).unwrap();
        let p = branches(&fast);
        let st = structure::lockstep(&p).unwrap();
        let table = |user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let fast_st = structure::structure(&fast).unwrap();
        let res =
            crate::resource::track(&fast, &[table(0), table(1)], HwStage::Cs, Some(&fast_st)).unwrap();
        assert!(!res.waterfall.reads.is_empty(), "the waterfall is found");
        split_branch(&p, &st, &res.waterfall.reads)
    }

    #[test]
    fn a_waterfall_alone_keeps_every_branch_uniform() {
        // Its loop tests EXEC, the wide mask: the same in every thread.
        assert_eq!(check(WATERFALL_FETCHED_WAVE64), None);
    }

    #[test]
    fn a_branch_on_a_waterfall_read_would_split_the_halves_and_is_refused() {
        // After the loop, a branch on the descriptor dword the last trip read: in lockstep each
        // lane read its own, so threads would take different ways and miss each other's barriers.
        let mut w = WATERFALL_FETCHED_WAVE64.to_vec();
        let end = w.len() - 1;
        w.splice(
            end..end,
            [
                0xBF06_800C, // s_cmp_eq_u32 s12, 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E1A_0280, // v_mov_b32 v13, 0
            ],
        );
        let (offset, what) = check(&w).expect("refused");
        assert_eq!(what, WATERFALL_SOURCE);
        assert_eq!(offset, 0x3c, "the first-lane read of s12");
    }

    fn program(words: &[u32]) -> (Program, Structured) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = branches(&crate::ir::build(&code, true, 256).unwrap());
        let st = structure::lockstep(&p).unwrap();
        (p, st)
    }

    /// Only the second console wave of two (`v0 >> 6`) runs a loop a ballot counts.
    fn second_wave_loop(barrier: bool) -> Vec<u32> {
        let mut w = vec![
            0x7E04_0280, // v_mov_b32 v2, 0
            0x2C06_0086, // v_lshrrev_b32 v3, 6, v0
            0x3608_00BF, // v_and_b32 v4, 63, v0
            0xBE84_047E, // s_mov_b64 s[4:5], exec
            0x7DAA_0680, // v_cmpx_ne_u32 0, v3
            0xBF88_0006, // s_cbranch_execz 6
            0xBE86_03A0, // s_mov_b32 s6, 32
            0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
            0x8006_8806, // s_add_u32 s6, s6, 8
            0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
            0xBF85_FFFC, // s_cbranch_scc1 back to the v_cmp
            0x7E04_0206, // v_mov_b32 v2, s6
            0xBEFE_0404, // s_mov_b64 exec, s[4:5]
            0xBF8A_0000, // s_barrier
            0xBF81_0000, // s_endpgm
        ];
        if barrier {
            // In the loop: only the second console wave comes.
            w.insert(8, 0xBF8A_0000);
            w[5] += 1;
            w[11] -= 1;
        }
        w
    }

    #[test]
    fn a_barrier_after_the_console_waves_meet_again_is_allowed() {
        let (p, st) = program(&second_wave_loop(false));
        assert_eq!(wave_split_barrier(&p, &st, &Io::default()), None);
    }

    #[test]
    fn a_barrier_only_some_console_waves_reach_is_found() {
        let (p, st) = program(&second_wave_loop(true));
        assert_eq!(wave_split_barrier(&p, &st, &Io::default()), Some(0x20));
    }

    #[test]
    fn a_skip_only_an_endless_loop_takes_is_found() {
        // The water volumetrics' slice loop (victory-gpu `split_wave_tests`).
        let w = [
            0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
            0xBE88_046A, // s_mov_b64 s[8:9], vcc
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBF82_0001, // s_branch over the s_add
            0x8106_8106, // s_add_i32 s6, s6, 1
            0xBE8A_2408, // s_and_saveexec_b64 s[10:11], s[8:9]
            0xBF88_0005, // s_cbranch_execz 5
            0xBF03_8106, // s_cmp_ge_i32 s6, 1
            0x7E04_0206, // v_mov_b32 v2, s6
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
            0xBEFE_040A, // s_mov_b64 exec, s[10:11]
            0xBF84_FFF6, // s_cbranch_scc0 back to the s_add
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = w.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        assert_eq!(crate::emit::endless_skips(&p), vec![0x18]);
        // With M written in the loop, the next round may differ: not endless.
        let mut w2 = w.to_vec();
        w2[4] = 0xBE88_0480; // s_mov_b64 s[8:9], 0 in place of the s_add
        let code: Vec<u8> = w2.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let p = crate::ir::build(&code, true, 256).unwrap();
        assert!(crate::emit::endless_skips(&p).is_empty());
    }
}
