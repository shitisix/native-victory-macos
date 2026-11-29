//! Interval mode: how far the console's and Metal's approximate units (rcp, rsq, sqrt, exp,
//! log, sin, cos: within 1 ULP of the exact, the interpreter's results are the exact ones
//! rounded) can move a result that later arithmetic amplifies (a cancellation, a clamp, a
//! conversion to an integer, a compare). The judge reruns the program with every such result
//! moved by -2 and +2 ULP and takes the range of the three runs; a GPU dword inside it passes.
//! A compare of two approximate values within 2 ULP of each other can go either way on the GPU
//! whatever the bias did to both, so it excuses the dwords that lane stored afterwards (`near_dw`):
//! not other lanes' dwords and not earlier stores. Dependence through LDS or lane shuffles is not followed.
//! Design: `docs/approx-groups.md`.
use crate::{Dispatch, Images, Limits, Memory, Outcome, Schedule, Stop, float, group};
/// The bias, in ULPs, of the two extra runs.
pub const BIAS_ULPS: i32 = 2;
/// Whether interval mode is on: `JUDGE_INTERVAL` unset or anything but `0`.
pub fn enabled() -> bool {
    std::env::var("JUDGE_INTERVAL").map_or(true, |v| v != "0")
}
/// One run of the biased pair: the memory after it and whether it saw a near compare.
pub struct Biased<M> {
    pub mem: M,
    pub near_compare: bool,
    pub near_dw: std::collections::HashSet<u64>,
}
/// Runs `d` from `pristine` (a copy of the memory before the first run) with the bias at
/// -[`BIAS_ULPS`] and at +[`BIAS_ULPS`]. The bias is back at 0 on return.
pub fn biased_runs<M: Memory + Clone>(
    d: &Dispatch,
    pristine: &M,
    images: &mut dyn Images,
    limits: Limits,
) -> Result<[Biased<M>; 2], Stop> {
    let mut one = |by: i32| -> Result<Biased<M>, Stop> {
        let mut mem = pristine.clone();
        float::set_bias(by);
        let r: Result<Outcome, Stop> = group::run(d, &mut mem, images, Schedule::Lockstep, limits, false);
        float::set_bias(0);
        let r = r?;
        Ok(Biased { mem, near_compare: r.near_compare, near_dw: r.near_dw })
    };
    Ok([one(-BIAS_ULPS)?, one(BIAS_ULPS)?])
}
/// A part of a dword compared as one number: `width` bits at `shift`; `float` when its
/// ordering is the float's (f32, f16), otherwise it is an integer channel.
#[derive(Debug, Clone, Copy)]
pub struct Unit {
    pub shift: u32,
    pub width: u32,
    pub float: bool,
}
fn key(x: u32, width: u32) -> u32 {
    let top = 1u32 << (width - 1);
    if x & top != 0 { top - (x & (top - 1)) } else { x | top }
}
/// Whether `got` lies, unit by unit, between the smallest and the largest of `runs`, in the
/// float order of a float unit and as an unsigned integer otherwise.
pub fn in_range(units: &[Unit], runs: &[u32], got: u32) -> bool {
    units.iter().all(|u| {
        let m = if u.width == 32 { u32::MAX } else { (1 << u.width) - 1 };
        let part = |x: u32| x >> u.shift & m;
        let (lo, hi) = runs.iter().map(|&r| part(r)).fold((u32::MAX, 0), |(l, h), x| (l.min(x), h.max(x)));
        let g = part(got);
        if u.float {
            let (lo, hi) = runs.iter().map(|&r| key(part(r), u.width)).fold((u32::MAX, 0), |(l, h), x| (l.min(x), h.max(x)));
            (lo..=hi).contains(&key(g, u.width))
        } else {
            lo <= g && g <= hi
        }
    })
}
/// Whether the interval rule passes a differing dword: only a dword derived from an approximate
/// operation can, and then by lying in the range of the runs or by a near compare.
pub fn passes(tainted: bool, units: &[Unit], runs: &[u32], near_compare: bool, got: u32) -> bool {
    tainted && (near_compare || in_range(units, runs, got))
}
/// The units of a plain f32 dword.
pub const F32: [Unit; 1] = [Unit { shift: 0, width: 32, float: true }];
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlatMemory, Mode, NoImages, Program};
    /// `v1 = rcp(3.0); v4 = v1 * 2^24 - c; v5 = rcp(3.0) < rcp(b) ? 2.0 : 1.0`, stored at 0x10000.
    /// (llvm-mc, gfx1030, wave64; the two literals marked 0xDEAD000n are patched.)
    const PROGRAM: [u32; 24] = [
        0x7e0002ff, 0x40400000, 0x7e0c02ff, 0xdead0002, 0x7e025500, 0x7e0e5506, 0x7e0602ff, 0xdead0001, 0x100402ff,
        0x4b800000, 0x08080702, 0x7c020f01, 0xd5010005, 0x01a9e8f2, 0x7e1002ff, 0x00010000, 0x7e120280, 0xdc708000,
        0x007d0108, 0xdc708004, 0x007d0408, 0xdc708008, 0x007d0508, 0xbf810000,
    ];
    fn dispatch(b: u32) -> Dispatch {
        let mut code = PROGRAM;
        // v4's subtrahend: the nominal v1 * 2^24, exactly (a power of two).
        let x = f32::from_bits(float::transcendental32(Mode::CONSOLE, "rcp", 0x4040_0000));
        code[7] = (x * 16_777_216.0).to_bits();
        code[3] = b;
        Dispatch {
            program: Program::from_words(&code, true).unwrap(),
            user_sgprs: vec![],
            rsrc2: 0,
            threads: [1, 1, 1],
            groups: [1, 1, 1],
            thread_limit: None,
            vgprs: 16,
            mode: Mode::CONSOLE,
            lds_bytes: None,
        }
    }
    fn memory() -> FlatMemory {
        let mut m = FlatMemory::new();
        m.map(0x10000, 4096);
        m
    }
    fn out(m: &mut FlatMemory) -> [u32; 3] {
        let mut b = [0u8; 12];
        m.read(0x10000, &mut b).unwrap();
        [0, 4, 8].map(|i| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()))
    }
    /// The nominal run, the two biased ones (their outputs) and whether any saw a near compare.
    fn runs(d: &Dispatch) -> ([[u32; 3]; 3], bool) {
        let pristine = memory();
        let mut m = pristine.clone();
        let o = group::run(d, &mut m, &mut NoImages, Schedule::Lockstep, Limits::default(), false).unwrap();
        let [lo, hi] = biased_runs(d, &pristine, &mut NoImages, Limits::default()).unwrap();
        let near = o.near_compare || lo.near_compare || hi.near_compare;
        let (mut lo_m, mut hi_m) = (lo.mem, hi.mem);
        ([out(&mut m), out(&mut lo_m), out(&mut hi_m)], near)
    }
    /// What a GPU whose rcp is `by` ULP off the exact would leave.
    fn gpu_like(d: &Dispatch, by: i32) -> [u32; 3] {
        let mut m = memory();
        float::set_bias(by);
        group::run(d, &mut m, &mut NoImages, Schedule::Lockstep, Limits::default(), false).unwrap();
        float::set_bias(0);
        out(&mut m)
    }
    fn column(r: &[[u32; 3]; 3], k: usize) -> [u32; 3] {
        [r[0][k], r[1][k], r[2][k]]
    }
    const FAR: u32 = 0x4040_0400;
    const NEAR: u32 = 0x4040_0001;
    #[test]
    fn a_cancellation_of_an_rcp_two_ulp_off_passes_in_interval_mode_not_in_strict() {
        let d = dispatch(FAR);
        let (r, near) = runs(&d);
        assert!(!near);
        for by in [1, 2] {
            let gpu = gpu_like(&d, by);
            // rcp itself: 1-2 ULP, within the strict tolerance too.
            assert!(passes(true, &F32, &column(&r, 0), near, gpu[0]));
            // 2^24 * rcp - c: the 2 ULP became 0.5 per ULP, a whole unit away from the exact 0.
            assert_ne!(r[0][1], gpu[1]);
            assert!(!crate::compare::close(r[0][1], gpu[1]), "strict must fail at {by} ULP");
            assert!(passes(true, &F32, &column(&r, 1), near, gpu[1]), "interval must pass at {by} ULP");
        }
    }
    #[test]
    fn a_thirty_percent_error_fails_in_interval_mode() {
        let d = dispatch(FAR);
        let (r, near) = runs(&d);
        let c = column(&r, 0);
        let gpu = (f32::from_bits(c[0]) * 1.3).to_bits();
        assert!(!passes(true, &F32, &c, near, gpu));
    }
    #[test]
    fn a_four_ulp_rcp_error_fails_in_interval_mode() {
        let d = dispatch(FAR);
        let (r, near) = runs(&d);
        let gpu = gpu_like(&d, 4);
        assert!(!passes(true, &F32, &column(&r, 0), near, gpu[0]), "the rcp itself, 4 ULP off");
        assert!(!passes(true, &F32, &column(&r, 1), near, gpu[1]), "the cancellation, 4 ULP off");
        // And a dword that is not approximate never passes by interval.
        assert!(!passes(false, &F32, &column(&r, 1), near, gpu[1]));
    }
    #[test]
    fn a_compare_flip_passes_on_near_equal_values_and_fails_on_far_ones() {
        let flipped = 0x4000_0000; // 2.0: the GPU's rcp(b) came out above rcp(a)
        let near_d = dispatch(NEAR);
        let (r, near) = runs(&near_d);
        assert_eq!(column(&r, 2), [0x3F80_0000; 3], "every run: rcp(a) is not below rcp(b)");
        assert!(near);
        assert!(!in_range(&F32, &column(&r, 2), flipped), "the range alone does not hold the flip");
        assert!(passes(true, &F32, &column(&r, 2), near, flipped));
        let far_d = dispatch(FAR);
        let (r, near) = runs(&far_d);
        assert!(!near);
        assert!(!passes(true, &F32, &column(&r, 2), near, flipped));
    }

    /// Two lanes of `v1 = rcp(3.0); v4 = v1 * 2^24 - c; v5 = rcp(3.0) < rcp(b) ? 2.0 : 1.0`, stored
    /// at 0x10000 + 16 * lane: b is 1 ULP off 3.0 in lane 0 and 1024 ULP off in lane 1.
    /// (llvm-mc, gfx1030, wave64; the literal 0xDEAD0001 is patched.)
    const TWO_LANES: [u32; 28] = [
        0x7e140300, 0x7e0002ff, 0x40400000, 0x160c14ff, 0x00000400, 0x4a0c0cff, 0x40400001, 0x7e025500,
        0x7e0e5506, 0x7e0602ff, 0xdead0001, 0x100402ff, 0x4b800000, 0x08080702, 0x7c020f01, 0xd5010005,
        0x01a9e8f2, 0x34101484, 0x4a1010ff, 0x00010000, 0x7e120280, 0xdc708000, 0x007d0108, 0xdc708004,
        0x007d0408, 0xdc708008, 0x007d0508, 0xbf810000,
    ];
    #[test]
    fn a_near_flip_in_lane_0_does_not_excuse_a_far_error_in_lane_1() {
        let mut code = TWO_LANES;
        let x = f32::from_bits(float::transcendental32(Mode::CONSOLE, "rcp", 0x4040_0000));
        code[10] = (x * 16_777_216.0).to_bits();
        let d = Dispatch {
            program: Program::from_words(&code, true).unwrap(),
            user_sgprs: vec![],
            rsrc2: 0,
            threads: [2, 1, 1],
            groups: [1, 1, 1],
            thread_limit: None,
            vgprs: 16,
            mode: Mode::CONSOLE,
            lds_bytes: None,
        };
        let pristine = memory();
        let mut m = pristine.clone();
        let o = group::run(&d, &mut m, &mut NoImages, Schedule::Lockstep, Limits::default(), false).unwrap();
        let [lo, hi] = biased_runs(&d, &pristine, &mut NoImages, Limits::default()).unwrap();
        let word = |m: &mut FlatMemory, at: u64| {
            let mut b = [0u8; 4];
            m.read(at, &mut b).unwrap();
            u32::from_le_bytes(b)
        };
        let (flag0, flag1) = (0x10008u64, 0x10018u64);
        let mut near = o.near_dw.clone();
        near.extend(lo.near_dw.iter().chain(&hi.near_dw).copied());
        assert!(near.contains(&(flag0 / 4)), "lane 0 compared two values within 2 ULP");
        assert!(!near.contains(&(flag1 / 4)), "lane 1's compare was far");
        let (mut lo_m, mut hi_m) = (lo.mem, hi.mem);
        let runs = |m: &mut FlatMemory, lo_m: &mut FlatMemory, hi_m: &mut FlatMemory, at| [word(m, at), word(lo_m, at), word(hi_m, at)];
        let flipped = 0x4000_0000;
        let r0 = runs(&mut m, &mut lo_m, &mut hi_m, flag0);
        let r1 = runs(&mut m, &mut lo_m, &mut hi_m, flag1);
        assert_eq!(r0, [0x3F80_0000; 3]);
        assert_eq!(r1, [0x3F80_0000; 3]);
        assert!(passes(true, &F32, &r0, near.contains(&(flag0 / 4)), flipped), "lane 0's flip is excused");
        assert!(!passes(true, &F32, &r1, near.contains(&(flag1 / 4)), flipped), "lane 1's far error is not");
    }
}
