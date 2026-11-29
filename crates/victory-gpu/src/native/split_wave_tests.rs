//! A console wave of 64 lanes split into two 32-lane host waves (`lower/halves.rs` in
//! `victory_shader`), run on the GPU: synthetic GFX10 programs of our own (assembled with
//! `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`) whose lanes exchange values across
//! the halves after part of the wave has left. `s[2:3]` is `dst`, `s4` a flag. Skipped without the
//! Metal Shader Converter.

use super::addr_tests::{
    CANARY, Fixture, VA_A, VA_B, dispatch, halves, title, translate_io, translate_wave, try_translate_wave,
    try_translate_wave_with,
};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::title::Pipe;

const S_ENDPGM: u32 = 0xBF81_0000;
/// `v_cmp_gt_u32 vcc, 40, v0; s_and_saveexec_b64 s[4:5], vcc`: lanes 40 and up leave.
const LANES_BELOW_40: [u32; 2] = [0x7D88_00A8, 0xBE84_246A];
const fn skip_execz(words: u32) -> u32 {
    0xBF88_0000 | words
}
const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082;
const GLOBAL_STORE_V2_AT_V1: [u32; 2] = [0xDC70_8000, 0x0002_0201];
const DS_WRITE_V0_AT_V1: [u32; 2] = [0xD834_0000, 0x0000_0001];
const DS_READ_V2_AT_V3: [u32; 2] = [0xD8D8_0000, 0x0200_0003];
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// Pool offset of `dst`, at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;

/// What the fast path refuses `words` for (five user SGPRs, two wave64 waves a group, which
/// lockstep does not take).
fn refusal(words: &[u32]) -> Option<String> {
    try_translate_wave(words, 5, 0, 128, true, shaders::options()).err().map(|e| e.to_string())
}

/// [`refusal`] of a program of 32-lane waves, one a group.
fn refusal32(words: &[u32]) -> Option<String> {
    try_translate_wave(words, 5, 0, 32, false, shaders::options()).err().map(|e| e.to_string())
}

/// [`run`] of a program of 32-lane waves, one a group.
fn run32(words: &[u32], flag: u32) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_wave(words, 5, 0, 32, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, 32)
}

fn run(words: &[u32], lds: u32, flag: u32) -> Vec<u32> {
    run_io(words, lds << 15, 64, flag)
}

/// [`run`] of `threads` in a group, with `rsrc2` bits of system SGPRs and LDS.
fn run_io(words: &[u32], rsrc2: u32, threads: u32, flag: u32) -> Vec<u32> {
    run_io_with(words, rsrc2, threads, flag, shaders::options())
}

fn run_io_with(words: &[u32], rsrc2: u32, threads: u32, flag: u32, options: victory_shader::emit::Options) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, rsrc2, threads, options);
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, flag], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, threads as usize)
}

#[test]
fn bpermute_reads_an_active_source_in_the_same_half() {
    // Only lanes 0..39 run. Byte address 124 + offset 4 wraps to local lane 0
    // (console lanes 0 and 32). Offset 36 picks local lane 8 (8 on, 40 off).
    for (offset, lo, hi) in [(4, 1, 33), (36, 9, 0)] {
        let mut w = vec![
            0x7E06_02FF, 124, // v_mov_b32 v3, 124
            0x4A08_0081, // v_add_nc_u32 v4, 1, v0 (distinct nonzero data)
            V_LSHLREV_V1_2_V0,
        ];
        w.extend(LANES_BELOW_40);
        w.extend([0xDACC_0000 | offset, 0x0200_0403, S_WAITCNT_LGKM]); // ds_bpermute_b32 v2, v3, v4
        w.extend(GLOBAL_STORE_V2_AT_V1);
        w.push(S_ENDPGM);
        let got = run(&w, 0, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..32], [lo; 32]);
        assert_eq!(got[32..40], [hi; 8]);
        assert_eq!(got[40..], [CANARY; 24]);
    }
}

#[test]
fn a_ballot_across_the_halves_after_lanes_left_for_the_end() {
    // Lanes 0..39 stay; each stores the count of lanes above 5 among them (34: 26 in the
    // lower half, 8 in the upper). The lanes that left store nothing and count as off.
    let mut w = LANES_BELOW_40.to_vec();
    w.extend([
        skip_execz(6),
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        V_LSHLREV_V1_2_V0,
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [34; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn lds_shared_across_the_halves_after_lanes_left_for_the_end() {
    // Lanes 0..39 write their index to LDS and read lane 39 - i's, with no barrier (the console
    // runs the wave in lockstep).
    let mut w = LANES_BELOW_40.to_vec();
    w.extend([skip_execz(11), V_LSHLREV_V1_2_V0]);
    w.extend(DS_WRITE_V0_AT_V1);
    w.extend([
        0x4C06_00A7, // v_sub_nc_u32 v3, 39, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        S_WAITCNT_LGKM,
    ]);
    w.extend(DS_READ_V2_AT_V3);
    w.push(S_WAITCNT_LGKM);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 1, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], (0..40).rev().collect::<Vec<u32>>());
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn lds_shared_across_the_halves_behind_a_uniform_branch() {
    // Every lane writes its index to LDS; when `s4` is not 0, each reads lane 63 - i's, with no
    // barrier. The branch is on SCC, so both host waves take it or skip it together.
    let mut w = vec![V_LSHLREV_V1_2_V0];
    w.extend(DS_WRITE_V0_AT_V1);
    w.extend([
        0x4C06_00BF, // v_sub_nc_u32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0xBF84_0006, // s_cbranch_scc0 6
        S_WAITCNT_LGKM,
    ]);
    w.extend(DS_READ_V2_AT_V3);
    w.push(S_WAITCNT_LGKM);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 1, 1);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..64).rev().collect::<Vec<u32>>());
    assert_eq!(run(&w, 1, 0), [CANARY; 64]);
}

#[test]
fn the_thread_group_info_sgpr_numbers_the_console_waves() {
    // Two console waves of 64, four host waves. `s5`, the info SGPR (bit 10), holds the wave's
    // index from bit 6 and the group's wave count; index * 64 plus the lane's count of lanes below
    // it is the thread's index, so each slot is written once.
    let w = [
        0x8706_FF05,
        0x0000_0FC0, // s_and_b32 s6, s5, 0xfc0
        0xD765_0001,
        0x0200_0CC1, // v_mbcnt_lo_u32_b32 v1, -1, s6
        0xD766_0001,
        0x0202_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x3404_0282, // v_lshlrev_b32 v2, 2, v1
        0x7E06_0205, // v_mov_b32 v3, s5
        0xDC70_8000,
        0x0002_0302, // global_store_dword v2, v3, s[2:3]
        S_ENDPGM,
    ];
    let got = run_io(&w, 1 << 10, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, (0..128).map(|i| i / 64 << 6 | 2).collect::<Vec<u32>>());
}

/// `v_ldexp_f32` (a pixel shader of the game's world was refused for it): `s0` scaled by two to
/// the power `s1`, a signed integer, in range or past it.
#[test]
fn ldexp_scales_by_an_integer_power_of_two() {
    let cases: &[(f32, i32, f32)] = &[
        (1.5, 3, 12.0),
        (3.0, -2, 0.75),
        (1.0, 127, 2f32.powi(127)),
        (2f32.powi(-126), 200, 2f32.powi(74)),
        (2f32.powi(100), -200, 2f32.powi(-100)),
        (1.0, 1000, f32::INFINITY),
        (-1.0, 1000, f32::NEG_INFINITY),
        (1.0, -1000, 0.0),
    ];
    for &(a, e, want) in cases {
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        let mut w = vec![
            0x7E04_0201, // v_mov_b32 v2, s1
            0xD762_0002, // v_ldexp_f32 v2, s0, v2
            0x0002_0400,
            V_LSHLREV_V1_2_V0,
        ];
        w.extend(GLOBAL_STORE_V2_AT_V1);
        w.push(S_ENDPGM);
        let cs = translate_io(&w, 5, 0, 64, shaders::options());
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut t, &cs, &[a.to_bits(), e as u32, c, d, 0], false);
        assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
        let got = f.get(DST, 1)[0];
        assert_eq!(got, want.to_bits(), "ldexp({a}, {e}) = {}, want {want}", f32::from_bits(got));
    }
}

/// `v_cvt_f32_f64` (a world compute program was refused for it; Metal has no binary64): each
/// lane converts the double at `VA_B + 8 * lane`, to the nearest float with ties to even, as
/// Rust's `as` does, NaNs aside (the console's is quiet, with the sign and the payload's top).
#[test]
fn a_double_converts_to_the_nearest_float() {
    let one_ulp = 2f64.powi(-23); // of 1.0f32
    let mut cases: Vec<f64> = vec![
        0.0, -0.0, 1.0, -1.5, std::f64::consts::PI, 1.0e-3, 65504.0, 123456789.0,
        f64::from(f32::MAX), -f64::from(f32::MAX), 1.0e39, -1.0e300, f64::INFINITY, f64::NEG_INFINITY,
        1.0 + one_ulp / 2.0, // a tie: to 1.0, the even one
        1.0 + one_ulp * 1.5, // a tie: to 1 + 2 ulp
        1.0 + one_ulp / 2.0 + 2f64.powi(-50), // just past the tie: up
        f64::from(f32::MAX) + 2f64.powi(103), // f32::MAX and half an ulp, a tie: to infinity
        f64::from(f32::MAX) + 2f64.powi(103) - 2f64.powi(60), // under the tie: f32::MAX
        f64::from(f32::MIN_POSITIVE), f64::from(f32::MIN_POSITIVE) * 0.75, // normal, subnormal
        2f64.powi(-149), 2f64.powi(-150), 2f64.powi(-150) * 1.5, 2f64.powi(-151), -2f64.powi(-149) * 2.5,
        f64::from(f32::MIN_POSITIVE) - 2f64.powi(-151), // the largest subnormal rounds up to normal
        f64::MIN_POSITIVE, 5.0e-324, -1.0e-200, // binary64 tiny and subnormal: zero
    ];
    let nans = [0x7FF8_0000_0000_0000u64, 0xFFF0_0000_2000_0001, 0x7FF4_5678_9ABC_DEF0];
    let mut bits: Vec<u64> = cases.drain(..).map(f64::to_bits).collect();
    bits.extend(nans);
    // The rest: spread over the exponents binary32 has and some it lacks.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    while bits.len() < 64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let exp = 1023 - 160 + (x >> 52) % 320;
        bits.push(x & 0x800F_FFFF_FFFF_FFFF | exp << 52);
    }
    let want: Vec<u32> = bits
        .iter()
        .map(|&b| {
            let d = f64::from_bits(b);
            if d.is_nan() {
                (b >> 32) as u32 & 0x8000_0000 | 0x7FC0_0000 | ((b & 0xF_FFFF_FFFF_FFFF) >> 29) as u32
            } else {
                (d as f32).to_bits()
            }
        })
        .collect();
    let w = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0
        0xDC34_8000, 0x0204_0001, // global_load_dwordx2 v[2:3], v1, s[4:5]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E04_1F02, // v_cvt_f32_f64 v2, v[2:3]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal_in(&w, 64), None);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(0, &bits); // VA_B
    let cs = translate_io(&w, 5, 0, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, VA_B as u32], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 64);
    for (n, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "lane {n}: {:e} gave {:e} ({g:#x}), want {:e} ({w:#x})", f64::from_bits(bits[n]), f32::from_bits(g), f32::from_bits(w));
    }
}

/// `v_add_f64` (the world compute programs that convert a double to a float first sum doubles):
/// each lane adds the two doubles at `VA_B + 16 * lane` and stores the sum's bits, compared with
/// Rust's addition (ties to even, subnormals kept), NaNs aside (quiet; the default NaN for
/// infinities of opposite signs).
#[test]
fn a_sum_of_doubles_is_the_nearest_double() {
    let ulp = 2f64.powi(-52);
    let mut pairs: Vec<(f64, f64)> = vec![
        (1.0, 2.0), (1.5, -0.25), (0.1, 0.2), (1.0e300, 1.0e300), (f64::MAX, f64::MAX), (-f64::MAX, -1.0e292),
        (1.0, ulp / 2.0), // a tie: to 1.0
        (1.0 + ulp, ulp / 2.0), // a tie: to 1 + 2 ulp
        (1.0, ulp / 2.0 + ulp * ulp), // past the tie: up
        (1.0, -ulp / 4.0), // just under 1.0
        (1.0, -1.0), (-1.0, 1.0), (0.0, -0.0), (-0.0, -0.0), (-0.0, 0.0), (3.0, -3.0000000000000004),
        (1.0e16, 1.0), (1.0e16, 3.0), (-1.0e16, -3.0), (1.0, 1.0e-30), (1.0, -1.0e-30),
        (f64::MIN_POSITIVE, -f64::MIN_POSITIVE / 2.0), // to a subnormal
        (f64::MIN_POSITIVE / 2.0, f64::MIN_POSITIVE / 2.0), // two subnormals to a normal
        (5.0e-324, 5.0e-324), (5.0e-324, -5.0e-324), (f64::MIN_POSITIVE, -5.0e-324),
        (f64::INFINITY, 1.0), (1.0, f64::NEG_INFINITY), (f64::INFINITY, f64::INFINITY),
        (1.0e308, f64::INFINITY), (123.456, -123.455), (2.0f64.powi(60), -1.0),
    ];
    let infs = (f64::INFINITY, f64::NEG_INFINITY);
    let mut bits: Vec<(u64, u64)> = pairs.drain(..).map(|(a, b)| (a.to_bits(), b.to_bits())).collect();
    bits.push((infs.0.to_bits(), infs.1.to_bits()));
    bits.push((0x7FF4_0000_0000_0001, 1.0f64.to_bits()));
    bits.push((2.0f64.to_bits(), 0xFFF0_0000_0000_0002));
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    while bits.len() < 64 {
        let (a, b) = (next(), next());
        // Exponents close enough to interact, in both orders and signs.
        let ea = 1023 - 40 + (a >> 52) % 80;
        let eb = ea - 60 + (b >> 52) % 120;
        bits.push((a & 0x800F_FFFF_FFFF_FFFF | ea << 52, b & 0x800F_FFFF_FFFF_FFFF | eb << 52));
    }
    let want: Vec<u64> = bits
        .iter()
        .map(|&(a, b)| {
            let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
            let big = if b & !(1 << 63) > a & !(1 << 63) { b } else { a };
            match (fa.is_nan() || fb.is_nan(), fa.is_infinite() && fb.is_infinite() && fa != fb) {
                (true, _) => big | 1 << 51,
                (_, true) => 0x7FF8_0000_0000_0000,
                _ => (fa + fb).to_bits(),
            }
        })
        .collect();
    let w = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3402_0084, // v_lshlrev_b32 v1, 4, v0
        0xDC38_8000, 0x0204_0001, // global_load_dwordx4 v[2:5], v1, s[4:5]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xD564_0002, 0x0202_0902, // v_add_f64 v[2:3], v[2:3], v[4:5]
        0x3402_0083, // v_lshlrev_b32 v1, 3, v0
        0xDC74_8000, 0x0002_0201, // global_store_dwordx2 v1, v[2:3], s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal_in(&w, 64), None);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let flat: Vec<u64> = bits.iter().flat_map(|&(a, b)| [a, b]).collect();
    f.put(0, &flat); // VA_B
    let cs = translate_io(&w, 5, 0, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, VA_B as u32], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 128);
    for (n, &(a, b)) in bits.iter().enumerate() {
        let g = u64::from(got[2 * n]) | u64::from(got[2 * n + 1]) << 32;
        let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
        assert_eq!(g, want[n], "lane {n}: {fa:e} + {fb:e} gave {:e} ({g:#x}), want {:e}", f64::from_bits(g), f64::from_bits(want[n]));
    }
}

/// `v_mov_b32 v1, -1; v_readlane_b32 s7, v1, 0`: a lane read, which fills every thread's exchange
/// slot with -1.
const FILL_XCHG: [u32; 3] = [0x7E02_02C1, 0xD760_0007, 0x0201_0101];

#[test]
fn a_group_of_96_lanes_exchanges_nothing_with_the_lanes_it_lacks() {
    // Two console waves, the second of 32 lanes: one host wave, no upper half to exchange with.
    // Each lane stores the count of lanes above 5 in its wave's ballot, plus the -1 of the fill:
    // the second wave's high dword is no lane's, 0, not the slot the fill left.
    let mut w = FILL_XCHG.to_vec();
    w.extend([
        0x7D82_0085, // v_cmp_lt_u32 vcc, 5, v0
        0xBE86_106A, // s_bcnt1_i32_b64 s6, vcc
        0x8006_0706, // s_add_u32 s6, s6, s7
        V_LSHLREV_V1_2_V0,
        0x7E04_0206, // v_mov_b32 v2, s6
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run_io(&w, 0, 96, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [57; 64]);
    assert_eq!(got[64..], [31; 32]);

    // A whole-wave sum of the lanes' indices (the lanes the wave lacks add the 0 of the
    // v_cndmask), plus the fill's -1: the missing upper half adds nothing.
    let mut w = FILL_XCHG.to_vec();
    w.extend([
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x4A02_02FA, 0xFF00_B101, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x4A02_02FA, 0xFF00_4E01, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x4A02_02FA, 0xFF01_4101, // v_add_nc_u32_dpp v1, v1, v1 row_half_mirror
        0x4A02_02FA, 0xFF01_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0xD760_0004, 0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005, 0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD525_0003, 0x0200_0A04, // v_add_nc_u32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x4A06_0607, // v_add_nc_u32_e32 v3, s7, v3
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ]);
    let got = run_io(&w, 0, 96, 0);
    assert_eq!(got[..64], [(0..64).sum::<u32>() - 1; 64]);
    assert_eq!(got[64..], [(64..96).sum::<u32>() - 1; 32]);
}

/// The G-buffer culling shaders' group flag (#182), in groups of two console waves (128 lanes,
/// `s5` the info SGPR, LDS on): LDS word 0 cleared and a barrier, then (with `end_wave_1`) the
/// second console wave ends, as a culled one does. A whole-wave OR of each lane's flag, lane 0
/// alone ORs lane 63's total into LDS word 0, and after the title's barrier every lane stores it.
/// Thread 5 (the lower host half) flags 2 and thread 40 (the upper) 4, so lane 63 has the 2 only
/// through lane 0's read and lane 0 has the 4 only through lane 63's; thread 70 flags 8.
fn group_flag(end_wave_1: bool) -> Vec<u32> {
    let mut w = vec![
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD834_0000, 0x0000_0505, // ds_write_b32 v5, v5
        S_WAITCNT_LGKM,
        0xBF8A_0000, // s_barrier
    ];
    if end_wave_1 {
        w.extend([
            0x8706_FF05, 0x0000_0FC0, // s_and_b32 s6, s5, 0xfc0
            0xBF07_8006, // s_cmp_lg_u32 s6, 0
            0xBF85_002C, // s_cbranch_scc1 (the s_endpgm)
        ]);
    }
    w.extend([
        0x7D84_0085, // v_cmp_eq_u32 vcc, 5, v0
        0xD501_0004, 0x01A9_0480, // v_cndmask_b32_e64 v4, 0, 2, vcc
        0x7D84_00A8, // v_cmp_eq_u32 vcc, 40, v0
        0xD501_0004, 0x01A9_0904, // v_cndmask_b32_e64 v4, v4, 4, vcc
        0x7D84_00FF, 70, // v_cmp_eq_u32 vcc, 70, v0
        0xD501_0004, 0x01A9_1104, // v_cndmask_b32_e64 v4, v4, 8, vcc
        // The title's words from here.
        0xBE8E_25C1, // s_or_saveexec_b64 s[14:15], -1
        0xD501_001E, 0x003A_0880, // v_cndmask_b32_e64 v30, 0, v4, s[14:15]
        0x383C_3CFA, 0xFF04_B11E, // v_or_b32_dpp v30, v30, v30 quad_perm:[1,0,3,2] fi:1
        0x383C_3CFA, 0xFF04_4E1E, // v_or_b32_dpp v30, v30, v30 quad_perm:[2,3,0,1] fi:1
        0x383C_3CFA, 0xFF05_411E, // v_or_b32_dpp v30, v30, v30 row_half_mirror fi:1
        0x383C_3CFA, 0xFF05_401E, // v_or_b32_dpp v30, v30, v30 row_mirror fi:1
        0xD778_001F, 0x0201_011E, // v_permlanex16_b32 v31, v30, 0, 0
        0x383C_3F1E, // v_or_b32_e32 v30, v30, v31
        0xD760_0008, 0x0001_011E, // v_readlane_b32 s8, v30, 0
        0x383C_3C08, // v_or_b32_e32 v30, s8, v30
        0xBEFE_0481, // s_mov_b64 exec, 1
        0xD760_0008, 0x0001_7F1E, // v_readlane_b32 s8, v30, 63
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E0C_0208, // v_mov_b32 v6, s8
        0xD828_0000, 0x0000_0601, // ds_or_b32 v1, v6
        0xBEFE_04C1, // s_mov_b64 exec, -1
        0xBFA3_FFE3, // s_waitcnt_depctr 0xffe3
        0xBF8A_0000, // s_barrier
        // Every lane stores LDS word 0.
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xD8D8_0000, 0x0700_0007, // ds_read_b32 v7, v7
        S_WAITCNT_LGKM,
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0701, // global_store_dword v1, v7, s[2:3]
        S_ENDPGM,
    ]);
    run_io(&w, 1 << 10 | 1 << 15, 128, 0)
}

#[test]
fn a_whole_wave_or_one_lane_puts_in_lds_reaches_the_group_at_its_barrier() {
    // Without the title's barrier in the block, the exchanges were refused there: the block is
    // reached by uniform branches, and a culled wave may already have ended.
    let got = group_flag(true);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [6; 64]);
    assert_eq!(got[64..], [CANARY; 64]);
    // Both console waves there: each ORs its own flags in.
    assert_eq!(group_flag(false), [14; 128]);
}

/// A whole-wave product (`WaveActiveProduct`): lanes 0..34 hold 2.0, the rest 1.0, so both
/// halves contribute and every lane must see 2^35.
#[test]
fn a_whole_wave_product_multiplies_both_halves() {
    let mut w = vec![
        0x7D88_00A3, // v_cmp_gt_u32 vcc, 35, v0
        0xD501_0004,
        0x01A9_E8F2, // v_cndmask_b32_e64 v4, 1.0, 2.0, vcc
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001,
        0x0022_08F2, // v_cndmask_b32_e64 v1, 1.0, v4, s[8:9]
        0x1002_02FA,
        0xFF00_B101, // v_mul_f32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x1002_02FA,
        0xFF00_4E01, // v_mul_f32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x1002_02FA,
        0xFF01_4101, // v_mul_f32_dpp v1, v1, v1 row_half_mirror
        0x1002_02FA,
        0xFF01_4001, // v_mul_f32_dpp v1, v1, v1 row_mirror
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x1002_0501, // v_mul_f32_e32 v1, v1, v2
        0xD760_0004,
        0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005,
        0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD508_0003,
        0x0200_0A04, // v_mul_f32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        V_LSHLREV_V1_2_V0,
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
    ];
    w.push(S_ENDPGM);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [2f32.powi(35).to_bits(); 64]);
}

/// A dispatch of thread counts (`DispatchX` with thread dimensions, `Options::thread_counts`) of
/// `count` threads in x, in groups of `per` lanes of 64-lane waves (`wave64`) or 32: the first
/// `slots` dwords of `dst`. `s5` is the group id.
fn run_threads(words: &[u32], wave64: bool, per: u32, count: u32, slots: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let options = victory_shader::emit::Options { thread_counts: true, ..shaders::options() };
    let cs = translate_wave(words, 5, 1 << 7, per, wave64, options);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "threads") else {
        panic!("not made: {:?}", t.shaders)
    };
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    let [c, d] = halves(VA_A + 0x4_0000);
    l.set_compute_root_constants(0, &[0, 0, c, d, 0]);
    l.dispatch_threads([count, 1, 1]).unwrap();
    let table = t.host.memory();
    let mut oracle =
        super::oracle_hook::before(&table, &cs, &[0, 0, c, d, 0], [count.div_ceil(per), 1, 1], Some([count, 1, 1]));
    if !super::oracle_hook::instead(&table, &mut oracle) {
        super::run(&t.host, &[&l]);
    }
    super::oracle_hook::after(&table, oracle);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, slots)
}

/// Each lane EXEC has on stores the count of EXEC's lanes at `dst[group * lanes + lane]`:
/// `s_bcnt1_i32_b64 s6, exec` (`_b32`, `exec_lo` in 32-lane waves), `s_lshl_b32 s7, s5, 6` (5).
fn count_of_exec(wave64: bool) -> Vec<u32> {
    let (count, shift) = if wave64 { (0xBE86_107E, 0x8F07_8605) } else { (0xBE86_0F7E, 0x8F07_8505) };
    let mut w = vec![
        count,
        0x7E04_0206, // v_mov_b32 v2, s6
        shift,
        0x4A02_0007, // v_add_nc_u32 v1, s7, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

#[test]
fn a_dispatch_of_thread_counts_starts_the_lanes_past_them_off() {
    // 100 threads in groups of 64: the second group's lanes from 36 on are not launched. They
    // store nothing and the group's count of EXEC is 36 (the ray-tracing node writers of the game count their nodes so; run as 100 groups they wrote 6,400).
    let w = count_of_exec(true);
    let got = run_threads(&w, true, 64, 100, 192);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [64; 64]);
    assert_eq!(got[64..100], [36; 36]);
    assert_eq!(got[100..], [CANARY; 92]);
    // One host wave's worth: the upper half of the console wave has no lane on.
    let got = run_threads(&w, true, 64, 21, 64);
    assert_eq!(got[..21], [21; 21]);
    assert_eq!(got[21..], [CANARY; 43]);
    // A count that fills its groups leaves every lane on.
    let got = run_threads(&w, true, 64, 128, 192);
    assert_eq!(got[..128], [64; 128]);
    assert_eq!(got[128..], [CANARY; 64]);
}

#[test]
fn a_dispatch_of_thread_counts_in_32_lane_waves() {
    // The title's third such shader runs 32-lane waves, one thread of one group.
    let w = count_of_exec(false);
    let got = run_threads(&w, false, 32, 1, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[0], 1);
    assert_eq!(got[1..], [CANARY; 63]);
    let got = run_threads(&w, false, 32, 40, 64);
    assert_eq!(got[..32], [32; 32]);
    assert_eq!(got[32..40], [8; 8]);
    assert_eq!(got[40..], [CANARY; 24]);
}

#[test]
fn a_whole_wave_sum_under_thread_counts_leaves_out_the_lanes_past_them() {
    // The sum of the lanes' indices with every lane forced on, the lanes EXEC had off adding the
    // 0 of the v_cndmask: the lanes past the count are such lanes, as on the console, where they
    // run the section too.
    let w = [
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0001, 0x0022_0080, // v_cndmask_b32_e64 v1, 0, v0, s[8:9]
        0x4A02_02FA, 0xFF00_B101, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[1,0,3,2]
        0x4A02_02FA, 0xFF00_4E01, // v_add_nc_u32_dpp v1, v1, v1 quad_perm:[2,3,0,1]
        0x4A02_02FA, 0xFF01_4101, // v_add_nc_u32_dpp v1, v1, v1 row_half_mirror
        0x4A02_02FA, 0xFF01_4001, // v_add_nc_u32_dpp v1, v1, v1 row_mirror
        0xD778_0002, 0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32_e32 v1, v1, v2
        0xD760_0004, 0x0201_0101, // v_readlane_b32 s4, v1, 0
        0xD760_0005, 0x0201_4101, // v_readlane_b32 s5, v1, 32
        0xD525_0003, 0x0200_0A04, // v_add_nc_u32_e64 v3, s4, s5
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ];
    let got = run_threads(&w, true, 64, 45, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..45], [(0..45).sum::<u32>(); 45]);
    assert_eq!(got[45..], [CANARY; 19]);
}

#[test]
fn a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes() {
    // A join of a lane mask where lanes arrive from two places (per lane, as the translation
    // follows the console's EXEC regions): lanes 0..39 set `s[8:9]` to -1 and branch to it, lanes
    // 40..63 skip that region and compare themselves against 50. Each reads its own path's bit:
    // 1 below 50, 0 from 50 (was refused: "data, at a join of several edges").
    let w = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x8A86_7E04, // s_andn2_b64 s[6:7], s[4:5], exec
        skip_execz(2),
        0xBE88_04C1, // s_mov_b64 s[8:9], -1
        0xBF82_0003, // s_branch to the join
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0404, // join: s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..50], [1; 50]);
    assert_eq!(got[50..], [0; 14]);
}

#[test]
fn a_mask_anded_with_an_exec_its_skipping_lanes_are_not_in_is_theirs_at_zero() {
    // `s[8:9]` holds an address (data) until lanes 0..39 make it the lanes below 10 or outside
    // EXEC (`s_orn2`, which sets lanes 40..63); lanes 40..63 skip that and join holding the
    // address, but the join's only read is an AND with an EXEC they are not in, so each reads a 0
    // there (was refused: "data, ...").
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(2),
        0x7D88_008A, // v_cmp_gt_u32 vcc, 10, v0
        0x8B88_7E6A, // s_orn2_b64 s[8:9], vcc, exec: lanes 40..63 set too
        0x8788_7E08, // join: s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [1; 10]);
    assert_eq!(got[10..], [0; 54]);
}

#[test]
fn data_joined_into_a_mask_seen_only_anded_off_at_a_later_join_is_not_needed() {
    // `s[8:9]` holds a mask (the lanes below 50) that lanes 0..39 replace with loaded data; the
    // first join (data for lanes 0..39) is read only by a second join, where lanes 20..63 skip in holding it and
    // the only read is an AND with an EXEC they are not in. No lane sees the first join's bits
    // (the title's 1280x720 compute pass; was refused: "data, ...").
    let w = [
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0xBEFE_0404, // first join: s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(2),
        0xD4C4_0008, 0x0202_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        0x8788_7E08, // second join: s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..5], [1; 5]);
    assert_eq!(got[5..], [0; 59]);
}

#[test]
fn data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed() {
    // `s[8:9]` holds the lanes below 50, then loaded data for lanes 0..59 (a first join of data
    // and a mask). An if/else on the lanes below 40 follows: the then part makes a new mask, and
    // the lanes that skip it (40..63, holding the first join) run the else part, which writes
    // the register again before any read. They never take the edge that brings the first join
    // to the end, so no lane sees it (the title's 1280x720 compute pass; was refused: "data,
    // ...").
    let w = [
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00BC, // v_cmp_gt_u32 vcc, 60, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0xBEFE_0404, // first join: s_mov_b64 exec, s[4:5]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(2),
        0xD4C4_0008, 0x0202_008A, // then: v_cmp_gt_u32 s[8:9], 10, v0
        0x8AFE_7E06, // s_andn2_b64 exec, s[6:7], exec
        skip_execz(2),
        0xD4C4_0008, 0x0202_00B2, // else: v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0406, // end: s_mov_b64 exec, s[6:7]
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [1; 10]);
    assert_eq!(got[10..40], [0; 30]);
    assert_eq!(got[40..50], [1; 10]);
    assert_eq!(got[50..], [0; 14]);
}

#[test]
fn a_mask_selected_by_scc_joined_with_data_nanded_with_exec_is_each_lanes_bit() {
    // `s[8:9]` holds loaded data; lanes 0..39 make it -1 or 0 by SCC (here -1). At the join
    // the only read is an `s_nand` with EXEC: lanes 40..63 skipped in with the data and are not
    // in that EXEC, so their bits are 1 whatever it holds; lanes 0..39 read SCC's bit, giving
    // 0 (a small compute pass of the title's that holds the HDR scene colour; was refused:
    // "data, ...").
    let w = [
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(2),
        0xBF07_8004, // s_cmp_lg_u32 s4, 0
        0x8588_80C1, // s_cselect_b64 s[8:9], -1, 0
        0x8C88_7E08, // join: s_nand_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [1; 24]);
}

#[test]
fn a_mask_join_read_by_two_ands_with_execs_its_skipping_lanes_are_not_in_is_theirs_at_zero() {
    // `s[8:9]` holds the lanes below 50, then loaded data for lanes 0..39 (a join of data and a
    // mask). Two ifs follow, on the lanes below 20 and below 30, each making a new mask; the
    // lanes that skip each join holding the older value, read there only ANDed with the EXEC
    // of the lanes that ran the if: no lane sees the data.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0003, // s_cbranch_execz j1
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // j1:
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j2
        0xD4C4_0008, 0x0002_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        // j2:
        0x878A_7E08, // s_and_b64 s[10:11], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7D88_009E, // v_cmp_gt_u32 vcc, 30, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j3
        0xD4C4_0008, 0x0002_0083, // v_cmp_gt_u32 s[8:9], 3, v0
        // j3:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
        0xD501_0003, 0x0021_0480, // v_cndmask_b32 v3, 0, 2, s[8:9]
        0x3804_0702, // v_or_b32 v2, v2, v3
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..3], [3; 3]);
    assert_eq!(got[3..5], [1; 2]);
    assert_eq!(got[5..], [0; 59]);
}

#[test]
fn a_mask_a_uniform_loop_carries_round_anded_off_is_not_needed() {
    // A uniform loop of three: the lanes below 40 run an if on the lanes below 20 that makes
    // the lanes below 10, read ANDed with the if's EXEC, then load data into the register,
    // which the loop carries round to the next if's join. The lanes that skip the inner if
    // read it ANDed off, so no lane sees the data: the lanes below 10 count 3, the rest 0.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8E_0380, // s_mov_b32 s14, 0
        // loop:
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000D, // s_cbranch_execz latch
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz ij
        0xD4C4_0008, 0x0002_008A, // v_cmp_gt_u32 s[8:9], 10, v0
        // ij:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD501_0003, 0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0x4A04_0702, // v_add_nc_u32 v2, v2, v3
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // latch:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x800E_810E, // s_add_u32 s14, s14, 1
        0xBF0A_830E, // s_cmp_lt_u32 s14, 3
        0xBF85_FFEC, // s_cbranch_scc1 loop
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [3; 10]);
    assert_eq!(got[10..], [0; 54]);
}

#[test]
fn data_joined_with_a_mask_nanded_with_exec_is_set_for_lanes_outside_it() {
    // `s[8:9]` holds an address; lanes 0..39 make it the lanes below 50. The join's only read
    // is an `s_nand` with EXEC (lanes 0..39): lanes 40..63 hold the address there but are not in
    // that EXEC, so their bits are 1 whatever it holds; lanes 0..39 get NOT of their bit, 0.
    let w = [
        0xD4C4_000C, 0x0002_00B2, // v_cmp_gt_u32 s[12:13], 50, v0
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, // s_cbranch_execz j
        0xBE88_040C, // s_mov_b64 s[8:9], s[12:13]
        // j:
        0x8C88_7E08, // s_nand_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [1; 24]);
}

#[test]
fn a_mask_selected_by_scc_is_scc_for_every_lane() {
    // `s[8:9]` holds an address; lanes 0..39 make it -1 or 0 by SCC (`s4` is 0: -1). The join
    // ANDs it with their EXEC: lanes 0..39 read SCC, 1; the others are not in that EXEC.
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8588_80C1, // s_cselect_b64 s[8:9], -1, 0
        // j:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1; 40]);
    assert_eq!(got[40..], [0; 24]);
}

#[test]
fn a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them() {
    // A loop whose lanes leave as `v3` (`v0` plus 16 a time) reaches 64, ORing each leaver into
    // `s[8:9]` (moved to 0 before it), and that the wave leaves early when `s14` reaches `s4`
    // (2): at the uniform exit the mask holds the lanes from 32 (the title's shadow pass; was
    // refused: "data, at a join of several edges").
    let w = [
        0xBE88_0480, // s_mov_b64 s[8:9], 0
        0xBE8A_047E, // s_mov_b64 s[10:11], exec
        0xBE8E_0380, // s_mov_b32 s14, 0
        0x7E06_0300, // v_mov_b32 v3, v0
        // loop:
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xBF06_040E, // s_cmp_eq_u32 s14, s4
        0xBF85_0006, // s_cbranch_scc1 out
        0x800E_810E, // s_add_u32 s14, s14, 1
        0x4A06_0690, // v_add_nc_u32 v3, 16, v3
        0x7DA6_06C0, // v_cmpx_le_u32 64, v3
        0x8888_7E08, // s_or_b64 s[8:9], s[8:9], exec
        0xBE8C_3A0C, // s_andn2_wrexec_b64 s[12:13], s[12:13]
        0xBF85_FFF7, // s_cbranch_scc1 loop
        // out:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 2);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..32], [0; 32]);
    assert_eq!(got[32..], [1; 32]);
}

#[test]
fn a_mask_join_read_by_an_or_with_exec_is_not_taken_as_anded_off() {
    // As the two-AND case, but the first read is an `s_or` with EXEC, whose bits for lanes
    // outside EXEC are the data's own: still refused.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0003, // s_cbranch_execz j1
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // j1:
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j2
        0xD4C4_0008, 0x0002_0085, // v_cmp_gt_u32 s[8:9], 5, v0
        // j2:
        0x888A_7E08, // s_or_b64 s[10:11], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7D88_009E, // v_cmp_gt_u32 vcc, 30, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j3
        0xD4C4_0008, 0x0002_0083, // v_cmp_gt_u32 s[8:9], 3, v0
        // j3:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0029_0280, // v_cndmask_b32 v2, 0, 1, s[10:11]
        0xD501_0003, 0x0021_0480, // v_cndmask_b32 v3, 0, 2, s[8:9]
        0x3804_0702, // v_or_b32 v2, v2, v3
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    // The fast path refuses it (a lane-mask join of an untracked mask); in a group of two
    // console waves lockstep one console wave at a time runs it, with the console's masks.
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    let addr = VA_A + 0x4_0000;
    let want = |i: usize| -> u32 { let _ = addr;
        // wave 0: s10 = lanes < 20 (lanes < 5 | EXEC), s8 = lanes < 3; wave 1: none.
        match i { 0..3 => 3, 3..20 => 1, _ => 0 } };
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, want(i), "thread {i}");
    }
}

#[test]
fn a_mask_join_read_by_an_xor_with_exec_is_not_taken_as_anded_off() {
    // As the NAND case, but an `s_xor` with EXEC: lanes outside EXEC keep the address's bits,
    // so it is still refused.
    let w = [
        0xD4C4_000C, 0x0002_00B2, // v_cmp_gt_u32 s[12:13], 50, v0
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBF88_0001, // s_cbranch_execz j
        0xBE88_040C, // s_mov_b64 s[8:9], s[12:13]
        // j:
        0x8988_7E08, // s_xor_b64 s[8:9], s[8:9], exec
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    // The fast path refuses it (a lane-mask join of an untracked mask); in a group of two
    // console waves lockstep one console wave at a time runs it, with the console's masks.
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    let addr = VA_A + 0x4_0000;
    let want = |i: usize| -> u32 { // wave 0: (lanes < 50) ^ (lanes < 40) = 40..49; wave 1 skips the copy: the address's
        // bits, XOR an EXEC of 0.
        if i < 64 { u32::from((40..50).contains(&i)) } else { (addr >> (i - 64)) as u32 & 1 } };
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, want(i), "thread {i}");
    }
}

#[test]
fn a_loop_carried_mask_read_by_an_or_with_exec_is_not_taken_as_anded_off() {
    // As the uniform loop case, but the inner join's read is an `s_or` with EXEC: still refused.
    let w = [
        0xD4C4_0008, 0x0002_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE8E_0380, // s_mov_b32 s14, 0
        // loop:
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000D, // s_cbranch_execz latch
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz ij
        0xD4C4_0008, 0x0002_008A, // v_cmp_gt_u32 s[8:9], 10, v0
        // ij:
        0x8888_7E08, // s_or_b64 s[8:9], s[8:9], exec
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD501_0003, 0x0021_0280, // v_cndmask_b32 v3, 0, 1, s[8:9]
        0x4A04_0702, // v_add_nc_u32 v2, v2, v3
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], null
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        // latch:
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        0x800E_810E, // s_add_u32 s14, s14, 1
        0xBF0A_830E, // s_cmp_lt_u32 s14, 3
        0xBF85_FFEC, // s_cbranch_scc1 loop
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    // The fast path refuses it (a lane-mask join of an untracked mask); in a group of two
    // console waves lockstep one console wave at a time runs it, with the console's masks.
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    let addr = VA_A + 0x4_0000;
    let want = |i: usize| -> u32 { let _ = addr;
        // Each of the 3 rounds: s8 = (lanes < 10) | EXEC (lanes < 20); lanes 0..19 add 1.
        if i < 20 { 3 } else { 0 } };
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, want(i), "thread {i}");
    }
}

#[test]
fn a_select_of_an_address_by_scc_is_not_taken_as_a_mask() {
    // As the SCC case, but the select is of the address or 0, not -1 or 0: still refused.
    let w = [
        0xBE88_0402, // s_mov_b64 s[8:9], s[2:3]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0xBF88_0002, // s_cbranch_execz j
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0x8588_8002, // s_cselect_b64 s[8:9], s[2:3], 0
        // j:
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    // The fast path refuses it (a lane-mask join of an untracked mask); in a group of two
    // console waves lockstep one console wave at a time runs it, with the console's masks.
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    let addr = VA_A + 0x4_0000;
    let want = |i: usize| -> u32 { // wave 0 (flag 0): the address AND lanes < 40; wave 1: AND an EXEC of 0.
        if i < 40 { (addr >> i) as u32 & 1 } else { 0 } };
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, want(i), "thread {i}");
    }
}

/// [`run_io`] of a wave64 group of 64, `dwords` read back from `dst`.
fn run_lockstep(words: &[u32], lds: u32, dwords: usize) -> Vec<u32> {
    let Some(mut t) = title() else { return Vec::new() };
    let f = Fixture::new(&t);
    let cs = translate_io(words, 5, lds << 15, 64, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    f.get(DST, dwords)
}

#[test]
fn a_lane_read_behind_an_exec_branch_runs_in_lockstep() {
    // Lanes 0..39 read lane 35's `v3` (1035) and `exec_hi` as data (lanes 32..39: 0xff) behind
    // `s_cbranch_execz`: refused on the fast path (the halves split), run in lockstep.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        LANES_BELOW_40[0],
        LANES_BELOW_40[1],
        skip_execz(8),
        0xD760_0006,
        0x0001_4703, // v_readlane_b32 s6, v3, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x7E04_027F, // v_mov_b32 v2, exec_hi
        0xDC70_8100,
        0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1035; 40]);
    assert_eq!(got[40..64], [CANARY; 24]);
    assert_eq!(got[64..104], [0xff; 40]);
    assert_eq!(got[104..], [CANARY; 24]);
    // Two console waves a group: refused on the fast path, made again without the skip (no lane
    // of the second console wave is below 40, so it stores nothing).
    let got = run_io(&w, 0, 128, 0);
    assert_eq!(got[..40], [1035; 40]);
    assert_eq!(got[40..64], [CANARY; 24]);
    assert_eq!(got[64..104], [0xff; 40]);
    assert_eq!(got[104..], [CANARY; 24]);
}

#[test]
fn a_first_lane_read_in_lockstep_is_the_console_waves_first_lane() {
    // Lanes 10..63 read the first lane EXEC leaves on (10: `v3` 1010), not each host wave's own
    // (32 in the upper one); with the lane read behind the branch the program runs in lockstep.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x4A06_00FF,
        0x0000_03E8, // v_add_nc_u32 v3, 1000, v0
        0x7D82_0089, // v_cmp_lt_u32 vcc, 9, v0
        LANES_BELOW_40[1],
        skip_execz(9),
        0x7E0C_0503, // v_readfirstlane_b32 s6, v3
        0xD760_0007,
        0x0001_4703, // v_readlane_b32 s7, v3, 35
        0x7E04_0206, // v_mov_b32 v2, s6
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0x7E04_0207, // v_mov_b32 v2, s7
        0xDC70_8100,
        0x0002_0201, // global_store_dword v1, v2, s[2:3] offset:256
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 128);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..10], [CANARY; 10]);
    assert_eq!(got[10..64], [1010; 54]);
    assert_eq!(got[74..], [1035; 54]);
}

#[test]
fn a_per_lane_loop_shares_lds_across_the_halves_in_lockstep() {
    // Lane i loops `i & 3` times; each trip it adds the value lane `i ^ 32` last wrote to LDS to
    // its own and writes that back, with no barrier (the console runs the wave in lockstep).
    let w = [
        V_LSHLREV_V1_2_V0,
        0x3A06_02FF,
        0x0000_0080, // v_xor_b32 v3, 0x80, v1: lane i ^ 32's slot
        0x3608_0083, // v_and_b32 v4, 3, v0
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(8),
        DS_READ_V2_AT_V3[0],
        DS_READ_V2_AT_V3[1],
        S_WAITCNT_LGKM,
        0x4A0A_0505, // v_add_nc_u32 v5, v5, v2
        0xD834_0000,
        0x0000_0501, // ds_write_b32 v1, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF5, // s_branch loop
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xDC70_8000,
        0x0002_0501, // global_store_dword v1, v5, s[2:3]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 1, 64);
    if got.is_empty() {
        return;
    }
    // The console: each trip, every lane still looping reads, then each writes.
    let (mut acc, mut lds): (Vec<u32>, Vec<u32>) = ((0..64).collect(), (0..64).collect());
    for trip in 0..3 {
        let on: Vec<usize> = (0..64).filter(|&i| i & 3 > trip).collect();
        let read: Vec<u32> = on.iter().map(|&i| lds[i ^ 32]).collect();
        for (&i, r) in on.iter().zip(read) {
            acc[i] += r;
            lds[i] = acc[i];
        }
    }
    assert_eq!(got, acc);
}

#[test]
fn a_whole_wave_prefix_sum_behind_an_exec_branch_runs_in_lockstep() {
    // In lanes 0..49, an inclusive prefix sum of the lane indices over the whole wave (lanes off
    // give 0): DPP row shifts, the other row's lane 15, then lane 31 added in the upper half.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x7D88_00B2, // v_cmp_gt_u32 vcc, 50, v0
        LANES_BELOW_40[1],
        skip_execz(23),
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0xD501_0003,
        0x0022_0080, // v_cndmask_b32_e64 v3, 0, v0, s[8:9]
        0x4A06_06FA,
        0xFF09_1103, // v_add_nc_u32_dpp v3, v3, v3 row_shr:1 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1203, // v_add_nc_u32_dpp v3, v3, v3 row_shr:2 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1403, // v_add_nc_u32_dpp v3, v3, v3 row_shr:4 bound_ctrl:1
        0x4A06_06FA,
        0xFF09_1803, // v_add_nc_u32_dpp v3, v3, v3 row_shr:8 bound_ctrl:1
        0xD778_0002,
        0x0305_8303, // v_permlanex16_b32 v2, v3, -1, -1
        0x4A06_06FA,
        0xAF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xa
        0xD760_000A,
        0x0201_3F03, // v_readlane_b32 s10, v3, 31
        0x7E04_020A, // v_mov_b32 v2, s10
        0x4A06_06FA,
        0xCF00_E402, // v_add_nc_u32_dpp v3, v2, v3 row_mask:0xc
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 64);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..50], (0..50).map(|i| i * (i + 1) / 2).collect::<Vec<u32>>());
    assert_eq!(got[50..], [CANARY; 14]);
}

#[test]
fn whole_wave_code_that_is_no_reduction_runs_literally_in_lockstep() {
    // Behind an EXEC branch, with every lane on: a DPP row shift (lane i takes lane i - 1 of its
    // row of 16, 0 at a row's start) and lane 33's result read back, which no reduction or prefix
    // describes. Lockstep runs the instructions as they are.
    let w = [
        V_LSHLREV_V1_2_V0,
        0x7D88_00B2, // v_cmp_gt_u32 vcc, 50, v0
        LANES_BELOW_40[1],
        skip_execz(9),
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0x7E06_02FA,
        0xFF09_1100, // v_mov_b32_dpp v3, v0 row_shr:1 bound_ctrl:1
        0xD760_000A,
        0x0201_4303, // v_readlane_b32 s10, v3, 33
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0x4A06_060A, // v_add_nc_u32 v3, s10, v3
        0xDC70_8000,
        0x0002_0301, // global_store_dword v1, v3, s[2:3]
        0x88FE_047E, // s_or_b64 exec, exec, s[4:5]
        S_ENDPGM,
    ];
    let got = run_lockstep(&w, 0, 64);
    if got.is_empty() {
        return;
    }
    let want: Vec<u32> = (0..50).map(|i| if i % 16 == 0 { 32 } else { i - 1 + 32 }).collect();
    assert_eq!(got[..50], want);
    assert_eq!(got[50..], [CANARY; 14]);
}

#[test]
fn a_mask_a_32_lane_wave_starts_as_a_pairs_constant_holds_the_lanes_ored_in() {
    // The loop above in 32-lane waves, its mask made 0 by `s_mov_b64 s[8:9], 0` or
    // `s_bfm_b64 s[8:9], 32, 32` (as the G-buffer's 32-lane compute programs do): lanes leave
    // as `v0` plus 8 a time reaches 32, and the wave when `s14` reaches `s4` (2), so the mask
    // holds the lanes from 16 (was refused as data at a lane-mask join).
    // s_mov_b64 s[8:9], 0; s_bfm_b64 s[8:9], 32, 32
    for zero in [0xBE88_0480, 0x9288_A0A0] {
        let w = [
            zero,
            0xBE8A_037E, // s_mov_b32 s10, exec_lo
            0xBE8E_0380, // s_mov_b32 s14, 0
            0x7E06_0300, // v_mov_b32 v3, v0
            // loop:
            0xBE8C_037E, // s_mov_b32 s12, exec_lo
            0xBF06_040E, // s_cmp_eq_u32 s14, s4
            0xBF85_0006, // s_cbranch_scc1 out
            0x800E_810E, // s_add_u32 s14, s14, 1
            0x4A06_0688, // v_add_nc_u32 v3, 8, v3
            0x7DA6_06A0, // v_cmpx_le_u32 32, v3
            0x8808_7E08, // s_or_b32 s8, s8, exec_lo
            0xBE8C_470C, // s_andn2_wrexec_b32 s12, s12
            0xBF85_FFF7, // s_cbranch_scc1 loop
            // out:
            0xBEFE_030A, // s_mov_b32 exec_lo, s10
            0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s8
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
            S_ENDPGM,
        ];
        assert_eq!(refusal32(&w), None, "{zero:#x}");
        let got = run32(&w, 2);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..16], [0; 16]);
        assert_eq!(got[16..], [1; 16]);
    }
}

#[test]
fn a_mask_a_divergent_loop_copies_away_and_back_is_the_mask_it_entered_with() {
    // VCC holds the lanes below 20 into a loop the lanes leave as `v0` plus 8 a time reaches 32;
    // inside, the lanes of VCC count their passes and copy VCC to `s20` and back (the G-buffer's
    // 32-lane compute programs spill so). Every edge brings VCC or a copy of it, so it is the
    // mask it entered with (was refused as data at a lane-mask join).
    let w = [
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0003, // s_cbranch_execz skip
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0xBEEA_0314, // s_mov_b32 vcc_lo, s20
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..16], [3; 8]);
    assert_eq!(got[16..20], [2; 4]);
    assert_eq!(got[20..], [0; 12]);
}

#[test]
fn a_mask_a_divergent_loop_replaces_is_not_taken_as_the_one_it_entered_with() {
    // As the copy case, but the copy back is of another mask (the lanes below 10): after the
    // first pass VCC holds those, so lanes 10 to 19 count one pass. Refused, or that.
    let w = [
        0xD4C4_0015, 0x0002_008A, // v_cmp_gt_u32 s21, 10, v0
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0003, // s_cbranch_execz skip
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0xBEEA_0315, // s_mov_b32 vcc_lo, s21
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    if refusal32(&w).is_some() {
        return;
    }
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..10], [3; 2]);
    assert_eq!(got[10..20], [1; 10]);
    assert_eq!(got[20..], [0; 12]);
}

#[test]
fn a_mask_a_divergent_loop_swaps_away_and_back_by_xors_is_the_mask_it_entered_with() {
    // As the copy case, but VCC is swapped with data (`s4`) by three XORs and back by three
    // more (the NGG vertex programs swap SGPRs so): the swap's last XOR is a copy, so VCC at
    // the loop head is still the mask it entered with.
    let w = [
        0x7D88_0094, // v_cmp_gt_u32 vcc_lo, 20, v0
        0xBE8A_037E, // s_mov_b32 s10, exec_lo
        0x7E06_0300, // v_mov_b32 v3, v0
        0x7E04_0280, // v_mov_b32 v2, 0
        // loop:
        0xBE90_3C6A, // s_and_saveexec_b32 s16, vcc_lo
        0xBF88_0008, // s_cbranch_execz skip
        0xBE94_0304, // s_mov_b32 s20, s4
        0x8914_6A14, // s_xor_b32 s20, s20, vcc_lo
        0x896A_6A14, // s_xor_b32 vcc_lo, s20, vcc_lo
        0x8914_6A14, // s_xor_b32 s20, s20, vcc_lo
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0x896A_146A, // s_xor_b32 vcc_lo, vcc_lo, s20
        0x8914_146A, // s_xor_b32 s20, vcc_lo, s20
        0x896A_146A, // s_xor_b32 vcc_lo, vcc_lo, s20
        // skip:
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0x4A06_0688, // v_add_nc_u32 v3, 8, v3
        0x7DA8_06A0, // v_cmpx_gt_u32 32, v3
        0xBF89_FFF2, // s_cbranch_execnz loop
        0xBEFE_030A, // s_mov_b32 exec_lo, s10
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal32(&w), None);
    let got = run32(&w, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..8], [4; 8]);
    assert_eq!(got[8..16], [3; 8]);
    assert_eq!(got[16..20], [2; 4]);
    assert_eq!(got[20..], [0; 12]);
}

/// `v_readfirstlane_b32` of a wave64 program split into two host waves reads the first lane of
/// the console's 64-lane EXEC in both halves, as the console does (#254); assembled with llvm-mc
/// (gfx1030, wavefrontsize64).
const V_READFIRSTLANE_S12_V0: u32 = 0x7E18_0500;
const V_MOV_V2_S12: u32 = 0x7E04_020C;
const S_MOV_EXEC_LANES_8_9: [u32; 2] = [0xBEFE_04FF, 0x0000_0300];
const S_MOV_EXEC_ALL: u32 = 0xBEFE_04C1;

/// Every lane on: lane 0's value, in the upper half too (each half used to read its own first
/// lane, so lanes 32-63 read 32).
#[test]
fn a_first_lane_read_with_every_lane_on_reads_lane_0_in_both_halves() {
    let w = [V_READFIRSTLANE_S12_V0, V_MOV_V2_S12, V_LSHLREV_V1_2_V0, GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1], S_ENDPGM];
    assert_eq!(refusal(&w), None, "a group of two console waves translates it exactly");
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![0; 64]);
}

/// EXEC set to lanes 8 and 9 (the repro of #254): every lane reads lane 8's value, in a group of
/// two console waves too (an EXEC a scalar move sets leaves every thread running, so the halves
/// meet).
#[test]
fn a_first_lane_read_under_a_narrowed_exec_reads_the_first_lane_on() {
    let mut w = S_MOV_EXEC_LANES_8_9.to_vec();
    w.extend([V_READFIRSTLANE_S12_V0, S_MOV_EXEC_ALL, V_MOV_V2_S12, V_LSHLREV_V1_2_V0]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![8; 64]);
}

/// A value every lane of the console wave holds (a user SGPR) needs no exchange: each half reads
/// its own first lane, which holds it, under any EXEC.
#[test]
fn a_first_lane_read_of_a_wave_uniform_value_stays_in_its_half() {
    let mut w = vec![0x7E06_0204]; // v_mov_b32 v3, s4
    w.extend(S_MOV_EXEC_LANES_8_9);
    w.extend([0x7E1A_0503, S_MOV_EXEC_ALL, 0x7E04_020D, V_LSHLREV_V1_2_V0]); // v_readfirstlane_b32 s13, v3; ..; v_mov_b32 v2, s13
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 77);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![77; 64]);
}

/// Inside a branch that lanes 40 and up skip, the halves cannot meet: each half's own first lane
/// would be read (lanes 32-39 used to read 32). A group of one console wave gets lane 0's value
/// from lockstep; in a group of two, the program is made again without the skip, which only
/// saves work (`emit::rejoin`, `lower::idle_skips`), and the read lands where both halves meet.
#[test]
fn a_first_lane_read_in_a_branch_some_lanes_skip_is_exact() {
    let body = [V_READFIRSTLANE_S12_V0, V_MOV_V2_S12, V_LSHLREV_V1_2_V0, GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1]];
    let mut w = LANES_BELOW_40.to_vec();
    w.push(skip_execz(body.len() as u32));
    w.extend(body);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None, "made again without the skip");
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
    let got = run_io(&w, 0, 128, 0);
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..], [CANARY; 88], "no lane of the second console wave is below 40");
}

/// With EXEC empty the console's first lane read reads lane 0 (RDNA 2 ISA, `v_readfirstlane_b32`).
/// The lowest set bit of an empty EXEC used to come out as lane 31 (`FirstbitLo(0)` is all ones,
/// plus 32); found in review of #254 by evan-kolberg. Both the fast path and lockstep.
#[test]
fn a_first_lane_read_with_exec_empty_reads_lane_0() {
    let mut w = vec![0xBEFE_0480]; // s_mov_b64 exec, 0
    w.extend([V_READFIRSTLANE_S12_V0, S_MOV_EXEC_ALL, V_MOV_V2_S12, V_LSHLREV_V1_2_V0]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![0; 64]);
}

/// A branch's EXEC with no branch instruction (`s_and_saveexec_b64`, the read, EXEC restored: the
/// shape the console compiler emits for a short body, as in the tails of the world's culling
/// programs): every host thread runs the read, and the console reads the first lane the compare
/// leaves on, in the lower half (lanes 8 and 9) or the upper (40 and 41). Two console waves a
/// group, each reading a lane of its own. Form given by 4TheDoctor on #254.
#[test]
fn a_first_lane_read_under_a_saved_exec_reads_the_first_lane_on_in_either_half() {
    for (compare, lane) in [(0x7D84_0684, 8), (0x7D84_0694, 40)] {
        let mut w = vec![
            0x2C06_0081, // v_lshrrev_b32 v3, 1, v0
            compare,     // v_cmp_eq_u32 vcc, 4 (or 20), v3
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            V_READFIRSTLANE_S12_V0,
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            V_MOV_V2_S12,
            V_LSHLREV_V1_2_V0,
        ];
        w.extend(GLOBAL_STORE_V2_AT_V1);
        w.push(S_ENDPGM);
        assert_eq!(refusal(&w), None);
        let got = run_io(&w, 0, 128, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..64], [lane; 64], "lanes {lane} and {} on", lane + 1);
        // No thread of the second console wave passes the compare: its EXEC is empty there, and
        // the read is of its lane 0 (thread 64).
        assert_eq!(got[64..], [64; 64], "the second console wave");
    }
}

/// Not the same in every lane, though a constant: `v3` is 5 only in lanes 0..19, where a narrowed
/// EXEC wrote it, and 77 elsewhere. Read after EXEC widens, the console gives lane 0's 5 to every
/// lane; read per half, the upper half would give 77.
#[test]
fn a_first_lane_read_of_a_constant_written_under_a_narrowed_exec_is_not_read_per_half() {
    let mut w = vec![
        0x7E06_02FF,
        77,          // v_mov_b32 v3, 77
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0x7E06_0285, // v_mov_b32 v3, 5
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7E18_0503, // v_readfirstlane_b32 s12, v3
        V_MOV_V2_S12,
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [5; 64]);
    assert_eq!(got[64..], [77; 64], "the second console wave has no lane below 20");
}

/// A scalar moved to a VGPR under the read's own EXEC, narrowed with no branch: only lanes 8 and
/// 9 hold it, and every host thread runs the read, so a half's first running lane (0 or 32) holds
/// the old 77. The console reads lane 8's.
#[test]
fn a_first_lane_read_of_a_scalar_moved_under_its_own_narrowed_exec_reads_a_lane_that_holds_it() {
    let mut w = vec![0x7E06_02FF, 77]; // v_mov_b32 v3, 77
    w.extend(S_MOV_EXEC_LANES_8_9);
    w.extend([0x7E06_0204, 0x7E1A_0503, S_MOV_EXEC_ALL, 0x7E04_020D, V_LSHLREV_V1_2_V0]); // v_mov_b32 v3, s4; v_readfirstlane_b32 s13, v3; ..; v_mov_b32 v2, s13
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run(&w, 0, 5);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![5; 64]);
}

/// A value a per-lane loop carries out differs between lanes (lane i adds 100 `(i >> 4) & 3`
/// times: lane 0 none, lane 32 twice): read after the loop, every lane gets lane 0's.
#[test]
fn a_first_lane_read_of_a_value_a_per_lane_loop_carries_out_is_lane_0s() {
    let mut w = vec![
        V_LSHLREV_V1_2_V0,
        0x2C08_0084, // v_lshrrev_b32 v4, 4, v0
        0x3608_0883, // v_and_b32 v4, 3, v4
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7D8A_0880, // loop: v_cmp_ne_u32 vcc, 0, v4
        0x87FE_6A7E, // s_and_b64 exec, exec, vcc
        skip_execz(4),
        0x4A0A_0AFF,
        100,         // v_add_nc_u32 v5, 100, v5
        0x4A08_08C1, // v_add_nc_u32 v4, -1, v4
        0xBF82_FFF9, // s_branch loop
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0x7E18_0505, // v_readfirstlane_b32 s12, v5
        V_MOV_V2_S12,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, vec![0; 64]);
}

/// An instruction that reads the register it writes (`v_add_nc_u32 v3, 1, v3`) keeps what
/// differs between lanes: its read of `v3` is an operand, not only the old value the lanes
/// outside EXEC keep.
#[test]
fn a_first_lane_read_of_a_register_an_instruction_reads_and_writes_is_not_read_per_half() {
    let mut w = vec![
        0x4A06_00FF,
        1000,        // v_add_nc_u32 v3, 1000, v0
        0x4A06_0681, // v_add_nc_u32 v3, 1, v3
        0x7E18_0503, // v_readfirstlane_b32 s12, v3
        V_MOV_V2_S12,
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [1001; 64]);
    assert_eq!(got[64..], [1065; 64], "the second console wave");
}

/// A select between two constants by a lane mask held in an SGPR pair is each lane's own choice:
/// `v3` is 5 in lanes 0..19 and 77 elsewhere, and the console gives lane 0's to every lane.
#[test]
fn a_first_lane_read_of_a_select_by_a_mask_in_sgprs_is_not_read_per_half() {
    let mut w = vec![
        0x7D88_0094, // v_cmp_gt_u32 vcc, 20, v0
        0xBE86_046A, // s_mov_b64 s[6:7], vcc
        0xD501_0003,
        0x0019_0AFF,
        77,          // v_cndmask_b32 v3, 77, 5, s[6:7]
        0x7E18_0503, // v_readfirstlane_b32 s12, v3
        V_MOV_V2_S12,
        V_LSHLREV_V1_2_V0,
    ];
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [5; 64]);
    assert_eq!(got[64..], [77; 64], "the second console wave has no lane below 20");
}

/// What the fast path refuses `words` for in a group of `threads` (wave64, five user SGPRs).
fn refusal_in(words: &[u32], threads: u32) -> Option<String> {
    try_translate_wave(words, 5, 0, threads, true, shaders::options()).err().map(|e| e.to_string())
}

/// `v_mul_u32_u24 v3, 3, v0`: a value that differs in every lane.
const V3_THRICE_V0: u32 = 0x1606_0083;
const V_READFIRSTLANE_S12_V3: u32 = 0x7E18_0503;
const V_READFIRSTLANE_S13_V3: u32 = 0x7E1A_0503;
const V_READFIRSTLANE_S14_V3: u32 = 0x7E1C_0503;
const S_BARRIER: u32 = 0xBF8A_0000;
const fn branch_scc0(words: u32) -> u32 {
    0xBF84_0000 | words
}
const fn branch_scc1(words: u32) -> u32 {
    0xBF85_0000 | words
}

/// The shape of the G-buffer culling shaders' tails: the console waves of a group take a branch
/// on SCC apart after one of the title's barriers, and join again. Each console wave's `s12` is
/// its first thread (`64n`); wave 3 ends early (a culled wave); after the barrier, with every
/// lane on, `s13` is 7, and wave 1 alone runs a body that sets it to its first lane's `3 * v0`
/// plus 1000. `join` is the code at the join, before `v2` is stored at the lane's slot.
fn culler(join: &[u32]) -> Vec<u32> {
    let mut w = vec![
        V_READFIRSTLANE_S12_V0,
        0xBF06_FF0C, 0xC0, // s_cmp_eq_u32 s12, 192
        0,                 // s_cbranch_scc1 to the end (below)
        S_BARRIER,
        S_MOV_EXEC_ALL,
        0xB00D_0007, // s_movk_i32 s13, 7
        V3_THRICE_V0,
        0xBF06_C00C, // s_cmp_eq_u32 s12, 64
        branch_scc0(3),
        V_READFIRSTLANE_S13_V3,
        0x800D_FF0D, 1000, // s_add_u32 s13, s13, 1000
    ];
    w.extend(join);
    w.extend([V_LSHLREV_V1_2_V0, GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1]]);
    w[3] = branch_scc1((w.len() - 4) as u32);
    w.push(S_ENDPGM);
    w
}

/// [`culler`]: in the body only one console wave runs, so the halves cannot meet there, and
/// the first lane read in it (EXEC holds every lane, so lane 0's) used to be each half's own
/// (lanes 32-63 of wave 1 would read 96 * 3 + 1000), then refused (#254). Now the lower half's
/// read, which is the console's, is what both halves take at the join, where every live lane
/// arrives (`lower::handed_on_blocks`, `Lower::settle_deferred`). Groups of two and four console
/// waves.
#[test]
fn a_first_lane_read_in_a_branch_the_console_waves_take_apart_is_the_consoles() {
    let w = culler(&[0x7E04_020D]); // v_mov_b32 v2, s13
    for threads in [128, 256] {
        assert_eq!(refusal_in(&w, threads), None, "{threads} threads");
        let got = run_io(&w, 0, threads, 0);
        if got.is_empty() {
            return;
        }
        assert_eq!(got[..64], [7; 64], "wave 0 skips the body ({threads} threads)");
        assert_eq!(got[64..128], [64 * 3 + 1000; 64], "wave 1: its lane 0's, in both halves ({threads} threads)");
        if threads == 256 {
            assert_eq!(got[128..192], [7; 64], "wave 2 skips the body");
            assert_eq!(got[192..], [CANARY; 64], "wave 3 ended before the barrier");
        }
    }
}

/// [`culler`]: at the join, a first lane read under an EXEC narrowed with no branch to lanes 8
/// and 9, to 40 and 41 (the upper half) or to none (lane 0's, RDNA 2 ISA) reads the console's
/// first lane on, in every lane of each console wave, though only the console waves that did not
/// end arrive there: past the title's barrier, the join is reached by the same lanes, each once.
#[test]
fn a_first_lane_read_at_the_join_after_the_console_waves_parted_is_the_consoles() {
    for (compare, lane) in [(0x7D84_0A84, 8), (0x7D84_0A94, 40), (0x7D84_0AC0, 0)] {
        let w = culler(&[
            0x3608_00BF, // v_and_b32 v4, 63, v0
            0x2C0A_0881, // v_lshrrev_b32 v5, 1, v4
            compare,     // v_cmp_eq_u32 vcc, 4 (20, 64), v5: lanes 8 and 9 (40 and 41, none)
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            V_READFIRSTLANE_S14_V3,
            0xBEFE_0406, // s_mov_b64 exec, s[6:7]
            0x7E04_020E, // v_mov_b32 v2, s14
        ]);
        for threads in [128, 256] {
            assert_eq!(refusal_in(&w, threads), None, "lane {lane}, {threads} threads");
            let got = run_io(&w, 0, threads, 0);
            if got.is_empty() {
                return;
            }
            for n in 0..threads as usize / 64 {
                let want = if n == 3 { CANARY } else { 3 * (64 * n as u32 + lane) };
                assert_eq!(got[64 * n..64 * n + 64], [want; 64], "lane {lane}, wave {n}, {threads} threads");
            }
        }
    }
}

/// A first lane read inside a branch that EXEC skips when empty, where the console's first lane
/// on is lane 0 (lanes below 40 on), lane 40 (lanes 40 and up, the upper half), or none (the
/// console skips the code): every lane on stores the console's value, the others nothing. A group
/// of one console wave runs in lockstep; groups of two and four are made again without the skip
/// (`lower::idle_skips`): the program used to be refused there.
#[test]
fn a_first_lane_read_behind_a_skip_reads_the_consoles_first_lane_in_either_half() {
    for (compare, first, on) in [
        (vec![0x7D88_08A8], 0, 0..40),           // v_cmp_gt_u32 vcc, 40, v4
        (vec![0x7D82_08A7], 40, 40..64),         // v_cmp_lt_u32 vcc, 39, v4
        (vec![0x7D82_08FF, 0x63], 0, 0..0),      // v_cmp_lt_u32 vcc, 99, v4: none
    ] {
        let body = [V_READFIRSTLANE_S12_V3, V_MOV_V2_S12, V_LSHLREV_V1_2_V0, GLOBAL_STORE_V2_AT_V1[0], GLOBAL_STORE_V2_AT_V1[1]];
        let mut w = vec![0x3608_00BF, V3_THRICE_V0]; // v_and_b32 v4, 63, v0
        w.extend(compare);
        w.extend([0xBE84_246A, skip_execz(body.len() as u32)]); // s_and_saveexec_b64 s[4:5], vcc
        w.extend(body);
        w.push(S_ENDPGM);
        for threads in [64, 128, 256] {
            assert_eq!(refusal_in(&w, threads), None, "first lane {first}, {threads} threads");
            let got = run_io(&w, 0, threads, 0);
            if got.is_empty() {
                return;
            }
            for (i, &x) in got.iter().enumerate() {
                let want = if on.contains(&(i % 64)) { 3 * ((i as u32) / 64 * 64 + first) } else { CANARY };
                assert_eq!(x, want, "thread {i}, first lane {first}, {threads} threads");
            }
        }
    }
}

/// The luminance reductions' serial loop: one thread of the group (`v0` equal to a constant) adds
/// up a first lane read in a loop. EXEC holds at most that lane, so the read runs in that
/// thread's half alone, and reads it, as the console does (`Lower::at_most_one_lane`); the lane
/// may be in the lower half (8), the upper (40, 104) or in none (300). A loop is code a skip
/// over it cannot leave out. Groups of 64 (lockstep), 128 and 256 threads.
#[test]
fn a_first_lane_read_in_a_loop_one_thread_runs_is_that_threads() {
    for k in [8u32, 40, 104, 300] {
        let body = [
            0xBE8E_0380, // s_mov_b32 s14, 0
            0xBE8D_0380, // s_mov_b32 s13, 0
            V_READFIRSTLANE_S12_V3, // loop:
            0x800D_0C0D, // s_add_u32 s13, s13, s12
            0x800E_810E, // s_add_u32 s14, s14, 1
            0xBF06_820E, // s_cmp_eq_u32 s14, 2
            branch_scc0(0xFFFB),
            0x7E04_020D, // v_mov_b32 v2, s13
            V_LSHLREV_V1_2_V0,
            GLOBAL_STORE_V2_AT_V1[0],
            GLOBAL_STORE_V2_AT_V1[1],
        ];
        let mut w = vec![V3_THRICE_V0, 0x7D84_00FF, k]; // v_cmp_eq_u32 vcc, k, v0
        w.extend([0xBE84_246A, skip_execz(body.len() as u32)]); // s_and_saveexec_b64 s[4:5], vcc
        w.extend(body);
        w.push(S_ENDPGM);
        for threads in [64, 128, 256] {
            assert_eq!(refusal_in(&w, threads), None, "lane {k}, {threads} threads");
            let got = run_io(&w, 0, threads, 0);
            if got.is_empty() {
                return;
            }
            for (i, &x) in got.iter().enumerate() {
                let want = if i as u32 == k { 2 * 3 * k } else { CANARY };
                assert_eq!(x, want, "thread {i}, lane {k}, {threads} threads");
            }
        }
    }
}

/// Where the console's first lane is not provably lane 0 nor the only lane on, a first lane read
/// in a branch the console waves take apart stays refused: the culling shape with the body's
/// EXEC narrowed to lanes 40 and 41 (the upper half's) has no exact form yet.
#[test]
fn a_first_lane_read_in_a_branch_the_console_waves_take_apart_under_an_upper_exec_is_refused() {
    let mut w = culler(&[0x7E04_020D]);
    // In the body: s_mov_b64 exec, 0; s_mov_b32 exec_hi, 0x300 before the read, all lanes after.
    let at = w.iter().position(|&x| x == V_READFIRSTLANE_S13_V3).unwrap();
    w.splice(at..at, [0xBEFE_0480, 0xBEFF_03FF, 0x300]);
    w.splice(at + 4..at + 4, [S_MOV_EXEC_ALL]);
    // The branch over the body skips the four words added too.
    let b = w.iter().position(|&x| x == branch_scc0(3)).unwrap();
    w[b] = branch_scc0(7);
    let end = w.iter().position(|&x| x >> 16 == 0xBF85).unwrap();
    w[end] = branch_scc1((w.len() - 1 - (end + 1)) as u32);
    let why = try_translate_wave_with(&w, 5, 0, 128, true, shaders::options(), true).err().expect("refused").to_string();
    assert!(why.contains("first lane read across the two host waves"), "{why}");
}

/// `WaveActiveSum(lane) >> 4` in an `if (lane < 40)` (`lanes` 40, `wave64`) or `lane < 20` (32
/// lanes): the console compiler's whole-wave sum (`s_or_saveexec -1`, DPP, `v_permlanex16`, on 64
/// lanes the lower half added into lane 63 with `v_writelane`), read with `v_readlane_b32 s10`
/// and shifted with `s_lshr_b32 s11, s10, 4` before EXEC is restored. After the `if`, every lane
/// stores `s11`. `inside` comes before the restore.
fn sum_shifted(wave64: bool, inside: &[u32]) -> Vec<u32> {
    let (top, save, or_save) = if wave64 {
        // v_cmp_gt_u32 vcc, 40, v5; s_and_saveexec_b64 s[4:5], vcc; s_or_saveexec_b64 s[8:9], -1
        (0x7D88_0AA8, 0xBE84_246A, 0xBE88_25C1)
    } else {
        // v_cmp_gt_u32 vcc_lo, 20, v5; s_and_saveexec_b32 s4, vcc_lo; s_or_saveexec_b32 s8, -1
        (0x7D88_0A94, 0xBE84_3C6A, 0xBE88_3DC1)
    };
    let mut w = vec![
        // v_and_b32 v5, 63 (31), v0: the lane in its console wave
        if wave64 { 0x360A_00BF } else { 0x360A_009F },
        top,
        save,
        or_save,
        0xD501_0001,
        0x0022_0A80, // v_cndmask_b32_e64 v1, 0, v5, s[8:9]
    ];
    for ctrl in [0xFF00_B101, 0xFF00_4E01, 0xFF01_4101, 0xFF01_4001] {
        w.extend([0x4A02_02FA, ctrl]); // v_add_nc_u32_dpp v1, v1, v1 (quad perms, mirrors)
    }
    w.extend([
        0xD778_0002,
        0x0305_8301, // v_permlanex16_b32 v2, v1, -1, -1
        0x4A02_0501, // v_add_nc_u32 v1, v1, v2
    ]);
    if wave64 {
        w.extend([
            0x7E04_0280, // v_mov_b32 v2, 0
            0xD760_0006,
            0x0001_0101, // v_readlane_b32 s6, v1, 0
            0xD761_0002,
            0x0001_7E06, // v_writelane_b32 v2, s6, 63
            0x4A02_0302, // v_add_nc_u32 v1, v2, v1
            0xD760_000A,
            0x0001_7F01, // v_readlane_b32 s10, v1, 63
        ]);
    } else {
        w.extend([0xD760_000A, 0x0001_3F01]); // v_readlane_b32 s10, v1, 31
    }
    w.push(0x900B_840A); // s_lshr_b32 s11, s10, 4
    w.extend_from_slice(inside);
    if wave64 {
        // s_mov_b64 exec, s[8:9]; s_or_b64 exec, exec, s[4:5]
        w.extend([0xBEFE_0408, 0x88FE_047E]);
    } else {
        // s_mov_b32 exec_lo, s8; s_or_b32 exec_lo, exec_lo, s4
        w.extend([0xBEFE_0308, 0x887E_047E]);
    }
    w.extend([V_LSHLREV_V1_2_V0, 0x7E04_020B]); // v_mov_b32 v2, s11
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    w
}

/// [`sum_shifted`]: on the console every lane stores (0 + 1 + ... + 39) >> 4 = 780 >> 4 = 48,
/// those that were off in the `if` too; each 64-lane wave is split over two 32-lane host waves,
/// whose halves hold 0..31 (496) and 32..39 (284). Two console waves a group, which the fast path
/// translates (lockstep takes 64 lanes at most).
#[test]
fn a_whole_wave_sum_shifted_inside_the_section_reaches_every_lane() {
    let w = sum_shifted(true, &[]);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [48; 128]);
}

/// [`sum_shifted`] of 32-lane waves, two a group: (0 + ... + 19) >> 4 = 190 >> 4 = 11.
#[test]
fn a_whole_wave_sum_of_32_lanes_shifted_inside_the_section_reaches_every_lane() {
    let w = sum_shifted(false, &[]);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let cs = translate_wave(&w, 5, 0, 64, false, shaders::options());
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    assert_eq!(f.get(DST, 64), [11; 64]);
}

/// A store inside the section cannot be replayed on the lanes the host is not running: it is
/// still refused, by name, at the instruction.
#[test]
fn a_store_inside_a_whole_wave_section_is_still_refused() {
    let w = sum_shifted(true, &GLOBAL_STORE_V2_AT_V1);
    // A group that is not whole console waves: no lockstep form takes it.
    let why = refusal_in(&w, 96).expect("refused");
    assert!(why.contains("global_store_dword"), "{why}");
}

/// The head of both programs below: a raw buffer at the flag's address, and lanes 0..39 of each
/// console wave left in EXEC (`v_and_b32 v5, 63, v0; v_cmp_gt_u32 vcc, 40, v5;
/// s_and_saveexec_b64 s[4:5], vcc`).
const UNIFORM_LOAD_HEAD: [u32; 8] = [
    0xBE88_0304, // s_mov_b32 s8, s4 (the flag: a buffer's address below 4 GiB)
    0xBE89_0380, // s_mov_b32 s9, 0 (stride 0)
    0xBE8A_03C1, // s_mov_b32 s10, -1
    0xBE8B_03FF, 0x3001_4FAC, // s_mov_b32 s11, 0x30014fac (raw bounds: the byte count)
    0x360A_00BF, // v_and_b32 v5, 63, v0
    0x7D88_0AA8, // v_cmp_gt_u32 vcc, 40, v5
    0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
];
/// `buffer_load_dword v3, off, s[8:11], 0 offset:1024; s_waitcnt vmcnt(0)`: one dword for every lane.
const UNIFORM_LOAD: [u32; 3] = [0xE030_0400, 0x8002_0300, 0xBF8C_3F70];
/// `v_readfirstlane_b32 s12, v3; v_mov_b32 v2, 5; s_cmp_eq_u32 s12, 0; s_cbranch_scc1 +1;
/// v_add_nc_u32 v2, s12, v2`: 5 plus the dword read, unless it is 0.
const BRANCH_ON_IT: [u32; 5] = [0x7E18_0503, 0x7E04_0285, 0xBF06_800C, 0xBF85_0001, 0x4A04_040C];

fn uniform_load(w: &[u32]) -> Result<victory_shader::emit::HostShader, String> {
    try_translate_wave_with(w, 5, 0, 128, true, shaders::options(), true).map_err(|e| e.to_string())
}

/// A buffer load with no per-lane address (no `offen`, no `idxen`) reads the same dword in every
/// lane, so a first lane read of it, in a branch that lanes 40 and up skip, is each half's own,
/// and so is a branch on it (the title's mesh normal pass reads a header word this way). No
/// memory write runs between the load and the title's barrier, so both halves read the same
/// data. Group of two console waves (lockstep does not take it); assembled with llvm-mc.
#[test]
fn a_first_lane_read_of_a_buffer_load_at_one_address_in_divergent_code_is_the_consoles() {
    let mut w = UNIFORM_LOAD_HEAD.to_vec();
    w.push(skip_execz(12));
    w.extend(UNIFORM_LOAD);
    w.extend(BRANCH_ON_IT);
    w.extend([S_BARRIER, V_LSHLREV_V1_2_V0]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(uniform_load(&w).err(), None);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(1024, &[37u32]); // VA_B + 1024
    let cs = uniform_load(&w).unwrap();
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, VA_B as u32], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 128);
    for wave in [0, 64] {
        assert_eq!(got[wave..wave + 40], [42; 40], "console wave at {wave}: both halves read the dword");
        assert_eq!(got[wave + 40..wave + 64], [CANARY; 24], "console wave at {wave}: lanes that left");
    }
}

/// [`a_first_lane_read_of_a_buffer_load_at_one_address_in_divergent_code_is_the_consoles`] with
/// the store before the barrier: one half might store before the other loads, so the load is
/// not taken as the same in both halves.
#[test]
fn a_first_lane_read_of_a_buffer_load_with_a_store_before_the_barrier_is_refused() {
    let mut w = UNIFORM_LOAD_HEAD.to_vec();
    w.push(skip_execz(12));
    w.extend(UNIFORM_LOAD);
    w.push(V_LSHLREV_V1_2_V0);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.extend(BRANCH_ON_IT);
    w.extend([S_BARRIER, S_ENDPGM]);
    assert_eq!(uniform_load(&w).err(), None);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(1024, &[37u32]); // VA_B + 1024
    let cs = uniform_load(&w).unwrap();
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, VA_B as u32], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 128);
    // The store runs before the program sets `v2`: the register still holds its initial 0 in the
    // lanes that stored; the lanes that left keep the canary.
    for wave in [0, 64] {
        assert_eq!(got[wave..wave + 40], [0; 40], "console wave at {wave}");
        assert_eq!(got[wave + 40..wave + 64], [CANARY; 24], "console wave at {wave}: lanes that left");
    }
}

/// `victory_shader`'s `SECTION_IN_A_LOOP` with a store: a uniform loop of three with a whole-wave
/// section, after which the restored EXEC (the lanes below 40) adds 1 but in the second round.
/// Threads below 40 count 2, the rest 0 (both halves of the first console wave, none of the second). It was refused (a lane-mask join of an untracked mask) before the section's saved
/// register was taken for a copy of EXEC.
fn section_in_a_loop(threads: u32) -> Vec<u32> {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0xBE8E_0380, // s_mov_b32 s14, 0
        0xBF06_810E, // loop: s_cmp_eq_u32 s14, 1
        0xBF85_0005, // s_cbranch_scc1 latch
        0xBE88_25C1, // s_or_saveexec_b64 s[8:9], -1
        0x7E0C_0280, // v_mov_b32 v6, 0 (every lane)
        0xBEFE_0408, // s_mov_b64 exec, s[8:9]
        0xBE89_0385, // s_mov_b32 s9, 5 (data)
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        0x800E_810E, // latch: s_add_u32 s14, s14, 1
        0xBF0A_830E, // s_cmp_lt_u32 s14, 3
        0xBF85_FFF6, // s_cbranch_scc1 loop
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    if threads == 128 {
        assert_eq!(refusal(&w), None);
    }
    run_io(&w, 0, threads, 0)
}

#[test]
fn a_whole_wave_section_in_a_uniform_loop_keeps_the_loops_lanes() {
    for threads in [64, 128] {
        let got = section_in_a_loop(threads);
        if got.is_empty() {
            return;
        }
        for (i, &x) in got.iter().enumerate() {
            assert_eq!(x, if i < 40 { 2 } else { 0 }, "{threads} threads, lane {i}");
        }
    }
}

/// f32 to f16 bits, rounding to nearest even (normal values and zero only).
fn f16_bits(f: f32) -> u32 {
    if f == 0.0 {
        return 0;
    }
    let b = f.to_bits();
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    assert!(exp > 0 && exp < 31, "{f}: not a normal f16");
    let (man, rest) = ((b & 0x7F_FFFF) >> 13, b & 0x1FFF);
    let mut h = (exp as u32) << 10 | man;
    if rest > 0x1000 || rest == 0x1000 && h & 1 == 1 {
        h += 1;
    }
    (b >> 16 & 0x8000) | h
}

fn f16_value(h: u32) -> f32 {
    if h & 0x7FFF == 0 {
        return 0.0;
    }
    let e = (h >> 10 & 0x1F) as i32;
    let v = (1.0 + (h & 0x3FF) as f32 / 1024.0) * 2f32.powi(e - 15);
    if h & 0x8000 != 0 { -v } else { v }
}

/// A whole-wave f16 sum (the section of b22a16a178976e1b's dot products) of `tid * 1.7` over the
/// lanes of each console wave below `active`, the others holding 0, in groups of two console
/// waves (the halves, not lockstep). The console adds pairs of lanes, then pairs of pairs, up to
/// its two 32-lane halves, rounding to f16 at each step, then the halves: every active lane
/// stores that sum, bit for bit (summed once in f32 and rounded once it differs).
fn a_half_sum(active: u32) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
    let mut w = vec![
        0x7E04_A100, // v_cvt_f16_u16_e32 v2, v0
        0x6A04_04FF, 0x0000_3ECD, // v_mul_f16_e32 v2, 0x3ecd, v2
        0x3610_00BF, // v_and_b32 v8, 63, v0
    ];
    if active < 64 {
        w.extend([0x7DA8_1000 | 0x00FF, active]); // v_cmpx_gt_u32 active, v8
    }
    w.extend([
        0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
        0xD501_0001, 0x0012_0480, // v_cndmask_b32_e64 v1, 0, v2, s[4:5]
        0x6402_02E9, 0xDE54_C101, // v_add_f16_dpp v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
        0x6402_02E9, 0x9360_1201, // v_add_f16_dpp v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
        0x6402_02E9, 0x0009_2401, // v_add_f16_dpp v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
        0x6402_02FA, 0xFF09_4001, // v_add_f16_dpp v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1
        0xD778_0003, 0x0201_0101, // v_permlanex16_b32 v3, v1, 0, 0
        0x6402_0303, // v_add_f16_e32 v1, v3, v1
        0xD760_0007, 0x0201_4101, // v_readlane_b32 s7, v1, 32
        0x6402_0207, // v_add_f16_e32 v1, s7, v1
        0xD760_0007, 0x0201_0101, // v_readlane_b32 s7, v1, 0
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD51B_0003, 0x0200_0EFF, 0x0000_FFFF, // v_and_b32_e64 v3, 0xffff, s7
        0x3408_0082, // v_lshlrev_b32_e32 v4, 2, v0
        0xDC70_8000, 0x0002_0304, // global_store_dword v4, v3, s[2:3]
        0xBF81_0000, // s_endpgm
    ]);
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return None;
    }
    let k = f16_value(0x3ECD);
    let mut singles = Vec::new();
    let want: Vec<u32> = (0..2u32)
        .map(|wave| {
            let mut v: Vec<u32> = (0..64)
                .map(|l| if l < active { f16_bits((64 * wave + l) as f32 * k) } else { 0 })
                .collect();
            let single = f16_bits(v.iter().map(|&h| f16_value(h)).sum());
            while v.len() > 1 {
                v = v.chunks(2).map(|p| f16_bits(f16_value(p[0]) + f16_value(p[1]))).collect();
            }
            singles.push(single);
            v[0]
        })
        .collect();
    Some((got, want, singles))
}

#[test]
fn a_16_bit_wave_sum_across_the_halves_rounds_as_the_console() {
    let mut told = false;
    for active in [64, 50] {
        let Some((got, want, singles)) = a_half_sum(active) else { return };
        told |= want != singles;
        for (i, &x) in got.iter().enumerate() {
            if (i as u32 % 64) < active {
                assert_eq!(x, want[i / 64], "{active} active, lane {i}: {x:#x} for {:#x}", want[i / 64]);
            }
        }
    }
    assert!(told, "the test should tell the console's order from one rounding");
}

// ---- Expectations the oracle corrects (`victory-gfx10-interp`; FINDINGS in its notes) ----
//
// The two tests above assert per-lane paths a console wave does not take. These assert what the
// hardware computes; they fail with today's translation, so they are ignored until it changes.

/// `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes` as the console runs
/// it: a wave has one program counter, and `s_branch` (SOPP) jumps for the whole wave whatever
/// EXEC holds (RDNA2 ISA, S_BRANCH: "PC = PC + signext(SIMM16 * 4) + 4"), so the block for lanes
/// 40..63 never runs: `s[8:9]` stays -1 and every lane stores 1.
#[test]
#[ignore = "oracle finding: the translation follows per-lane paths a scalar branch does not take"]
fn oracle_a_scalar_branch_jumps_for_the_whole_wave() {
    let w = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x8A86_7E04, // s_andn2_b64 s[6:7], s[4:5], exec
        skip_execz(2),
        0xBE88_04C1, // s_mov_b64 s[8:9], -1
        0xBF82_0003, // s_branch to the join
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0404, // join: s_mov_b64 exec, s[4:5]
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xDC70_8000, 0x0002_0201, // global_store_dword v1, v2, s[2:3]
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got, [1; 64]);
}

/// `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed` as the console
/// runs it: a compare into an SGPR writes the whole mask, 0 for the lanes EXEC leaves out (RDNA2
/// ISA, VOPC; LLVM drops an `s_and` of a compare's result with EXEC on that ground), so the
/// else's compare clears the then part's bits 0..9: only lanes 40..49 store 1.
#[test]
#[ignore = "oracle finding: the translation keeps a compare's mask bits of lanes EXEC leaves out"]
fn oracle_a_compare_clears_the_mask_bits_of_inactive_lanes() {
    let w = [
        0xD4C4_0008, 0x0202_00B2, // v_cmp_gt_u32 s[8:9], 50, v0
        0x7D88_00BC, // v_cmp_gt_u32 vcc, 60, v0
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(3),
        0xF404_0201, 0xFA00_0000, // s_load_dwordx2 s[8:9], s[2:3], 0
        S_WAITCNT_LGKM,
        0xBEFE_0404, // first join: s_mov_b64 exec, s[4:5]
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        skip_execz(2),
        0xD4C4_0008, 0x0202_008A, // then: v_cmp_gt_u32 s[8:9], 10, v0
        0x8AFE_7E06, // s_andn2_b64 exec, s[6:7], exec
        skip_execz(2),
        0xD4C4_0008, 0x0202_00B2, // else: v_cmp_gt_u32 s[8:9], 50, v0
        0xBEFE_0406, // end: s_mov_b64 exec, s[6:7]
        0x8788_7E08, // s_and_b64 s[8:9], s[8:9], exec
        0xD501_0002, 0x0021_0280, // v_cndmask_b32 v2, 0, 1, s[8:9]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    let got = run(&w, 0, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [0; 40]);
    assert_eq!(got[40..50], [1; 10]);
    assert_eq!(got[50..], [0; 14]);
}

/// A wave count (`s_bcnt1` of a compare) in a loop of three rounds on a scalar counter, after the
/// threads from 100 on left for the end, in groups of two console waves (eae3498e6553afa8's tile
/// classification: 25 rounds of per-wave counts). The group runs the loop together, so its
/// exchanges between the halves take group barriers there; was refused ("a cross-lane operation
/// between host waves in divergent code"). Each thread adds its console wave's count of the
/// threads below 100 with bit `k` of their id set, `k` = 0, 1, 2: 96 in the first console wave,
/// 18 + 18 + 16 in the second.
#[test]
fn a_wave_count_in_a_loop_the_group_runs_together() {
    let w = [
        0x7D88_00FF, 100, // v_cmp_gt_u32 vcc, 100, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000E, // s_cbranch_execz to the end
        0xBE85_0380, // s_mov_b32 s5, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x2C08_0005, // loop: v_lshrrev_b32 v4, s5, v0
        0x3608_0881, // v_and_b32 v4, 1, v4
        0xD4C5_0000, 0x0202_0880, // v_cmp_ne_u32 s[0:1], 0, v4
        0xBE80_1000, // s_bcnt1_i32_b64 s0, s[0:1]
        0x4A06_0600, // v_add_nc_u32 v3, s0, v3
        0x8105_8105, // s_add_i32 s5, s5, 1
        0xBF06_8305, // s_cmp_eq_u32 s5, 3
        0xBF84_FFF7, // s_cbranch_scc0 loop
        V_LSHLREV_V1_2_V0,
        0xDC70_8000, 0x0002_0301, // global_store_dword v1, v3, s[2:3]
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..64], [96; 64]);
    assert_eq!(got[64..100], [52; 36]);
    assert_eq!(got[100..], [CANARY; 28]);
}

/// A first-lane read in a loop that only the group's thread 0 runs (`if (tid == 0) for (i = 3;
/// i != 0; i--) s = readfirstlane(s + tid + i)`, the counting sort's prefix over its buckets,
/// SortRayTiles a1bf269d), in groups of two console waves. The loop counts by scalars alone, so
/// the program computes the same without the skip over it (`idle_skips` with `loops`): every lane
/// then runs it under EXEC and the read is in a loop the group runs together. Thread 0 stores
/// 1 + 3 + 2 + 1 = 7, every other thread 0. Refused before ("a first lane read across the two host
/// waves of a console wave, in divergent code").
#[test]
fn a_first_lane_read_in_a_counted_loop_only_thread_0_runs() {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0x4A06_0004, // v_add_nc_u32 v3, s4, v0 (the flag is 0: the group's thread id)
        0x7D84_0680, // v_cmp_eq_u32 vcc, 0, v3
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        skip_execz(9),
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBE87_0383, // s_mov_b32 s7, 3
        0x4A0A_0006, // v_add_nc_u32 v5, s6, v0
        0x4A0A_0A07, // v_add_nc_u32 v5, s7, v5
        0x7E0C_0505, // v_readfirstlane_b32 s6, v5
        0x8087_8107, // s_sub_u32 s7, s7, 1
        0xBF07_8007, // s_cmp_lg_u32 s7, 0
        0xBF85_FFFA, // s_cbranch_scc1 back to the first v_add
        0x7E04_0206, // v_mov_b32 v2, s6
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, if i == 0 { 7 } else { 0 }, "thread {i}");
    }
}

/// A wave-wide vote in divergent code (`v_cmp vcc; s_bcnt1; s_cbranch_scc0`, the per-tile
/// lighting kernels' "skip if no lane needs it"), in groups of two console waves. Lanes 0..47 of
/// each console wave enter; of those only 40..47 (the upper half) vote yes, so the console runs
/// the body for every entering lane, the lower half's too: they store 7, the rest 0. Each half
/// alone would skip it in the lower half. The halves meet for the vote (`lower::meet`); it was
/// refused ("a cross-lane operation between host waves in divergent code").
#[test]
fn a_wave_vote_in_divergent_code_counts_both_halves() {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0x3606_00BF, // v_and_b32 v3, 63, v0
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0x7DA8_06B0, // v_cmpx_gt_u32 48, v3
        skip_execz(8),
        // A scalar loop of two rounds, so the skip stays (`idle_skips`) and the halves must meet.
        0xBE86_0382, // s_mov_b32 s6, 2
        0x8086_8106, // s_sub_u32 s6, s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_FFFD, // s_cbranch_scc1 back to the s_sub
        0x7D86_06A8, // v_cmp_le_u32 vcc, 40, v3
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        0xBF84_0001, // s_cbranch_scc0 to the end
        0x7E04_0287, // v_mov_b32 v2, 7
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, if i % 64 < 48 { 7 } else { 0 }, "thread {i}");
    }
}

/// A wave vote's `if` inside a loop the group counts by scalars, with the title's barrier in it
/// (ShallowWaterSim:CS_AssembleComputeList's shape), in groups of two console waves. Each of two
/// rounds, the console wave whose thread 40 (upper half) votes yes adds 7 in every lane; the
/// other adds nothing: 14 in threads 0..63, 0 in 64..127. Each half alone would leave the lower
/// half of wave 0 at 0. The loop's blocks depend on its scalar branch alone, so the group runs
/// them together and the vote is exchanged there (`ir::Program::dependent_cycles`, the last
/// retry `emit::in_step_loops`); it was refused ("a cross-lane operation between host waves in
/// divergent code"), and is with `VICTORY_NO_STEP_LOOPS=1`.
#[test]
fn a_wave_vote_in_a_loop_the_group_counts_reaches_both_halves() {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE86_0382, // s_mov_b32 s6, 2
        0x7D84_00A8, // v_cmp_eq_u32 vcc, 40, v0 (the loop)
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        0xBF84_0001, // s_cbranch_scc0 over the add
        0x4A04_0487, // v_add_nc_u32 v2, 7, v2
        0xBF8A_0000, // s_barrier
        0x8086_8106, // s_sub_u32 s6, s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_FFF8, // s_cbranch_scc1 back to the v_cmp
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, if i < 64 { 14 } else { 0 }, "thread {i}");
    }
}

/// A first-lane read under a wave vote's `if`, behind a branch on the group's uniform values
/// (`s4 == 0`; CS_ShadowUnifiedClearRT's shape), in groups of two console waves. Only thread 40
/// (upper half of wave 0) votes yes, so wave 0 runs the body with every lane: the console's
/// first lane is 0 and every lane of wave 0 stores 0 + 1; wave 1 stores 0. The upper half alone
/// would read lane 32. The uniform branch opens no region where the halves meet, so the vote's
/// region inside it is not dropped as nested (`ir::Program::uniform_regions`, the last retry
/// `emit::in_step_loops`). It was refused ("a first lane read across the two host waves of a
/// console wave, in divergent code"), and is with `VICTORY_NO_STEP_LOOPS=1`.
#[test]
fn a_first_lane_read_under_a_vote_behind_a_uniform_branch_is_the_console_waves() {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBF06_8004, // s_cmp_eq_u32 s4, 0
        0xBF84_0006, // s_cbranch_scc0 to the store
        0x7D84_00A8, // v_cmp_eq_u32 vcc, 40, v0
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        0xBF84_0003, // s_cbranch_scc0 to the store
        0x7E00_0500, // v_readfirstlane_b32 s0, v0
        0x7E04_0200, // v_mov_b32 v2, s0
        0x4A04_0481, // v_add_nc_u32 v2, 1, v2
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, if i < 64 { 1 } else { 0 }, "thread {i}");
    }
}

/// A first-lane read in divergent code where both halves have lanes (20..49 of each console
/// wave enter): the console's first lane is 20, in the lower half; the upper half's own would be
/// 32. The halves meet for it (`lower::meet`): every entering lane stores `64w + 20`.
#[test]
fn a_first_lane_read_in_divergent_code_is_the_console_waves() {
    let w = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0x3606_00BF, // v_and_b32 v3, 63, v0
        0x4E08_0694, // v_subrev_nc_u32 v4, 20, v3
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0x7DA8_089E, // v_cmpx_gt_u32 30, v4
        skip_execz(6),
        // A scalar loop of two rounds, so the skip stays (`idle_skips`) and the halves must meet.
        0xBE86_0382, // s_mov_b32 s6, 2
        0x8086_8106, // s_sub_u32 s6, s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_FFFD, // s_cbranch_scc1 back to the s_sub
        0x7E00_0500, // v_readfirstlane_b32 s0, v0
        0x7E04_0200, // v_mov_b32 v2, s0
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        S_ENDPGM,
    ];
    assert_eq!(refusal(&w), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        let l = i as u32 % 64;
        let want = if (20..50).contains(&l) { 64 * (i as u32 / 64) + 20 } else { 0 };
        assert_eq!(x, want, "thread {i}");
    }
}

/// A compaction in groups of two console waves (the fire and decal classifiers'
/// `CS_Compact*Classification`): thread 0 zeroes an LDS counter, then for as many rounds as a
/// dword read by a buffer load at one address says (`v_readfirstlane` of it: the same in every
/// wave of the group), each console wave counts its kept lanes (`s_bcnt1` of a 64-lane mask), its
/// first lane adds the count to the counter (`ds_add_rtn_u32` under `v_cmpx` of `s_ff1 exec`), a
/// title barrier, every lane reads the old count from that first lane (`v_readfirstlane`, in the
/// lower half) and its kept lanes store at the count plus their place among the wave's kept
/// lanes (`v_mbcnt` of the mask). The loop has barriers and exchanges in its body, so the group
/// must run it together: it was refused ("a cross-lane operation between host waves in divergent
/// code") until the first-lane read of the load counts as the group's (`ir::Program::
/// uniform_loads`). Round `r` keeps the threads `t` with `(t + r) & 3 == 0` (16 a console wave)
/// and fills slots `32r..32r + 32` with `t << 8 | r`: each console wave's 16 in thread order, the
/// two waves in either order (the order of their atomic adds, on the console too). Assembled with
/// llvm-mc.
#[test]
fn a_compaction_whose_rounds_a_uniform_load_counts_fills_every_slot_once() {
    let w = [
        0xBE88_0304, // s_mov_b32 s8, s4 (the flag: a raw buffer's address)
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE8A_03C1, // s_mov_b32 s10, -1
        0xBE8B_03FF, 0x3001_4FAC, // s_mov_b32 s11, 0x30014fac
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
        0x7E02_0280, // v_mov_b32 v1, 0
        0xD834_0000, 0x0000_0101, // ds_write_b32 v1, v1
        0xBEFE_0406, // s_mov_b64 exec, s[6:7]
        S_WAITCNT_LGKM,
        S_BARRIER,
        0xE030_0400, 0x8002_0300, // buffer_load_dword v3, off, s[8:11], 0 offset:1024
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0x7E18_0503, // v_readfirstlane_b32 s12, v3
        0xBF06_800C, // s_cmp_eq_u32 s12, 0
        0xBF85_0026, // s_cbranch_scc1 to the end
        0xBE8D_0380, // s_mov_b32 s13, 0
        0x4A08_000D, // loop: v_add_nc_u32 v4, s13, v0
        0x3608_0883, // v_and_b32 v4, 3, v4
        0xD4C2_000E, 0x0202_0880, // v_cmp_eq_u32 s[14:15], 0, v4
        0x878E_7E0E, // s_and_b64 s[14:15], s[14:15], exec
        0xD765_0005, 0x0201_000E, // v_mbcnt_lo_u32_b32 v5, s14, 0
        0xD766_0005, 0x0202_0A0F, // v_mbcnt_hi_u32_b32 v5, s15, v5
        0xBE90_147E, // s_ff1_i32_b64 s16, exec
        0xD765_0006, 0x0201_00C1, // v_mbcnt_lo_u32_b32 v6, -1, 0
        0xD766_0006, 0x0202_0CC1, // v_mbcnt_hi_u32_b32 v6, -1, v6
        0xBE92_047E, // s_mov_b64 s[18:19], exec
        0x7E0E_0280, // v_mov_b32 v7, 0
        0x7D24_0C10, // v_cmpx_eq_i32 s16, v6
        0xBE91_100E, // s_bcnt1_i32_b64 s17, s[14:15]
        0x7E10_0211, // v_mov_b32 v8, s17
        0xD880_0000, 0x0700_0807, // ds_add_rtn_u32 v7, v7, v8
        0xBEFE_0412, // s_mov_b64 exec, s[18:19]
        S_WAITCNT_LGKM,
        S_BARRIER,
        0x7E22_0507, // v_readfirstlane_b32 s17, v7
        0xBE94_240E, // s_and_saveexec_b64 s[20:21], s[14:15]
        skip_execz(6),
        0x4A0A_0A11, // v_add_nc_u32 v5, s17, v5
        0x3402_0A82, // v_lshlrev_b32 v1, 2, v5
        0x3404_0088, // v_lshlrev_b32 v2, 8, v0
        0x3804_040D, // v_or_b32 v2, s13, v2
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0x810D_810D, // s_add_i32 s13, s13, 1
        0xBF06_0C0D, // s_cmp_eq_u32 s13, s12
        0xBF84_FFDB, // s_cbranch_scc0 loop
        S_ENDPGM,
    ];
    let lds = 1 << 15;
    let translate = || try_translate_wave_with(&w, 5, lds, 128, true, shaders::options(), true);
    assert_eq!(translate().err().map(|e| e.to_string()), None);
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    f.put(1024, &[4u32]); // VA_B + 1024: four rounds
    let cs = translate().unwrap();
    let [c, d] = halves(VA_A + 0x4_0000);
    dispatch(&mut t, &cs, &[0, 0, c, d, VA_B as u32], false);
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    let got = f.get(DST, 128);
    for r in 0..4u32 {
        let kept = |wave: u32| -> Vec<u32> {
            (64 * wave..64 * wave + 64).filter(|t| (t + r) & 3 == 0).map(|t| t << 8 | r).collect()
        };
        let slots = &got[32 * r as usize..32 * r as usize + 32];
        let (a, b) = (kept(0), kept(1));
        let either = [a.iter().chain(&b).copied().collect::<Vec<_>>(), b.iter().chain(&a).copied().collect()];
        assert!(either.iter().any(|x| x == slots), "round {r}: {slots:x?}");
    }
}

/// `v_cmpx_ne_u32 0, v3` with v3 the console wave's index in the group (`v0 >> 6`): only the
/// second console wave of a group of two goes on, and both of its halves.
const SECOND_WAVE_ONLY: [u32; 4] = [
    0x2C06_0086, // v_lshrrev_b32 v3, 6, v0
    0x3608_00BF, // v_and_b32 v4, 63, v0 (the console lane)
    0xBE84_047E, // s_mov_b64 s[4:5], exec
    0x7DAA_0680, // v_cmpx_ne_u32 0, v3
];

/// A loop whose rounds a ballot counts, in code only the second console wave of a group of two
/// runs: from s6 = 32, while any lane of the console wave has its lane number at least s6, s6
/// grows by 8. The console's wave counts lanes 32..63 (both halves'), then 40.., 48.., 56..,
/// then none: s6 ends at 72 in every lane, the lower half's too (alone it would stop at 40). A
/// meeting of the halves cannot sit in a loop (`lower::meet`) and the skip over it stays
/// (`idle_skips`: the loop is not counted by scalars), so this was refused; in a group of two
/// console waves lockstep did not take it either. Lockstep one console wave at a time
/// (`lockstep::fits_waves`) runs it, the two halves of a console wave meeting each other alone.
#[test]
fn a_ballot_counted_loop_in_one_console_wave_of_two_runs_in_lockstep() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(SECOND_WAVE_ONLY);
    w.extend([
        skip_execz(6),
        0xBE86_03A0, // s_mov_b32 s6, 32
        0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
        0x8006_8806, // s_add_u32 s6, s6, 8
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        branch_scc1(0xFFFC), // back to the v_cmp
        0x7E04_0206, // v_mov_b32 v2, s6
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert_eq!(refusal_in(&w, 128), None);
    let got = run_io(&w, 0, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        assert_eq!(x, if i >= 64 { 72 } else { 0 }, "thread {i}");
    }
}

/// The loop of [`a_ballot_counted_loop_in_one_console_wave_of_two_runs_in_lockstep`], then every
/// lane of the second console wave adds 1 to an LDS counter and keeps the old value it gets
/// (`ds_add_rtn_u32`, the defrag heap's append slots). The console hands the slots out in lane
/// order, the host in whatever order its two host waves reach the atomic: it was refused for
/// that ("an LDS atomic returning its old value"), but the language orders no threads there, so
/// the 64 lanes must hold 64 different consecutive values, in any order.
#[test]
fn an_lds_atomic_returning_its_old_value_hands_every_lane_of_the_wave_its_own_slot() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(SECOND_WAVE_ONLY);
    w.extend([
        skip_execz(10),
        0xBE86_03A0, // s_mov_b32 s6, 32
        0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
        0x8006_8806, // s_add_u32 s6, s6, 8
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        branch_scc1(0xFFFC), // back to the v_cmp
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7E10_0281, // v_mov_b32 v8, 1
        0xD880_0000, 0x0200_0809, // ds_add_rtn_u32 v2, v9, v8
        S_WAITCNT_LGKM,
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let rsrc2 = 1 << 15;
    assert_eq!(
        try_translate_wave(&w, 5, rsrc2, 128, true, relaxed()).err().map(|e| e.to_string()),
        None
    );
    let got = run_io_with(&w, rsrc2, 128, 0, relaxed());
    if got.is_empty() {
        return;
    }
    let mut slots: Vec<u32> = got[64..].to_vec();
    slots.sort_unstable();
    for pair in slots.windows(2) {
        assert_eq!(pair[1], pair[0] + 1, "slots {slots:?}");
    }
}
fn relaxed() -> victory_shader::emit::Options {
    victory_shader::emit::Options { lds_order_relax: true, ..shaders::options() }
}

/// Without `lds_order_relax` (the default) the same program is refused.
#[test]
fn an_lds_atomic_returning_its_old_value_is_refused_unless_relaxed() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(SECOND_WAVE_ONLY);
    w.extend([
        skip_execz(10),
        0xBE86_03A0, // s_mov_b32 s6, 32
        0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
        0x8006_8806, // s_add_u32 s6, s6, 8
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        branch_scc1(0xFFFC), // back to the v_cmp
        0x7E12_0280, // v_mov_b32 v9, 0
        0x7E10_0281, // v_mov_b32 v8, 1
        0xD880_0000, 0x0200_0809, // ds_add_rtn_u32 v2, v9, v8
        S_WAITCNT_LGKM,
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    let rsrc2 = 1 << 15;
    let why = try_translate_wave(&w, 5, rsrc2, 128, true, shaders::options()).err().map(|e| e.to_string());
    assert!(why.is_some(), "translated without the switch");
}
/// [`a_ballot_counted_loop_in_one_console_wave_of_two_runs_in_lockstep`] whose lanes then share
/// LDS across the halves with no barrier (the console runs its wave in lockstep): lane l writes
/// 72 + l at dword l and reads dword 63 - l, the other half's. Every lane of the second console
/// wave reads 72 + 63 - l; the halves meet around the write (`split_sync`).
#[test]
fn lds_shared_across_the_halves_in_one_console_wave_of_two_runs_in_lockstep() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(SECOND_WAVE_ONLY);
    w.extend([
        skip_execz(14),
        0xBE86_03A0, // s_mov_b32 s6, 32
        0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
        0x8006_8806, // s_add_u32 s6, s6, 8
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        branch_scc1(0xFFFC), // back to the v_cmp
        0x340A_0882, // v_lshlrev_b32 v5, 2, v4
        0x4A0C_0806, // v_add_nc_u32 v6, s6, v4
        0xD834_0000, 0x0000_0605, // ds_write_b32 v5, v6
        0x4C0E_08BF, // v_sub_nc_u32 v7, 63, v4
        0x340E_0E82, // v_lshlrev_b32 v7, 2, v7
        0xD8D8_0000, 0x0200_0007, // ds_read_b32 v2, v7
        S_WAITCNT_LGKM,
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    // 512 bytes of LDS.
    let rsrc2 = 1 << 15;
    assert_eq!(
        try_translate_wave(&w, 5, rsrc2, 128, true, shaders::options()).err().map(|e| e.to_string()),
        None
    );
    let got = run_io(&w, rsrc2, 128, 0);
    if got.is_empty() {
        return;
    }
    for (i, &x) in got.iter().enumerate() {
        let l = i as u32 % 64;
        assert_eq!(x, if i >= 64 { 72 + 63 - l } else { 0 }, "thread {i}");
    }
}

/// [`a_ballot_counted_loop_in_one_console_wave_of_two_runs_in_lockstep`] with a title barrier in
/// the loop: only the second console wave reaches it, so no group barrier can stand for it
/// (`lockstep::wave_split_barrier`): still refused.
#[test]
fn a_barrier_only_one_console_wave_of_two_reaches_stays_refused() {
    let mut w = vec![0x7E04_0280]; // v_mov_b32 v2, 0
    w.extend(SECOND_WAVE_ONLY);
    w.extend([
        skip_execz(7),
        0xBE86_03A0, // s_mov_b32 s6, 32
        0x7D86_0806, // v_cmp_le_u32 vcc, s6, v4
        S_BARRIER,
        0x8006_8806, // s_add_u32 s6, s6, 8
        0xBE80_106A, // s_bcnt1_i32_b64 s0, vcc
        branch_scc1(0xFFFB), // back to the v_cmp
        0x7E04_0206, // v_mov_b32 v2, s6
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        V_LSHLREV_V1_2_V0,
    ]);
    w.extend(GLOBAL_STORE_V2_AT_V1);
    w.push(S_ENDPGM);
    assert!(refusal_in(&w, 128).is_some());
}

/// A loop over the depth slices as the water volumetrics make it: `s6` counts the rounds, and
/// inside each the stores of the lanes below 40 (mask `s[8:9]`) sit behind
/// `s_and_saveexec_b64 s[10:11], s[8:9]; s_cbranch_execz`, the loop's test (`s_cmp_ge_i32 s6, 1`)
/// inside the skipped code. Taken, the skip would leave SCC 0 from the saveexec and loop for ever
/// (`emit::endless_skips`), so in a run that ends it is never taken. The console's lanes 0..39
/// store 0, then 1; the others store nothing. Was refused ("a lane mask read as data": the SCC
/// that reaches the loop's branch from the skip).
#[test]
fn a_skip_taken_only_by_a_loop_that_never_ends_is_left_out() {
    let w = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE88_046A, // s_mov_b64 s[8:9], vcc
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF82_0001, // s_branch over the s_add
        0x8106_8106, // s_add_i32 s6, s6, 1
        0xBE8A_2408, // s_and_saveexec_b64 s[10:11], s[8:9]
        skip_execz(5),
        0xBF03_8106, // s_cmp_ge_i32 s6, 1
        0x7E04_0206, // v_mov_b32 v2, s6
        V_LSHLREV_V1_2_V0,
        GLOBAL_STORE_V2_AT_V1[0],
        GLOBAL_STORE_V2_AT_V1[1],
        0xBEFE_040A, // s_mov_b64 exec, s[10:11]
        branch_scc0(0xFFF6), // back to the s_add
        S_ENDPGM,
    ];
    assert_eq!(refusal_in(&w, 64), None);
    let got = run_io(&w, 0, 64, 0);
    if got.is_empty() {
        return;
    }
    assert_eq!(got[..40], [1; 40]);
    assert_eq!(got[40..], [CANARY; 24]);
}
