//! The interpreter on programs of our own (assembled with LLVM's `llvm-mc -arch=amdgcn
//! -mcpu=gfx1030 -mattr=+wavefrontsize64`), against results worked out by hand.

use crate::{Dispatch, FlatMemory, Limits, Mode, NoImages, Program, Schedule, run};

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// One group of `threads` lanes in waves of 64, `exec` on entry, and the wave's SGPRs after.
fn run_wave(code: &[u32], threads: u32) -> crate::wave::Wave {
    let program = Program::from_words(code, true).unwrap();
    let d = Dispatch {
        program,
        user_sgprs: vec![],
        rsrc2: 0,
        threads: [threads, 1, 1],
        groups: [1, 1, 1],
        thread_limit: None,
        vgprs: 16,
        mode: Mode::CONSOLE,
        lds_bytes: None,
    };
    // The test reads SGPRs: run a copy of the group loop by hand.
    let mut mem = FlatMemory::new();
    let _ = run(&d, &mut mem, &mut NoImages, Schedule::Lockstep, Limits::default(), false).unwrap();
    let mut w = crate::wave::Wave::new(64, 16, Mode::CONSOLE, 0);
    let exec = if threads >= 64 { u64::MAX } else { (1u64 << threads) - 1 };
    w.set_mask_at(crate::wave::EXEC, exec);
    for l in 0..64 {
        w.v[0][l] = l as u32;
    }
    let mut lds = Vec::new();
    let mut lt = Default::default();
    let mut log = Default::default();
    let mut taint = Default::default();
    let mut cx = crate::exec::Ctx {
        program: &d.program,
        mem: &mut mem,
        images: &mut NoImages,
        lds: &mut lds,
        lds_taint: &mut lt,
        log: &mut log,
        taint: &mut taint,
        group: [0; 3],
    };
    while w.state == crate::wave::State::Running {
        if crate::exec::step(&mut w, &mut cx).unwrap() == crate::exec::Event::End {
            break;
        }
    }
    w
}

/// The 64-lane f16 sum of the title's reduction (DPP8 within 8, row_mirror within 16,
/// permlanex16 across the rows of 32, `v_readlane` of lane 32 across the halves): integers,
/// whose f16 sums are exact, so the order does not matter.
const F16_WAVE_SUM: &[u8] = &[
    0x00, 0xa1, 0x02, 0x7e, 0xc1, 0x25, 0x84, 0xbe, 0x01, 0x00, 0x01, 0xd5, 0x80, 0x02, 0x12, 0x00, 0xe9, 0x02, 0x02,
    0x64, 0x01, 0xc1, 0x54, 0xde, 0xe9, 0x02, 0x02, 0x64, 0x01, 0x12, 0x60, 0x93, 0xe9, 0x02, 0x02, 0x64, 0x01, 0x24,
    0x09, 0x00, 0xfa, 0x02, 0x02, 0x64, 0x01, 0x40, 0x09, 0xff, 0x02, 0x00, 0x78, 0xd7, 0x01, 0x01, 0x01, 0x02, 0x02,
    0x03, 0x02, 0x64, 0x07, 0x00, 0x60, 0xd7, 0x01, 0x41, 0x01, 0x02, 0x07, 0x02, 0x02, 0x64, 0x07, 0x00, 0x60, 0xd7,
    0x01, 0x01, 0x01, 0x02, 0x00, 0x00, 0x81, 0xbf,
];

#[test]
fn a_wave_sum_of_halves_reaches_all_64_lanes() {
    let w = run_wave(&words(F16_WAVE_SUM), 64);
    // 0 + 1 + ... + 63 = 2016.
    assert_eq!(crate::float::f16_to_f32(w.s[7]), 2016.0);
}

#[test]
fn a_wave_sum_of_halves_counts_the_lanes_that_were_off_as_zero() {
    let w = run_wave(&words(F16_WAVE_SUM), 40);
    // 0 + ... + 39 = 780: `s_or_saveexec -1` turns every lane on, the select zeroes the others.
    assert_eq!(crate::float::f16_to_f32(w.s[7]), 780.0);
}

/// `v1 = 100 + lane; ds_swizzle_b32 v2, v1 offset:0x041F` (bit masks: xor 1); lanes 0 and 33 of
/// the result read out. The swizzle's source is its ADDR operand (`ds_swizzle_b32 vdst, vaddr`):
/// reading another register (v0, the lane id) gave the title's 2x2 minimum 0 in
/// CS_MinMaxDilate1x1's real inputs where every texel is 1.0.
const SWIZZLE_XOR1: &[u8] = &[
    0xff, 0x00, 0x02, 0x4a, 0x64, 0x00, 0x00, 0x00, 0x1f, 0x04, 0xd4, 0xd8, 0x01, 0x00, 0x00, 0x02, 0x7f, 0xc0, 0x8c,
    0xbf, 0x07, 0x00, 0x60, 0xd7, 0x02, 0x01, 0x01, 0x02, 0x08, 0x00, 0x60, 0xd7, 0x02, 0x43, 0x01, 0x02, 0x00, 0x00,
    0x81, 0xbf,
];

#[test]
fn a_swizzle_reads_its_address_operand() {
    let w = run_wave(&words(SWIZZLE_XOR1), 64);
    assert_eq!((w.s[7], w.s[8]), (101, 132));
}

/// `buffer_atomic_add v1, v2, s[4:7], 0 idxen glc` at index 100 of a 4-record buffer
/// (assembled from the source in the test's comment): out of range, so no write, and the
/// returned value is 0, not the source (0x1234) left in the VGPR.
const ATOMIC_OUT_OF_RANGE: &[u8] = &[
    0xff, 0x03, 0x84, 0xbe, 0x00, 0x00, 0x01, 0x00, 0xff, 0x03, 0x85, 0xbe, 0x00, 0x00, 0x04, 0x00, 0x84, 0x03, 0x86,
    0xbe, 0xff, 0x03, 0x87, 0xbe, 0x00, 0x00, 0x00, 0x10, 0xff, 0x02, 0x02, 0x7e, 0x34, 0x12, 0x00, 0x00, 0xff, 0x02,
    0x04, 0x7e, 0x64, 0x00, 0x00, 0x00, 0x00, 0x60, 0xc8, 0xe0, 0x02, 0x01, 0x01, 0x80, 0x70, 0x3f, 0x8c, 0xbf, 0x01,
    0x05, 0x12, 0x7e, 0x00, 0x00, 0x81, 0xbf,
];

#[test]
fn an_out_of_range_buffer_atomic_with_glc_returns_zero() {
    let w = run_wave(&words(ATOMIC_OUT_OF_RANGE), 64);
    assert_eq!(w.s[9], 0);
}

/// RDNA2's legacy multiply-add is fused. Its opcodes (VOP3 0x140, VOP2 6) are `V_FMA_LEGACY_F32`
/// and `V_FMAC_LEGACY_F32` in AMD's RDNA2 ISA XML (and in `llvm-mc -mcpu=gfx1030`); the unfused
/// `v_mad_legacy_f32` and `v_mac_legacy_f32` are GFX10.1's names for them. Assembled with
/// `llvm-mc -arch=amdgcn -mcpu=gfx1030 -mattr=+wavefrontsize64`:
///   v1 = 1 + 2^-23, v2 = 1 - 2^-23, v3 = -1; v4 = fma_legacy(v1, v2, v3); v5 = -1;
///   v_fmac_legacy_f32 v5, v1, v2; v7 = 0, v8 = +inf, v9 = 1, v11 = -0;
///   v10 = fma_legacy(v7, v8, v9); v12 = fma_legacy(v7, v9, v11); v13 = mul_legacy(v7, v8).
const LEGACY_FMA: &[u8] = &[
    0xff, 0x02, 0x02, 0x7e, 0x01, 0x00, 0x80, 0x3f, 0xff, 0x02, 0x04, 0x7e, 0xfe, 0xff, 0x7f, 0x3f, 0xf3, 0x02, 0x06,
    0x7e, 0x04, 0x00, 0x40, 0xd5, 0x01, 0x05, 0x0e, 0x04, 0xf3, 0x02, 0x0a, 0x7e, 0x01, 0x05, 0x0a, 0x0c, 0x80, 0x02,
    0x0e, 0x7e, 0xff, 0x02, 0x10, 0x7e, 0x00, 0x00, 0x80, 0x7f, 0xf2, 0x02, 0x12, 0x7e, 0x0a, 0x00, 0x40, 0xd5, 0x07,
    0x11, 0x26, 0x04, 0xff, 0x02, 0x16, 0x7e, 0x00, 0x00, 0x00, 0x80, 0x0c, 0x00, 0x40, 0xd5, 0x07, 0x13, 0x2e, 0x04,
    0x07, 0x11, 0x1a, 0x0e, 0x00, 0x00, 0x81, 0xbf,
];

#[test]
fn the_legacy_multiply_add_is_fused() {
    let w = run_wave(&words(LEGACY_FMA), 64);
    // (1 + 2^-23)(1 - 2^-23) - 1 = -2^-46 exactly: one rounding keeps it, a rounded product
    // (1.0) would give 0.
    assert_eq!(w.v[4][0], 0xa880_0000, "v_fma_legacy_f32");
    assert_eq!(w.v[5][0], 0xa880_0000, "v_fmac_legacy_f32");
    // A zero factor gives a +0 product against infinity, and `+0 + c` with a -0 addend is +0.
    assert_eq!(w.v[10][0], 0x3f80_0000);
    assert_eq!(w.v[12][0], 0);
    assert_eq!(w.v[13][0], 0);
}
