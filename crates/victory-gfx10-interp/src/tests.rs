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
        lds_written: &mut Vec::new(),
        lds_undefined: &mut false,
        log: &mut log,
        taint: &mut taint,
        group: [0; 3],
        ps: None,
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

/// A waterfall loop as LLVM writes it: `s_mov_b64 s[22:23], exec; L: v_readfirstlane_b32 s8, v1;
/// v_cmpx_eq_u32 s8, v1; s_andn2_wrexec_b64 s[22:23], s[22:23]; s_cbranch_execnz L`, over four
/// groups of lanes (`v1 = lane & 3`). It must end with the todo mask empty.
#[test]
fn a_waterfall_loop_with_wrexec_ends() {
    let code = [0x3602_0083, 0xBE96_047E, 0x7E10_0501, 0x7DA4_0208, 0xBE96_3A16, 0xBF89_FFFC, 0xBF81_0000];
    let w = run_wave(&code, 40);
    assert_eq!((w.s[22], w.s[23]), (0, 0));
}

// ---- cube and MSAA images ----

use crate::image::{LinearImages, Tsharp};

/// Runs `code` (then `s_endpgm`) in one wave of 64 with the image T# in s[8:15], the S# in s[16:19],
/// the coordinates of lane 0 in v4.. and the texels of `texels` (address, f32 values); returns v0.
fn run_image(code: &[u32], tsharp: [u32; 8], sampler: [u32; 4], coords: &[u32], texels: &[(u64, f32)]) -> u32 {
    run_image_lanes(code, tsharp, sampler, &[coords.to_vec()], texels).v[0][0]
}

/// As [`run_image`] with one lane for each entry of `lanes` (their coordinates in v4..); the wave is returned.
fn run_image_lanes(code: &[u32], tsharp: [u32; 8], sampler: [u32; 4], lanes: &[Vec<u32>], texels: &[(u64, f32)]) -> crate::wave::Wave {
    let mut words = code.to_vec();
    words.push(0xBF81_0000);
    let program = Program::from_words(&words, true).unwrap();
    let mut mem = FlatMemory::new();
    for &(a, v) in texels {
        mem.put(a, &v.to_le_bytes());
    }
    let mut w = crate::wave::Wave::new(64, 16, Mode::CONSOLE, 0);
    w.set_mask_at(crate::wave::EXEC, (1u64 << lanes.len()) - 1);
    w.s[8..16].copy_from_slice(&tsharp);
    w.s[16..20].copy_from_slice(&sampler);
    for (lane, coords) in lanes.iter().enumerate() {
        for (k, c) in coords.iter().enumerate() {
            w.v[4 + k][lane] = *c;
        }
    }
    let mut lds = Vec::new();
    let mut lt = Default::default();
    let mut log = Default::default();
    let mut taint = Default::default();
    let mut images = LinearImages;
    let mut cx = crate::exec::Ctx {
        program: &program,
        mem: &mut mem,
        images: &mut images,
        lds: &mut lds,
        lds_taint: &mut lt,
        lds_written: &mut Vec::new(),
        lds_undefined: &mut false,
        log: &mut log,
        taint: &mut taint,
        group: [0; 3],
        ps: None,
    };
    while w.state == crate::wave::State::Running {
        if crate::exec::step(&mut w, &mut cx).unwrap() == crate::exec::Event::End {
            break;
        }
    }
    w
}

/// R32_FLOAT in the interpreter's (buffer) format numbers.
const R32F: u32 = 22;
/// `image_sample_lz v[0:3], v[4:6], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_CUBE`.
const CUBE_SAMPLE_LZ: [u32; 2] = [0xF09C_0F18, 0x0082_0004];
/// `image_load v[0:3], v[4:6], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE unorm`.
const CUBE_LOAD: [u32; 2] = [0xF000_1F18, 0x0002_0004];
/// `image_load ... dim:SQ_RSRC_IMG_2D_MSAA unorm`: v[4:6] = x, y, fragment.
const MSAA_LOAD: [u32; 2] = [0xF000_1F30, 0x0002_0004];
/// `image_load ... dim:SQ_RSRC_IMG_2D_MSAA_ARRAY unorm`: v[4:7] = x, y, slice, fragment.
const MSAA_ARRAY_LOAD: [u32; 2] = [0xF000_1F38, 0x0002_0004];

/// Cube of `n` texels a face at 0x1000, R32_FLOAT, texel (face, x, y) = 10 * face + 2 * y + x + 1
/// (n = 2), the faces one after the other.
fn cube_texels(n: u32) -> Vec<(u64, f32)> {
    let mut v = Vec::new();
    for f in 0..6u32 {
        for y in 0..n {
            for x in 0..n {
                v.push((0x1000 + 4 * u64::from((f * n + y) * n + x), (10 * f + n * y + x + 1) as f32));
            }
        }
    }
    v
}

/// The face and texel of a direction, worked out by hand from [ISA] (V_CUBEID/SC/TC/MA: the
/// major axis, ties z over y over x; s = sc / |ma| + 0.5 with ma twice the major component) for
/// a cube of 4 texels a face.
#[test]
fn a_cube_direction_picks_its_face_and_texel() {
    use crate::image::cube_tap;
    // cube_tap on an in-range tap is the identity; the directions below go through the same
    // routine from the tap centres one texel off a face (see the seam tests).
    assert_eq!(cube_tap(3, 2, 1, 4), (3, 2, 1));
    // Direction (1, .5, -.25): +X, ma 2, sc = -z = .25 -> s .625 -> texel 2, tc = -y = -.5 -> t .25 -> 1.
    assert_eq!(crate::image::cube_texel_of([1.0, 0.5, -0.25], 4), (0, 2, 1));
    // (-1, .5, -.25): -X, sc = z = -.25 -> .375 -> 1, tc = -y = -.5 -> 1.
    assert_eq!(crate::image::cube_texel_of([-1.0, 0.5, -0.25], 4), (1, 1, 1));
    // (.25, 1, .5): +Y, sc = x -> 2, tc = z = .5 -> .75 -> 3.
    assert_eq!(crate::image::cube_texel_of([0.25, 1.0, 0.5], 4), (2, 2, 3));
    // (.25, -1, .5): -Y, sc = x -> 2, tc = -z = -.5 -> .25 -> 1.
    assert_eq!(crate::image::cube_texel_of([0.25, -1.0, 0.5], 4), (3, 2, 1));
    // (.25, -.5, 1): +Z, sc = x -> 2, tc = -y = .5 -> 3.
    assert_eq!(crate::image::cube_texel_of([0.25, -0.5, 1.0], 4), (4, 2, 3));
    // (.25, -.5, -1): -Z, sc = -x = -.25 -> .375 -> 1, tc = -y = .5 -> 3.
    assert_eq!(crate::image::cube_texel_of([0.25, -0.5, -1.0], 4), (5, 1, 3));
    // Ties: z beats y beats x ((1, 1, 1) is +Z, (1, 1, 0) is +Y, (-1, -1, 1) is +Z, (-1, 1, 0) +Y).
    assert_eq!(crate::image::cube_texel_of([1.0, 1.0, 1.0], 4).0, 4);
    assert_eq!(crate::image::cube_texel_of([1.0, 1.0, 0.0], 4).0, 2);
    assert_eq!(crate::image::cube_texel_of([-1.0, -1.0, 1.0], 4).0, 4);
    assert_eq!(crate::image::cube_texel_of([-1.0, 1.0, 0.0], 4).0, 2);
}

/// Bilinear taps off a face's edge, 4 texels a face. Tap centres are (k + .5) / 4 * 2 - 1.
#[test]
fn a_cube_tap_off_the_edge_reads_the_neighbour_face() {
    use crate::image::cube_tap;
    // +Z (4), i = 4, j = 1: centre (1.25, -.25), direction (1.25, .25, 1): +X, ma 2.5,
    // sc = -z = -1 -> s .1 -> texel 0, tc = -y = -.25 -> t .4 -> 1.
    assert_eq!(cube_tap(4, 4, 1, 4), (0, 0, 1));
    // +X (0), i = -1, j = 2: centre (-1.25, .25), direction (1, -.25, 1.25): +Z, sc = x = 1 -> .9 -> 3, tc = -y = .25 -> .6 -> 2.
    assert_eq!(cube_tap(0, -1, 2, 4), (4, 3, 2));
    // +Y (2), i = 1, j = -1: centre (-.25, -1.25), direction (-.25, 1, -1.25): -Z, sc = -x = .25 -> .6 -> 2, tc = -y = -1 -> .1 -> 0.
    assert_eq!(cube_tap(2, 1, -1, 4), (5, 2, 0));
    // The corner tap of +Z: direction (1.25, -1.25, 1): x and y tie, y wins: -Y, sc = x = 1.25 -> 1.0 -> 4, clamped 3, tc = -z = -1 -> .1 -> 0.
    assert_eq!(cube_tap(4, 4, 4, 4), (3, 3, 0));
}

#[test]
fn a_cube_sample_takes_s_t_and_the_face() {
    let t = Tsharp::encode(crate::image::IMG_CUBE, 0x1000, R32F, 2, 2, 6);
    // Point filter; direction (1, .5, -.25) of a 2-texel cube: +X, s = .625 -> texel 1, t = .25 -> 0;
    // texel (0, 1, 0) = 1 + 1 = 2. The coordinates are (s + 1, t + 1, face): the shader adds 1.5 to sc / |ma|.
    let c = [1.625f32.to_bits(), 1.25f32.to_bits(), 0f32.to_bits()];
    let v = run_image(&CUBE_SAMPLE_LZ, t, [0; 4], &c, &cube_texels(2));
    assert_eq!(f32::from_bits(v), 2.0);
    // Face 5, (.75, .75): texel (1, 1) = 50 + 2 + 1 + 1 = 54.
    let c = [1.75f32.to_bits(), 1.75f32.to_bits(), 5f32.to_bits()];
    let v = run_image(&CUBE_SAMPLE_LZ, t, [0; 4], &c, &cube_texels(2));
    assert_eq!(f32::from_bits(v), 54.0);
}

/// The direction to texel path a shader takes: `v_cube*` over (x, y, z) in v4..v6, `s = sc *
/// rcp(|ma|) + 1.5` (and t), the face from `v_cubeid`, then a point `image_sample_lz` of a cube of 4
/// texels a face where texel (face, x, y) = 100 * face + 4 * y + x. Six axes and eight other
/// directions, against the texels worked out from [ISA] (the face table of `cube_direction`).
#[test]
fn a_direction_through_the_cube_instructions_reads_its_texel() {
    let vop3 = |op: u32, d: u32, a: u32, b: u32, c: u32, abs: u32| [0xD400_0000 | op << 16 | abs << 8 | d, a | b << 9 | c << 18];
    let (x, y, z) = (256 + 4, 256 + 5, 256 + 6);
    let mut code: Vec<u32> = Vec::new();
    code.extend(vop3(0x147, 10, x, y, z, 0)); // v_cubema_f32 v10
    code.extend(vop3(0x146, 11, x, y, z, 0)); // v_cubetc_f32 v11
    code.extend(vop3(0x145, 12, x, y, z, 0)); // v_cubesc_f32 v12
    code.extend(vop3(0x144, 13, x, y, z, 0)); // v_cubeid_f32 v13
    code.extend(vop3(0x1AA, 10, 256 + 10, 0, 0, 1)); // v_rcp_f32 v10, |v10|
    code.extend([0x7E00_0000 | 14 << 17 | 1 << 9 | 255, 0x3FC0_0000]); // v_mov_b32 v14, 1.5
    code.extend(vop3(0x141, 8, 256 + 12, 256 + 10, 256 + 14, 0)); // v_mad_f32 v8, v12, v10, v14
    code.extend(vop3(0x141, 9, 256 + 11, 256 + 10, 256 + 14, 0)); // v_mad_f32 v9, v11, v10, v14
    code.push(0x7E00_0000 | 10 << 17 | 1 << 9 | (256 + 13)); // v_mov_b32 v10, v13
    code.extend([0xF09C_0F18, 0x0082_0008]); // image_sample_lz v[0:3], v[8:10], s[8:15], s[16:19] dim:CUBE
    let texels: Vec<(u64, f32)> = (0..6u32 * 16).map(|i| (0x1000 + 4 * u64::from(i), (100 * (i / 16) + i % 16) as f32)).collect();
    let t = Tsharp::encode(crate::image::IMG_CUBE, 0x1000, R32F, 4, 4, 6);
    let dirs: [[f32; 3]; 14] = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [0.9, 0.3, -0.2], [-0.8, -0.4, 0.3], [0.2, 0.9, 0.4], [-0.3, -0.95, -0.1], [0.3, -0.2, 0.9], [-0.1, 0.4, -0.7],
        [0.7, 0.6, 0.5], [-0.5, 0.6, -0.65],
    ];
    for d in dirs {
        let [dx, dy, dz] = d.map(f64::from);
        // (face, sc, tc, major): ties z over y over x, as V_CUBEID.
        let (face, sc, tc, major) = if dz.abs() >= dx.abs() && dz.abs() >= dy.abs() {
            if dz > 0.0 { (4, dx, -dy, dz) } else { (5, -dx, -dy, -dz) }
        } else if dy.abs() >= dx.abs() {
            if dy > 0.0 { (2, dx, dz, dy) } else { (3, dx, -dz, -dy) }
        } else if dx > 0.0 {
            (0, -dz, -dy, dx)
        } else {
            (1, dz, -dy, -dx)
        };
        let texel = |u: f64| ((u / major * 0.5 + 0.5) * 4.0).floor().clamp(0.0, 3.0) as u32;
        let want = (100 * face + 4 * texel(tc) + texel(sc)) as f32;
        let c = d.map(f32::to_bits);
        let v = run_image(&code, t, [0; 4], &c, &texels);
        assert_eq!(f32::from_bits(v), want, "direction {d:?}");
    }
}
#[test]
fn a_bilinear_cube_sample_at_the_edge_blends_the_neighbour_face() {
    let t = Tsharp::encode(crate::image::IMG_CUBE, 0x1000, R32F, 2, 2, 6);
    let bilinear = [0, 0, 1 << 20, 0];
    // +Z (face 4) at (s, t) = (1, .25): texel space (1.5, 0): taps x = 1 and x = 2 (off the face,
    // cube_tap(4, 2, 0, 2) = (face 0, 0, 0): centre (1.5, -.5), direction (1.5, .5, 1), +X, ma 3,
    // s = -1/3 + .5 -> 0, t = -.5/3 + .5 = .33 -> 0); fy = 0. Texel (4, 1, 0) = 41 + 1 = 42,
    // (0, 0, 0) = 1: the average is 21.5.
    let c = [2f32.to_bits(), 1.25f32.to_bits(), 4f32.to_bits()];
    let v = run_image(&CUBE_SAMPLE_LZ, t, bilinear, &c, &cube_texels(2));
    assert_eq!(f32::from_bits(v), 21.5);
}

#[test]
fn a_cube_load_takes_x_y_and_the_face() {
    let t = Tsharp::encode(crate::image::IMG_CUBE, 0x1000, R32F, 2, 2, 6);
    // (x, y, face) = (1, 0, 3): 30 + 0 + 1 + 1 = 32.
    let v = run_image(&CUBE_LOAD, t, [0; 4], &[1, 0, 3], &cube_texels(2));
    assert_eq!(f32::from_bits(v), 32.0);
    // A face past the six reads 0.
    let v = run_image(&CUBE_LOAD, t, [0; 4], &[1, 0, 6], &cube_texels(2));
    assert_eq!(f32::from_bits(v), 0.0);
}

/// 2x2, 4 samples, R32_FLOAT: sample `s` of texel (x, y) = 100 s + 2 y + x, one plane a sample.
#[test]
fn an_msaa_load_reads_the_fragment() {
    let t = Tsharp::encode_msaa(0x1000, R32F, 2, 2, 1, 4, false);
    assert_eq!(Tsharp::decode(&t).samples, 4);
    let mut texels = Vec::new();
    for s in 0..4u32 {
        for y in 0..2u32 {
            for x in 0..2u32 {
                texels.push((0x1000 + 4 * u64::from((s * 2 + y) * 2 + x), (100 * s + 2 * y + x) as f32));
            }
        }
    }
    // (x, y, fragment) = (1, 1, 2): 200 + 2 + 1.
    let v = run_image(&MSAA_LOAD, t, [0; 4], &[1, 1, 2], &texels);
    assert_eq!(f32::from_bits(v), 203.0);
    // Fragment 4 of 4 samples: out of range, 0.
    let v = run_image(&MSAA_LOAD, t, [0; 4], &[1, 1, 4], &texels);
    assert_eq!(f32::from_bits(v), 0.0);
}

/// 2x2, 2 slices, 2 samples: (sample, slice, y, x) = 1000 s + 100 slice + 10 y + x; the planes of
/// the samples one after the other, each the slices of the array.
#[test]
fn an_msaa_array_load_reads_slice_then_fragment() {
    let t = Tsharp::encode_msaa(0x1000, R32F, 2, 2, 2, 2, true);
    assert_eq!(Tsharp::decode(&t).samples, 2);
    let mut texels = Vec::new();
    for s in 0..2u32 {
        for z in 0..2u32 {
            for y in 0..2u32 {
                for x in 0..2u32 {
                    texels.push((0x1000 + 4 * u64::from(((s * 2 + z) * 2 + y) * 2 + x), (1000 * s + 100 * z + 10 * y + x) as f32));
                }
            }
        }
    }
    // (x, y, slice, fragment) = (1, 0, 1, 1) = 1000 + 100 + 0 + 1.
    let v = run_image(&MSAA_ARRAY_LOAD, t, [0; 4], &[1, 0, 1, 1], &texels);
    assert_eq!(f32::from_bits(v), 1101.0);
}

/// `v_cvt_f16_f32` of 1 + 0.75 ulp(f16): nearest even gives 0x3c01; with `s_round_mode 0xc`
/// (f16/f64 toward zero) 0x3c00.
const CVT_F16_RTZ: &[u32] = &[0xBFA4_000C, 0x7E02_02FF, 0x3F80_1800, 0x7E04_1501, 0x7E0E_0502, 0xBF81_0000];

#[test]
fn an_f16_conversion_follows_the_f16_round_mode() {
    assert_eq!(run_wave(CVT_F16_RTZ, 64).s[7], 0x3C00);
    assert_eq!(run_wave(&CVT_F16_RTZ[1..], 64).s[7], 0x3C01);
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

// ---- mips and levels of detail ----
/// `image_get_lod v[0:1], v[4:5], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D`.
const GET_LOD_2D: [u32; 2] = [0xF180_0308, 0x0082_0004];
/// `image_sample v0, v[4:5], ... dmask:0x1 dim:2D` (implicit derivatives).
const SAMPLE_2D: [u32; 2] = [0xF080_0108, 0x0082_0004];
/// `image_sample_d v0, v[4:9], ... dmask:0x1 dim:2D`: dx (v4 v5), dy (v6 v7), coordinates (v8 v9).
const SAMPLE_D_2D: [u32; 2] = [0xF088_0108, 0x0082_0004];
/// R32_FLOAT 4x4 texels with 3 levels at 0x1000: level 0 all 100, level 1 (2x2) all 10, level 2 (1x1) 1.
fn mip_texels() -> Vec<(u64, f32)> {
    let mut v = Vec::new();
    for (at, n, x) in [(0x1000u64, 16u64, 100.0f32), (0x1040, 4, 10.0), (0x1050, 1, 1.0)] {
        v.extend((0..n).map(|k| (at + 4 * k, x)));
    }
    v
}
fn mip_tsharp() -> [u32; 8] {
    Tsharp::encode_mips(crate::image::IMG_2D, 0x1000, R32F, 4, 4, 1, 3)
}
/// A sampler of point filters, wrapping, levels 0..15.996, mip filter `mip` (0 none, 1 point, 2 linear).
fn lod_sampler(mip: u32) -> [u32; 4] {
    [0, 0xFFF << 12, mip << 26, 0]
}
/// The coordinates of a quad's four lanes (top left, top right, bottom left, bottom right): `u` and
/// `v` grow by `du` and `dv` along x and y.
fn quad(u: f32, v: f32, du: [f32; 2], dv: [f32; 2]) -> Vec<Vec<u32>> {
    (0..4)
        .map(|l| {
            let (x, y) = ((l & 1) as f32, (l >> 1) as f32);
            vec![(u + x * du[0] + y * dv[0]).to_bits(), (v + x * du[1] + y * dv[1]).to_bits()]
        })
        .collect()
}
#[test]
fn get_lod_is_the_log2_of_the_larger_gradient_in_texels() {
    // 16x16 texels, 5 levels. Across x the coordinate moves 0.25 (4 texels) in u; down y 0.125 (2) in v:
    // the larger length is 4, lod 2; both channels (clamped, unclamped) agree.
    let t = Tsharp::encode_mips(crate::image::IMG_2D, 0x1000, R32F, 16, 16, 1, 5);
    let w = run_image_lanes(&GET_LOD_2D, t, lod_sampler(2), &quad(0.5, 0.5, [0.25, 0.0], [0.0, 0.125]), &[]);
    for lane in 0..4 {
        assert_eq!((f32::from_bits(w.v[0][lane]), f32::from_bits(w.v[1][lane])), (2.0, 2.0), "lane {lane}");
    }
    // A diagonal gradient of length sqrt(2) * 4 texels: lod 2.5.
    let w = run_image_lanes(&GET_LOD_2D, t, lod_sampler(2), &quad(0.5, 0.5, [0.25, 0.25], [0.0, 0.0]), &[]);
    assert_eq!(f32::from_bits(w.v[1][0]), 2.5);
    // The sampler's levels clamp the first channel (max 1.5), not the second.
    let s = [0, 384 << 12, 2 << 26, 0];
    let w = run_image_lanes(&GET_LOD_2D, t, s, &quad(0.5, 0.5, [0.25, 0.0], [0.0, 0.125]), &[]);
    assert_eq!((f32::from_bits(w.v[0][0]), f32::from_bits(w.v[1][0])), (1.5, 2.0));
    // Without a mip filter the base level is the only one: clamped to 0.
    let w = run_image_lanes(&GET_LOD_2D, t, lod_sampler(0), &quad(0.5, 0.5, [0.25, 0.0], [0.0, 0.125]), &[]);
    assert_eq!((f32::from_bits(w.v[0][0]), f32::from_bits(w.v[1][0])), (0.0, 2.0));
}
#[test]
fn sample_d_at_two_times_minification_reads_mip_1() {
    // Gradients of 0.5 in u (x) and in v (y) on 4 texels: 2 texels a pixel, lod 1: the level of 10s.
    let g = |dx: [f32; 2], dy: [f32; 2]| {
        vec![dx[0].to_bits(), dx[1].to_bits(), dy[0].to_bits(), dy[1].to_bits(), 0.3f32.to_bits(), 0.3f32.to_bits()]
    };
    let v = |g: Vec<u32>, s: [u32; 4]| f32::from_bits(run_image_lanes(&SAMPLE_D_2D, mip_tsharp(), s, &[g], &mip_texels()).v[0][0]);
    assert_eq!(v(g([0.5, 0.0], [0.0, 0.5]), lod_sampler(1)), 10.0);
    // One texel a pixel: level 0. Four: level 2.
    assert_eq!(v(g([0.25, 0.0], [0.0, 0.25]), lod_sampler(1)), 100.0);
    assert_eq!(v(g([1.0, 0.0], [0.0, 1.0]), lod_sampler(1)), 1.0);
    // Past the last level: the last. Without a mip filter: the base level whatever the gradient.
    assert_eq!(v(g([8.0, 0.0], [0.0, 8.0]), lod_sampler(1)), 1.0);
    assert_eq!(v(g([0.5, 0.0], [0.0, 0.5]), lod_sampler(0)), 100.0);
    // A linear mip filter at lod 1.5 (gradient (0.5, 0.5): 2.83 texels) blends levels 1 and 2.
    assert_eq!(v(g([0.5, 0.5], [0.0, 0.0]), lod_sampler(2)), 5.5);
}
#[test]
fn an_implicit_sample_takes_its_gradients_from_the_quad() {
    // The quad moves 0.5 in u along x and 0.5 in v along y: lod 1 in all four lanes.
    let w = run_image_lanes(&SAMPLE_2D, mip_tsharp(), lod_sampler(1), &quad(0.1, 0.1, [0.5, 0.0], [0.0, 0.5]), &mip_texels());
    for lane in 0..4 {
        assert_eq!(f32::from_bits(w.v[0][lane]), 10.0, "lane {lane}");
    }
    // A texel a pixel: the base level.
    let w = run_image_lanes(&SAMPLE_2D, mip_tsharp(), lod_sampler(1), &quad(0.1, 0.1, [0.25, 0.0], [0.0, 0.25]), &mip_texels());
    assert_eq!(f32::from_bits(w.v[0][3]), 100.0);
}
