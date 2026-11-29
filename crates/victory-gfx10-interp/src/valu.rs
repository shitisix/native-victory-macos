//! VOP1, VOP2, VOPC, VOP3 and VOP3P: per-lane arithmetic, lane masks, and the cross-lane
//! operations (`v_readlane`, `v_readfirstlane`, `v_writelane`, `v_permlane*`, DPP).
//!
//! Lanes outside EXEC keep their VGPRs ([ISA] 3.3, "EXEC"); compares write 0 for them.
//! 16-bit results go to the low half (or the high half with op_sel bit 3 or an SDWA word
//! select) and keep the other half on GFX10 ([LLVM] `GCNSubtarget::zeroesHigh16BitsOfDest`:
//! from GFX10 on, 16-bit VALU results preserve the high bits; the translator agrees,
//! `lower.rs` `write_half`).

use crate::exec::{Ctx, Decoded, Event, Stop};
use crate::float::{self, Mode, fl, rd, rd16, rd64, wr, wr64};
use crate::wave::{EXEC, Ty, Wave};
use victory_shader::gfx10::{Dpp, Operand, Valu};

/// Operations whose hardware result is within an error bound, not exact ([ISA]: the
/// transcendental unit; the cube and trig helpers are exact): results derived from them are
/// compared with a tolerance.
pub fn approximate(name: &str) -> bool {
    let op = name.strip_prefix("v_").unwrap_or(name);
    ["rcp_", "rsq_", "sqrt_", "exp_", "log_", "sin_", "cos_", "rcp_iflag_"].iter().any(|p| op.starts_with(p))
        && !op.starts_with("exp_legacy")
        || op.starts_with("log_legacy")
        || op.starts_with("rcp_legacy")
        || op.starts_with("rsq_legacy")
}

fn ty_of(token: &str) -> Ty {
    match token {
        "f32" => Ty::F32,
        "f16" => Ty::F16,
        "f64" => Ty::F64,
        "b64" | "u64" => Ty::B64,
        "i64" => Ty::I64,
        "b16" | "u16" | "i16" => Ty::B16,
        _ => Ty::B32,
    }
}

/// (source types, destination type) of a VALU opcode.
pub fn types(name: &str) -> ([Ty; 3], Ty) {
    use Ty::*;
    let t: Vec<&str> = name.split('_').collect();
    let last = ty_of(t.last().copied().unwrap_or(""));
    match name {
        "v_cndmask_b32" => ([F32, F32, B64], B32),
        "v_ldexp_f32" | "v_ldexp_f64" => ([last, B32, B32], last),
        "v_ldexp_f16" => ([F16, B16, B32], F16),
        "v_cmp_class_f32" | "v_cmpx_class_f32" => ([F32, B32, B32], B32),
        "v_cmp_class_f16" | "v_cmpx_class_f16" => ([F16, B16, B32], B32),
        "v_cmp_class_f64" | "v_cmpx_class_f64" => ([F64, B32, B32], B32),
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => ([B32, B64, B32], B64),
        "v_mad_u64_u32" | "v_mad_i64_i32" => ([B32, B32, B64], B64),
        "v_trig_preop_f64" => ([F64, B32, B32], F64),
        "v_cvt_pk_u8_f32" => ([F32, B32, B32], B32),
        "v_cvt_pkrtz_f16_f32" | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => ([F32, F32, B32], B32),
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" | "v_pack_b32_f16" => ([F16, F16, B32], B32),
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => ([B32, B32, B32], B32),
        "v_frexp_exp_i32_f32" | "v_frexp_mant_f32" => ([F32; 3], B32),
        "v_frexp_exp_i32_f64" => ([F64; 3], B32),
        "v_frexp_exp_i16_f16" => ([F16; 3], B16),
        "v_mul_legacy_f32" | "v_fmac_legacy_f32" | "v_fma_legacy_f32" => {
            ([F32; 3], F32)
        }
        "v_sad_u8" | "v_sad_hi_u8" | "v_sad_u16" | "v_sad_u32" | "v_msad_u8" | "v_lerp_u8" => ([B32; 3], B32),
        _ if t.len() >= 4 && t[1] == "cvt" => {
            let dst = ty_of(t[t.len() - 2]);
            ([last; 3], if dst == B16 && t[t.len() - 2] != "f16" { B32 } else { dst })
        }
        _ if t[1] == "cmp" || t[1] == "cmpx" => ([last, last, B32], B32),
        _ if name.starts_with("v_mbcnt") || name.contains("_u24") || name.contains("_i24") => ([B32; 3], B32),
        _ => ([last; 3], last),
    }
}

/// What one lane computes.
#[derive(Debug, Clone, Copy, Default)]
struct R {
    val: u64,
    carry: bool,
}

fn sat(x: i64, lo: i64, hi: i64) -> u64 {
    x.clamp(lo, hi) as u64
}

fn bfe(a: u32, off: u32, width: u32, signed: bool) -> u32 {
    let (off, w) = (off & 31, width & 31);
    if w == 0 {
        return 0;
    }
    // [ISA] V_BFE: offset and width read from their low five bits; [SEM] `bfe`.
    let shifted = if signed { ((a as i32) >> off) as u32 } else { a >> off };
    let field = if w == 32 { shifted } else { shifted & ((1u32 << w) - 1) };
    if signed && w < 32 && field >> (w - 1) & 1 != 0 { field | !((1u32 << w) - 1) } else { field }
}

fn sext24(x: u32) -> i64 {
    i64::from((x << 8) as i32 >> 8)
}

/// `v_perm_b32`: each result byte picked from the eight bytes of {src0, src1} or a constant
/// ([ISA] V_PERM_B32).
fn perm(s0: u32, s1: u32, sel: u32) -> u32 {
    let bytes = (u64::from(s0) << 32 | u64::from(s1)).to_le_bytes();
    let mut r = 0u32;
    for k in 0..4 {
        let s = (sel >> (8 * k)) & 0xFF;
        let b: u32 = match s {
            0..=7 => u32::from(bytes[s as usize]),
            8 => if bytes[1] & 0x80 != 0 { 0xFF } else { 0 },
            9 => if bytes[3] & 0x80 != 0 { 0xFF } else { 0 },
            10 => if bytes[5] & 0x80 != 0 { 0xFF } else { 0 },
            11 => if bytes[7] & 0x80 != 0 { 0xFF } else { 0 },
            12 => 0,
            _ => 0xFF,
        };
        r |= b << (8 * k);
    }
    r
}

/// The value of one lane: `s` are the sources after selection and modifiers, as the source
/// types say (f16 and 16-bit integers in the low 16 bits).
fn lane_op(name: &str, m: Mode, s: [u64; 3], lane: usize, carry_in: bool, clamp: bool) -> Result<R, String> {
    // f64 arithmetic is computed to nearest even only.
    if m.round16_64() != 0
        && name.ends_with("f64")
        && ["add", "mul", "fma", "ldexp", "rcp", "rsq", "sqrt", "div"].iter().any(|op| name.starts_with(&format!("v_{op}")))
    {
        return Err(format!("{name} under a non-default f64 rounding mode"));
    }
    let a = s[0] as u32;
    let b = s[1] as u32;
    let c = s[2] as u32;
    let f = |x: u32| rd(m, x);
    let w = |r: f32| u64::from(wr(m, r));
    let h = |x: u32| rd16(m, x);
    let wh = |r: f64| u64::from(float::f64_to_f16_mode(m, r, false));
    let d = |x: u64| rd64(m, x);
    let wd = |r: f64| wr64(m, r);
    let v = |x: u32| R { val: u64::from(x), carry: false };
    let r = |x: u64| R { val: x, carry: false };
    // Unsigned saturation for `clamp` on integer adds ([ISA] VOP3 CLAMP: "integer
    // operations saturate").
    let addu = |x: u64, bits: u32| {
        let max = (1u64 << bits) - 1;
        if clamp { x.min(max) } else { x & max }
    };
    Ok(match name {
        "v_mov_b32" | "v_mov_fed_b32" => v(a),
        "v_cndmask_b32" => unreachable!(),
        // ---- f32 arithmetic ----
        "v_add_f32" => r(w(f(a) + f(b))),
        "v_sub_f32" => r(w(f(a) - f(b))),
        "v_subrev_f32" => r(w(f(b) - f(a))),
        "v_mul_f32" => r(w(f(a) * f(b))),
        // DX9's multiply: a zero operand gives +0 against anything ([ISA] V_MUL_LEGACY_F32;
        // [SEM] `mul_legacy`).
        "v_mul_legacy_f32" => {
            let (x, y) = (float::ftz(m, a), float::ftz(m, b));
            if x & 0x7FFF_FFFF == 0 || y & 0x7FFF_FFFF == 0 { r(0) } else { r(w(fl(x) * fl(y))) }
        }
        "v_fma_f32" | "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" => r(w(f(a).mul_add(f(b), f(c)))),
        // `v_mad_f32` and `v_mac_f32`: the product rounded and flushed before the add
        // ([ISA] V_MAD_F32 is not fused; [SEM] `mad`).
        "v_mad_f32" | "v_mac_f32" | "v_madak_f32" | "v_madmk_f32" => {
            let p = wr(m, f(a) * f(b));
            r(w(fl(p) + f(c)))
        }
        // RDNA2's legacy multiply-add is fused: opcodes 0x140 and VOP2 6 are `V_FMA_LEGACY_F32` and
        // `V_FMAC_LEGACY_F32` there ([ISA] RDNA2 XML; GFX10.1's unfused `v_mad_legacy_f32` and
        // `v_mac_legacy_f32` are not in it). The zero-factor rule: a zero factor gives +0 + c.
        "v_fma_legacy_f32" | "v_fmac_legacy_f32" => {
            let (x, y) = (float::ftz(m, a), float::ftz(m, b));
            if x & 0x7FFF_FFFF == 0 || y & 0x7FFF_FFFF == 0 { r(w(0.0 + f(c))) } else { r(w(fl(x).mul_add(fl(y), f(c)))) }
        }
        "v_min_f32" => v(float::min_max32(m, false, a, b)),
        "v_max_f32" => v(float::min_max32(m, true, a, b)),
        "v_min3_f32" => v(float::min_max32(m, false, float::min_max32(m, false, a, b), c)),
        "v_max3_f32" => v(float::min_max32(m, true, float::min_max32(m, true, a, b), c)),
        "v_med3_f32" => v(float::med3_32(m, a, b, c)),
        "v_ldexp_f32" => v(float::ldexp32(m, a, b as i32)),
        "v_fract_f32" => v(float::fract32(m, a)),
        "v_trunc_f32" | "v_ceil_f32" | "v_floor_f32" | "v_rndne_f32" => v(float::round32(m, &name[2..name.len() - 4], a)),
        "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" => {
            v(float::transcendental32(m, &name[2..name.len() - 4], a))
        }
        "v_sin_f32" => v(float::turns(m, a, false)),
        "v_cos_f32" => v(float::turns(m, a, true)),
        "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
            r(w(float::cube(&name[2..name.len() - 4], f(a), f(b), f(c))))
        }
        "v_frexp_mant_f32" => {
            let x = float::ftz(m, a);
            if float::nan32(x) || x & 0x7FFF_FFFF == 0x7F80_0000 || x & 0x7FFF_FFFF == 0 {
                v(x)
            } else {
                let fx = f64::from(fl(x));
                let e = fx.abs().log2().floor() as i32 + 1;
                let mut mant = fx / 2f64.powi(e);
                if mant.abs() >= 1.0 {
                    mant /= 2.0;
                }
                r(w(mant as f32))
            }
        }
        "v_frexp_exp_i32_f32" => {
            let x = float::ftz(m, a);
            if float::nan32(x) || x & 0x7FFF_FFFF == 0x7F80_0000 || x & 0x7FFF_FFFF == 0 {
                v(0)
            } else {
                let mut e = (f64::from(fl(x)).abs().log2().floor() as i32) + 1;
                if f64::from(fl(x)).abs() / 2f64.powi(e) >= 1.0 {
                    e += 1;
                }
                v(e as u32)
            }
        }
        "v_cvt_pkrtz_f16_f32" => {
            let lo = float::f64_to_f16_mode(m, f64::from(f(a)), true);
            let hi = float::f64_to_f16_mode(m, f64::from(f(b)), true);
            v(hi << 16 | lo)
        }
        "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let signed = name.contains("i16");
            let one = |x: u32| {
                let x = f64::from(f(x));
                if x.is_nan() {
                    return 0;
                }
                if signed {
                    ((x.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i32 as u32) & 0xFFFF
                } else {
                    (x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u32
                }
            };
            v(one(b) << 16 | one(a))
        }
        "v_cvt_pk_u8_f32" => {
            let byte = (b & 3) * 8;
            let x = float::f_to_u32(f64::from(f(a)).round_ties_even()).min(255);
            v(c & !(0xFF << byte) | x << byte)
        }
        "v_cvt_pk_u16_u32" => v(b.min(0xFFFF) << 16 | a.min(0xFFFF)),
        "v_cvt_pk_i16_i32" => {
            let one = |x: u32| ((x as i32).clamp(-32768, 32767) as u32) & 0xFFFF;
            v(one(b) << 16 | one(a))
        }
        "v_pack_b32_f16" => v((b & 0xFFFF) << 16 | a & 0xFFFF),
        // ---- conversions ----
        "v_cvt_f32_i32" => r(w(a as i32 as f32)),
        "v_cvt_f32_u32" => r(w(a as f32)),
        "v_cvt_u32_f32" => v(float::f_to_u32(f64::from(f(a)))),
        "v_cvt_i32_f32" => v(float::f_to_i32(f64::from(f(a)))),
        "v_cvt_rpi_i32_f32" => v(float::f_to_i32_floor(float::ftz(m, a), f64::from(f(a)), true)),
        "v_cvt_flr_i32_f32" => v(float::f_to_i32_floor(float::ftz(m, a), f64::from(f(a)), false)),
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let k = u32::from(name.as_bytes()[name.len() - 1] - b'0');
            r(w((a >> (8 * k) & 0xFF) as f32))
        }
        "v_cvt_f16_f32" => wh(f64::from(f(a))).pipe(r),
        "v_cvt_f32_f16" => r(w(h(a) as f32)),
        "v_cvt_f16_u16" => wh(f64::from(a & 0xFFFF)).pipe(r),
        "v_cvt_f16_i16" => wh(f64::from(a as u16 as i16)).pipe(r),
        "v_cvt_u16_f16" => v(float::f_to_u32(h(a)).min(0xFFFF)),
        "v_cvt_i16_f16" => v(((float::f_to_i32(h(a)) as i32).clamp(-32768, 32767) as u32) & 0xFFFF),
        "v_cvt_f64_f32" => r(wd(f64::from(f(a)))),
        "v_cvt_f64_i32" => r(wd(f64::from(a as i32))),
        "v_cvt_f64_u32" => r(wd(f64::from(a))),
        "v_cvt_i32_f64" => v(float::f_to_i32(d(s[0]))),
        "v_cvt_u32_f64" => v(float::f_to_u32(d(s[0]))),
        // Nearest, ties to even; NaN quiet with the sign and the payload's top ([ISA]
        // V_CVT_F32_F64; the repo's `a_double_converts_to_the_nearest_float` GPU test).
        "v_cvt_f32_f64" => {
            let x = float::ftz64(m, s[0]);
            if float::nan64(x) {
                v((x >> 32) as u32 & 0x8000_0000 | 0x7FC0_0000 | ((x >> 29) as u32 & 0x003F_FFFF))
            } else {
                r(w(f64::from_bits(x) as f32))
            }
        }
        // ---- f16 arithmetic: exact in f64, rounded once ----
        "v_add_f16" => wh(h(a) + h(b)).pipe(r),
        "v_sub_f16" => wh(h(a) - h(b)).pipe(r),
        "v_subrev_f16" => wh(h(b) - h(a)).pipe(r),
        "v_mul_f16" => wh(h(a) * h(b)).pipe(r),
        "v_fma_f16" | "v_fmac_f16" | "v_fmaak_f16" | "v_fmamk_f16" => wh(h(a).mul_add(h(b), h(c))).pipe(r),
        "v_mad_f16" | "v_mac_f16" | "v_madak_f16" | "v_madmk_f16" => {
            let p = float::f64_to_f16_mode(m, h(a) * h(b), false);
            wh(f64::from(float::f16_to_f32(p)) + h(c)).pipe(r)
        }
        "v_min_f16" => v(float::min_max16(m, false, a, b)),
        "v_max_f16" => v(float::min_max16(m, true, a, b)),
        "v_min3_f16" => v(float::min_max16(m, false, float::min_max16(m, false, a, b), c)),
        "v_max3_f16" => v(float::min_max16(m, true, float::min_max16(m, true, a, b), c)),
        "v_med3_f16" => v(float::med3_16(m, a, b, c)),
        "v_ldexp_f16" => wh(h(a) * 2f64.powi(i32::from(b as u16 as i16))).pipe(r),
        "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_log_f16" | "v_exp_f16" => {
            v(float::transcendental16(m, &name[2..name.len() - 4], a))
        }
        "v_sin_f16" | "v_cos_f16" => {
            let x = float::f16_to_f32(float::ftz16(m, a));
            let t = float::turns(Mode(m.0 | 0x30), x.to_bits(), name == "v_cos_f16");
            wh(f64::from(fl(t))).pipe(r)
        }
        "v_trunc_f16" | "v_ceil_f16" | "v_floor_f16" | "v_rndne_f16" => {
            let x = float::ftz16(m, a);
            if float::nan16(x) {
                v(x)
            } else {
                let fx = h(x);
                let y = match &name[2..name.len() - 4] {
                    "trunc" => fx.trunc(),
                    "ceil" => fx.ceil(),
                    "floor" => fx.floor(),
                    _ => fx.round_ties_even(),
                };
                wh(y).pipe(r)
            }
        }
        "v_fract_f16" => {
            let x = float::ftz16(m, a);
            if float::nan16(x) {
                v(x)
            } else if x & 0x7FFF == 0x7C00 {
                v(0xFE00)
            } else {
                let fx = h(x);
                let y = float::f64_to_f16_mode(m, fx - fx.floor(), false);
                v(if float::f16_to_f32(y) >= 1.0 { 0x3BFF } else { y })
            }
        }
        // ---- f64 ----
        "v_add_f64" => r(wd(d(s[0]) + d(s[1]))),
        "v_mul_f64" => r(wd(d(s[0]) * d(s[1]))),
        "v_fma_f64" => r(wd(d(s[0]).mul_add(d(s[1]), d(s[2])))),
        "v_min_f64" => r(float::min_max64(m, false, s[0], s[1])),
        "v_max_f64" => r(float::min_max64(m, true, s[0], s[1])),
        "v_ldexp_f64" => r(wd(d(s[0]) * 2f64.powi((s[1] as i32).clamp(-2200, 2200)))),
        "v_trunc_f64" => r(wd(d(s[0]).trunc())),
        "v_ceil_f64" => r(wd(d(s[0]).ceil())),
        "v_floor_f64" => r(wd(d(s[0]).floor())),
        "v_rndne_f64" => r(wd(d(s[0]).round_ties_even())),
        "v_fract_f64" => {
            let x = d(s[0]);
            r(if x.is_nan() { s[0] } else { wd((x - x.floor()).min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF))) })
        }
        // ---- integers ----
        "v_add_nc_u32" => r(addu(u64::from(a) + u64::from(b), 32)),
        "v_sub_nc_u32" => r(if clamp { u64::from(a.saturating_sub(b)) } else { u64::from(a.wrapping_sub(b)) }),
        "v_subrev_nc_u32" => r(if clamp { u64::from(b.saturating_sub(a)) } else { u64::from(b.wrapping_sub(a)) }),
        "v_add_nc_i32" => r(if clamp { sat(i64::from(a as i32) + i64::from(b as i32), -(1 << 31), (1 << 31) - 1) & 0xFFFF_FFFF } else { u64::from(a.wrapping_add(b)) }),
        "v_sub_nc_i32" => r(if clamp { sat(i64::from(a as i32) - i64::from(b as i32), -(1 << 31), (1 << 31) - 1) & 0xFFFF_FFFF } else { u64::from(a.wrapping_sub(b)) }),
        "v_add_co_u32" => {
            let x = u64::from(a) + u64::from(b);
            R { val: if clamp { x.min(0xFFFF_FFFF) } else { x & 0xFFFF_FFFF }, carry: x >> 32 != 0 }
        }
        "v_sub_co_u32" => R { val: u64::from(if clamp { a.saturating_sub(b) } else { a.wrapping_sub(b) }), carry: b > a },
        "v_subrev_co_u32" => R { val: u64::from(if clamp { b.saturating_sub(a) } else { b.wrapping_sub(a) }), carry: a > b },
        "v_add_co_ci_u32" => {
            let x = u64::from(a) + u64::from(b) + u64::from(carry_in);
            R { val: if clamp { x.min(0xFFFF_FFFF) } else { x & 0xFFFF_FFFF }, carry: x >> 32 != 0 }
        }
        "v_sub_co_ci_u32" => {
            let x = i64::from(a) - i64::from(b) - i64::from(carry_in);
            R { val: if clamp { x.max(0) as u64 } else { x as u64 & 0xFFFF_FFFF }, carry: x < 0 }
        }
        "v_subrev_co_ci_u32" => {
            let x = i64::from(b) - i64::from(a) - i64::from(carry_in);
            R { val: if clamp { x.max(0) as u64 } else { x as u64 & 0xFFFF_FFFF }, carry: x < 0 }
        }
        "v_mul_lo_u32" | "v_mul_lo_i32" => v(a.wrapping_mul(b)),
        "v_mul_hi_u32" => v(((u64::from(a) * u64::from(b)) >> 32) as u32),
        "v_mul_hi_i32" => v(((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32),
        "v_mul_u32_u24" => v((a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)),
        "v_mul_hi_u32_u24" => v(((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32),
        "v_mul_i32_i24" => v((sext24(a) * sext24(b)) as u32),
        "v_mul_hi_i32_i24" => v(((sext24(a) * sext24(b)) >> 32) as u32),
        "v_mad_u32_u24" => v((a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c)),
        "v_mad_i32_i24" => v(((sext24(a) * sext24(b)) as u32).wrapping_add(c)),
        "v_mad_u64_u32" => R { val: (u64::from(a) * u64::from(b)).wrapping_add(s[2]), carry: (u128::from(a) * u128::from(b) + u128::from(s[2])) >> 64 != 0 },
        "v_mad_i64_i32" => {
            let x = i128::from(a as i32) * i128::from(b as i32) + i128::from(s[2] as i64);
            R { val: x as u64, carry: x != i128::from(x as i64) }
        }
        "v_min_u32" => v(a.min(b)),
        "v_max_u32" => v(a.max(b)),
        "v_min_i32" => v((a as i32).min(b as i32) as u32),
        "v_max_i32" => v((a as i32).max(b as i32) as u32),
        "v_min3_u32" => v(a.min(b).min(c)),
        "v_max3_u32" => v(a.max(b).max(c)),
        "v_min3_i32" => v((a as i32).min(b as i32).min(c as i32) as u32),
        "v_max3_i32" => v((a as i32).max(b as i32).max(c as i32) as u32),
        "v_med3_u32" => v(a.max(b).min(a.min(b).max(c))),
        "v_med3_i32" => {
            let (a, b, c) = (a as i32, b as i32, c as i32);
            v(a.max(b).min(a.min(b).max(c)) as u32)
        }
        "v_and_b32" => v(a & b),
        "v_or_b32" => v(a | b),
        "v_xor_b32" => v(a ^ b),
        "v_xnor_b32" => v(!(a ^ b)),
        "v_not_b32" => v(!a),
        "v_bfrev_b32" => v(a.reverse_bits()),
        "v_lshlrev_b32" => v(b << (a & 31)),
        "v_lshrrev_b32" => v(b >> (a & 31)),
        "v_ashrrev_i32" => v(((b as i32) >> (a & 31)) as u32),
        "v_lshlrev_b64" => r(s[1] << (a & 63)),
        "v_lshrrev_b64" => r(s[1] >> (a & 63)),
        "v_ashrrev_i64" => r(((s[1] as i64) >> (a & 63)) as u64),
        "v_lshl_add_u32" => v((a << (b & 31)).wrapping_add(c)),
        "v_add_lshl_u32" => v(a.wrapping_add(b) << (c & 31)),
        "v_lshl_or_b32" => v(a << (b & 31) | c),
        "v_and_or_b32" => v(a & b | c),
        "v_or3_b32" => v(a | b | c),
        "v_xor3_b32" => v(a ^ b ^ c),
        "v_add3_u32" => v(a.wrapping_add(b).wrapping_add(c)),
        "v_xad_u32" => v((a ^ b).wrapping_add(c)),
        "v_bfe_u32" => v(bfe(a, b, c, false)),
        "v_bfe_i32" => v(bfe(a, b, c, true)),
        "v_bfi_b32" => v(a & b | !a & c),
        "v_bfm_b32" => v(((1u64 << (a & 31)) as u32).wrapping_sub(1) << (b & 31)),
        "v_bcnt_u32_b32" => v(a.count_ones().wrapping_add(b)),
        "v_ffbh_u32" => v(if a == 0 { u32::MAX } else { a.leading_zeros() }),
        "v_ffbl_b32" => v(if a == 0 { u32::MAX } else { a.trailing_zeros() }),
        // The first bit from the top that differs from the sign; -1 for 0 and -1 ([ISA]
        // V_FFBH_I32).
        "v_ffbh_i32" => v(if a == 0 || a == u32::MAX { u32::MAX } else if (a as i32) < 0 { (!a).leading_zeros() } else { a.leading_zeros() }),
        "v_alignbit_b32" => v(((u64::from(a) << 32 | u64::from(b)) >> (c & 31)) as u32),
        "v_alignbyte_b32" => v(((u64::from(a) << 32 | u64::from(b)) >> (8 * (c & 3))) as u32),
        "v_perm_b32" => v(perm(a, b, c)),
        "v_lerp_u8" => {
            let mut out = 0;
            for k in 0..4 {
                let (x, y, z) = (a >> (8 * k) & 0xFF, b >> (8 * k) & 0xFF, c >> (8 * k) & 1);
                out |= ((x + y + z) >> 1) << (8 * k);
            }
            v(out)
        }
        "v_sad_u8" => {
            let mut sum = c;
            for k in 0..4 {
                sum = sum.wrapping_add((a >> (8 * k) & 0xFF).abs_diff(b >> (8 * k) & 0xFF));
            }
            v(sum)
        }
        "v_sad_hi_u8" => {
            let mut sum = 0u32;
            for k in 0..4 {
                sum += (a >> (8 * k) & 0xFF).abs_diff(b >> (8 * k) & 0xFF);
            }
            v((sum << 16).wrapping_add(c))
        }
        "v_sad_u16" => v(((a & 0xFFFF).abs_diff(b & 0xFFFF) + (a >> 16).abs_diff(b >> 16)).wrapping_add(c)),
        "v_sad_u32" => v(a.abs_diff(b).wrapping_add(c)),
        "v_mbcnt_lo_u32_b32" => {
            let below = if lane >= 32 { u32::MAX } else { (1u32 << lane) - 1 };
            v((a & below).count_ones().wrapping_add(b))
        }
        "v_mbcnt_hi_u32_b32" => {
            let below = if lane < 32 { 0 } else if lane == 64 { u32::MAX } else { (1u32 << (lane - 32)) - 1 };
            v((a & below).count_ones().wrapping_add(b))
        }
        // ---- 16-bit integers ----
        "v_add_nc_u16" | "v_add_u16" => v(addu(u64::from(a & 0xFFFF) + u64::from(b & 0xFFFF), 16) as u32),
        "v_sub_nc_u16" | "v_sub_u16" => v(if clamp { (a & 0xFFFF).saturating_sub(b & 0xFFFF) } else { a.wrapping_sub(b) & 0xFFFF }),
        "v_subrev_nc_u16" | "v_subrev_u16" => v(if clamp { (b & 0xFFFF).saturating_sub(a & 0xFFFF) } else { b.wrapping_sub(a) & 0xFFFF }),
        "v_add_nc_i16" => v(if clamp { (sat(i64::from(a as i16) + i64::from(b as i16), -32768, 32767) & 0xFFFF) as u32 } else { a.wrapping_add(b) & 0xFFFF }),
        "v_sub_nc_i16" => v(if clamp { (sat(i64::from(a as i16) - i64::from(b as i16), -32768, 32767) & 0xFFFF) as u32 } else { a.wrapping_sub(b) & 0xFFFF }),
        "v_mul_lo_u16" => v(a.wrapping_mul(b) & 0xFFFF),
        "v_lshlrev_b16" => v((b << (a & 15)) & 0xFFFF),
        "v_lshrrev_b16" => v((b & 0xFFFF) >> (a & 15)),
        "v_ashrrev_i16" => v((((b as u16 as i16) >> (a & 15)) as u16).into()),
        "v_max_u16" => v((a & 0xFFFF).max(b & 0xFFFF)),
        "v_min_u16" => v((a & 0xFFFF).min(b & 0xFFFF)),
        "v_max_i16" => v(((a as i16).max(b as i16) as u16).into()),
        "v_min_i16" => v(((a as i16).min(b as i16) as u16).into()),
        _ => return Err(name.to_string()),
    })
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}
impl Pipe for u64 {}

/// The integer compare predicate (F LT EQ LE GT NE GE T) by name.
fn int_pred(op: &str) -> Option<u32> {
    Some(match op {
        "f" => 0,
        "lt" => 1,
        "eq" => 2,
        "le" => 3,
        "gt" => 4,
        "ne" | "lg" => 5,
        "ge" => 6,
        "t" | "tru" => 7,
        _ => return None,
    })
}

fn float_pred(op: &str) -> Option<u32> {
    let all = ["f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru"];
    all.iter().position(|&p| p == op).map(|i| i as u32)
}

fn compare(name: &str, m: Mode, s: [u64; 3]) -> Result<bool, String> {
    let t: Vec<&str> = name.split('_').collect();
    let (op, ty) = (t[2], t[3]);
    if op == "class" {
        let bit = match ty {
            "f32" => float::class32(s[0] as u32),
            "f16" => float::class16(s[0] as u32 & 0xFFFF),
            _ => float::class64(s[0]),
        };
        return Ok(s[1] >> bit & 1 != 0);
    }
    if ty.starts_with('f') {
        let p = float_pred(op).ok_or_else(|| name.to_string())?;
        let (a, b) = match ty {
            "f32" => (f64::from(rd(m, s[0] as u32)), f64::from(rd(m, s[1] as u32))),
            "f16" => (rd16(m, s[0] as u32), rd16(m, s[1] as u32)),
            _ => (rd64(m, s[0]), rd64(m, s[1])),
        };
        return Ok(float::compare_f(p, a, b));
    }
    let p = int_pred(op).ok_or_else(|| name.to_string())?;
    let ord = match ty {
        "i32" => (s[0] as u32 as i32).cmp(&(s[1] as u32 as i32)),
        "u32" => (s[0] as u32).cmp(&(s[1] as u32)),
        "i16" => (s[0] as u16 as i16).cmp(&(s[1] as u16 as i16)),
        "u16" => (s[0] as u16).cmp(&(s[1] as u16)),
        "i64" => (s[0] as i64).cmp(&(s[1] as i64)),
        "u64" => s[0].cmp(&s[1]),
        _ => return Err(name.to_string()),
    };
    use std::cmp::Ordering::*;
    Ok(match p {
        0 => false,
        1 => ord == Less,
        2 => ord == Equal,
        3 => ord != Greater,
        4 => ord == Greater,
        5 => ord != Equal,
        6 => ord != Less,
        _ => true,
    })
}

/// Source `k` of `lane` after SDWA selection, op_sel half selection (16-bit types) and the
/// abs/neg modifiers (float types).
fn source(w: &Wave, v: &Valu, k: usize, ty: Ty, lane: usize, dpp_value: Option<(u32, bool)>) -> Result<(u64, bool), String> {
    let op = v.src[k];
    let (mut x, t) = match dpp_value {
        Some((x, t)) if k == 0 => (u64::from(x), t),
        _ => w.lane_src(op, ty, lane)?,
    };
    if let Some(sd) = v.sdwa {
        if k < 2 {
            let sel = sd.src_sel[k];
            let sext = sd.sext >> k & 1 != 0;
            if sel < 6 {
                let (width, at) = if sel < 4 { (8, 8 * u32::from(sel)) } else { (16, 16 * u32::from(sel - 4)) };
                let field = (x as u32 >> at) & ((1u32 << width) - 1);
                x = u64::from(if sext && field >> (width - 1) & 1 != 0 { field | !((1u32 << width) - 1) } else { field });
            }
        }
    } else if matches!(ty, Ty::F16 | Ty::B16) && v.opsel >> k & 1 != 0 && !matches!(op, Operand::Const(_)) {
        x >>= 16;
    }
    match ty {
        Ty::F16 => {
            x &= 0xFFFF;
            if v.abs >> k & 1 != 0 {
                x &= 0x7FFF;
            }
            if v.neg >> k & 1 != 0 {
                x ^= 0x8000;
            }
        }
        Ty::B16 => x &= 0xFFFF,
        Ty::F32 => {
            x &= 0xFFFF_FFFF;
            if v.abs >> k & 1 != 0 {
                x &= 0x7FFF_FFFF;
            }
            if v.neg >> k & 1 != 0 {
                x ^= 0x8000_0000;
            }
        }
        Ty::F64 => {
            if v.abs >> k & 1 != 0 {
                x &= !(1 << 63);
            }
            if v.neg >> k & 1 != 0 {
                x ^= 1 << 63;
            }
        }
        Ty::B32 => x &= 0xFFFF_FFFF,
        Ty::B64 | Ty::I64 => {}
    }
    Ok((x, t))
}

/// DPP's source lane for `lane`, or `None` out of its row ([ISA] 6.2.2 "DPP"; GFX10 controls:
/// quad_perm, row_shl/shr/ror, row_mirror, row_half_mirror, row_share, row_xmask).
fn dpp_lane(d: Dpp, lane: usize) -> Result<Option<usize>, String> {
    let row = lane & !15;
    let pos = lane & 15;
    Ok(match d {
        Dpp::Lanes { sel, .. } => Some((lane & !7) | (sel >> (3 * (lane & 7)) & 7) as usize),
        Dpp::Row { ctrl, .. } => {
            let n = usize::from(ctrl & 15);
            match ctrl {
                0..=0xFF => Some((lane & !3) | (usize::from(ctrl) >> (2 * (lane & 3)) & 3)),
                0x101..=0x10F => (pos + n < 16).then_some(lane + n),
                0x111..=0x11F => (pos >= n).then(|| lane - n),
                0x121..=0x12F => Some(row | (pos.wrapping_sub(n) & 15)),
                0x140 => Some(row | (15 - pos)),
                0x141 => Some(row | (pos ^ 7)),
                0x150..=0x15F => Some(row | n),
                0x160..=0x16F => Some(row | (pos ^ n)),
                _ => return Err(format!("DPP control {ctrl:#x}")),
            }
        }
    })
}

pub fn valu(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let name = d.name;
    let pc = d.inst.offset;
    let un = |what: String| Stop::Unsupported { pc, what };
    let victory_shader::gfx10::Fields::Valu(v) = &d.fields else { unreachable!() };
    let m = w.mode;
    let lanes = w.lanes;
    let exec = w.exec();
    match name {
        "v_nop" | "v_pipeflush" | "v_clrexcp" => return Ok(Event::Next),
        "v_readfirstlane_b32" => {
            // [ISA] V_READFIRSTLANE_B32: the first lane EXEC holds; lane 0 when EXEC is 0.
            let l = if exec == 0 { 0 } else { exec.trailing_zeros() as usize };
            let (x, t) = w.lane_src(v.src[0], Ty::B32, l).map_err(un)?;
            if let Some(Operand::Scalar { code, .. }) = v.dst {
                w.set_sreg(code, x as u32, t);
            }
            return Ok(Event::Next);
        }
        "v_readlane_b32" => {
            let (sel, _) = w.lane_src(v.src[1], Ty::B32, 0).map_err(un)?;
            let l = sel as usize & (lanes - 1);
            let (x, t) = w.lane_src(v.src[0], Ty::B32, l).map_err(un)?;
            if let Some(Operand::Scalar { code, .. }) = v.dst {
                w.set_sreg(code, x as u32, t);
            }
            return Ok(Event::Next);
        }
        "v_writelane_b32" => {
            // Writes one lane whatever EXEC holds ([ISA] V_WRITELANE_B32).
            let (x, t) = w.lane_src(v.src[0], Ty::B32, 0).map_err(un)?;
            let (sel, _) = w.lane_src(v.src[1], Ty::B32, 0).map_err(un)?;
            let l = sel as usize & (lanes - 1);
            if let Some(Operand::Vector { reg, .. }) = v.dst {
                w.set_vreg(usize::from(reg), l, x as u32, t);
            }
            return Ok(Event::Next);
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            // Within each row of 16 (x16: from the other row of the same 32 lanes), lane i
            // reads lane sel[i] (four bits each, s1 for lanes 0-7, s2 for 8-15); op_sel bit 0
            // fetches inactive lanes, bit 1 is the bound control ([ISA] V_PERMLANE16_B32).
            let Some(Operand::Vector { reg: dst, .. }) = v.dst else { return Err(un("v_permlane destination".into())) };
            let (s1, _) = w.lane_src(v.src[1], Ty::B32, 0).map_err(un)?;
            let (s2, _) = w.lane_src(v.src[2], Ty::B32, 0).map_err(un)?;
            let sel = s1 | s2 << 32;
            let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
            let snapshot = w.clone();
            for lane in 0..lanes {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                let row = lane & !15;
                let row = if name == "v_permlanex16_b32" { row ^ 16 } else { row };
                let from = row | (sel >> (4 * (lane & 15)) & 15) as usize;
                let active = exec >> from & 1 != 0 || fi;
                let (x, t) = if active {
                    snapshot.lane_src(v.src[0], Ty::B32, from).map_err(un)?
                } else if bc {
                    (0, false)
                } else {
                    continue;
                };
                w.set_vreg(usize::from(dst), lane, x as u32, t);
            }
            return Ok(Event::Next);
        }
        "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swap_b32" | "v_swaprel_b32" => {
            let m0 = w.s[usize::from(crate::wave::M0)] as usize;
            let (Some(Operand::Vector { reg: dst, .. }), Operand::Vector { reg: src, .. }) = (v.dst, v.src[0]) else {
                if name == "v_movreld_b32" {
                    let Some(Operand::Vector { reg: dst, .. }) = v.dst else { return Err(un(name.into())) };
                    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                        let (x, t) = w.lane_src(v.src[0], Ty::B32, lane).map_err(un)?;
                        w.set_vreg(usize::from(dst) + m0, lane, x as u32, t);
                    }
                    return Ok(Event::Next);
                }
                return Err(un(format!("{name} operands")));
            };
            let (dst, src) = (usize::from(dst), usize::from(src));
            for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                match name {
                    "v_movrels_b32" => {
                        let (x, t) = (w.vreg(src + m0, lane), w.vtaint(src + m0, lane));
                        w.set_vreg(dst, lane, x, t);
                    }
                    "v_movreld_b32" => {
                        let (x, t) = (w.vreg(src, lane), w.vtaint(src, lane));
                        w.set_vreg(dst + m0, lane, x, t);
                    }
                    "v_movrelsd_b32" => {
                        let (x, t) = (w.vreg(src + m0, lane), w.vtaint(src + m0, lane));
                        w.set_vreg(dst + m0, lane, x, t);
                    }
                    "v_swap_b32" => {
                        let (x, tx) = (w.vreg(src, lane), w.vtaint(src, lane));
                        let (y, ty) = (w.vreg(dst, lane), w.vtaint(dst, lane));
                        w.set_vreg(dst, lane, x, tx);
                        w.set_vreg(src, lane, y, ty);
                    }
                    _ => return Err(un(name.into())),
                }
            }
            return Ok(Event::Next);
        }
        _ => {}
    }
    if d.inst.encoding == victory_shader::gfx10::Encoding::Vop3p {
        return packed(w, d, v, cx);
    }
    if name.starts_with("v_interp_") && d.inst.encoding == victory_shader::gfx10::Encoding::Vop3 {
        return crate::pixel::vintrp16(w, d, v, cx);
    }
    if name.starts_with("v_div_") || name.starts_with("v_interp") || name.starts_with("v_dot") {
        return Err(un(name.into()));
    }
    let compare_op = name.starts_with("v_cmp_") || name.starts_with("v_cmpx_");
    let cmpx = name.starts_with("v_cmpx_");
    let (tys, dty) = types(name);
    // Integer clamp is defined for the adds and subtracts; elsewhere refuse it rather than guess.
    if v.clamp && !compare_op && !dty_is_float(dty, name) && !(name.contains("add") || name.contains("sub")) {
        return Err(un(format!("{name} with clamp")));
    }
    let snapshot_needed = v.dpp.is_some();
    let snap = snapshot_needed.then(|| w.clone());
    let carry_in_mask = match name {
        "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
            let op = *v.src.last().expect("a mask operand");
            Some(w.scalar_src(op, Ty::B64).map_err(un)?.0 & w.lane_mask())
        }
        _ => None,
    };
    let mut mask_out = 0u64;
    let mut carry_out = 0u64;
    let nsrc = v.src.len() - usize::from(carry_in_mask.is_some());
    for lane in 0..lanes {
        if exec >> lane & 1 == 0 {
            continue;
        }
        // DPP: src0 from another lane; whether this lane writes.
        let mut dpp_value = None;
        if let Some(dp) = v.dpp {
            let snap = snap.as_ref().expect("snapshot");
            let Operand::Vector { reg, .. } = v.src[0] else { return Err(un("a DPP source".into())) };
            let from = dpp_lane(dp, lane).map_err(un)?;
            let (fi, bound, rows, banks) = match dp {
                Dpp::Row { fi, bound_ctrl, row_mask, bank_mask, .. } => (fi, bound_ctrl, row_mask, bank_mask),
                // DPP8: an invalid source reads 0 ([ISA] DPP8).
                Dpp::Lanes { fi, .. } => (fi, true, 0xF, 0xF),
            };
            if rows >> (lane >> 4 & 3) & 1 == 0 || banks >> (lane >> 2 & 3) & 1 == 0 {
                continue;
            }
            let valid = from.filter(|&f| f < lanes && (fi || exec >> f & 1 != 0));
            dpp_value = Some(match valid {
                Some(f) => (snap.vreg(usize::from(reg), f), snap.vtaint(usize::from(reg), f)),
                None if bound => (0, false),
                None => continue,
            });
        }
        let mut s = [0u64; 3];
        let mut t = false;
        for k in 0..nsrc.min(3) {
            let (x, tk) = source(w, v, k, tys[k], lane, dpp_value).map_err(un)?;
            s[k] = x;
            t |= tk;
        }
        // VOP2 forms that take their third source from the destination.
        if matches!(name, "v_mac_f32" | "v_fmac_f32" | "v_fmac_legacy_f32" | "v_fmac_f16" | "v_mac_f16")
            && nsrc == 2
        {
            if let Some(Operand::Vector { reg, .. }) = v.dst {
                let old = w.vreg(usize::from(reg), lane);
                s[2] = u64::from(if dty == Ty::F16 { old & 0xFFFF } else { old });
                t |= w.vtaint(usize::from(reg), lane);
            }
        }
        let ci = carry_in_mask.is_some_and(|mk| mk >> lane & 1 != 0);
        if compare_op {
            if t && !name.contains("class") {
                let near = match &name[name.len() - 3..] {
                    "f32" => float::note_compare(32, s[0] as u32, s[1] as u32),
                    "f16" => float::note_compare(16, s[0] as u32, s[1] as u32),
                    _ => false,
                };
                if near {
                    w.near |= 1 << lane;
                }
            }
            if compare(name, m, s).map_err(un)? {
                mask_out |= 1 << lane;
            }
            continue;
        }
        let result = if name == "v_cndmask_b32" {
            R { val: if ci { s[1] } else { s[0] }, carry: false }
        } else {
            lane_op(name, m, s, lane, ci, v.clamp).map_err(un)?
        };
        if result.carry {
            carry_out |= 1 << lane;
        }
        let approx = t || approximate(name);
        let mut val = result.val;
        if dty_is_float(dty, name) && name != "v_cndmask_b32" {
            val = match dty {
                Ty::F32 => u64::from(float::omod_clamp32(m, val as u32, v.omod, v.clamp)),
                Ty::F16 => u64::from(float::omod_clamp16(m, val as u32, v.omod, v.clamp)),
                Ty::F64 => float::omod_clamp64(m, val, v.omod, v.clamp),
                _ => val,
            };
        } else if name == "v_cndmask_b32" && (v.clamp || v.omod != 0) {
            val = u64::from(float::omod_clamp32(m, val as u32, v.omod, v.clamp));
        }
        write_dst(w, v, dty, lane, val, approx).map_err(un)?;
    }
    if compare_op {
        if cmpx {
            // GFX10 `v_cmpx` writes EXEC only ([ISA] VOPC; [LLVM] GFX10 VOPCX).
            w.set_mask_at(EXEC, mask_out & exec);
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => {
                    w.set_mask_at(code, mask_out);
                    w.st[usize::from(code) & 127] = false;
                }
                _ => return Err(un("a compare's destination".into())),
            }
        }
    }
    if let Some(Operand::Scalar { code, .. }) = v.carry {
        // Lanes outside EXEC write 0 in a carry-out mask, as in compares.
        w.set_mask_at(code, carry_out);
    }
    let _ = cx;
    Ok(Event::Next)
}

fn dty_is_float(dty: Ty, name: &str) -> bool {
    matches!(dty, Ty::F32 | Ty::F16 | Ty::F64) && !name.starts_with("v_cvt_pk")
}

/// Writes a lane's result: a VGPR (two for 64-bit), a 16-bit half, or an SDWA selection.
fn write_dst(w: &mut Wave, v: &Valu, dty: Ty, lane: usize, val: u64, approx: bool) -> Result<(), String> {
    let Some(Operand::Vector { reg, dwords }) = v.dst else {
        return Err("a VALU destination outside VGPRs".into());
    };
    let reg = usize::from(reg);
    if dwords >= 2 || dty.wide() {
        w.set_vreg(reg, lane, val as u32, approx);
        w.set_vreg(reg + 1, lane, (val >> 32) as u32, approx);
        return Ok(());
    }
    let old = w.vreg(reg, lane);
    let x = val as u32;
    let out = if let Some(sd) = v.sdwa {
        let (width, at) = match sd.dst_sel {
            0..=3 => (8, 8 * u32::from(sd.dst_sel)),
            4 | 5 => (16, 16 * u32::from(sd.dst_sel - 4)),
            _ => (32, 0),
        };
        if width == 32 {
            x
        } else {
            let field_mask = ((1u64 << width) - 1) as u32;
            let field = (x & field_mask) << at;
            match sd.dst_unused {
                2 => old & !(field_mask << at) | field,
                1 => {
                    let sign = x >> (width - 1) & 1 != 0;
                    let above = if at + width >= 32 { 0 } else { u32::MAX << (at + width) };
                    field | if sign { above } else { 0 }
                }
                _ => field,
            }
        }
    } else if matches!(dty, Ty::F16 | Ty::B16) {
        if v.opsel >> 3 & 1 != 0 { old & 0xFFFF | (x & 0xFFFF) << 16 } else { old & 0xFFFF_0000 | x & 0xFFFF }
    } else {
        x
    };
    w.set_vreg(reg, lane, out, approx);
    Ok(())
}

/// VOP3P: two 16-bit lanes per dword (`v_pk_*`), and the mixed-precision `v_fma_mix*`.
fn packed(w: &mut Wave, d: &Decoded, v: &Valu, _cx: &mut Ctx) -> Result<Event, Stop> {
    let name = d.name;
    let pc = d.inst.offset;
    let un = |what: String| Stop::Unsupported { pc, what };
    let m = w.mode;
    let exec = w.exec();
    let Some(Operand::Vector { reg, .. }) = v.dst else { return Err(un("a VOP3P destination".into())) };
    let reg = usize::from(reg);
    let n = v.src.len();
    for lane in 0..w.lanes {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let mut raw = [0u32; 3];
        let mut t = false;
        for k in 0..n {
            let op = v.src[k];
            let (x, tk) = w.lane_src(op, Ty::B32, lane).map_err(un)?;
            // A 16-bit inline constant of a packed operation is in both halves ([LLVM]
            // `isInlinableLiteralV216`: a pattern is inline only when its halves agree).
            raw[k] = match op {
                Operand::Const(c @ 240..=248) => {
                    let h = crate::wave::inline(c, if name.starts_with("v_fma_mix") { Ty::F32 } else { Ty::F16 }).unwrap() as u32;
                    if name.starts_with("v_fma_mix") { h } else { h | h << 16 }
                }
                Operand::Const(c @ 128..=208) if !name.starts_with("v_fma_mix") => {
                    let h = x as u32 & 0xFFFF;
                    let _ = c;
                    h | h << 16
                }
                _ => x as u32,
            };
            t |= tk;
        }
        if name.starts_with("v_fma_mix") {
            // Source k: an f16 (op_sel_hi bit k) of the half op_sel bit k picks, or the f32;
            // `neg` negates, `neg_hi` takes the absolute value ([ISA] V_FMA_MIX_F32).
            let src = |k: usize| -> f64 {
                let x = raw[k];
                let mut f = if v.opsel_hi >> k & 1 != 0 {
                    let hbits = if v.opsel >> k & 1 != 0 { x >> 16 } else { x & 0xFFFF };
                    rd16(m, hbits)
                } else {
                    f64::from(rd(m, x))
                };
                if v.neg_hi >> k & 1 != 0 {
                    f = f.abs();
                }
                if v.neg >> k & 1 != 0 {
                    f = -f;
                }
                f
            };
            let (a, b, c) = (src(0), src(1), src(2));
            let old = w.vreg(reg, lane);
            let out = match name {
                // f16 and f32 operands are exact in f32: one fused rounding in f32.
                "v_fma_mix_f32" => float::omod_clamp32(m, wr(m, (a as f32).mul_add(b as f32, c as f32)), 0, v.clamp),
                "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                    // FINDING candidate: rounding the f32-exact product sum once to f16 needs
                    // more than f32; computed here in f64 (exact for these operands' products,
                    // one rounding of the sum).
                    let hres = float::omod_clamp16(m, float::f64_to_f16_mode(m, a.mul_add(b, c), false), 0, v.clamp);
                    if name == "v_fma_mixlo_f16" { old & 0xFFFF_0000 | hres } else { old & 0xFFFF | hres << 16 }
                }
                _ => return Err(un(name.into())),
            };
            w.set_vreg(reg, lane, out, t);
            continue;
        }
        let half = |k: usize, hi: bool| -> u32 {
            let sel = if hi { v.opsel_hi >> k & 1 } else { v.opsel >> k & 1 };
            let x = if sel != 0 { raw[k] >> 16 } else { raw[k] & 0xFFFF };
            let neg = if hi { v.neg_hi } else { v.neg } >> k & 1 != 0;
            if neg && name.ends_with("_f16") { x ^ 0x8000 } else { x }
        };
        let mut out = 0u32;
        for hi in [false, true] {
            let (a, b, c) = (half(0, hi), half(1, hi), if n > 2 { half(2, hi) } else { 0 });
            let hm = |x: f64| float::f64_to_f16_mode(m, x, false);
            let r = match name {
                "v_pk_add_f16" => hm(rd16(m, a) + rd16(m, b)),
                "v_pk_mul_f16" => hm(rd16(m, a) * rd16(m, b)),
                "v_pk_fma_f16" => hm(rd16(m, a).mul_add(rd16(m, b), rd16(m, c))),
                "v_pk_min_f16" => float::min_max16(m, false, a, b),
                "v_pk_max_f16" => float::min_max16(m, true, a, b),
                "v_pk_add_u16" => (a + b) & 0xFFFF,
                "v_pk_sub_u16" => a.wrapping_sub(b) & 0xFFFF,
                "v_pk_add_i16" => a.wrapping_add(b) & 0xFFFF,
                "v_pk_sub_i16" => a.wrapping_sub(b) & 0xFFFF,
                "v_pk_mul_lo_u16" => a.wrapping_mul(b) & 0xFFFF,
                "v_pk_lshlrev_b16" => (b << (a & 15)) & 0xFFFF,
                "v_pk_lshrrev_b16" => b >> (a & 15),
                "v_pk_ashrrev_i16" => ((b as u16 as i16) >> (a & 15)) as u16 as u32,
                "v_pk_max_u16" => a.max(b),
                "v_pk_min_u16" => a.min(b),
                "v_pk_max_i16" => (a as u16 as i16).max(b as u16 as i16) as u16 as u32,
                "v_pk_min_i16" => (a as u16 as i16).min(b as u16 as i16) as u16 as u32,
                "v_pk_mad_u16" => a.wrapping_mul(b).wrapping_add(c) & 0xFFFF,
                _ => return Err(un(name.into())),
            };
            let r = if name.ends_with("_f16") { float::omod_clamp16(m, r, 0, v.clamp) } else { r };
            out |= (r & 0xFFFF) << if hi { 16 } else { 0 };
        }
        w.set_vreg(reg, lane, out, t || approximate(name));
    }
    Ok(Event::Next)
}
