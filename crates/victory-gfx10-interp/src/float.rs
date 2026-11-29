//! Float arithmetic as RDNA2 does it, in the float mode a wave runs under.
//!
//! Sources, per family (each function says which applies):
//! - [ISA]: AMD, "RDNA 2 Instruction Set Architecture Reference Guide" (30 November 2020),
//!   the instruction descriptions and the MODE register.
//! - [SEM]: this repository's `victory-shader/src/emit/semantics_tests.rs`, "the hardware
//!   model", whose results are measurements on RDNA2 hardware published by others (the ProjectLeonida
//!   project, the AnyPS5 hardware oracle) where the ISA guide is silent.
//! - [LLVM]: LLVM's AMDGPU backend (`SIDefines.h`, `AMDGPUUsage`), for encodings and constants.
//!
//! Results are computed in Rust's IEEE binary32/binary64 arithmetic (round to nearest even,
//! one rounding, denormals kept) and then flushed as the mode says. Whether the hardware flushes
//! a result that is denormal before or after rounding is not public: here, after.

/// The MODE register fields this interpreter honours ([ISA] 3.3, "MODE").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode(pub u32);

impl Mode {
    /// The float mode the console compiles compute programs for, per [SEM]'s notes: round to
    /// nearest even, 32-bit denormals flushed, 16- and 64-bit kept, DX10 clamp on, IEEE off.
    /// `FP_DENORM` (bits 7:4): bits 5:4 single precision, 7:6 double and half; 3 keeps both
    /// input and output denormals, 0 flushes both.
    pub const CONSOLE: Mode = Mode(0xC0 | 1 << 8);

    pub fn round(self) -> u32 {
        self.0 & 0xF
    }
    /// `FP_ROUND` of f16 and f64 (bits 3:2): 0 nearest even, 1 +inf, 2 -inf, 3 toward zero.
    pub fn round16_64(self) -> u32 {
        self.0 >> 2 & 3
    }
    /// Single-precision denormals kept on input and output.
    pub fn denorm32(self) -> bool {
        self.0 >> 4 & 3 == 3
    }
    pub fn denorm16_64(self) -> bool {
        self.0 >> 6 & 3 == 3
    }
    pub fn dx10_clamp(self) -> bool {
        self.0 >> 8 & 1 != 0
    }
    pub fn ieee(self) -> bool {
        self.0 >> 9 & 1 != 0
    }
}

pub fn fl(x: u32) -> f32 {
    f32::from_bits(x)
}

pub fn nan32(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

pub fn nan16(x: u32) -> bool {
    x & 0x7FFF > 0x7C00
}

pub fn nan64(x: u64) -> bool {
    x & 0x7FFF_FFFF_FFFF_FFFF > 0x7FF0_0000_0000_0000
}

/// A 32-bit denormal flushed to a zero of its sign, unless the mode keeps them.
pub fn ftz(m: Mode, x: u32) -> u32 {
    if !m.denorm32() && x & 0x7F80_0000 == 0 { x & 0x8000_0000 } else { x }
}

pub fn ftz16(m: Mode, x: u32) -> u32 {
    let x = x & 0xFFFF;
    if !m.denorm16_64() && x & 0x7C00 == 0 { x & 0x8000 } else { x }
}

pub fn ftz64(m: Mode, x: u64) -> u64 {
    if !m.denorm16_64() && x & 0x7FF0_0000_0000_0000 == 0 { x & 1 << 63 } else { x }
}

/// The operand of an f32 operation: flushed.
pub fn rd(m: Mode, x: u32) -> f32 {
    fl(ftz(m, x))
}

/// An f32 result: quieted NaN kept as computed (Rust's NaN propagation matches the hardware's
/// "a quiet NaN" only in kind; the comparison treats every NaN alike), flushed.
pub fn wr(m: Mode, r: f32) -> u32 {
    ftz(m, r.to_bits())
}

pub fn rd64(m: Mode, x: u64) -> f64 {
    f64::from_bits(ftz64(m, x))
}

pub fn wr64(m: Mode, r: f64) -> u64 {
    ftz64(m, r.to_bits())
}

/// Minimum or maximum with IEEE mode off: one NaN operand gives the other, two give the first;
/// -0 orders below +0 ([SEM] `min_max`, measured on RDNA2). With IEEE mode on, signalling NaNs
/// would be quieted and returned ([ISA] V_MIN_F32): the console runs with it off.
pub fn min_max32(m: Mode, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(m, a), ftz(m, b));
    match (nan32(a), nan32(b)) {
        (true, true) => a | if m.ieee() { 0x0040_0000 } else { 0 },
        (false, true) => a,
        (true, false) => b,
        _ if fl(a) == fl(b) => {
            if max { a & b } else { a | b }
        }
        _ => {
            if (fl(a) > fl(b)) == max { a } else { b }
        }
    }
}

/// The median of three; with a NaN among the operands their minimum ([SEM] `med3`).
pub fn med3_32(m: Mode, a: u32, b: u32, c: u32) -> u32 {
    if nan32(a) || nan32(b) || nan32(c) {
        return min_max32(m, false, min_max32(m, false, a, b), c);
    }
    let lo = min_max32(m, false, a, b);
    let hi = min_max32(m, true, a, b);
    min_max32(m, true, lo, min_max32(m, false, hi, c))
}

pub fn min_max16(m: Mode, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz16(m, a), ftz16(m, b));
    let (fa, fb) = (f16_to_f32(a), f16_to_f32(b));
    match (nan16(a), nan16(b)) {
        (true, true) => a,
        (false, true) => a,
        (true, false) => b,
        _ if fa == fb => {
            if max { a & b } else { a | b }
        }
        _ => {
            if (fa > fb) == max { a } else { b }
        }
    }
}

pub fn med3_16(m: Mode, a: u32, b: u32, c: u32) -> u32 {
    if nan16(a) || nan16(b) || nan16(c) {
        return min_max16(m, false, min_max16(m, false, a, b), c);
    }
    let lo = min_max16(m, false, a, b);
    let hi = min_max16(m, true, a, b);
    min_max16(m, true, lo, min_max16(m, false, hi, c))
}

pub fn min_max64(m: Mode, max: bool, a: u64, b: u64) -> u64 {
    let (a, b) = (ftz64(m, a), ftz64(m, b));
    let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
    match (nan64(a), nan64(b)) {
        (true, true) | (false, true) => a,
        (true, false) => b,
        _ if fa == fb => {
            if max { a & b } else { a | b }
        }
        _ => {
            if (fa > fb) == max { a } else { b }
        }
    }
}

/// Output modifiers of an f32 result: the multiplier (which turns -0 into +0), then the clamp
/// to [0, 1], which gives +0 for NaN with DX10 clamp ([SEM] `mods_out`, measured on RDNA2).
pub fn omod_clamp32(m: Mode, r: u32, omod: u8, clamp: bool) -> u32 {
    let mut r = r;
    if omod != 0 && !nan32(r) {
        r = wr(m, fl(r) * [1.0, 2.0, 4.0, 0.5][usize::from(omod & 3)]);
        if r == 0x8000_0000 {
            r = 0;
        }
    }
    if clamp {
        r = if nan32(r) {
            if m.dx10_clamp() { 0 } else { r }
        } else if fl(r) <= 0.0 {
            0
        } else if fl(r) >= 1.0 {
            0x3F80_0000
        } else {
            r
        };
    }
    r
}

pub fn omod_clamp16(m: Mode, r: u32, omod: u8, clamp: bool) -> u32 {
    let mut r = r & 0xFFFF;
    if omod != 0 && !nan16(r) {
        r = f32_to_f16(m, f16_to_f32(r) * [1.0, 2.0, 4.0, 0.5][usize::from(omod & 3)]);
        if r == 0x8000 {
            r = 0;
        }
    }
    if clamp {
        let f = f16_to_f32(r);
        r = if nan16(r) {
            if m.dx10_clamp() { 0 } else { r }
        } else if f <= 0.0 {
            0
        } else if f >= 1.0 {
            0x3C00
        } else {
            r
        };
    }
    r
}

pub fn omod_clamp64(m: Mode, r: u64, omod: u8, clamp: bool) -> u64 {
    let mut r = r;
    if omod != 0 && !nan64(r) {
        r = wr64(m, f64::from_bits(r) * [1.0, 2.0, 4.0, 0.5][usize::from(omod & 3)]);
        if r == 1 << 63 {
            r = 0;
        }
    }
    if clamp {
        let f = f64::from_bits(r);
        r = if nan64(r) {
            if m.dx10_clamp() { 0 } else { r }
        } else if f <= 0.0 {
            0
        } else if f >= 1.0 {
            1f64.to_bits()
        } else {
            r
        };
    }
    r
}

/// An f16 (low 16 bits) as an f32, exactly: denormals, infinities and NaN payloads kept.
pub fn f16_to_f32(h: u32) -> f32 {
    let (sign, e, mant) = (h >> 15 & 1, h >> 10 & 0x1F, h & 0x3FF);
    let v = match e {
        0 => f64::from(mant) * 2f64.powi(-24),
        0x1F if mant == 0 => f64::INFINITY,
        0x1F => return f32::from_bits(sign << 31 | 0x7FC0_0000 | mant << 13),
        _ => f64::from(mant | 0x400) * 2f64.powi(e as i32 - 25),
    };
    (if sign != 0 { -v } else { v }) as f32
}

/// A value to f16, to nearest even (or toward zero), denormals made ([SEM] `to_f16`); then
/// flushed as the mode says. NaN: a quiet NaN of the sign.
pub fn f64_to_f16_mode(m: Mode, x: f64, toward_zero: bool) -> u32 {
    let toward_zero = toward_zero || m.round16_64() == 3;
    let b = x.to_bits();
    let sign = (b >> 48) as u32 & 0x8000;
    if x.is_nan() {
        return sign | 0x7E00;
    }
    let a = x.abs();
    if a == f64::INFINITY {
        return sign | 0x7C00;
    }
    let scaled = a * f64::from(1u32 << 24);
    let (e, mant) = if a < 2f64.powi(-14) {
        (0, scaled)
    } else {
        let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
        (e + 15, a / 2f64.powi(e - 10))
    };
    let r = if toward_zero { mant.trunc() } else { mant.round_ties_even() };
    let bits = if e == 0 { r as u32 } else { ((e as u32) << 10) + (r as u32 - 0x400) };
    if bits >= 0x7C00 {
        return sign | if toward_zero { 0x7BFF } else { 0x7C00 };
    }
    ftz16(m, sign | bits)
}

/// A format conversion (typed loads and stores, image data): always to nearest even, whatever
/// MODE says.
pub fn f32_to_f16(m: Mode, x: f32) -> u32 {
    f64_to_f16_mode(Mode(m.0 & !0xC), f64::from(x), false)
}

/// An ALU result: rounded as MODE's f16 rounding says.
pub fn f32_to_f16_alu(m: Mode, x: f32) -> u32 {
    f64_to_f16_mode(m, f64::from(x), false)
}

/// An f16 operand as f64 (exact), flushed as the mode says.
pub fn rd16(m: Mode, h: u32) -> f64 {
    f64::from(f16_to_f32(ftz16(m, h)))
}

/// `v_cmp_class_f32` bit of `x` ([ISA] V_CMP_CLASS_F32: 0 signalling NaN, 1 quiet NaN, 2 -inf,
/// 3 -normal, 4 -denormal, 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf). Denormals are classed
/// as such whatever the mode ([SEM] `class`).
pub fn class32(x: u32) -> u32 {
    let (neg, mag) = (x >> 31 != 0, x & 0x7FFF_FFFF);
    let bit = match mag {
        0x7F80_0001..=0x7FBF_FFFF => 0,
        0x7FC0_0000.. => 1,
        0x7F80_0000 => 9,
        0x0080_0000.. => 8,
        1.. => 7,
        0 => 6,
    };
    match (neg, bit) {
        (_, 0 | 1) => bit,
        (true, b) => 11 - b,
        (false, b) => b,
    }
}

pub fn class16(x: u32) -> u32 {
    let (neg, mag) = (x >> 15 & 1 != 0, x & 0x7FFF);
    let bit = match mag {
        0x7C01..=0x7DFF => 0,
        0x7E00.. => 1,
        0x7C00 => 9,
        0x0400.. => 8,
        1.. => 7,
        0 => 6,
    };
    match (neg, bit) {
        (_, 0 | 1) => bit,
        (true, b) => 11 - b,
        (false, b) => b,
    }
}

pub fn class64(x: u64) -> u32 {
    let (neg, mag) = (x >> 63 != 0, x & 0x7FFF_FFFF_FFFF_FFFF);
    let bit = match mag {
        0x7FF0_0000_0000_0001..=0x7FF7_FFFF_FFFF_FFFF => 0,
        0x7FF8_0000_0000_0000.. => 1,
        0x7FF0_0000_0000_0000 => 9,
        0x0010_0000_0000_0000.. => 8,
        1.. => 7,
        0 => 6,
    };
    match (neg, bit) {
        (_, 0 | 1) => bit,
        (true, b) => 11 - b,
        (false, b) => b,
    }
}

/// A float compare predicate (VOPC opcode low four bits: F LT EQ LE GT LG GE O U NGE NLG NGT
/// NLE NEQ NLT TRU; [ISA] VOPC).
pub fn compare_f(op: u32, a: f64, b: f64) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let o = a.partial_cmp(&b);
    let ordered = |want: &[std::cmp::Ordering]| o.is_some_and(|o| want.contains(&o));
    match op & 0xF {
        0x0 => false,
        0x1 => ordered(&[Less]),
        0x2 => ordered(&[Equal]),
        0x3 => ordered(&[Less, Equal]),
        0x4 => ordered(&[Greater]),
        0x5 => ordered(&[Less, Greater]),
        0x6 => ordered(&[Greater, Equal]),
        0x7 => o.is_some(),
        0x8 => o.is_none(),
        0x9 => !ordered(&[Greater, Equal]),
        0xA => !ordered(&[Less, Greater]),
        0xB => !ordered(&[Greater]),
        0xC => !ordered(&[Less, Equal]),
        0xD => !ordered(&[Equal]),
        0xE => !ordered(&[Less]),
        _ => true,
    }
}

/// Float to signed integer: toward zero, saturating, NaN 0 ([ISA] V_CVT_I32_F32; [SEM]).
pub fn f_to_i32(x: f64) -> u32 {
    if x.is_nan() {
        return 0;
    }
    x.trunc().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 as u32
}

pub fn f_to_u32(x: f64) -> u32 {
    if x.is_nan() {
        return 0;
    }
    x.trunc().clamp(0.0, f64::from(u32::MAX)) as u32
}

/// `v_cvt_flr_i32_f32` (`half`: `v_cvt_rpi_i32_f32`, floor of x + 0.5 taken exactly):
/// saturating, a NaN saturates by its sign ([SEM] `to_i32_floor`, measured on RDNA2).
pub fn f_to_i32_floor(x: u32, xf: f64, half: bool) -> u32 {
    if nan32(x) {
        return if x >> 31 != 0 { 0x8000_0000 } else { 0x7FFF_FFFF };
    }
    let f = (xf + if half { 0.5 } else { 0.0 }).floor();
    f.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 as u32
}

/// `v_fract_f32`: x - floor(x), below 1; infinities give NaN ([SEM] `fract`).
pub fn fract32(m: Mode, x: u32) -> u32 {
    let x = ftz(m, x);
    if nan32(x) {
        return x;
    }
    if x & 0x7FFF_FFFF == 0x7F80_0000 {
        return 0xFFC0_0000;
    }
    let f = fl(x);
    let r = wr(m, f - f.floor());
    if fl(r) >= 1.0 { 0x3F7F_FFFF } else { r & 0x7FFF_FFFF | if x == 0x8000_0000 { 0x8000_0000 } else { 0 } }
}

/// Sine or cosine of `x` turns, reduced first: infinities and NaN give NaN, half turns of sine
/// and quarter turns of cosine exact zeros, a zero passes ([SEM] `turns`, measured on RDNA2).
/// The value between is the exact one rounded: the hardware's is approximate (an approximate
/// result: see `approx`).
pub fn turns(m: Mode, x: u32, cosine: bool) -> u32 {
    let x = ftz(m, x);
    if nan32(x) || x & 0x7FFF_FFFF == 0x7F80_0000 {
        return 0xFFC0_0000;
    }
    if x & 0x7FFF_FFFF == 0 {
        return if cosine { 0x3F80_0000 } else { x };
    }
    let f = f64::from(fl(x));
    let part = f - f.round_ties_even();
    if part.abs() == if cosine { 0.25 } else { 0.5 } || !cosine && part == 0.0 {
        return 0;
    }
    let a = part * std::f64::consts::TAU;
    bias32(wr(m, (if cosine { a.cos() } else { a.sin() }) as f32))
}

/// The transcendental and reciprocal family on f32 ([SEM] `transcendental`): NaN quieted,
/// rsq(-0) = -inf, log(0) = -inf. Values are the exact ones rounded once; the hardware's are
/// within its stated error ([ISA]: 1 ULP), so results derived from them are approximate.
pub fn transcendental32(m: Mode, op: &str, x: u32) -> u32 {
    let x = ftz(m, x);
    let f = f64::from(fl(x));
    if nan32(x) {
        return x | 0x0040_0000;
    }
    let r = match op {
        "rcp" | "rcp_iflag" => 1.0 / f,
        "rsq" if x == 0x8000_0000 => f64::NEG_INFINITY,
        "rsq" => 1.0 / f.sqrt(),
        "sqrt" => f.sqrt(),
        "log" if f == 0.0 => f64::NEG_INFINITY,
        "log" => f.log2(),
        "exp" => f.exp2(),
        _ => unreachable!("{op}"),
    };
    bias32(wr(m, r as f32))
}

pub fn transcendental16(m: Mode, op: &str, x: u32) -> u32 {
    let x = ftz16(m, x);
    if nan16(x) {
        return x | 0x0200;
    }
    let f = f64::from(f16_to_f32(x));
    let r = match op {
        "rcp" => 1.0 / f,
        "rsq" if x == 0x8000 => f64::NEG_INFINITY,
        "rsq" => 1.0 / f.sqrt(),
        "sqrt" => f.sqrt(),
        "log" if f == 0.0 => f64::NEG_INFINITY,
        "log" => f.log2(),
        "exp" => f.exp2(),
        _ => unreachable!("{op}"),
    };
    bias16(f64_to_f16_mode(m, r, false))
}

/// The rounding family on f32: NaN passes, denormals flushed first.
pub fn round32(m: Mode, op: &str, x: u32) -> u32 {
    let x = ftz(m, x);
    if nan32(x) {
        return x;
    }
    let f = fl(x);
    let r = match op {
        "trunc" => f.trunc(),
        "ceil" => f.ceil(),
        "floor" => f.floor(),
        "rndne" => f.round_ties_even(),
        _ => unreachable!("{op}"),
    };
    wr(m, r)
}

/// `v_ldexp_f32`: x * 2^e, exactly, then rounded ([ISA] V_LDEXP_F32).
pub fn ldexp32(m: Mode, x: u32, e: i32) -> u32 {
    let x = ftz(m, x);
    if nan32(x) {
        return x | 0x0040_0000;
    }
    let f = f64::from(fl(x));
    let e = e.clamp(-1100, 1100);
    // Two steps keep the intermediate finite and exact.
    let r = f * 2f64.powi(e / 2) * 2f64.powi(e - e / 2);
    wr(m, r as f32)
}

/// The cube map family ([ISA] V_CUBEID_F32 ... V_CUBEMA_F32), as LLVM's
/// `AMDGPUInstCombine` constant folding computes them.
pub fn cube(op: &str, x: f32, y: f32, z: f32) -> f32 {
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    match op {
        "cubeid" => {
            if az >= ax && az >= ay {
                if z < 0.0 { 5.0 } else { 4.0 }
            } else if ay >= ax {
                if y < 0.0 { 3.0 } else { 2.0 }
            } else if x < 0.0 {
                1.0
            } else {
                0.0
            }
        }
        "cubema" => {
            if az >= ax && az >= ay {
                2.0 * z
            } else if ay >= ax {
                2.0 * y
            } else {
                2.0 * x
            }
        }
        "cubesc" => {
            if az >= ax && az >= ay {
                if z < 0.0 { -x } else { x }
            } else if ay >= ax {
                x
            } else if x < 0.0 {
                z
            } else {
                -z
            }
        }
        "cubetc" => {
            if az >= ax && az >= ay {
                -y
            } else if ay >= ax {
                if y < 0.0 { -z } else { z }
            } else {
                -y
            }
        }
        _ => unreachable!("{op}"),
    }
}

thread_local! {
    static BIAS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    static NEAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static NEAR_DW: std::cell::RefCell<std::collections::HashSet<u64>> = std::cell::RefCell::new(std::collections::HashSet::new());
}
/// Interval mode: shifts every transcendental result (rcp, rsq, sqrt, exp, log, sin, cos) by
/// `ulps` ULPs, f32 and f16 alike, on this thread (0 = the exact ones rounded). The judge reruns
/// a program at -2 and +2 to learn how far the consoles and Metals approximate units can move
/// what is derived from them (`docs/approx-groups.md`).
pub fn set_bias(ulps: i32) {
    BIAS.with(|b| b.set(ulps));
}
fn shift_key(x: u32, bits: u32, by: i32) -> u32 {
    let (top, mask) = (1u32 << (bits - 1), (1u32 << (bits - 1)) - 1);
    let key = if x & top != 0 { top - (x & mask) } else { x | top };
    let k = i64::from(key) + i64::from(by);
    let k = k.clamp(0, (i64::from(top) << 1) - 1) as u32;
    if k >= top { k & mask } else { top | (top - k) }
}
/// A finite non-zero result moved by the bias; zeros, infinities and NaNs stay.
fn bias32(r: u32) -> u32 {
    let by = BIAS.with(|b| b.get());
    if by == 0 || r & 0x7FFF_FFFF == 0 || r & 0x7F80_0000 == 0x7F80_0000 {
        return r;
    }
    shift_key(r, 32, by)
}
fn bias16(r: u32) -> u32 {
    let by = BIAS.with(|b| b.get());
    if by == 0 || r & 0x7FFF == 0 || r & 0x7C00 == 0x7C00 {
        return r;
    }
    shift_key(r & 0xFFFF, 16, by)
}
/// Notes a float compare of a value derived from an approximate operation: when the two
/// operands are within 2 ULP (f16: 2 half ULPs), the consoles and Metals different errors may
/// decide it differently, so the branch it feeds may flip legitimately.
pub fn note_compare(bits: u32, a: u32, b: u32) -> bool {
    let near = if bits == 16 {
        let key = |x: u32| if x >> 15 & 1 != 0 { 0x8000 - (x & 0x7FFF) } else { x | 0x8000 };
        key(a & 0xFFFF).abs_diff(key(b & 0xFFFF)) <= 2
    } else {
        crate::compare::ulps(a, b) <= crate::compare::ULPS
    };
    if near {
        NEAR.with(|n| n.set(true));
    }
    near
}
/// A store of dword `dw` by a lane that had a near compare (`Wave::near`) is excused in interval
/// mode; any later store of it by another lane is not.
pub fn note_store(dw: u64, near: bool) {
    NEAR_DW.with(|s| {
        if near {
            s.borrow_mut().insert(dw);
        } else {
            s.borrow_mut().remove(&dw);
        }
    });
}
/// The dwords last stored by a lane with a near compare since the last call; clears them.
pub fn take_near_dw() -> std::collections::HashSet<u64> {
    NEAR_DW.with(|s| std::mem::take(&mut *s.borrow_mut()))
}
/// Whether a tainted float compare was near-equal since the last call; clears it.
pub fn take_near() -> bool {
    NEAR.with(|n| n.replace(false))
}
