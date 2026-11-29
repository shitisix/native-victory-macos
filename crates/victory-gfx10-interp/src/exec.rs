//! One instruction of one wave: the program, the shared state an instruction touches, and
//! the scalar unit (SOP1, SOP2, SOPC, SOPK, SOPP, SMEM).

use std::collections::{HashMap, HashSet};

use crate::float::Mode;
use crate::image::Images;
use crate::memory::{Memory, StoreLog};
use crate::wave::{EXEC, M0, NULL, State, Ty, Wave};
use victory_shader::gfx10::{self, Encoding, Fields, Instruction, Operand};

/// Why execution stopped before the end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// An opcode or feature the interpreter does not model (yet): this list drives its growth.
    Unsupported { pc: usize, what: String },
    /// The program did something the console would fault on or never finish.
    Fault { pc: usize, what: String },
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::Unsupported { pc, what } => write!(f, "unsupported at {pc:#x}: {what}"),
            Stop::Fault { pc, what } => write!(f, "fault at {pc:#x}: {what}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Next,
    Barrier,
    End,
}

#[derive(Debug, Clone)]
pub struct Decoded {
    pub inst: Instruction,
    pub fields: Fields,
    pub name: &'static str,
}

/// A decoded program: the translator's own decoder (`victory_shader::gfx10`), which follows
/// control flow from offset 0 (so constant data after the end is not taken for code).
#[derive(Debug, Clone)]
pub struct Program {
    pub wave64: bool,
    pub code: Vec<u8>,
    pub insts: Vec<Decoded>,
    at: HashMap<usize, usize>,
}

impl Program {
    pub fn new(code: &[u8], wave64: bool) -> Result<Program, victory_shader::ShaderError> {
        let list = gfx10::decode(code)?;
        let mut insts = Vec::with_capacity(list.len());
        let mut at = HashMap::new();
        for inst in list {
            at.insert(inst.offset, insts.len());
            let fields = inst.fields(wave64);
            let name = inst.name().unwrap_or("?");
            insts.push(Decoded { inst, fields, name });
        }
        Ok(Program { wave64, code: code.to_vec(), insts, at })
    }

    pub fn from_words(words: &[u32], wave64: bool) -> Result<Program, victory_shader::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Program::new(&code, wave64)
    }

    pub fn at(&self, pc: usize) -> Option<&Decoded> {
        self.at.get(&pc).map(|&i| &self.insts[i])
    }
}

/// What one instruction may touch beyond its wave.
pub struct Ctx<'a> {
    pub program: &'a Program,
    pub mem: &'a mut dyn Memory,
    pub images: &'a mut dyn Images,
    /// The group's LDS.
    pub lds: &'a mut Vec<u8>,
    /// Approximate dwords of LDS (byte address / 4).
    pub lds_taint: &'a mut HashSet<u32>,
    /// Which LDS bytes the program has written, and whether it read one it had not (undefined
    /// on the console; the interpreter's zero is only a choice).
    pub lds_written: &'a mut Vec<bool>,
    pub lds_undefined: &'a mut bool,
    pub log: &'a mut StoreLog,
    /// Approximate dwords of memory (address / 4).
    pub taint: &'a mut HashSet<u64>,
    pub group: [u32; 3],
    /// What a pixel shader launch holds ([`crate::pixel`]); none for compute.
    pub ps: Option<&'a mut crate::pixel::PsCtx>,
}

/// The GPU address of the program's code (what `s_getpc_b64` gives at offset 0): code is
/// readable there ([`crate::group`] maps it), for the constant tables compilers put after it.
pub const CODE_BASE: u64 = 0x7FF0_0000_0000;

/// `VICTORY_INTERP_TRACE=<gx>,<gy>,<gz>,<wave>,<lane>`: prints, for that lane, each instruction's
/// pc, name and the VGPRs it changed (a judge aid, off by default).
fn trace_target() -> Option<[u32; 5]> {
    static T: std::sync::OnceLock<Option<[u32; 5]>> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let v = std::env::var("VICTORY_INTERP_TRACE").ok()?;
        let p: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (p.len() == 5).then(|| [p[0], p[1], p[2], p[3], p[4]])
    })
}

pub fn step(w: &mut Wave, cx: &mut Ctx) -> Result<Event, Stop> {
    let Some(t) = trace_target() else { return step_inner(w, cx) };
    if cx.group != [t[0], t[1], t[2]] || w.index != t[3] {
        return step_inner(w, cx);
    }
    let lane = t[4] as usize;
    let pc = w.pc;
    let before: Vec<u32> = w.v.iter().map(|r| r[lane]).collect();
    let name = cx.program.at(pc).map(|d| d.name).unwrap_or("?");
    let exec = w.exec();
    let r = step_inner(w, cx);
    let mut ch = String::new();
    for (i, r) in w.v.iter().enumerate() {
        if r[lane] != before[i] {
            ch += &format!(" v{i}={:#010x}({})", r[lane], f32::from_bits(r[lane]));
        }
    }
    eprintln!("TRACE {pc:#06x} {name} exec_lane={}{ch} vcc={:#x}", exec >> lane & 1, w.s[106]);
    r
}

fn step_inner(w: &mut Wave, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = w.pc;
    let Some(d) = cx.program.at(pc) else {
        return Err(Stop::Fault { pc, what: "no instruction at the program counter".into() });
    };
    w.pc = pc + 4 * d.inst.words.len();
    w.steps += 1;
    cx.log.pcs.insert(pc);
    let d = d.clone();
    match d.inst.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => sop(w, &d, cx),
        Encoding::Sopp => sopp(w, &d),
        Encoding::Smem => smem(w, &d, cx),
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
            crate::valu::valu(w, &d, cx)
        }
        Encoding::Ds => crate::mem::ds(w, &d, cx),
        Encoding::Mubuf | Encoding::Mtbuf => crate::mem::buffer(w, &d, cx),
        Encoding::Flat | Encoding::Global | Encoding::Scratch => crate::mem::flat(w, &d, cx),
        Encoding::Mimg => crate::image::mimg(w, &d, cx),
        Encoding::Vintrp => crate::pixel::vintrp(w, &d, cx),
        Encoding::Exp => crate::pixel::export(w, &d, cx),
    }
}

fn un(pc: usize, what: impl Into<String>) -> Stop {
    Stop::Unsupported { pc, what: what.into() }
}

/// The scalar destination of `f`, if any: (code, dwords).
fn sdst(f: &Fields) -> Option<(u8, u8)> {
    match f {
        Fields::Sop { dst: Some(Operand::Scalar { code, dwords }), .. } => Some((*code, *dwords)),
        _ => None,
    }
}

fn write_s(w: &mut Wave, code: u8, dwords: u8, x: u64, approx: bool) {
    w.set_sreg(code, x as u32, approx);
    if dwords >= 2 {
        w.set_sreg(code + 1, (x >> 32) as u32, approx);
    }
}

/// The hardware register field of `s_getreg`/`s_setreg`: (id, offset, size).
fn hwreg(imm: u16) -> (u16, u32, u32) {
    (imm & 0x3F, u32::from(imm >> 6 & 0x1F), u32::from(imm >> 11 & 0x1F) + 1)
}

fn sop(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let Fields::Sop { src, imm, .. } = &d.fields else { unreachable!() };
    let dst = sdst(&d.fields);
    let wide = |k: usize| match src.get(k) {
        Some(Operand::Scalar { dwords, .. }) => *dwords >= 2,
        _ => false,
    };
    let ty = |k: usize| {
        if name.ends_with("_i64") {
            Ty::I64
        } else if wide(k) || name.ends_with("_b64") || name.ends_with("_u64") {
            Ty::B64
        } else {
            Ty::B32
        }
    };
    let mut t = false;
    let mut get = |k: usize| -> Result<u64, Stop> {
        let op = *src.get(k).ok_or_else(|| un(pc, format!("{name}: a missing operand")))?;
        let (x, tk) = w.scalar_src(op, ty(k)).map_err(|e| un(pc, e))?;
        t |= tk;
        Ok(x)
    };
    let lanes64 = w.lanes == 64;
    let exec = w.exec();
    let sk = imm.map(|i| i as i16 as i32 as u32);
    // (result, SCC) of the plain operations; None: handled below.
    let b64 = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
    let mask = if b64 { u64::MAX } else { 0xFFFF_FFFF };
    let nz = |x: u64| x & mask != 0;
    macro_rules! out {
        ($r:expr, $scc:expr) => {{
            let r: u64 = $r;
            let scc: Option<bool> = $scc;
            if let Some((code, dwords)) = dst {
                write_s(w, code, dwords, r, t);
            }
            if let Some(c) = scc {
                w.scc = c;
                w.scct = t;
            }
            return Ok(Event::Next);
        }};
    }
    // EXEC-modifying forms ([ISA] S_AND_SAVEEXEC_B64 etc.): `sdst` gets the old EXEC (the new
    // one for `*_wrexec`), EXEC the result, SCC whether it is not zero.
    if let Some(op) = name.strip_prefix("s_").and_then(|n| n.strip_suffix(if lanes64 { "_b64" } else { "_b32" })) {
        let wrexec = op.ends_with("_wrexec");
        if let Some(op) = op.strip_suffix("_saveexec").or(op.strip_suffix("_wrexec")) {
            let s0 = get(0)? & w.lane_mask();
            let e = exec;
            let r = match op {
                "and" => s0 & e,
                "or" => s0 | e,
                "xor" => s0 ^ e,
                "andn2" => s0 & !e,
                "orn2" => s0 | !e,
                "nand" => !(s0 & e),
                "nor" => !(s0 | e),
                "xnor" => !(s0 ^ e),
                "andn1" => !s0 & e,
                "orn1" => !s0 | e,
                _ => return Err(un(pc, name)),
            } & w.lane_mask();
            let saved = if wrexec { r } else { e };
            if let Some((code, dwords)) = dst {
                write_s(w, code, dwords, saved, false);
            }
            w.set_mask_at(EXEC, r);
            w.scc = r != 0;
            w.scct = false;
            return Ok(Event::Next);
        }
    }
    match name {
        "s_mov_b32" | "s_mov_b64" => out!(get(0)?, None),
        "s_cmov_b32" | "s_cmov_b64" => {
            let x = get(0)?;
            if w.scc {
                out!(x, None)
            }
            return Ok(Event::Next);
        }
        "s_not_b32" | "s_not_b64" => {
            let r = !get(0)? & mask;
            out!(r, Some(nz(r)))
        }
        "s_wqm_b32" | "s_wqm_b64" => {
            let x = get(0)?;
            let mut r = 0u64;
            for q in 0..16 {
                if x >> (4 * q) & 0xF != 0 {
                    r |= 0xF << (4 * q);
                }
            }
            let r = r & mask;
            out!(r, Some(nz(r)))
        }
        "s_brev_b32" => out!(u64::from((get(0)? as u32).reverse_bits()), None),
        "s_brev_b64" => out!(get(0)?.reverse_bits(), None),
        "s_bcnt0_i32_b32" => {
            let r = u64::from((!get(0)? as u32).count_ones());
            out!(r, Some(r != 0))
        }
        "s_bcnt0_i32_b64" => {
            let r = u64::from((!get(0)?).count_ones());
            out!(r, Some(r != 0))
        }
        "s_bcnt1_i32_b32" => {
            let r = u64::from((get(0)? as u32).count_ones());
            out!(r, Some(r != 0))
        }
        "s_bcnt1_i32_b64" => {
            let r = u64::from(get(0)?.count_ones());
            out!(r, Some(r != 0))
        }
        // First zero or one bit from the bottom, -1 for none ([ISA] S_FF1_I32_B32).
        "s_ff0_i32_b32" => {
            let x = !(get(0)? as u32);
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.trailing_zeros()) }, None)
        }
        "s_ff0_i32_b64" => {
            let x = !get(0)?;
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.trailing_zeros()) }, None)
        }
        "s_ff1_i32_b32" => {
            let x = get(0)? as u32;
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.trailing_zeros()) }, None)
        }
        "s_ff1_i32_b64" => {
            let x = get(0)?;
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.trailing_zeros()) }, None)
        }
        "s_flbit_i32_b32" => {
            let x = get(0)? as u32;
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.leading_zeros()) }, None)
        }
        "s_flbit_i32_b64" => {
            let x = get(0)?;
            out!(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.leading_zeros()) }, None)
        }
        // From the top, the first bit that differs from the sign; -1 for 0 and -1.
        "s_flbit_i32" => {
            let x = get(0)? as u32;
            let r = if x == 0 || x == u32::MAX { u32::MAX } else if (x as i32) < 0 { (!x).leading_zeros() } else { x.leading_zeros() };
            out!(u64::from(r), None)
        }
        "s_flbit_i32_i64" => {
            let x = get(0)?;
            let r = if x == 0 || x == u64::MAX { u32::MAX } else if (x as i64) < 0 { (!x).leading_zeros() } else { x.leading_zeros() };
            out!(u64::from(r), None)
        }
        "s_sext_i32_i8" => out!(u64::from(get(0)? as u8 as i8 as i32 as u32), None),
        "s_sext_i32_i16" => out!(u64::from(get(0)? as u16 as i16 as i32 as u32), None),
        "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
            let (code, dwords) = dst.ok_or_else(|| un(pc, name))?;
            let bit = get(0)? & if dwords == 2 { 63 } else { 31 };
            let old = u64::from(w.sreg(code)) | if dwords == 2 { u64::from(w.sreg(code + 1)) << 32 } else { 0 };
            let r = if name.starts_with("s_bitset1") { old | 1 << bit } else { old & !(1 << bit) };
            out!(r, None)
        }
        "s_abs_i32" => {
            let r = u64::from((get(0)? as u32 as i32).wrapping_abs() as u32);
            out!(r, Some(r != 0))
        }
        "s_bitreplicate_b64_b32" => {
            let a = get(0)? as u32;
            out!((0..32).fold(0u64, |r, k| r | (u64::from(a >> k & 1) * (3 << (2 * k)))), None)
        }
        "s_quadmask_b32" | "s_quadmask_b64" => {
            let x = get(0)?;
            let n = if name.ends_with("b64") { 16 } else { 8 };
            let r = (0..n).fold(0u64, |r, q| r | u64::from(x >> (4 * q) & 0xF != 0) << q);
            out!(r, Some(r != 0))
        }
        "s_getpc_b64" => out!(crate::exec::CODE_BASE + w.pc as u64, None),
        "s_setpc_b64" | "s_swappc_b64" => {
            let target = get(0)?;
            if name == "s_swappc_b64" {
                if let Some((code, dwords)) = dst {
                    write_s(w, code, dwords, CODE_BASE + w.pc as u64, false);
                }
            }
            let off = target.wrapping_sub(CODE_BASE);
            if off >= cx.program.code.len() as u64 || cx.program.at(off as usize).is_none() {
                return Err(un(pc, format!("{name} to {target:#x}: code the decoder did not reach")));
            }
            w.pc = off as usize;
            return Ok(Event::Next);
        }
        "s_movrels_b32" | "s_movrels_b64" => {
            let Some(Operand::Scalar { code, .. }) = src.first().copied() else { return Err(un(pc, name)) };
            let at = u32::from(code) + w.s[usize::from(M0)];
            if at >= 106 {
                return Err(Stop::Fault { pc, what: format!("{name} past the SGPRs") });
            }
            let lo = u64::from(w.s[at as usize]);
            let hi = if name.ends_with("b64") { u64::from(w.s[at as usize + 1]) << 32 } else { 0 };
            out!(lo | hi, None)
        }
        "s_movreld_b32" | "s_movreld_b64" => {
            let x = get(0)?;
            let (code, dwords) = dst.ok_or_else(|| un(pc, name))?;
            let at = u32::from(code) + w.s[usize::from(M0)];
            if at >= 106 {
                return Err(Stop::Fault { pc, what: format!("{name} past the SGPRs") });
            }
            write_s(w, at as u8, dwords, x, t);
            return Ok(Event::Next);
        }
        // ---- SOP2 ----
        "s_add_u32" => {
            let x = get(0)? + get(1)?;
            out!(x & 0xFFFF_FFFF, Some(x >> 32 != 0))
        }
        "s_sub_u32" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(a.wrapping_sub(b) & 0xFFFF_FFFF, Some(b > a))
        }
        "s_addc_u32" => {
            let x = get(0)? + get(1)? + u64::from(w.scc);
            out!(x & 0xFFFF_FFFF, Some(x >> 32 != 0))
        }
        "s_subb_u32" => {
            let (a, b) = (get(0)?, get(1)? + u64::from(w.scc));
            out!(a.wrapping_sub(b) & 0xFFFF_FFFF, Some(b > a))
        }
        // SCC: the signed overflow ([ISA] S_ADD_I32; [SEM] scalar probes).
        "s_add_i32" => {
            let (r, o) = (get(0)? as i32).overflowing_add(get(1)? as i32);
            out!(u64::from(r as u32), Some(o))
        }
        "s_sub_i32" => {
            let (r, o) = (get(0)? as i32).overflowing_sub(get(1)? as i32);
            out!(u64::from(r as u32), Some(o))
        }
        // SCC: whether the first operand was chosen ([ISA] S_MIN_U32; [SEM]).
        "s_min_u32" => {
            let (a, b) = (get(0)? as u32, get(1)? as u32);
            out!(u64::from(a.min(b)), Some(a < b))
        }
        "s_max_u32" => {
            let (a, b) = (get(0)? as u32, get(1)? as u32);
            out!(u64::from(a.max(b)), Some(a > b))
        }
        "s_min_i32" => {
            let (a, b) = (get(0)? as i32, get(1)? as i32);
            out!(u64::from(a.min(b) as u32), Some(a < b))
        }
        "s_max_i32" => {
            let (a, b) = (get(0)? as i32, get(1)? as i32);
            out!(u64::from(a.max(b) as u32), Some(a > b))
        }
        "s_cselect_b32" | "s_cselect_b64" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(if w.scc { a } else { b }, None)
        }
        "s_and_b32" | "s_and_b64" => {
            let r = get(0)? & get(1)? & mask;
            out!(r, Some(nz(r)))
        }
        "s_or_b32" | "s_or_b64" => {
            let r = (get(0)? | get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_xor_b32" | "s_xor_b64" => {
            let r = (get(0)? ^ get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_andn2_b32" | "s_andn2_b64" => {
            let r = get(0)? & !get(1)? & mask;
            out!(r, Some(nz(r)))
        }
        "s_orn2_b32" | "s_orn2_b64" => {
            let r = (get(0)? | !get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_nand_b32" | "s_nand_b64" => {
            let r = !(get(0)? & get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_nor_b32" | "s_nor_b64" => {
            let r = !(get(0)? | get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_xnor_b32" | "s_xnor_b64" => {
            let r = !(get(0)? ^ get(1)?) & mask;
            out!(r, Some(nz(r)))
        }
        "s_lshl_b32" => {
            let r = (get(0)? << (get(1)? & 31)) & 0xFFFF_FFFF;
            out!(r, Some(r != 0))
        }
        "s_lshl_b64" => {
            let r = get(0)? << (get(1)? & 63);
            out!(r, Some(r != 0))
        }
        "s_lshr_b32" => {
            let r = (get(0)? & 0xFFFF_FFFF) >> (get(1)? & 31);
            out!(r, Some(r != 0))
        }
        "s_lshr_b64" => {
            let r = get(0)? >> (get(1)? & 63);
            out!(r, Some(r != 0))
        }
        "s_ashr_i32" => {
            let r = u64::from(((get(0)? as i32) >> (get(1)? & 31)) as u32);
            out!(r, Some(r != 0))
        }
        "s_ashr_i64" => {
            let r = ((get(0)? as i64) >> (get(1)? & 63)) as u64;
            out!(r, Some(r != 0))
        }
        "s_bfm_b32" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(u64::from(((1u64 << (a & 31)) as u32).wrapping_sub(1) << (b & 31)), None)
        }
        // Both counts read six bits ([SEM] `s_bfm_b64`).
        "s_bfm_b64" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(((1u64 << (a & 63)).wrapping_sub(1)) << (b & 63), None)
        }
        "s_mul_i32" => out!(u64::from((get(0)? as u32).wrapping_mul(get(1)? as u32)), None),
        "s_mul_hi_u32" => out!((get(0)? & 0xFFFF_FFFF) * (get(1)? & 0xFFFF_FFFF) >> 32, None),
        "s_mul_hi_i32" => out!(u64::from(((i64::from(get(0)? as i32) * i64::from(get(1)? as i32)) >> 32) as u32), None),
        // Field at src1[4:0] (64-bit: [5:0]) of width src1[22:16] ([ISA] S_BFE_U32; [SEM]).
        "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
            let (a, b) = (get(0)?, get(1)?);
            let w64 = name.ends_with("64");
            let bits = if w64 { 64 } else { 32 };
            let o = b & if w64 { 63 } else { 31 };
            let wd = (b >> 16 & 0x7F) as u32;
            let signed = name.contains("_i");
            let x = if signed {
                if w64 { ((a as i64) >> o) as u64 } else { u64::from(((a as i32) >> o) as u32) }
            } else {
                (a & mask) >> o
            };
            let r = if wd == 0 {
                0
            } else if wd >= bits {
                x & mask
            } else {
                let f = x & ((1u64 << wd) - 1);
                if signed && f >> (wd - 1) & 1 != 0 { (f | !((1u64 << wd) - 1)) & mask } else { f }
            };
            out!(r, Some(r != 0))
        }
        "s_absdiff_i32" => {
            let r = u64::from((get(0)? as i32).wrapping_sub(get(1)? as i32).wrapping_abs() as u32);
            out!(r, Some(r != 0))
        }
        // SCC: whether (S0 << n) + S1 in 64 bits reaches 2^32 ([ISA]; [SEM] `shift_add`).
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = u32::from(name.as_bytes()[6] - b'0');
            let x = ((get(0)? & 0xFFFF_FFFF) << n) + (get(1)? & 0xFFFF_FFFF);
            out!(x & 0xFFFF_FFFF, Some(x >> 32 != 0))
        }
        "s_pack_ll_b32_b16" => {
            let (a, b) = (get(0)?, get(1)?);
            out!((b & 0xFFFF) << 16 | a & 0xFFFF, None)
        }
        "s_pack_lh_b32_b16" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(b & 0xFFFF_0000 | a & 0xFFFF, None)
        }
        "s_pack_hh_b32_b16" => {
            let (a, b) = (get(0)?, get(1)?);
            out!(b & 0xFFFF_0000 | (a >> 16) & 0xFFFF, None)
        }
        // ---- SOPC ----
        "s_cmp_eq_i32" | "s_cmp_eq_u32" | "s_cmp_lg_i32" | "s_cmp_lg_u32" | "s_cmp_gt_i32" | "s_cmp_ge_i32"
        | "s_cmp_lt_i32" | "s_cmp_le_i32" | "s_cmp_gt_u32" | "s_cmp_ge_u32" | "s_cmp_lt_u32" | "s_cmp_le_u32"
        | "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
            let (a, b) = (get(0)?, get(1)?);
            let ord = if name.ends_with("_i32") {
                (a as u32 as i32).cmp(&(b as u32 as i32))
            } else if name.ends_with("_u64") {
                a.cmp(&b)
            } else {
                (a as u32).cmp(&(b as u32))
            };
            let r = cmp_by(&name[6..8], ord);
            w.scc = r;
            w.scct = t;
            return Ok(Event::Next);
        }
        "s_bitcmp0_b32" | "s_bitcmp1_b32" | "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
            let (a, b) = (get(0)?, get(1)?);
            let bit = a >> (b & if name.ends_with("b64") { 63 } else { 31 }) & 1;
            w.scc = (bit != 0) == name.starts_with("s_bitcmp1");
            w.scct = t;
            return Ok(Event::Next);
        }
        // ---- SOPK ----
        "s_movk_i32" => out!(u64::from(sk.unwrap()), None),
        "s_cmovk_i32" => {
            if w.scc {
                out!(u64::from(sk.unwrap()), None)
            }
            return Ok(Event::Next);
        }
        "s_addk_i32" => {
            let (code, _) = dst.ok_or_else(|| un(pc, name))?;
            let (r, o) = (w.sreg(code) as i32).overflowing_add(sk.unwrap() as i32);
            t = w.st[usize::from(code)];
            out!(u64::from(r as u32), Some(o))
        }
        "s_mulk_i32" => {
            let (code, _) = dst.ok_or_else(|| un(pc, name))?;
            t = w.st[usize::from(code)];
            out!(u64::from(w.sreg(code).wrapping_mul(sk.unwrap())), None)
        }
        _ if name.starts_with("s_cmpk_") => {
            let a = get(0)? as u32;
            let i = imm.unwrap();
            let ord = if name.ends_with("_i32") { (a as i32).cmp(&i32::from(i as i16)) } else { a.cmp(&u32::from(i)) };
            w.scc = cmp_by(&name[7..9], ord);
            w.scct = t;
            return Ok(Event::Next);
        }
        "s_call_b64" => {
            if let Some((code, dwords)) = dst {
                write_s(w, code, dwords, CODE_BASE + w.pc as u64, false);
            }
            let target = (w.pc as i64 + 4 * i64::from(imm.unwrap() as i16)) as usize;
            w.pc = target;
            return Ok(Event::Next);
        }
        "s_getreg_b32" => {
            let (id, off, size) = hwreg(imm.unwrap());
            let value = match id {
                1 => w.mode.0,
                _ => return Err(un(pc, format!("s_getreg_b32 of hardware register {id}"))),
            };
            let field = (value >> off) & ((1u64 << size) - 1) as u32;
            out!(u64::from(field), None)
        }
        "s_setreg_b32" | "s_setreg_imm32_b32" => {
            let (id, off, size) = hwreg(imm.unwrap());
            let x = get(0)? as u32;
            // 20 and 21: FLAT_SCR_LO/HI ([LLVM] GFX10 `ID_FLAT_SCR_*`), the scratch base: no
            // effect here (scratch is unsupported).
            if matches!(id, 20 | 21) {
                return Ok(Event::Next);
            }
            if id != 1 {
                return Err(un(pc, format!("{name} of hardware register {id}")));
            }
            let fm = (((1u64 << size) - 1) as u32) << off;
            w.mode = Mode(w.mode.0 & !fm | (x << off) & fm);
            round_modelled(w.mode.round()).map_err(|what| un(pc, what))?;
            return Ok(Event::Next);
        }
        "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" | "s_version" => {
            Ok(Event::Next)
        }
        _ => Err(un(pc, name)),
    }
}

/// MODE FP_ROUND (bits 3:0) the interpreter models: f32 to nearest even; f16 and f64 to nearest
/// even or toward zero (+inf and -inf are not modelled).
fn round_modelled(round: u32) -> Result<(), String> {
    if round & 3 != 0 || matches!(round >> 2 & 3, 1 | 2) {
        return Err(format!("float round mode {round:#x}"));
    }
    Ok(())
}

fn cmp_by(op: &str, ord: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::*;
    match op {
        "eq" => ord == Equal,
        "lg" => ord != Equal,
        "gt" => ord == Greater,
        "ge" => ord != Less,
        "lt" => ord == Less,
        "le" => ord != Greater,
        _ => false,
    }
}

fn sopp(w: &mut Wave, d: &Decoded) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let Fields::Sopp { imm } = d.fields else { unreachable!() };
    let target = || (w.pc as i64 + 4 * i64::from(imm as i16)) as usize;
    let branch = |w: &mut Wave, taken: bool| {
        if taken {
            w.pc = (w.pc as i64 + 4 * i64::from(imm as i16)) as usize;
        }
        Ok(Event::Next)
    };
    match d.name {
        "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end" => {
            w.state = State::Done;
            Ok(Event::End)
        }
        "s_branch" => {
            w.pc = target();
            Ok(Event::Next)
        }
        "s_cbranch_scc0" => branch(w, !w.scc),
        "s_cbranch_scc1" => branch(w, w.scc),
        "s_cbranch_vccz" => branch(w, w.vcc() == 0),
        "s_cbranch_vccnz" => branch(w, w.vcc() != 0),
        "s_cbranch_execz" => branch(w, w.exec() == 0),
        "s_cbranch_execnz" => branch(w, w.exec() != 0),
        "s_barrier" => Ok(Event::Barrier),
        // GFX10 `s_round_mode` and `s_denorm_mode` set MODE[3:0] and MODE[7:4] ([ISA] SOPP).
        "s_round_mode" => {
            // f32 to nearest even; f16/f64 to nearest even or toward zero (the +inf and -inf
            // modes are not modelled).
            round_modelled(u32::from(imm & 0xF)).map_err(|what| un(pc, what))?;
            w.mode = Mode(w.mode.0 & !0xF | u32::from(imm & 0xF));
            Ok(Event::Next)
        }
        "s_denorm_mode" => {
            w.mode = Mode(w.mode.0 & !0xF0 | u32::from(imm & 0xF) << 4);
            Ok(Event::Next)
        }
        "s_nop" | "s_waitcnt" | "s_sleep" | "s_setprio" | "s_inst_prefetch" | "s_icache_inv" | "s_clause"
        | "s_wait_idle" | "s_waitcnt_depctr" | "s_incperflevel" | "s_decperflevel" | "s_ttracedata"
        | "s_ttracedata_imm" | "s_setkill" => Ok(Event::Next),
        // A message to the scheduler; compute programs send only `dealloc_vgprs`-style hints.
        "s_sendmsg" => Ok(Event::Next),
        name => Err(un(pc, name)),
    }
}

/// The address and range of a buffer descriptor (V#, [ISA] 8.1.5 "Buffer resource"):
/// (base, stride, records, word 3).
pub fn vsharp(words: [u32; 4]) -> (u64, u32, u32, u32) {
    let base = u64::from(words[0]) | u64::from(words[1] & 0xFFFF) << 32;
    (base, words[1] >> 16 & 0x3FFF, words[2], words[3])
}

fn smem(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let Fields::Smem { data, base, offset, soffset, .. } = d.fields else { unreachable!() };
    match name {
        "s_dcache_inv" | "s_gl1_inv" | "s_dcache_wb" | "s_atc_probe" | "s_atc_probe_buffer" => return Ok(Event::Next),
        _ if name.starts_with("s_dcache_discard") => return Ok(Event::Next),
        "s_memtime" | "s_memrealtime" => return Err(un(pc, format!("{name} (a clock: no fixed result)"))),
        _ => {}
    }
    let Some(Operand::Scalar { code: dcode, dwords: n }) = data else { return Err(un(pc, name)) };
    if !name.starts_with("s_load_") && !name.starts_with("s_buffer_load_") {
        return Err(un(pc, name));
    }
    let Operand::Scalar { code: bcode, .. } = base else { unreachable!() };
    let soff = match soffset {
        Operand::Scalar { code, .. } if code != NULL => u64::from(w.sreg(code)),
        _ => 0,
    };
    let rel = (i64::from(offset) + soff as i64) as u64;
    let taint_base = w.st[usize::from(bcode)];
    let mut out = vec![0u32; usize::from(n)];
    if name.starts_with("s_buffer_") {
        let desc = [w.sreg(bcode), w.sreg(bcode + 1), w.sreg(bcode + 2), w.sreg(bcode + 3)];
        let (addr, stride, records, w3) = vsharp(desc);
        // Out-of-range dwords read 0. The range is `num_records` bytes; GUESS ([ISA] 4.6.1 is
        // silent; Mesa's RADV builds uniform-buffer descriptors with stride 0): a structured
        // descriptor (OOB_SELECT 0, a stride) counts `num_records` elements of `stride` bytes,
        // as the vector loads do. The title reads its structured views with scalar loads
        // (CS_Alpha_Schedule: a 2044-byte element at 0x3ec), so it ranges over the elements.
        // Typed views (OOB_SELECT 1, element count and size) likewise (CS_GpuSorting_Sort reads
        // its count from a one-element R32 view); a raw descriptor (OOB_SELECT 3) is in bytes.
        let range = if stride != 0 && w3 >> 28 & 3 != 3 { u64::from(records) * u64::from(stride) } else { u64::from(records) };
        let rel = rel & !3;
        for (i, o) in out.iter_mut().enumerate() {
            let at = rel + 4 * i as u64;
            if at + 4 > range {
                continue;
            }
            *o = read_u32(cx, pc, addr + at);
        }
    } else {
        let addr = (u64::from(w.sreg(bcode)) | u64::from(w.sreg(bcode + 1) & 0xFFFF) << 32).wrapping_add(rel) & !3;
        for (i, o) in out.iter_mut().enumerate() {
            *o = read_u32(cx, pc, addr + 4 * i as u64);
        }
    }
    for (i, x) in out.into_iter().enumerate() {
        w.set_sreg(dcode + i as u8, x, taint_base);
    }
    Ok(Event::Next)
}

/// A dword of memory, or of the code; zeros (logged) outside both.
pub fn read_u32(cx: &mut Ctx, pc: usize, addr: u64) -> u32 {
    let mut b = [0u8; 4];
    read_bytes(cx, pc, addr, &mut b);
    u32::from_le_bytes(b)
}

pub fn read_bytes(cx: &mut Ctx, pc: usize, addr: u64, out: &mut [u8]) {
    if addr >= CODE_BASE && addr < CODE_BASE + cx.program.code.len() as u64 {
        let at = (addr - CODE_BASE) as usize;
        for (i, b) in out.iter_mut().enumerate() {
            *b = cx.program.code.get(at + i).copied().unwrap_or(0);
        }
        return;
    }
    if cx.mem.read(addr, out).is_err() {
        out.fill(0);
        cx.log.missed.push((pc, addr));
    } else if out.len() >= 4 && out.iter().all(|&b| b == 0xAB) && cx.log.filled.len() < 64 {
        cx.log.filled.push((pc, addr));
    }
}
