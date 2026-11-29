//! Vector memory: LDS (`ds_*`), buffers through descriptors (MUBUF, MTBUF), and flat and
//! global addresses (FLAT, GLOBAL).
//!
//! Lanes are served in lane order within an instruction; for atomics that return the old
//! value this order decides which lane sees which. GUESS: the hardware serialises lanes of
//! one wave in lane order ([ISA] does not say).

use crate::exec::{Ctx, Decoded, Event, Stop, read_bytes, vsharp};
use crate::float::{self, Mode};
use crate::memory::{Store, StoreKind};
use crate::wave::{NULL, Ty, Wave};
use victory_shader::gfx10::{Fields, Operand};

fn un(pc: usize, what: impl Into<String>) -> Stop {
    Stop::Unsupported { pc, what: what.into() }
}

fn vreg(op: Option<Operand>) -> Option<(usize, usize)> {
    match op {
        Some(Operand::Vector { reg, dwords }) => Some((usize::from(reg), usize::from(dwords))),
        _ => None,
    }
}

/// An atomic's new value from the old one and the operands ([ISA] 12.12 / 11: the atomic
/// opcodes), 32 or 64 bits.
pub(crate) fn atomic(op: &str, old: u64, src: u64, cmp: u64, wide: bool, m: Mode) -> Option<u64> {
    let mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
    let (o, s) = (old & mask, src & mask);
    let signed = |x: u64| if wide { x as i64 } else { i64::from(x as u32 as i32) };
    Some(match op {
        "add" => o.wrapping_add(s) & mask,
        "sub" => o.wrapping_sub(s) & mask,
        "rsub" => s.wrapping_sub(o) & mask,
        "smin" | "min_i32" | "min_i64" => if signed(s) < signed(o) { s } else { o },
        "smax" | "max_i32" | "max_i64" => if signed(s) > signed(o) { s } else { o },
        "umin" | "min_u32" | "min_u64" => s.min(o),
        "umax" | "max_u32" | "max_u64" => s.max(o),
        "and" => o & s,
        "or" => o | s,
        "xor" => o ^ s,
        "inc" => if o >= s { 0 } else { o + 1 },
        "dec" => if o == 0 || o > s { s } else { o - 1 },
        "swap" | "wrxchg" => s,
        // cmpswap: the data is {src, cmp} ([ISA] BUFFER_ATOMIC_CMPSWAP).
        "cmpswap" => if o == cmp & mask { s } else { o },
        "fmin" | "min_f32" => u64::from(float::min_max32(m, false, s as u32, o as u32)),
        "fmax" | "max_f32" => u64::from(float::min_max32(m, true, s as u32, o as u32)),
        "add_f32" => u64::from(float::wr(m, float::rd(m, o as u32) + float::rd(m, s as u32))),
        _ => return None,
    })
}

// ---------------------------------------------------------------- LDS

fn lds_read(cx: &mut Ctx, addr: u32, n: usize) -> (u64, bool) {
    let mut x = 0u64;
    let mut t = false;
    for i in 0..n {
        let a = addr as usize + i;
        // Out of range: zero ([ISA] 11.1 "LDS": reads outside the allocation return 0).
        let b = cx.lds.get(a).copied().unwrap_or(0);
        if a < cx.lds.len() && !cx.lds_written.get(a).copied().unwrap_or(false) {
            *cx.lds_undefined = true;
        }
        x |= u64::from(b) << (8 * i);
    }
    for dw in addr / 4..(addr + n as u32).div_ceil(4) {
        t |= cx.lds_taint.contains(&dw);
    }
    (x, t)
}

fn lds_write(cx: &mut Ctx, addr: u32, n: usize, x: u64, t: bool) {
    for i in 0..n {
        let a = addr as usize + i;
        if let Some(b) = cx.lds.get_mut(a) {
            *b = (x >> (8 * i)) as u8;
            if let Some(w) = cx.lds_written.get_mut(a) {
                *w = true;
            }
        }
    }
    for dw in addr / 4..(addr + n as u32).div_ceil(4) {
        if t {
            cx.lds_taint.insert(dw);
        } else {
            cx.lds_taint.remove(&dw);
        }
    }
}

pub fn ds(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let Fields::Ds { dst, addr, data, offset0, offset1, gds } = &d.fields else { unreachable!() };
    if *gds {
        return Err(un(pc, format!("{name} gds")));
    }
    let exec = w.exec();
    let lanes = w.lanes;
    let off16 = u32::from(*offset0) | u32::from(*offset1) << 8;
    let op = name.strip_prefix("ds_").unwrap_or(name);
    let a_reg = vreg(*addr).map(|(r, _)| r);
    let data_regs: Vec<(usize, usize)> = data.iter().filter_map(|o| vreg(Some(*o))).collect();
    let dst_reg = vreg(*dst);
    let addr_of = |w: &Wave, lane: usize| a_reg.map_or(0, |r| w.vreg(r, lane));
    let dval = |w: &Wave, k: usize, lane: usize| -> (u64, bool) {
        let (r, n) = data_regs[k];
        let lo = u64::from(w.vreg(r, lane));
        let hi = if n >= 2 { u64::from(w.vreg(r + 1, lane)) << 32 } else { 0 };
        (lo | hi, w.vtaint(r, lane))
    };
    // Cross-lane forms: no LDS access ([ISA] DS_SWIZZLE_B32, DS_PERMUTE_B32, DS_BPERMUTE_B32).
    match op {
        "swizzle_b32" | "permute_b32" | "bpermute_b32" => {
            let snap = w.clone();
            let (dr, _) = dst_reg.ok_or_else(|| un(pc, name))?;
            let mut results: Vec<Option<(u32, bool)>> = vec![None; lanes];
            match op {
                "swizzle_b32" => {
                    let pattern = off16;
                    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                        let from = if pattern & 0x8000 != 0 {
                            if pattern >> 13 & 3 != 0 {
                                return Err(un(pc, format!("ds_swizzle_b32 mode {pattern:#x}")));
                            }
                            // Quad permute: offset[7:0], two bits per lane of a quad.
                            (lane & !3) | (pattern as usize >> (2 * (lane & 3)) & 3)
                        } else {
                            // Bit masks within 32 lanes: and [4:0], or [9:5], xor [14:10].
                            let (and, or, xor) = (pattern & 31, pattern >> 5 & 31, pattern >> 10 & 31);
                            (lane & !31) | (((lane as u32 & 31 & and) | or) ^ xor) as usize
                        };
                        // The source is the ADDR operand (`ds_swizzle_b32 vdst, vaddr`).
                        let src = a_reg.ok_or_else(|| un(pc, "ds_swizzle_b32 without a source"))?;
                        let (x, t) = if exec >> from & 1 != 0 { (snap.vreg(src, from), snap.vtaint(src, from)) } else { (0, false) };
                        results[lane] = Some((x, t));
                    }
                }
                "bpermute_b32" => {
                    // Each lane reads the lane its address names (bytes / 4), within its 32-lane
                    // half of a wave64 (the repo's `bpermute_reads_an_active_source_in_the_same_half`
                    // states it for the console); an inactive source reads 0.
                    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                        let at = addr_of(&snap, lane).wrapping_add(off16);
                        let from = (lane & !31) | ((at / 4) as usize & 31);
                        let (x, t) = if exec >> from & 1 != 0 { dval(&snap, 0, from) } else { (0, false) };
                        results[lane] = Some((x as u32, t));
                    }
                }
                _ => {
                    // permute: each lane writes its data to the lane its address names; the
                    // highest lane wins a collision; lanes no one writes get 0 (GUESS).
                    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                        results[lane].get_or_insert((0, false));
                    }
                    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                        let at = addr_of(&snap, lane).wrapping_add(off16);
                        let to = (lane & !31) | ((at / 4) as usize & 31);
                        if exec >> to & 1 != 0 {
                            let (x, t) = dval(&snap, 0, lane);
                            results[to] = Some((x as u32, t));
                        }
                    }
                }
            }
            for (lane, r) in results.into_iter().enumerate() {
                if let Some((x, t)) = r {
                    w.set_vreg(dr, lane, x, t);
                }
            }
            return Ok(Event::Next);
        }
        // A counter in LDS at M0[15:0] + offset: EXEC's lane count added (or taken away), the
        // value before returned to every lane ([ISA] DS_APPEND, DS_CONSUME).
        "append" | "consume" => {
            let at = (w.s[usize::from(crate::wave::M0)] & 0xFFFF).wrapping_add(off16);
            let (old, t) = lds_read(cx, at, 4);
            let n = u64::from(exec.count_ones());
            let new = if op == "append" { old.wrapping_add(n) } else { old.wrapping_sub(n) };
            lds_write(cx, at, 4, new & 0xFFFF_FFFF, t);
            if let Some((dr, _)) = dst_reg {
                for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                    w.set_vreg(dr, lane, old as u32, t);
                }
            }
            return Ok(Event::Next);
        }
        // Each lane at M0[15:0] + offset + 4 * lane ([ISA] DS_WRITE_ADDTID_B32).
        "write_addtid_b32" | "read_addtid_b32" => {
            let base = (w.s[usize::from(crate::wave::M0)] & 0xFFFF).wrapping_add(off16);
            for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
                let at = base + 4 * lane as u32;
                if op == "write_addtid_b32" {
                    let (x, t) = dval(w, 0, lane);
                    lds_write(cx, at, 4, x, t);
                } else {
                    let (dr, _) = dst_reg.ok_or_else(|| un(pc, name))?;
                    let (x, t) = lds_read(cx, at, 4);
                    w.set_vreg(dr, lane, x as u32, t);
                }
            }
            return Ok(Event::Next);
        }
        "gws_init" | "gws_barrier" | "ordered_count" => return Err(un(pc, name)),
        "nop" => return Ok(Event::Next),
        _ => {}
    }
    let size = |tok: &str| -> Option<usize> {
        Some(match tok {
            "b8" | "u8" | "i8" => 1,
            "b16" | "u16" | "i16" => 2,
            "b32" | "u32" | "i32" | "f32" => 4,
            "b64" | "u64" | "i64" | "f64" => 8,
            "b96" => 12,
            "b128" => 16,
            _ => return None,
        })
    };
    let tokens: Vec<&str> = op.split('_').collect();
    let elem = tokens.iter().filter_map(|t| size(t)).next().unwrap_or(4);
    let d16_hi = op.ends_with("d16_hi");
    let d16 = op.contains("d16");
    let m = w.mode;
    for lane in (0..lanes).filter(|l| exec >> l & 1 != 0) {
        let base = addr_of(w, lane);
        match tokens[0] {
            "write" | "read" if !tokens[0].is_empty() && !op.starts_with("write2") && !op.starts_with("read2") => {
                let at = base.wrapping_add(off16);
                if tokens[0] == "write" {
                    let (x, t) = if elem > 8 {
                        // b96 / b128: data registers in a row.
                        let (r, _) = data_regs[0];
                        for k in 0..elem / 4 {
                            let x = w.vreg(r + k, lane);
                            lds_write(cx, at + 4 * k as u32, 4, u64::from(x), w.vtaint(r + k, lane));
                        }
                        continue;
                    } else {
                        dval(w, 0, lane)
                    };
                    let x = if d16_hi { x >> 16 } else { x };
                    lds_write(cx, at, elem, x, t);
                } else {
                    let (dr, dn) = dst_reg.ok_or_else(|| un(pc, name))?;
                    if elem > 8 {
                        for k in 0..elem / 4 {
                            let (x, t) = lds_read(cx, at + 4 * k as u32, 4);
                            w.set_vreg(dr + k, lane, x as u32, t);
                        }
                        continue;
                    }
                    let (mut x, t) = lds_read(cx, at, elem);
                    if tokens.get(1).is_some_and(|t| t.starts_with('i')) {
                        x = match elem {
                            1 => x as u8 as i8 as i64 as u64,
                            2 => x as u16 as i16 as i64 as u64,
                            _ => x,
                        };
                    }
                    if d16 {
                        let old = w.vreg(dr, lane);
                        let v = (x as u32) & 0xFFFF;
                        let v = if d16_hi { old & 0xFFFF | v << 16 } else { old & 0xFFFF_0000 | v };
                        w.set_vreg(dr, lane, v, t);
                    } else {
                        w.set_vreg(dr, lane, x as u32, t);
                        if dn >= 2 {
                            w.set_vreg(dr + 1, lane, (x >> 32) as u32, t);
                        }
                    }
                }
            }
            "write2" | "write2st64" | "read2" | "read2st64" => {
                let stride = if tokens[0].ends_with("st64") { 64 * elem as u32 } else { elem as u32 };
                let ats = [base.wrapping_add(u32::from(*offset0) * stride), base.wrapping_add(u32::from(*offset1) * stride)];
                if tokens[0].starts_with("write") {
                    for (k, &at) in ats.iter().enumerate() {
                        let (x, t) = dval(w, k, lane);
                        lds_write(cx, at, elem, x, t);
                    }
                } else {
                    let (dr, _) = dst_reg.ok_or_else(|| un(pc, name))?;
                    let per = elem / 4;
                    for (k, &at) in ats.iter().enumerate() {
                        let (x, t) = lds_read(cx, at, elem);
                        w.set_vreg(dr + k * per, lane, x as u32, t);
                        if per == 2 {
                            w.set_vreg(dr + k * per + 1, lane, (x >> 32) as u32, t);
                        }
                    }
                }
            }
            _ => {
                // Atomics: `ds_<op>[_rtn]_<type>`, `ds_wrxchg_rtn_b32`, `ds_cmpst[_rtn]_b32`,
                // `ds_mskor[_rtn]_b32`.
                let at = base.wrapping_add(off16);
                let rtn = op.contains("_rtn");
                let opname = tokens[0];
                let (old, told) = lds_read(cx, at, elem);
                let (x0, t0) = if data_regs.is_empty() { (0, false) } else { dval(w, 0, lane) };
                let (x1, t1) = if data_regs.len() > 1 { dval(w, 1, lane) } else { (0, false) };
                let wide = elem == 8;
                let new = match opname {
                    // DS_CMPST: memory becomes DATA2 when it equals DATA ([ISA] DS_CMPST_B32).
                    "cmpst" => {
                        if old == x0 { x1 } else { old }
                    }
                    "mskor" => (old & !x0) | x1,
                    "min" | "max" if tokens.last() == Some(&"f32") => {
                        atomic(&format!("{opname}_f32"), old, x0, 0, false, m).unwrap()
                    }
                    "min" | "max" => {
                        let ty = tokens.last().copied().unwrap_or("u32");
                        atomic(&format!("{opname}_{ty}"), old, x0, 0, wide, m).ok_or_else(|| un(pc, name))?
                    }
                    "add" if tokens.last() == Some(&"f32") => atomic("add_f32", old, x0, 0, false, m).unwrap(),
                    o => atomic(o, old, x0, 0, wide, m).ok_or_else(|| un(pc, name))?,
                };
                lds_write(cx, at, elem, new, t0 || t1 || told);
                if rtn {
                    let (dr, dn) = dst_reg.ok_or_else(|| un(pc, name))?;
                    w.set_vreg(dr, lane, old as u32, told);
                    if dn >= 2 {
                        w.set_vreg(dr + 1, lane, (old >> 32) as u32, told);
                    }
                }
            }
        }
    }
    let _ = Ty::B32;
    Ok(Event::Next)
}

// ---------------------------------------------------------------- memory

pub(crate) fn mem_read(cx: &mut Ctx, pc: usize, addr: u64, n: usize) -> (u64, bool) {
    let mut b = [0u8; 8];
    read_bytes(cx, pc, addr, &mut b[..n]);
    let t = (addr / 4..(addr + n as u64).div_ceil(4)).any(|d| cx.taint.contains(&d));
    (u64::from_le_bytes(b), t)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mem_write(cx: &mut Ctx, w: &Wave, pc: usize, lane: usize, addr: u64, n: usize, x: u64, t: bool, kind: StoreKind) {
    let bytes = x.to_le_bytes()[..n].to_vec();
    if cx.mem.write(addr, &bytes).is_err() {
        cx.log.dropped.push((pc, addr));
        return;
    }
    let near = w.near >> lane & 1 != 0;
    for d in addr / 4..(addr + n as u64).div_ceil(4) {
        crate::float::note_store(d, near);
        if t {
            cx.taint.insert(d);
        } else {
            cx.taint.remove(&d);
        }
    }
    if cx.log.keep {
        cx.log.stores.push(Store {
            group: cx.group,
            wave: w.index,
            lane: lane as u32,
            pc,
            addr,
            bytes,
            kind,
            approximate: t,
        });
    }
}

/// A GFX10 buffer data format (V# FORMAT or MTBUF's): channel widths from the lowest bits,
/// and the numeric kind. Numbers and order from [LLVM] `UfmtGFX10` (`SIDefines.h`), the
/// channel order of the packed formats from Mesa (`ac_formats.c`); the translator's
/// `buffer_format` follows the same sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

pub fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// A small float of `width` bits (16, or 11 and 10 without a sign) as f32 bits.
fn small_float(x: u32, width: u32) -> u32 {
    match width {
        16 => float::f16_to_f32(x).to_bits(),
        // Unsigned 11- and 10-bit floats: a half's exponent and the top of its mantissa.
        11 | 10 => float::f16_to_f32(x << (15 - width)).to_bits(),
        32 => x,
        _ => 0,
    }
}

fn to_small_float(m: Mode, f: u32, width: u32) -> u32 {
    match width {
        16 => float::f32_to_f16(m, float::fl(f)),
        // Negative values clamp to 0 in the unsigned small floats (GUESS: as D3D's R11G11B10).
        11 | 10 => {
            let x = float::fl(f);
            if x.is_nan() {
                return (0x1F << (width - 5)) | 1;
            }
            let h = float::f32_to_f16(m, x.max(0.0));
            h >> (15 - width)
        }
        32 => f,
        _ => 0,
    }
}

/// The channels of a packed element as 32-bit values (floats as f32 bits, integers as is);
/// absent channels are 0, 0, 0, 1.
pub fn unpack(format: u8, raw: &[u8]) -> Option<[u32; 4]> {
    let (bits, num) = buffer_format(format)?;
    let total: u32 = bits.iter().sum();
    let mut word = 0u128;
    for (i, &b) in raw.iter().take((total / 8) as usize).enumerate() {
        word |= u128::from(b) << (8 * i);
    }
    let one = if matches!(num, Numeric::Uint | Numeric::Sint) { 1 } else { 1f32.to_bits() };
    let mut out = [0, 0, 0, one];
    let mut at = 0;
    for (c, &wd) in bits.iter().enumerate() {
        let x = ((word >> at) as u64 & ((1u64 << wd) - 1)) as u32;
        at += wd;
        let s = |x: u32| -> i64 { i64::from(x as i32) << (32 - wd) >> (32 - wd) };
        out[c] = match num {
            Numeric::Unorm => (x as f64 / ((1u64 << wd) - 1) as f64).to_bits_f32(),
            Numeric::Snorm => ((s(x) as f64 / ((1u64 << (wd - 1)) - 1) as f64).max(-1.0)).to_bits_f32(),
            Numeric::Uscaled => (x as f32).to_bits(),
            Numeric::Sscaled => (s(x) as f32).to_bits(),
            Numeric::Uint => x,
            Numeric::Sint => s(x) as u32,
            Numeric::Float => small_float(x, wd),
        };
    }
    Some(out)
}

trait F32Bits {
    fn to_bits_f32(self) -> u32;
}
impl F32Bits for f64 {
    fn to_bits_f32(self) -> u32 {
        (self as f32).to_bits()
    }
}

/// Channels to a packed element ([ISA] 8.1.8: conversions on store: unorm and snorm round to
/// nearest and clamp; integers clamp, GUESS: saturate rather than wrap).
pub fn pack(m: Mode, format: u8, ch: [u32; 4]) -> Option<Vec<u8>> {
    let (bits, num) = buffer_format(format)?;
    let mut word = 0u128;
    let mut at = 0;
    for (c, &wd) in bits.iter().enumerate() {
        let max = (1u64 << wd) - 1;
        let f = f64::from(float::fl(ch[c]));
        let x: u64 = match num {
            Numeric::Unorm => {
                if f.is_nan() { 0 } else { (f.clamp(0.0, 1.0) * max as f64).round_ties_even() as u64 }
            }
            Numeric::Snorm => {
                let half = ((1u64 << (wd - 1)) - 1) as f64;
                let v = if f.is_nan() { 0 } else { (f.clamp(-1.0, 1.0) * half).round_ties_even() as i64 };
                v as u64 & max
            }
            Numeric::Uscaled => f.clamp(0.0, max as f64) as u64,
            Numeric::Sscaled => (f.clamp(-((max / 2 + 1) as f64), (max / 2) as f64) as i64) as u64 & max,
            Numeric::Uint => u64::from(ch[c]).min(max),
            Numeric::Sint => {
                let lim = (max / 2) as i64;
                (i64::from(ch[c] as i32).clamp(-lim - 1, lim)) as u64 & max
            }
            Numeric::Float => u64::from(to_small_float(m, ch[c], wd)) & max,
        };
        word |= u128::from(x) << at;
        at += wd;
    }
    let n = (bits.iter().sum::<u32>() / 8) as usize;
    Some(word.to_le_bytes()[..n].to_vec())
}

pub fn buffer(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, .. } = d.fields.clone() else {
        unreachable!()
    };
    if lds || tfe {
        return Err(un(pc, format!("{name} with lds or tfe")));
    }
    if name.ends_with("_inv") || name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
        return Ok(Event::Next);
    }
    let Operand::Scalar { code: rc, .. } = rsrc else { unreachable!() };
    let desc = [w.sreg(rc), w.sreg(rc + 1), w.sreg(rc + 2), w.sreg(rc + 3)];
    let (base, stride, records, w3) = vsharp(desc);
    cx.log.uses.insert((base, name));
    if idxen {
        cx.log.uses.insert((base, "idxen"));
    }
    let swizzle = desc[1] >> 31 != 0;
    if swizzle {
        return Err(un(pc, "a swizzled buffer descriptor"));
    }
    let add_tid = w3 >> 23 & 1 != 0;
    let oob_select = w3 >> 28 & 3;
    let soff = match soffset {
        Operand::Scalar { code, .. } if code != NULL => u64::from(w.sreg(code)),
        Operand::Const(c) => w.special(c, Ty::B32).map_err(|e| un(pc, e))?,
        _ => 0,
    };
    let Operand::Vector { reg: areg, .. } = addr else { unreachable!() };
    let areg = usize::from(areg);
    let (dreg, dn) = vreg(data).unwrap_or((0, 0));
    let typed = name.contains("format") || format.is_some();
    let fmt = format.unwrap_or((w3 >> 12 & 0x7F) as u8);
    let d16 = name.contains("_d16");
    let store = name.contains("_store_");
    let atomic_op = name.strip_prefix("buffer_atomic_");
    let exec = w.exec();
    let m = w.mode;
    // Channels of a typed access, and bytes per dword of a raw one.
    let chans = if typed {
        match name.rsplit('_').next() {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            _ => 4,
        }
    } else {
        0
    };
    let raw_bytes: usize = match () {
        _ if name.ends_with("ubyte") || name.ends_with("sbyte") || name.ends_with("byte") => 1,
        _ if name.ends_with("ushort") || name.ends_with("sshort") || name.ends_with("short") => 2,
        _ if name.contains("ubyte_d16") || name.contains("sbyte_d16") || name.contains("byte_d16") => 1,
        _ if name.contains("short_d16") => 2,
        _ => 4,
    };
    for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
        let index = u64::from(if idxen { w.vreg(areg, lane) } else { 0 }) + if add_tid { lane as u64 } else { 0 };
        let voff = u64::from(if offen { w.vreg(areg + usize::from(idxen), lane) } else { 0 });
        let off = voff + u64::from(offset);
        let elem_addr = base.wrapping_add(soff).wrapping_add(off).wrapping_add(u64::from(stride) * index);
        // Range ([ISA] 8.1.6 "Buffer addressing"; Mesa's GFX10 OOB_SELECT: 0 structured with
        // the offset checked against the stride, 1 structured, 2 none unless no records,
        // 3 raw). GUESS: `soffset` is outside the check, and a raw buffer checks each dword.
        let out_of_range = |size: u64, at: u64| -> bool {
            match oob_select {
                0 => index >= u64::from(records) || (stride != 0 && at + size > u64::from(stride)),
                1 => index >= u64::from(records),
                2 => records == 0,
                _ => u64::from(stride) * index + at + size > u64::from(records),
            }
        };
        if let Some(op) = atomic_op {
            let wide = op.ends_with("_x2");
            let op = op.trim_end_matches("_x2");
            let n = if wide { 8 } else { 4 };
            if out_of_range(n, off) {
                // An out-of-range atomic does nothing and returns 0 with glc (not the source).
                if let Fields::Buffer { cache, .. } = d.fields {
                    if cache.glc {
                        w.set_vreg(dreg, lane, 0, false);
                        if wide {
                            w.set_vreg(dreg + 1, lane, 0, false);
                        }
                    }
                }
                continue;
            }
            let src = u64::from(w.vreg(dreg, lane)) | if wide { u64::from(w.vreg(dreg + 1, lane)) << 32 } else { 0 };
            let cmp_at = if wide { 2 } else { 1 };
            let cmp = if op == "cmpswap" {
                u64::from(w.vreg(dreg + cmp_at, lane)) | if wide { u64::from(w.vreg(dreg + cmp_at + 1, lane)) << 32 } else { 0 }
            } else {
                0
            };
            let (old, told) = mem_read(cx, pc, elem_addr, n as usize);
            let new = atomic(op, old, src, cmp, wide, m).ok_or_else(|| un(pc, name))?;
            let t = told || w.vtaint(dreg, lane);
            mem_write(cx, w, pc, lane, elem_addr, n as usize, new, t, StoreKind::Atomic);
            if let Fields::Buffer { cache, .. } = d.fields {
                if cache.glc {
                    w.set_vreg(dreg, lane, old as u32, told);
                    if wide {
                        w.set_vreg(dreg + 1, lane, (old >> 32) as u32, told);
                    }
                }
            }
            continue;
        }
        if typed {
            // A null descriptor (no records, as a slot the title left empty or an unwritten heap
            // entry) has no format and every access is out of range: loads give 0, stores do
            // nothing (the range check below; GUESS for the console).
            let (bits, _): (&[u32], Numeric) = match buffer_format(fmt) {
                Some(f) => f,
                None if records == 0 => (&[], Numeric::Uint),
                None => return Err(un(pc, format!("buffer format {fmt}"))),
            };
            let size = u64::from(bits.iter().sum::<u32>() / 8);
            if store {
                let mut ch = [0u32; 4];
                let mut t = false;
                for (c, slot) in ch.iter_mut().enumerate().take(chans) {
                    *slot = if d16 {
                        let x = w.vreg(dreg + c / 2, lane) >> (16 * (c % 2)) & 0xFFFF;
                        // d16: f16 or 16-bit integer channels.
                        if matches!(buffer_format(fmt).map(|f| f.1), Some(Numeric::Uint | Numeric::Sint)) { x } else { float::f16_to_f32(x).to_bits() }
                    } else {
                        w.vreg(dreg + c, lane)
                    };
                    t |= w.vtaint(dreg + c / if d16 { 2 } else { 1 }, lane);
                }
                // Channels the instruction does not give keep... the element is written whole
                // from the channels given; missing ones are 0 (GUESS).
                if out_of_range(size, off) {
                    continue;
                }
                let bytes = pack(m, fmt, ch).ok_or_else(|| un(pc, format!("buffer format {fmt}")))?;
                let mut x = 0u64;
                if bytes.len() > 8 {
                    for (k, chunk) in bytes.chunks(4).enumerate() {
                        let v = u32::from_le_bytes(chunk.try_into().unwrap());
                        mem_write(cx, w, pc, lane, elem_addr + 4 * k as u64, 4, u64::from(v), t, StoreKind::Buffer);
                    }
                    continue;
                }
                for (i, b) in bytes.iter().enumerate() {
                    x |= u64::from(*b) << (8 * i);
                }
                mem_write(cx, w, pc, lane, elem_addr, bytes.len(), x, t, StoreKind::Buffer);
            } else {
                let (ch, t) = if out_of_range(size, off) {
                    ([0u32; 4], false)
                } else {
                    let mut raw = vec![0u8; size as usize];
                    read_bytes(cx, pc, elem_addr, &mut raw);
                    let t = (elem_addr / 4..(elem_addr + size).div_ceil(4)).any(|d| cx.taint.contains(&d));
                    (unpack(fmt, &raw).ok_or_else(|| un(pc, format!("buffer format {fmt}")))?, t)
                };
                // Typed loads through the descriptor's channel selects (MUBUF format loads; for
                // MTBUF the instruction's format and the same selects, GUESS).
                let sel = |s: u32| -> u32 {
                    match s {
                        0 => 0,
                        1 => {
                            if matches!(buffer_format(fmt).map(|f| f.1), Some(Numeric::Uint | Numeric::Sint)) { 1 } else { 1f32.to_bits() }
                        }
                        4..=7 => ch[(s - 4) as usize],
                        _ => 0,
                    }
                };
                let out: Vec<u32> = (0..chans).map(|c| sel(w3 >> (3 * c) & 7)).collect();
                if d16 {
                    let int = matches!(buffer_format(fmt).map(|f| f.1), Some(Numeric::Uint | Numeric::Sint));
                    for k in 0..chans.div_ceil(2) {
                        let h = |c: usize| -> u32 {
                            let x = out.get(c).copied().unwrap_or(0);
                            if int { x & 0xFFFF } else { float::f32_to_f16(m, float::fl(x)) }
                        };
                        let v = h(2 * k) | if 2 * k + 1 < chans { h(2 * k + 1) << 16 } else { 0 };
                        w.set_vreg(dreg + k, lane, v, t);
                    }
                } else {
                    for (c, x) in out.into_iter().enumerate() {
                        w.set_vreg(dreg + c, lane, x, t);
                    }
                }
            }
            continue;
        }
        // Raw dwords (or a byte or short).
        let n = if raw_bytes < 4 { 1 } else { dn };
        for k in 0..n {
            let at = off + 4 * k as u64;
            let size = raw_bytes as u64;
            let a = elem_addr + 4 * k as u64;
            if store {
                if out_of_range(size, at) {
                    continue;
                }
                let x = w.vreg(dreg + k, lane);
                let x = if name.ends_with("_d16_hi") { x >> 16 } else { x };
                mem_write(cx, w, pc, lane, a, raw_bytes, u64::from(x), w.vtaint(dreg + k, lane), StoreKind::Buffer);
            } else {
                let (x, t) = if out_of_range(size, at) { (0, false) } else { mem_read(cx, pc, a, raw_bytes) };
                let x = x as u32;
                let x = match () {
                    _ if name.contains("sbyte") => x as u8 as i8 as i32 as u32,
                    _ if name.contains("sshort") => x as u16 as i16 as i32 as u32,
                    _ => x,
                };
                if name.contains("_d16") {
                    let old = w.vreg(dreg, lane);
                    let v = if name.ends_with("_hi") { old & 0xFFFF | (x & 0xFFFF) << 16 } else { old & 0xFFFF_0000 | x & 0xFFFF };
                    w.set_vreg(dreg, lane, v, t);
                } else {
                    w.set_vreg(dreg + k, lane, x, t);
                }
            }
        }
    }
    Ok(Event::Next)
}

pub fn flat(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let name = d.name;
    let Fields::Flat { dst, addr, data, saddr, offset, lds, cache } = d.fields.clone() else { unreachable!() };
    if lds {
        return Err(un(pc, format!("{name} lds")));
    }
    if name.starts_with("scratch_") {
        return Err(un(pc, "scratch memory"));
    }
    let exec = w.exec();
    let m = w.mode;
    let sbase = match saddr {
        Some(Operand::Scalar { code, .. }) if code != NULL => Some(u64::from(w.sreg(code)) | u64::from(w.sreg(code + 1)) << 32),
        _ => None,
    };
    let (areg, _) = vreg(addr).ok_or_else(|| un(pc, name))?;
    let op = name.split_once('_').map_or(name, |p| p.1);
    let elem = match op.rsplit('_').next() {
        Some("ubyte" | "sbyte" | "byte") => 1,
        Some("ushort" | "sshort" | "short") => 2,
        _ => 4,
    };
    let elem = if op.contains("byte_d16") { 1 } else if op.contains("short_d16") { 2 } else { elem };
    for lane in (0..w.lanes).filter(|l| exec >> l & 1 != 0) {
        let a = match sbase {
            Some(b) => b.wrapping_add(u64::from(w.vreg(areg, lane))),
            None => u64::from(w.vreg(areg, lane)) | u64::from(w.vreg(areg + 1, lane)) << 32,
        }
        .wrapping_add(offset as i64 as u64)
            & 0xFFFF_FFFF_FFFF;
        if name.starts_with("flat_") && (a >> 32 == crate::APERTURE_SHARED >> 32 || a >> 32 == crate::APERTURE_PRIVATE >> 32) {
            return Err(un(pc, "a flat access to an LDS or scratch aperture"));
        }
        if let Some(aop) = op.strip_prefix("atomic_") {
            let wide = aop.ends_with("_x2");
            let aop = aop.trim_end_matches("_x2");
            let (dr, _) = vreg(data).ok_or_else(|| un(pc, name))?;
            let n = if wide { 8 } else { 4 };
            let src = u64::from(w.vreg(dr, lane)) | if wide { u64::from(w.vreg(dr + 1, lane)) << 32 } else { 0 };
            let cmp_at = if wide { 2 } else { 1 };
            let cmp = if aop == "cmpswap" {
                u64::from(w.vreg(dr + cmp_at, lane)) | if wide { u64::from(w.vreg(dr + cmp_at + 1, lane)) << 32 } else { 0 }
            } else {
                0
            };
            let (old, told) = mem_read(cx, pc, a, n);
            let new = atomic(aop, old, src, cmp, wide, m).ok_or_else(|| un(pc, name))?;
            mem_write(cx, w, pc, lane, a, n, new, told || w.vtaint(dr, lane), StoreKind::Atomic);
            if cache.glc {
                if let Some((vr, _)) = vreg(dst) {
                    w.set_vreg(vr, lane, old as u32, told);
                    if wide {
                        w.set_vreg(vr + 1, lane, (old >> 32) as u32, told);
                    }
                }
            }
            continue;
        }
        if op.starts_with("store_") {
            let (dr, dn) = vreg(data).ok_or_else(|| un(pc, name))?;
            if elem < 4 {
                let x = w.vreg(dr, lane);
                let x = if op.ends_with("_d16_hi") { x >> 16 } else { x };
                mem_write(cx, w, pc, lane, a, elem, u64::from(x), w.vtaint(dr, lane), StoreKind::Flat);
            } else {
                for k in 0..dn {
                    mem_write(cx, w, pc, lane, a + 4 * k as u64, 4, u64::from(w.vreg(dr + k, lane)), w.vtaint(dr + k, lane), StoreKind::Flat);
                }
            }
        } else if op.starts_with("load_") {
            let (vr, vn) = vreg(dst).ok_or_else(|| un(pc, name))?;
            if elem < 4 {
                let (x, t) = mem_read(cx, pc, a, elem);
                let x = x as u32;
                let x = match () {
                    _ if op.contains("sbyte") => x as u8 as i8 as i32 as u32,
                    _ if op.contains("sshort") => x as u16 as i16 as i32 as u32,
                    _ => x,
                };
                if op.contains("_d16") {
                    let old = w.vreg(vr, lane);
                    let v = if op.ends_with("_hi") { old & 0xFFFF | (x & 0xFFFF) << 16 } else { old & 0xFFFF_0000 | x & 0xFFFF };
                    w.set_vreg(vr, lane, v, t);
                } else {
                    w.set_vreg(vr, lane, x, t);
                }
            } else {
                for k in 0..vn {
                    let (x, t) = mem_read(cx, pc, a + 4 * k as u64, 4);
                    w.set_vreg(vr + k, lane, x as u32, t);
                }
            }
        } else {
            return Err(un(pc, name));
        }
    }
    Ok(Event::Next)
}
