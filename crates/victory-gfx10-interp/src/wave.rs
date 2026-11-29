//! A wave's registers and how operands read them.

use crate::float::Mode;
use victory_shader::gfx10::Operand;

pub const VCC: u8 = 106;
pub const M0: u8 = 124;
pub const NULL: u8 = 125;
pub const EXEC: u8 = 126;

/// Where a wave is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Running,
    /// Waiting at `s_barrier` for the rest of its group.
    Barrier,
    Done,
}

/// The operand type of a source, which decides what an inline constant is
/// ([ISA] 3.6.2: inline constants are of the operand's size and kind; [LLVM] `SIDefines.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    B32,
    F32,
    F16,
    /// A 16-bit integer: integer constants, as B32's.
    B16,
    F64,
    B64,
    /// A signed 64-bit integer: a literal sign-extends.
    I64,
}

impl Ty {
    pub fn wide(self) -> bool {
        matches!(self, Ty::F64 | Ty::B64 | Ty::I64)
    }
}

/// An inline constant of `ty` ([ISA] 3.6.2, "Inline constants"): integers 0 to 64 and -1 to
/// -16, and nine floats of the operand's precision. A float constant read by a 64-bit
/// integer operand is the f64 value's bits ([LLVM] `isInlinableLiteral64` takes a 64-bit
/// operand's float constants as doubles, of any type). FINDING: the translator reads it as
/// the f32 bits zero-extended (`lower.rs`, 64-bit scalar sources).
pub fn inline(code: u8, ty: Ty) -> Option<u64> {
    match code {
        128..=192 => Some(u64::from(code) - 128),
        193..=208 => Some((192 - i64::from(code)) as u64),
        240..=248 => {
            let i = usize::from(code - 240);
            Some(match ty {
                Ty::F16 => u64::from([0x3800u16, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118][i]),
                Ty::F64 | Ty::B64 | Ty::I64 => [0.5f64, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.15915494309189535]
                    [i]
                    .to_bits(),
                _ => u64::from([0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][..].get(i).map_or(0x3E22_F983, |f| f.to_bits())),
            })
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct Wave {
    /// Scalar registers by operand code: 0-105 SGPRs, 106/107 VCC, 108-123 trap temporaries,
    /// 124 M0, 126/127 EXEC.
    pub s: [u32; 128],
    pub v: Vec<[u32; 64]>,
    pub scc: bool,
    /// Byte offset of the next instruction.
    pub pc: usize,
    /// 32 or 64.
    pub lanes: usize,
    pub mode: Mode,
    pub state: State,
    /// Index of the wave in its group.
    pub index: u32,
    /// Approximate (see [`crate::taint`]): per VGPR, a lane bit; per SGPR; SCC.
    pub vt: Vec<u64>,
    pub st: [bool; 128],
    pub scct: bool,
    /// Instructions executed, against [`crate::Limits::steps`].
    pub steps: u64,
    /// Lanes that decided a compare of two near-equal approximate values (`float::note_compare`).
    pub near: u64,
}

impl Wave {
    pub fn new(lanes: usize, vgprs: usize, mode: Mode, index: u32) -> Wave {
        Wave {
            s: [0; 128],
            v: vec![[0; 64]; vgprs.max(1)],
            scc: false,
            pc: 0,
            lanes,
            mode,
            state: State::Running,
            index,
            vt: vec![0; vgprs.max(1)],
            st: [false; 128],
            scct: false,
            steps: 0,
            near: 0,
        }
    }

    pub fn lane_mask(&self) -> u64 {
        if self.lanes == 64 { u64::MAX } else { (1u64 << self.lanes) - 1 }
    }

    pub fn mask_at(&self, code: u8) -> u64 {
        let lo = u64::from(self.s[usize::from(code)]);
        let hi = if self.lanes == 64 { u64::from(self.s[usize::from(code) + 1]) } else { 0 };
        lo | hi << 32
    }

    pub fn set_mask_at(&mut self, code: u8, m: u64) {
        self.s[usize::from(code)] = m as u32;
        if self.lanes == 64 {
            self.s[usize::from(code) + 1] = (m >> 32) as u32;
        }
    }

    pub fn exec(&self) -> u64 {
        self.mask_at(EXEC)
    }

    pub fn vcc(&self) -> u64 {
        self.mask_at(VCC)
    }

    /// Reads SGPR dword `code + i`, with `null` and the read-only codes.
    pub fn sreg(&self, code: u8) -> u32 {
        if code == NULL { 0 } else { self.s[usize::from(code & 127)] }
    }

    pub fn set_sreg(&mut self, code: u8, x: u32, approx: bool) {
        if code == NULL || code >= 128 {
            return;
        }
        self.s[usize::from(code)] = x;
        self.st[usize::from(code)] = approx;
    }

    pub fn vreg(&self, reg: usize, lane: usize) -> u32 {
        self.v.get(reg).map_or(0, |r| r[lane])
    }

    pub fn set_vreg(&mut self, reg: usize, lane: usize, x: u32, approx: bool) {
        if reg >= self.v.len() {
            self.v.resize(reg + 1, [0; 64]);
            self.vt.resize(reg + 1, 0);
        }
        self.v[reg][lane] = x;
        if approx {
            self.vt[reg] |= 1 << lane;
        } else {
            self.vt[reg] &= !(1 << lane);
        }
    }

    pub fn vtaint(&self, reg: usize, lane: usize) -> bool {
        self.vt.get(reg).is_some_and(|t| t >> lane & 1 != 0)
    }

    /// A scalar source of `ty` (and its taint): one or two dwords.
    pub fn scalar_src(&self, op: Operand, ty: Ty) -> Result<(u64, bool), String> {
        Ok(match op {
            Operand::Scalar { code, dwords } => {
                let lo = u64::from(self.sreg(code));
                let t = code < 128 && self.st[usize::from(code)];
                if dwords >= 2 || ty.wide() {
                    let hi = if code == NULL { 0 } else { u64::from(self.sreg(code + 1)) };
                    (lo | hi << 32, t || self.st[usize::from((code + 1) & 127)])
                } else {
                    (lo, t)
                }
            }
            Operand::Const(c) => (self.special(c, ty)?, false),
            Operand::Literal(x) => (literal(x, ty), false),
            Operand::Vector { .. } | Operand::Attr { .. } => return Err("a vector operand of a scalar instruction".into()),
        })
    }

    /// An inline constant or a read-only special source (vccz, execz, scc), of `ty`.
    pub fn special(&self, c: u8, ty: Ty) -> Result<u64, String> {
        if let Some(x) = inline(c, ty) {
            return Ok(if ty.wide() { x } else { x & 0xFFFF_FFFF });
        }
        Ok(match c {
            // src_shared_base, src_shared_limit, src_private_base, src_private_limit: the
            // apertures of LDS and scratch in the flat address space (the high dword; [ISA]
            // 10.1, "Flat"; the values are the hardware's choice, fixed here).
            235 => u64::from(crate::APERTURE_SHARED >> 32) << if ty.wide() { 32 } else { 0 },
            236 => u64::from((crate::APERTURE_SHARED >> 32) as u32 | 0xFFFF) << if ty.wide() { 32 } else { 0 },
            237 => u64::from(crate::APERTURE_PRIVATE >> 32) << if ty.wide() { 32 } else { 0 },
            238 => u64::from((crate::APERTURE_PRIVATE >> 32) as u32 | 0xFFFF) << if ty.wide() { 32 } else { 0 },
            // src_pops_exiting_wave_id: no POPS in compute.
            239 => 0,
            251 => u64::from(self.vcc() == 0),
            252 => u64::from(self.exec() == 0),
            253 => u64::from(self.scc),
            254 => return Err("lds_direct".into()),
            _ => return Err(format!("operand code {c}")),
        })
    }

    /// A vector source of `ty` on `lane`: (bits, approximate).
    pub fn lane_src(&self, op: Operand, ty: Ty, lane: usize) -> Result<(u64, bool), String> {
        Ok(match op {
            Operand::Vector { reg, dwords } => {
                let r = usize::from(reg);
                let lo = u64::from(self.vreg(r, lane));
                let t = self.vtaint(r, lane);
                if dwords >= 2 || ty.wide() {
                    (lo | u64::from(self.vreg(r + 1, lane)) << 32, t || self.vtaint(r + 1, lane))
                } else {
                    (lo, t)
                }
            }
            Operand::Attr { .. } => return Err("an interpolation attribute".into()),
            op => self.scalar_src(op, ty)?,
        })
    }
}

/// The 32-bit literal as an operand of `ty`: the high half of a double; sign-extended for a
/// signed 64-bit integer, zero-extended otherwise ([LLVM] AMDGPU operand rules; the
/// translator agrees, `lower.rs`).
pub fn literal(x: u32, ty: Ty) -> u64 {
    match ty {
        Ty::F64 => u64::from(x) << 32,
        Ty::I64 => x as i32 as i64 as u64,
        _ => u64::from(x),
    }
}
