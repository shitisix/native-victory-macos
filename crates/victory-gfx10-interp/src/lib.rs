//! A reference interpreter of GFX10 (RDNA2) machine code with the console's semantics: the
//! oracle a translation is checked against.
//!
//! It executes the instruction stream the translator consumes (`victory_shader::gfx10`'s
//! decoder and operand fields; no second decoder) as the console GPU does: waves of 64 (or
//! the program's 32) lanes, per-lane VGPRs, shared SGPRs, EXEC/VCC/SCC, the MODE register,
//! LDS shared by a group's waves, barriers, and memory through a host-given [`Memory`]. Each
//! opcode family names its source (see [`float`]); where the translator's lowering reads the
//! ISA differently the code says FINDING.
//!
//! Results derived from approximate operations (the transcendental unit) are marked
//! (`approximate` in [`Store`]): a translation may differ there within a tolerance; every
//! other result must match bit for bit.
//!
//! Correctness over speed: one lane at a time, no caching. Design and status:
//! `$NV_WORK/oracle/DESIGN.md` (outside the repo).

pub mod bc;
mod bc_tables;
#[cfg(test)]
mod bc_tests;
pub mod compare;
pub mod exec;
pub mod float;
pub mod group;
pub mod image;
pub mod interval;
pub mod mem;
pub mod memory;
pub mod pixel;
pub mod valu;
pub mod wave;

pub use exec::{CODE_BASE, Program, Stop};
pub use float::{Mode, set_bias, take_near, take_near_dw};
pub use group::{Dispatch, Limits, Outcome, Ran, Schedule, first_difference, races, run};
pub use image::{Images, set_f16_unrounded, LinearImages, NoImages, Tsharp};
pub use memory::{FlatMemory, Memory, Store, StoreKind, StoreLog};

/// The flat address space's LDS and scratch apertures (`src_shared_base` and
/// `src_private_base` read their high dwords). The values are the hardware's choice; these
/// are fixed and outside any memory a test maps.
pub const APERTURE_SHARED: u64 = 0x0001_0000_0000_0000 - 0x2_0000_0000;
pub const APERTURE_PRIVATE: u64 = 0x0001_0000_0000_0000 - 0x1_0000_0000;

use victory_shader::{Container, FourCC, NativeProgram, ShaderError};

/// The program a container holds, as the translator picks it (`emit::translate_with`).
pub fn container_program(container: &[u8]) -> Result<NativeProgram, ShaderError> {
    let c = Container::parse(container)?;
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).ok_or(ShaderError::Malformed("no DXIL part"))?;
    victory_shader::native_programs(part.data)?
        .into_iter()
        .find(|p| {
            use victory_shader::HwStage::*;
            matches!(p.stage, Vs | Ps | Cs | Ms)
        })
        .ok_or(ShaderError::Malformed("no vertex, pixel, compute or mesh program"))
}

/// The float mode a container's program starts in, from its `COMPUTE_PGM_RSRC1` (FSPX packet,
/// `victory_shader::native` "FSPX"; [ISA] COMPUTE_PGM_RSRC1: FLOAT_MODE [19:12], DX10_CLAMP
/// [21], IEEE_MODE [23]); `None` for containers without one.
pub fn container_mode(container: &[u8]) -> Option<Mode> {
    let c = Container::parse(container).ok()?;
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?.data;
    if !part.starts_with(b"FSPX") {
        return None;
    }
    let u32_at = |at: usize| part.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let count = u32_at(8)? as usize;
    for i in 0..count.min(64) {
        let at = 0x10 + 16 * i;
        if u32_at(at)? == 0 {
            let rsrc1 = u32_at(u32_at(at + 4)? as usize + 0x14)?;
            return Some(Mode(rsrc1 >> 12 & 0xFF | (rsrc1 >> 21 & 1) << 8 | (rsrc1 >> 23 & 1) << 9));
        }
    }
    None
}

#[cfg(test)]
mod tests;
