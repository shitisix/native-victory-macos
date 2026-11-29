//! Pixel shaders: the pieces of a graphics stage the interpreter models, for the judge
//! (`victory-gpu`'s `oracle_pixels`).
//!
//! * `v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32` read a fixed table of attribute
//!   planes ([`Plane`]: `P0`, `P10`, `P20` of each channel, as the hardware keeps them in LDS):
//!   `p1`: `D = P10 * i + P0`; `p2`: `D = P20 * j + D` ([ISA] "Parameter interpolation";
//!   [LLVM] `VINTRPInstructions.td`). `mov` selects a raw plane entry (0 `P10`, 1 `P20`,
//!   2 `P0`). The multiply-add is taken as fused (unverified; the judge's attribute data is
//!   chosen so that both roundings agree).
//! * `exp` records, per wave, the target, the enabled channels and the value of each lane in
//!   EXEC ([`Export`]): no blending, no format conversion (the judge's programs have their
//!   exports patched for 32-bit formats, `NativeProgram::patched_code`).
//! * [`run_pixels`] launches a pixel shader over a grid of whole 2 x 2 quads as the hardware
//!   does ([ISA] "Pixel shader initial state"): user SGPRs, then the primitive mask, VGPRs
//!   in `SPI_PS_INPUT_ADDR` bit order, one lane a pixel, lanes in quads (lane 0 top left, 1 top
//!   right, 2 bottom left, 3 bottom right).
//!
//! The triangle each quad is drawn with is [`quad_triangle`].
//!
//! Not modelled: helper lanes of partly covered quads (every pixel of the judge's grid is
//! covered), pull-model barycentrics, depth, stencil and sample
//! mask exports, MSAA, the primitive mask in M0.
use crate::exec::{Ctx, Decoded, Event, Program, Stop, step};
use crate::float::Mode;
use crate::image::Images;
use crate::memory::Memory;
use crate::wave::{EXEC, State, Wave};
use victory_shader::gfx10::{Fields, Operand, Valu};

/// One attribute's three planes, a channel each (x y z w).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Plane {
    pub p0: [f32; 4],
    pub p10: [f32; 4],
    pub p20: [f32; 4],
    /// The upper f16 halves of each channel's dwords (`attr.high` reads of 16-bit inputs); the
    /// lower halves are `p0`, `p10`, `p20` rounded to f16 on read.
    pub p0h: [f32; 4],
    pub p10h: [f32; 4],
    pub p20h: [f32; 4],
}
impl Plane {
    /// The planes of an attribute with value `a`, `b`, `c` at the triangle's three vertices.
    pub fn of_vertices(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> Plane {
        Plane { p0: a, p10: std::array::from_fn(|k| b[k] - a[k]), p20: std::array::from_fn(|k| c[k] - a[k]), ..Plane::default() }
    }
    /// A flat attribute: the same value at every entry.
    pub fn flat(a: [f32; 4]) -> Plane {
        Plane { p0: a, p10: a, p20: a, ..Plane::default() }
    }
    /// The same plane with `hi` supplying the upper f16 halves (its `p0`, `p10`, `p20`).
    pub fn with_high(self, hi: Plane) -> Plane {
        Plane { p0h: hi.p0, p10h: hi.p10, p20h: hi.p20, ..self }
    }
}

/// One `exp`, one wave.
#[derive(Debug, Clone)]
pub struct Export {
    pub wave: u32,
    pub target: u8,
    /// Enabled channels (bit k: channel k).
    pub en: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
    /// Lanes that exported (EXEC at the instruction).
    pub exec: u64,
    /// Per lane, the four channels (a compressed export: its two dwords in channels 0 and 2).
    pub vals: Vec<[u32; 4]>,
    /// Per lane, per channel: derived from an approximate operation.
    pub approx: Vec<[bool; 4]>,
    /// Lanes that had decided a compare of two near-equal approximate values by then.
    pub near: u64,
}

/// What the graphics instructions of a wave read and write.
#[derive(Debug, Default)]
pub struct PsCtx {
    /// By quad (row-major over the grid's 2 x 2 blocks), then attribute index (`attr<n>`): each
    /// quad has a triangle of its own.
    pub planes: Vec<Vec<Plane>>,
    pub exports: Vec<Export>,
}

fn un(pc: usize, what: impl Into<String>) -> Stop {
    Stop::Unsupported { pc, what: what.into() }
}

/// `v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32` (VINTRP encoding).
pub fn vintrp(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let Some(ps) = cx.ps.as_deref_mut() else {
        return Err(un(pc, format!("{} (outside a pixel shader launch)", d.name)));
    };
    let Fields::Vintrp { dst, src, attr } = &d.fields else { unreachable!() };
    let (Operand::Vector { reg: dreg, .. }, Operand::Attr { index, chan, .. }) = (dst, attr) else {
        return Err(un(pc, "interpolation operands"));
    };
    let (dreg, chan) = (usize::from(*dreg), usize::from(*chan));
    let exec = w.exec();
    for lane in 0..w.lanes {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let quad = w.index as usize * used_lanes(w.lanes) / 4 + lane / 4;
        let plane = ps
            .planes
            .get(quad)
            .and_then(|q| q.get(usize::from(*index)))
            .copied()
            .ok_or_else(|| un(pc, format!("attribute {index} has no data")))?;
        let x = match (d.name, src) {
            ("v_interp_p1_f32", Operand::Vector { reg, .. }) => {
                f32::from_bits(w.vreg(usize::from(*reg), lane)).mul_add(plane.p10[chan], plane.p0[chan])
            }
            ("v_interp_p2_f32", Operand::Vector { reg, .. }) => f32::from_bits(w.vreg(usize::from(*reg), lane))
                .mul_add(plane.p20[chan], f32::from_bits(w.vreg(dreg, lane))),
            ("v_interp_mov_f32", Operand::Const(p)) => match p {
                0 => plane.p10[chan],
                1 => plane.p20[chan],
                2 => plane.p0[chan],
                _ => return Err(un(pc, format!("v_interp_mov_f32 parameter {p}"))),
            },
            _ => return Err(un(pc, d.name)),
        };
        w.set_vreg(dreg, lane, x.to_bits(), false);
    }
    Ok(Event::Next)
}

/// `v_interp_p1ll_f16`, `v_interp_p1lv_f16`, `v_interp_p2_f16` (VOP3 encoding): see
/// refs/ps-interp-f16.md. The parameter halves are f16; `attr.high` picks the upper one.
pub fn vintrp16(w: &mut Wave, d: &Decoded, v: &Valu, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let Some(ps) = cx.ps.as_deref_mut() else {
        return Err(un(pc, format!("{} (outside a pixel shader launch)", d.name)));
    };
    let (Some(Operand::Vector { reg: dreg, .. }), Some(&Operand::Attr { index, chan, high })) = (v.dst, v.src.first()) else {
        return Err(un(pc, "16-bit interpolation operands"));
    };
    let vreg = |k: usize| match v.src.get(k) {
        Some(&Operand::Vector { reg, .. }) => Some(usize::from(reg)),
        _ => None,
    };
    let (dreg, chan) = (usize::from(dreg), usize::from(chan));
    let m = w.mode;
    let exec = w.exec();
    for lane in 0..w.lanes {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let quad = w.index as usize * used_lanes(w.lanes) / 4 + lane / 4;
        let plane = ps
            .planes
            .get(quad)
            .and_then(|q| q.get(usize::from(index)))
            .copied()
            .ok_or_else(|| un(pc, format!("attribute {index} has no data")))?;
        // The f16 the plane holds at (this channel, the half `high` selects), as f32 (exact).
        let half = |lo: [f32; 4], hi: [f32; 4]| {
            let bits = if high { crate::float::f32_to_f16(m, hi[chan]) } else { crate::float::f32_to_f16(m, lo[chan]) };
            crate::float::rd16(m, bits) as f32
        };
        let i_or_j = f32::from_bits(w.vreg(vreg(1).ok_or_else(|| un(pc, "16-bit interpolation i/j"))?, lane));
        let (x, taint) = match d.name {
            "v_interp_p1ll_f16" => (half(plane.p10, plane.p10h).mul_add(i_or_j, half(plane.p0, plane.p0h)), false),
            "v_interp_p1lv_f16" => {
                let r = vreg(2).ok_or_else(|| un(pc, "v_interp_p1lv_f16 P0"))?;
                let bits = w.vreg(r, lane);
                let p0 = crate::float::rd16(m, if high { bits >> 16 } else { bits & 0xFFFF }) as f32;
                (half(plane.p10, plane.p10h).mul_add(i_or_j, p0), false)
            }
            "v_interp_p2_f16" => {
                let s = f32::from_bits(w.vreg(vreg(2).ok_or_else(|| un(pc, "v_interp_p2_f16 S"))?, lane));
                let x = half(plane.p20, plane.p20h).mul_add(i_or_j, s);
                let h = crate::float::omod_clamp16(m, crate::float::f32_to_f16_alu(m, x), v.omod, v.clamp);
                let old = w.vreg(dreg, lane);
                let out = if v.opsel >> 3 & 1 != 0 { old & 0xFFFF | h << 16 } else { old & 0xFFFF_0000 | h };
                w.set_vreg(dreg, lane, out, false);
                continue;
            }
            _ => return Err(un(pc, d.name)),
        };
        w.set_vreg(dreg, lane, x.to_bits(), taint);
    }
    Ok(Event::Next)
}

/// `exp`: recorded, per lane in EXEC.
pub fn export(w: &mut Wave, d: &Decoded, cx: &mut Ctx) -> Result<Event, Stop> {
    let pc = d.inst.offset;
    let Some(ps) = cx.ps.as_deref_mut() else {
        return Err(un(pc, "exp (outside a pixel shader launch)"));
    };
    let Fields::Exp { target, src, compr, done, vm } = &d.fields else { unreachable!() };
    let exec = w.exec();
    let reg = |k: usize| match src[k] {
        Some(Operand::Vector { reg, .. }) => Some(usize::from(reg)),
        _ => None,
    };
    let mut vals = vec![[0u32; 4]; w.lanes];
    let mut approx = vec![[false; 4]; w.lanes];
    let mut en = 0u8;
    for k in 0..4 {
        if let Some(r) = reg(k) {
            en |= 1 << k;
            for lane in 0..w.lanes {
                if exec >> lane & 1 != 0 {
                    vals[lane][k] = w.vreg(r, lane);
                    approx[lane][k] = w.vtaint(r, lane);
                }
            }
        }
    }
    ps.exports.push(Export { wave: w.index, target: *target, en, compr: *compr, done: *done, vm: *vm, exec, vals, approx, near: w.near });
    Ok(Event::Next)
}

/// A pixel shader launch over a grid of `width` x `height` pixels (both even), the triangle
/// covering all of it.
#[derive(Debug, Clone)]
pub struct PixelLaunch {
    pub program: Program,
    /// User SGPRs, `s0` on; the primitive mask follows in the next SGPR.
    pub user_sgprs: Vec<u32>,
    /// `SPI_PS_INPUT_ADDR`.
    pub input_addr: u32,
    pub vgprs: usize,
    pub mode: Mode,
    pub width: u32,
    pub height: u32,
    /// SV_Position z.
    pub z: f32,
    pub front_face: bool,
    pub planes: Vec<Vec<Plane>>,
}

/// What a pixel launch left.
#[derive(Debug, Default)]
pub struct PixelOutcome {
    pub exports: Vec<Export>,
    /// Pixel (`x + y * width`) of each lane of each wave, `u32::MAX` for a lane with none.
    pub pixel_of: Vec<Vec<u32>>,
    pub waves: u64,
    pub steps: u64,
    pub log: crate::memory::StoreLog,
    pub taint: std::collections::HashSet<u64>,
}

/// The triangle drawn over quad (`qx`, `qy`) of a `width` x `height` grid, in pixels (w = 1): a
/// right isosceles triangle of side 4 with its right angle at the quad's corner (so every pixel
/// centre of the quad is inside and the weights are multiples of 1/8), turned inwards at the
/// grid's right and bottom edges so that it stays inside the grid (Metal clips a triangle that
/// leaves the viewport and interpolates 1 ULP off), and clockwise (front facing, D3D) always.
pub fn quad_triangle(qx: u32, qy: u32, width: u32, height: u32) -> [[f32; 2]; 3] {
    const S: f32 = 4.0;
    let (x, y) = ((2 * qx) as f32, (2 * qy) as f32);
    let (inside_x, inside_y) = (x + S <= width as f32, y + S <= height as f32);
    let (ax, dx) = if inside_x { (x, 1.0) } else { (x + 2.0, -1.0) };
    let (ay, dy) = if inside_y { (y, 1.0) } else { (y + 2.0, -1.0) };
    let (b, c) = ([ax + dx * S, ay], [ax, ay + dy * S]);
    if dx * dy > 0.0 { [[ax, ay], b, c] } else { [[ax, ay], c, b] }
}

/// The weights (i, j) of vertices 2 and 3 at `p`.
pub fn weights(tri: [[f32; 2]; 3], p: [f32; 2]) -> [f32; 2] {
    let [a, b, c] = tri.map(|v| [f64::from(v[0]), f64::from(v[1])]);
    let (px, py) = (f64::from(p[0]) - a[0], f64::from(p[1]) - a[1]);
    let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    let i = (px * (c[1] - a[1]) - (c[0] - a[0]) * py) / det;
    let j = ((b[0] - a[0]) * py - px * (b[1] - a[1])) / det;
    [i as f32, j as f32]
}

/// Runs `l`: every wave to its end.
/// The lanes of a wave that hold pixels: all, or with `VICTORY_PS_QUADWAVE=1` one quad.
fn used_lanes(lanes: usize) -> usize {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q.get_or_init(|| std::env::var_os("VICTORY_PS_QUADWAVE").is_some()) { 4 } else { lanes }
}
pub fn run_pixels(l: &PixelLaunch, mem: &mut dyn Memory, images: &mut dyn Images, max_steps: u64) -> Result<PixelOutcome, Stop> {
    let lanes = if l.program.wave64 { 64 } else { 32 };
    let (qw, qh) = (l.width / 2, l.height / 2);
    let quads = (qw * qh) as usize;
    // `VICTORY_PS_QUADWAVE=1` (judge aid): one quad a wave, as the GPU side draws it. A program that
    // branches wave-wide (`s_cbranch_vccnz` on a compare of an input the harness varies a quad) takes
    // the same path on both sides only then.
    let used = used_lanes(lanes);
    let count = (quads * 4).div_ceil(used).max(1);
    // VGPR layout: SPI_PS_INPUT_ADDR bits in order, with the dwords each takes.
    const DWORDS: [usize; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    if l.input_addr >> 3 & 1 != 0 {
        return Err(un(0, "pull-model barycentrics (SPI_PS_INPUT_ADDR bit 3)"));
    }
    if l.input_addr >> 7 & 1 != 0 || l.input_addr >> 15 & 1 != 0 {
        return Err(un(0, "line stipple / fixed-point position inputs"));
    }
    let mut first = [0usize; 16];
    let mut next = 0usize;
    for b in 0..16 {
        first[b] = next;
        if l.input_addr >> b & 1 != 0 {
            next += DWORDS[b];
        }
    }
    let mut out = PixelOutcome::default();
    out.log.keep = true;
    let mut ps = PsCtx { planes: l.planes.clone(), exports: Vec::new() };
    let mut lds = Vec::new();
    let (mut lt, mut lw, mut undefined) = (Default::default(), Vec::new(), false);
    for wi in 0..count {
        let mut w = Wave::new(lanes, l.vgprs.max(next + 1), l.mode, wi as u32);
        for (i, &x) in l.user_sgprs.iter().enumerate() {
            w.s[i] = x;
        }
        // The primitive mask: the new-primitive mask in bits 14:0 (one parameter), LDS offset above.
        w.s[l.user_sgprs.len()] = 1;
        let mut exec = 0u64;
        let mut pix = vec![u32::MAX; lanes];
        for lane in 0..lanes {
            let q = wi * used / 4 + lane / 4;
            if lane >= used || q >= quads {
                continue;
            }
            let (qx, qy) = (q as u32 % qw, q as u32 / qw);
            let (x, y) = (2 * qx + (lane as u32 & 1), 2 * qy + (lane as u32 >> 1 & 1));
            exec |= 1 << lane;
            pix[lane] = x + y * l.width;
            let c = [x as f32 + 0.5, y as f32 + 0.5];
            let [i, j] = weights(quad_triangle(qx, qy, l.width, l.height), c);
            let mut set = |bit: usize, k: usize, v: u32| w.v[first[bit] + k][lane] = v;
            for bit in [0, 1, 2, 4, 5, 6] {
                if l.input_addr >> bit & 1 != 0 {
                    set(bit, 0, i.to_bits());
                    set(bit, 1, j.to_bits());
                }
            }
            if l.input_addr >> 8 & 1 != 0 {
                set(8, 0, c[0].to_bits());
            }
            if l.input_addr >> 9 & 1 != 0 {
                set(9, 0, c[1].to_bits());
            }
            if l.input_addr >> 10 & 1 != 0 {
                set(10, 0, l.z.to_bits());
            }
            if l.input_addr >> 11 & 1 != 0 {
                set(11, 0, 1.0f32.to_bits());
            }
            if l.input_addr >> 12 & 1 != 0 {
                set(12, 0, u32::from(l.front_face));
            }
            if l.input_addr >> 14 & 1 != 0 {
                set(14, 0, 1);
            }
        }
        w.set_mask_at(EXEC, exec);
        out.pixel_of.push(pix);
        let mut cx = Ctx {
            program: &l.program,
            mem: &mut *mem,
            images: &mut *images,
            lds: &mut lds,
            lds_taint: &mut lt,
            lds_written: &mut lw,
            lds_undefined: &mut undefined,
            log: &mut out.log,
            taint: &mut out.taint,
            group: [0; 3],
            ps: Some(&mut ps),
        };
        while w.state == State::Running {
            if w.steps >= max_steps {
                return Err(Stop::Fault { pc: w.pc, what: format!("more than {max_steps} instructions in a wave") });
            }
            match step(&mut w, &mut cx)? {
                Event::Next => {}
                Event::Barrier => return Err(un(w.pc, "s_barrier in a pixel shader")),
                Event::End => w.state = State::Done,
            }
        }
        out.steps += w.steps;
        out.waves += 1;
    }
    out.exports = ps.exports;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlatMemory, LinearImages, container_mode, container_program};
    use victory_shader::native::StageIo;

    /// A launch of `p` over 16 x 16 pixels with generated planes.
    pub(crate) fn launch(container: &[u8]) -> Result<(PixelLaunch, Vec<victory_shader::native::PsInput>), String> {
        let p = container_program(container).map_err(|e| e.to_string())?;
        let StageIo::Ps { inputs, input_addr, .. } = p.io.clone() else { return Err("not pixel".into()) };
        let program = Program::new(&p.patched_code(), p.wave64).map_err(|e| e.to_string())?;
        let top = inputs.iter().map(|i| usize::from(i.attr) + 1).max().unwrap_or(0);
        let mut planes = vec![Plane::default(); top];
        for i in &inputs {
            let a = f32::from(i.attr);
            let v = |k: f32| [1.0 + a + k, 2.0 + k * 0.5, 0.25 * (a + 1.0), 4.0];
            let plane = |k: f32| if i.flat { Plane::flat(v(k)) } else { Plane::of_vertices(v(k), v(k + 8.0), v(k + 16.0)) };
            planes[usize::from(i.attr)] = plane(0.0).with_high(plane(1.0));
        }
        let planes = vec![planes; 64];
        Ok((
            PixelLaunch {
                program,
                user_sgprs: vec![0; 16],
                input_addr,
                vgprs: usize::from(p.vgprs).max(16),
                mode: container_mode(container).unwrap_or(Mode::CONSOLE),
                width: 16,
                height: 16,

                z: 0.25,
                front_face: true,
                planes,
            },
            inputs,
        ))
    }

    /// What the interpreter says about every pixel container of a folder
    /// (`VICTORY_PS_DIR`): one line each in `VICTORY_PS_OUT`.
    #[test]
    #[ignore]
    fn pixel_census() {
        let Ok(dir) = std::env::var("VICTORY_PS_DIR") else { return };
        let out = std::env::var("VICTORY_PS_OUT").expect("VICTORY_PS_OUT");
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
        names.sort();
        let mut text = String::new();
        for path in names {
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            let c = std::fs::read(&path).unwrap();
            let line = match launch(&c) {
                Err(e) => format!("{stem}\tHARNESS\t{e}"),
                Ok((l, inputs)) => {
                    let p = container_program(&c).unwrap();
                    let res = format!("used={} root={}", p.used.len(), p.layout.len());
                    let flat = inputs.iter().filter(|i| i.flat).count();
                    let h16 = inputs.iter().filter(|i| i.fp16).count();
                    let info = format!("{res} in={} flat={flat} fp16={h16} addr={:#x} w64={}", inputs.len(), l.input_addr, p.wave64);
                    match run_pixels(&l, &mut FlatMemory::new(), &mut LinearImages, 200_000) {
                        Ok(o) => {
                            let mut t: Vec<u8> = o.exports.iter().map(|e| e.target).collect();
                            t.dedup();
                            format!("{stem}\tRAN\t{info} targets={t:?} stores={}", o.log.stores.len())
                        }
                        Err(e) => format!("{stem}\t{}\t{info} {e}", if matches!(e, Stop::Unsupported { .. }) { "UNSUPPORTED" } else { "FAULT" }),
                    }
                }
            };
            text += &line;
            text.push('\n');
        }
        std::fs::write(out, text).unwrap();
    }

    // ---- 16-bit interpolation (refs/ps-interp-f16.md); programs assembled with llvm-mc -mcpu=gfx1030 ----
    use crate::float::{f16_to_f32, f32_to_f16};

    fn words(b: &[u8]) -> Vec<u32> {
        b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    const EXP_V4_V5: [u32; 3] = [0xF800_180F, 0x0504_0504, 0xBF81_0000];

    /// Runs `code` over 16 x 16 pixels, `plane` for attribute 0 of every quad.
    fn run16(code: &[u32], plane: Plane, mode: Mode) -> Result<PixelOutcome, Stop> {
        let l = PixelLaunch {
            program: Program::from_words(code, true).unwrap(),
            user_sgprs: vec![0; 16],
            input_addr: 0x2,
            vgprs: 16,
            mode,
            width: 16,
            height: 16,
            z: 0.25,
            front_face: true,
            planes: vec![vec![plane]; 64],
        };
        run_pixels(&l, &mut FlatMemory::new(), &mut LinearImages, 10_000)
    }

    /// Per pixel: the (i, j) weights and the first export's channels.
    fn per_pixel(o: &PixelOutcome) -> Vec<([f32; 2], [u32; 4])> {
        let mut out = Vec::new();
        for e in &o.exports {
            for lane in 0..e.vals.len() {
                let px = o.pixel_of[e.wave as usize][lane];
                if e.exec >> lane & 1 != 0 && px != u32::MAX {
                    let (x, y) = (px % 16, px / 16);
                    let tri = quad_triangle(x / 2, y / 2, 16, 16);
                    out.push((weights(tri, [x as f32 + 0.5, y as f32 + 0.5]), e.vals[lane]));
                }
            }
        }
        assert_eq!(out.len(), 256);
        out
    }

    fn halves() -> Plane {
        let lo = |a: f32, b: f32, c: f32| Plane { p0: [a; 4], p10: [b; 4], p20: [c; 4], ..Plane::default() };
        lo(1.0, 0.5, 0.25).with_high(lo(3.0, 2.0, 1.0))
    }

    /// `v_rcp_f32 v4, v0` (v0 = the pixel's i weight), exported with v5: the real-input judge's interval
    /// rule on it. A GPU rcp 2 ULP off passes; 4 ULP off fails.
    #[test]
    fn a_four_ulp_rcp_error_in_a_pixel_shader_fails_interval_two_ulp_passes() {
        use crate::interval;
        let code: Vec<u32> = [0x7e08_5500].into_iter().chain(EXP_V4_V5).collect();
        let at = |bias: i32| {
            crate::set_bias(bias);
            let o = run16(&code, halves(), Mode::CONSOLE);
            crate::set_bias(0);
            let o = o.unwrap();
            per_pixel(&o).into_iter().map(|(w, v)| (w, v[0])).collect::<Vec<_>>()
        };
        let (nom, lo, hi) = (at(0), at(-2), at(2));
        let mut checked = 0;
        for k in 0..nom.len() {
            let a = nom[k].1;
            if nom[k].0[0] <= 0.0 || !f32::from_bits(a).is_finite() {
                continue;
            }
            let runs = [a, lo[k].1, hi[k].1];
            for by in [-2i32, 2] {
                assert!(interval::passes(true, &interval::F32, &runs, false, (a as i32 + by) as u32), "{by} ULP");
            }
            for by in [-4i32, 4] {
                assert!(!interval::passes(true, &interval::F32, &runs, false, (a as i32 + by) as u32), "{by} ULP");
            }
            checked += 1;
        }
        assert!(checked > 100);
    }
    #[test]
    fn p1ll_and_p2_f16_read_the_half_attr_high_picks() {
        let code = words(&[
            0x02, 0x00, 0x42, 0xd7, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x5a, 0xd7, 0x00, 0x02, 0x0a, 0x04, 0x03, 0x00, 0x42,
            0xd7, 0x00, 0x01, 0x02, 0x00, 0x03, 0x00, 0x5a, 0xd7, 0x00, 0x03, 0x0e, 0x04, 0x02, 0x17, 0x08, 0x7e, 0x03, 0x17,
            0x0a, 0x7e,
        ])
        .into_iter()
        .chain(EXP_V4_V5)
        .collect::<Vec<_>>();
        let o = run16(&code, halves(), Mode::CONSOLE).unwrap();
        for ([i, j], v) in per_pixel(&o) {
            assert_eq!(f32::from_bits(v[0]), 1.0 + 0.5 * i + 0.25 * j, "low half");
            assert_eq!(f32::from_bits(v[1]), 3.0 + 2.0 * i + 1.0 * j, "high half");
        }
    }

    #[test]
    fn p2_f16_with_op_sel_3_writes_the_high_half_and_keeps_the_low() {
        let code = words(&[
            0xff, 0x02, 0x04, 0x7e, 0x00, 0x3c, 0x00, 0x00, 0x06, 0x00, 0x42, 0xd7, 0x00, 0x00, 0x02, 0x00, 0x02, 0x40, 0x5a,
            0xd7, 0x00, 0x02, 0x1a, 0x04, 0x0f, 0x18, 0x00, 0xf8, 0x02, 0x02, 0x02, 0x02, 0x00, 0x00, 0x81, 0xbf,
        ]);
        let o = run16(&code, halves(), Mode::CONSOLE).unwrap();
        for ([i, j], v) in per_pixel(&o) {
            assert_eq!(v[0] & 0xFFFF, 0x3C00, "low half kept");
            assert_eq!(f16_to_f32(v[0] >> 16), 1.0 + 0.5 * i + 0.25 * j);
        }
    }

    #[test]
    fn p1lv_takes_p0_from_the_vgpr_half_attr_high_picks() {
        // [LLVM] llvm.amdgcn.interp.f16.ll: `v_interp_p1lv_f16 v0, v0, attr2.y, v1 high` with v1
        // holding two f16 P0 values; llvm-mc rejects op_sel on this opcode (vintrp-e64 / vop3-gfx9
        // tests): `high` (src0 bit 8) selects the half of P0 as well as of the parameter.
        let code = words(&[
            0xff, 0x02, 0x06, 0x7e, 0x00, 0x3c, 0x00, 0x40, 0x02, 0x00, 0x43, 0xd7, 0x00, 0x00, 0x0e, 0x04, 0x04, 0x00, 0x43,
            0xd7, 0x00, 0x01, 0x0e, 0x04, 0x0f, 0x18, 0x00, 0xf8, 0x02, 0x04, 0x02, 0x04, 0x00, 0x00, 0x81, 0xbf,
        ]);
        assert_eq!(code[4] & 0x7800, 0, "no op_sel bit set");
        assert_eq!(code[5] & 0x100, 0x100, "high set by the bytes above");
        let o = run16(&code, halves(), Mode::CONSOLE).unwrap();
        for ([i, _], v) in per_pixel(&o) {
            assert_eq!(f32::from_bits(v[0]), 0.5 * i + 1.0, "P10 and P0 from the low halves");
            assert_eq!(f32::from_bits(v[1]), 2.0 * i + 2.0, "P10 (high half 2.0) and P0 (high half 2.0) from `high`");
        }
    }

    #[test]
    fn p2_f16_rounds_as_mode_says() {
        // P0 = 1, P10 = 2 ulp(f16), P20 = 0: i = 3/8 gives 1 + 0.75 ulp: nearest even rounds up,
        // toward zero down; i = 1/8 gives 0.25 ulp, down for both.
        let ulp = 2f32.powi(-10);
        let plane = Plane { p0: [1.0; 4], p10: [2.0 * ulp; 4], ..Plane::default() };
        let body = [
            0x02, 0x00, 0x42, 0xd7, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x5a, 0xd7, 0x00, 0x02, 0x0a, 0x04, 0x02, 0x17, 0x08,
            0x7e, 0x0f, 0x18, 0x00, 0xf8, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00, 0x81, 0xbf,
        ];
        let mut rtz = vec![0xBFA4_000C];
        rtz.extend(words(&body));
        let (mut up, mut down) = (0, 0);
        for ([i, _], v) in per_pixel(&run16(&words(&body), plane, Mode::CONSOLE).unwrap()) {
            let exact = 1.0 + 2.0 * ulp * i;
            assert_eq!(v[0], f16_to_f32(f32_to_f16(Mode::CONSOLE, exact)).to_bits());
            up += u32::from(f32::from_bits(v[0]) > 1.0);
        }
        for ([i, _], v) in per_pixel(&run16(&rtz, plane, Mode::CONSOLE).unwrap()) {
            assert_eq!(f32::from_bits(v[0]), 1.0, "toward zero at i = {i}");
            down += 1;
        }
        assert!(up > 0 && down == 256, "the case must tell the two modes apart");
    }

    #[test]
    fn rounding_modes_the_interpreter_does_not_model_stay_unsupported() {
        for imm in [0x1u32, 0x4, 0x8, 0xd] {
            let code = [0xBFA4_0000 | imm, 0xBF81_0000];
            let e = run16(&code, Plane::default(), Mode::CONSOLE).unwrap_err();
            assert!(matches!(e, Stop::Unsupported { .. }), "{imm:#x}");
        }
        // 0xc (f16/f64 toward zero) runs.
        run16(&[0xBFA4_000C, 0xBF81_0000], Plane::default(), Mode::CONSOLE).unwrap();
        // v_add_f64 v[2:3], v[0:1], v[0:1] under it: refused, not computed to nearest.
        let add = [0xBFA4_000C, 0xD564_0002, 0x0002_0100, 0xBF81_0000];
        let e = run16(&add, Plane::default(), Mode::CONSOLE).unwrap_err();
        assert!(matches!(e, Stop::Unsupported { ref what, .. } if what.contains("f64")), "{e:?}");
    }
}
