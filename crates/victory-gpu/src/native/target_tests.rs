//! Guessed pixel programs drawn into integer colour targets: hand-assembled GFX10 on Metal. The
//! guessed signature declares every colour output float, and Metal refuses a float output for an
//! integer attachment; the converter is told which attachments are integers
//! (`IRCompilerSetIntRTMask`, `Msc::convert_with`) and writes the output's bits to them as they
//! are, as the console's colour buffer does (docs/native-host.md, "Integer colour targets").

use super::addr_tests::title;
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use victory_backend::resources::*;
use victory_metal::metal::Metal;
use victory_shader::emit::HostShader;
use victory_shader::native::HwStage;

fn container(stage: HwStage, words: &[u32]) -> Vec<u8> {
    let mut meta = [0; 0x10];
    meta[12] = 0x40;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    victory_shader::emit::graphics::container(stage, &bytes, &meta).unwrap()
}

/// A vertex shader whose vertices 0-2 are the corners of a triangle covering the target.
const COVER: &[u32] = &[
    0x7E14_02F3, // v_mov_b32 v10, -1.0
    0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
    0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
    0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
    0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
    0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
    0x7E08_0280, // v_mov_b32 v4, 0
    0x7E0C_02F2, // v_mov_b32 v6, 1.0
    0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
    0xBF81_0000, // s_endpgm
];

/// Draws `ps` with [`COVER`] into 4x4 targets of `colors` cleared to 0; each target's bytes.
fn draw(t: &mut Title<Metal>, ps: &HostShader, colors: &[Format]) -> Result<Vec<Vec<u8>>, String> {
    let vs = shaders::translate(&container(HwStage::Vs, COVER)).unwrap();
    let state = Graphics::guess_base().for_draw(colors.to_vec(), None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(ps), &state, "integer targets") else {
        return Err(format!("{:?}", t.shaders.refused));
    };
    let targets: Vec<_> = colors
        .iter()
        .map(|&f| {
            let mut desc = TextureDesc::d2(f, 4, 4);
            desc.render_target = true;
            t.host.texture(&desc).unwrap()
        })
        .collect();
    let mut list = NativeList::default();
    list.set_render_targets(&targets, None);
    for target in &targets {
        list.clear_render_target(target, [0.0; 4]);
    }
    list.set_graphics_pipeline(&pso, Topology::Triangles);
    list.set_graphics_binding(binding);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    Ok(targets
        .iter()
        .zip(colors)
        .map(|(target, f)| {
            let row = f.row_bytes(4);
            let mut p = vec![0; row * 4];
            t.host.backend.read_texture(target, 0, 0, &mut p, row, 0);
            p
        })
        .collect())
}

/// The lighting pass's targets: `mrt0` floats into `Rgba16Float`, `mrt1` a register's bits into
/// `R32Uint`, in one draw. The `R32Uint` texels hold the bits exported: a small number (7), large
/// ones (0xDEADBEEF, past `i32::MAX`; 0xFFFFFFFF), 1.0 as a float (0x3F800000, which a numeric
/// conversion would make 1) and a NaN with a payload (0x7FC00001), so a bitcast, not a conversion.
/// The float target keeps its numeric conversion (0.5 is f16 0x3800). Without the converter's
/// integer-target mask Metal refuses the pipeline, as it did the title's lighting pass.
#[test]
fn a_float_export_to_an_r32uint_target_keeps_its_bits() {
    let Some(mut t) = title() else { return };
    let colors = [Format::Rgba16Float, Format::R32Uint];
    for bits in [7u32, 0xDEAD_BEEF, 0xFFFF_FFFF, 0x3F80_0000, 0x7FC0_0001] {
        let code = [
            0x7E00_02F2, // v_mov_b32 v0, 1.0
            0x7E02_02F0, // v_mov_b32 v1, 0.5
            0x7E04_02F4, // v_mov_b32 v2, 2.0
            0x7E06_02F2, // v_mov_b32 v3, 1.0
            0x7E08_02FF, bits, // v_mov_b32 v4, bits
            0xF800_0011, 0x0000_0004, // exp mrt1 v4
            0xF800_180F, 0x0302_0100, // exp mrt0 v0, v1, v2, v3 done vm
            0xBF81_0000, // s_endpgm
        ];
        let ps = shaders::translate(&container(HwStage::Ps, &code)).unwrap();
        let texels = draw(&mut t, &ps, &colors).unwrap();
        for px in texels[1].chunks(4) {
            assert_eq!(u32::from_le_bytes(px.try_into().unwrap()), bits, "{bits:#x}");
        }
        for px in texels[0].chunks(8) {
            let h: Vec<u16> = px.chunks(2).map(|h| u16::from_le_bytes([h[0], h[1]])).collect();
            assert_eq!(h, [0x3C00, 0x3800, 0x4000, 0x3C00], "{bits:#x}");
        }
    }
}
