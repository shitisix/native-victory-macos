//! A console pixel shader built with `[earlydepthstencil]` (`DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`,
//! bit 12) runs only for pixels that pass the depth test, so a hidden surface makes none of its
//! writes. The translator sets DXIL `ForceEarlyDepthStencil` for it, the Metal Shader Converter
//! makes that `[[early_fragment_tests]]`, and the native host's depth attachment and depth state
//! do the rest. the game's alpha prepass writes velocity through a view: without this the hidden
//! surface's motion vectors landed over the nearer one's, and TAA left trails (pragy's
//! VIctory-macOS #526). Colour targets cannot show it (a late test drops their writes too), so the
//! shader counts its runs with an atomic add to title memory, as a view write would land.

use super::addr_tests::{Fixture, VA_B, title};
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use victory_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};
use victory_metal::metal::Metal;
use victory_shader::emit::{HostShader, emit_with};
use victory_shader::native::{HwStage, StageIo};
use victory_shader::{Container, FourCC, io, ir, resource, structure};

const W: usize = 4;
const DEPTH_BEFORE_SHADER: u32 = 1 << 12;

/// A vertex shader whose vertices 0-2 are the corners of a triangle covering the target, at
/// depth `z`.
fn cover(z: f32) -> Vec<u32> {
    vec![
        0x7E14_02F3, // v_mov_b32 v10, -1.0
        0x7E16_02FF, 0x4040_0000, // v_mov_b32 v11, 3.0
        0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0082, // v_cmp_eq_u32 vcc, 2, v0
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x7E08_02FF, z.to_bits(), // v_mov_b32 v4, z
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xBF81_0000, // s_endpgm
    ]
}

/// Adds 1 to the dword at the address in root constant 0 (`s0`), then exports (1.0, 0.5) to
/// `mrt1` (a two-channel target, as velocity is) and to `mrt0`.
const COUNT: &[u32] = &[
    0xBE81_0380, // s_mov_b32 s1, 0
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_0281, // v_mov_b32 v9, 1
    0xDCC8_8000, 0x0000_0908, // global_atomic_add v8, v9, s[0:1]
    0x7E00_02F2, // v_mov_b32 v0, 1.0
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xF800_0013, 0x0000_0100, // exp mrt1 v0, v1
    0xF800_180F, 0x0000_0100, // exp mrt0 v0, v1, v0, v0 done vm
    0xBF81_0000, // s_endpgm
];

fn guessed(stage: HwStage, words: &[u32], meta: &[u8]) -> Vec<u8> {
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    victory_shader::emit::graphics::container(stage, &bytes, meta).unwrap()
}

/// [`COUNT`] as the host translates a pixel shader, its root constants in slot 0, with
/// `db_shader_control` as the console's stage data gives it (a guessed container has none).
fn counter(db_shader_control: u32) -> HostShader {
    let mut meta = [0; 0x30];
    meta[12..15].copy_from_slice(&[0x40, 0, 1]);
    meta[0x10] = 0x41;
    meta[0x14] = 2; // Root constants in slot 0.
    let bytes = guessed(HwStage::Ps, COUNT, &meta);
    let c = Container::parse(&bytes).unwrap();
    let mut native = victory_shader::emit::graphics::program(c.part(FourCC::ACCC).unwrap().data).unwrap();
    let StageIo::Ps { db_shader_control: control, .. } = &mut native.io else { panic!("not a pixel program") };
    *control = db_shader_control;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track_graphics(&p, &native.layout, native.stage, Some(&st), true).unwrap();
    let io = io::raise(&p, &native).unwrap();
    emit_with(&c, &native, &p, &st, &io, &res, shaders::options()).unwrap()
}

/// Draws an occluder at depth 0.25 over a depth target cleared to 1.0 (less-equal, with writes,
/// as the guessed state is), then `ps` at `z`; how many times each draw's shader ran (its counter
/// in title memory), and the `mrt1` texels.
fn draw_behind(t: &mut Title<Metal>, f: &Fixture, ps: &HostShader, z: f32) -> (u32, u32, Vec<u8>) {
    let colors = vec![Format::Rgba8Unorm, Format::Rg16Float];
    let state = Graphics::guess_base().for_draw(colors.clone(), Some(Format::D32FloatS8), vec![], &[], false);
    let near = shaders::translate(&guessed(HwStage::Vs, &cover(0.25), &[0; 0x10])).unwrap();
    let at = shaders::translate(&guessed(HwStage::Vs, &cover(z), &[0; 0x10])).unwrap();
    let occluder = counter(DEPTH_BEFORE_SHADER);
    let Pipe::Render(first, b1) = t.render_pipe(&near, Some(&occluder), &state, "occluder") else {
        panic!("{:?}", t.shaders.refused)
    };
    let Pipe::Render(second, b2) = t.render_pipe(&at, Some(ps), &state, "behind") else {
        panic!("{:?}", t.shaders.refused)
    };
    let targets: Vec<_> = colors
        .iter()
        .map(|&format| {
            let mut d = TextureDesc::d2(format, W, W);
            d.render_target = true;
            t.host.texture(&d).unwrap()
        })
        .collect();
    let mut d = TextureDesc::d2(Format::D32FloatS8, W, W);
    d.render_target = true;
    let depth = t.host.texture(&d).unwrap();
    f.put(0, &[0u32; 32]);
    let mut list = NativeList::default();
    list.set_render_targets(&targets, Some(&depth));
    for target in &targets {
        list.clear_render_target(target, [0.0; 4]);
    }
    list.clear_depth_stencil(&depth, Some(1.0), Some(0));
    list.set_graphics_pipeline(&first, Topology::Triangles);
    list.set_graphics_binding(b1);
    list.set_graphics_root_constants(0, &[VA_B as u32]);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    list.set_graphics_pipeline(&second, Topology::Triangles);
    list.set_graphics_binding(b2);
    list.set_graphics_root_constants(0, &[VA_B as u32 + 64]);
    list.draw_instanced(3, 1, 0, 0).unwrap();
    super::run(&t.host, &[&list]);
    let row = Format::Rg16Float.row_bytes(W);
    let mut texels = vec![0; row * W];
    t.host.backend.read_texture(&targets[1], 0, 0, &mut texels, row, 0);
    (f.get(0, 1)[0], f.get(64, 1)[0], texels)
}

/// The shader with the console's bit runs for none of the pixels it is hidden at, and for all of
/// those it is in front at; the occluder (in front of the cleared depth) for all of them. Without
/// the bit the hidden shader may run (Metal tests depth after a shader that writes memory), and
/// its writes land: that is what the bit is for.
#[test]
fn a_depth_before_shader_pixel_shader_makes_no_writes_where_it_is_hidden() {
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let early = counter(DEPTH_BEFORE_SHADER);
    let (occluder, hidden, texels) = draw_behind(&mut t, &f, &early, 0.75);
    assert_eq!(occluder, (W * W) as u32, "the occluder ran for every pixel");
    assert_eq!(hidden, 0, "a hidden pixel ran the early-depth shader");
    // (1.0, 0.5) in f16, from the occluder.
    for px in texels.chunks(4) {
        assert_eq!(px, [0x00, 0x3C, 0x00, 0x38]);
    }
    let (_, in_front, _) = draw_behind(&mut t, &f, &early, 0.1);
    assert_eq!(in_front, (W * W) as u32, "a pixel in front ran it");
    let (_, late, _) = draw_behind(&mut t, &f, &counter(0), 0.75);
    // 16 of 16 on an M5 Pro: Metal runs a shader that writes memory before its depth test.
    assert!(late > 0, "without the bit the hidden shader ran for no pixel");
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
}
