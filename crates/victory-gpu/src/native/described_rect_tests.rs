//! Rectangle lists (topology 17) of described pipelines on Metal: a stream pipeline's own vertex
//! shader (not guessed: its inputs are the title's input layout, or only the vertex id) translated
//! with `Options::rect_list` runs its body for the rectangle's three corners and completes the
//! fourth from their outputs (`victory-shader`'s `lower::RectOut`); its input layout is read for
//! three corners (`Graphics::for_rect`); each rectangle is one instance of a four-vertex strip,
//! which reads the rectangle's index from the host's stream (`NativeList::draw_rects` with
//! `rect_index`). Every pixel of the
//! rectangle is drawn, with the varying interpolated across it as the console interpolates it.
//! The plain translation of the same shader drawn as the rectangle's three vertices (what the
//! host drew before) covers only their triangle. Hand-assembled GFX10 (llvm-mc -triple=amdgcn
//! -mcpu=gfx1030), our own vertices.

use super::scaled_vertex_tests::translate;
use super::{Pool, host};
use crate::native::glue::{self, with_list, with_title};
use crate::native::list::{Binding, Cmd, NativeList, RECT_INDEX_SLOT, rect_index_back};
use crate::native::memory::PoolInfo;
use crate::native::shaders;
use crate::native::state::{self, Graphics};
use crate::native::title::{Pipe, Title};
use crate::object::{This, slot};
use std::sync::Arc;
use victory_backend::resources::{DrawCall, Format, GraphicsBackend, ResourceBackend, TextureDesc, Topology};
use victory_metal::mem::{Alias, page_size};
use victory_metal::metal::Metal;
use victory_shader::emit::graphics::{StreamElement, stream_vertex_container};
use victory_shader::native::HwStage;

pub(super) const SIDE: usize = 16;
/// float2 POSITION, float2 TEXCOORD0.
const STRIDE: usize = 16;
pub(super) const CLEAR: f32 = -999.0;

/// Corners top-left, bottom-left (the right angle), bottom-right in clip space; the fourth is the
/// top-right one, opposite the right angle.
pub(super) const CORNERS: [[f32; 2]; 3] = [[-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]];

/// The fetched varying of a vertex at `xy`: affine in the position, so the value interpolated at
/// a pixel is the same function of the pixel's position.
fn uv(xy: [f32; 2]) -> [f32; 2] {
    [2.0 * xy[0], 2.0 * xy[1] + 1.0]
}

/// POSITION in v4-v5 and TEXCOORD0 in v6-v7 (the fetch shader's): `exp pos0 (v4, v5, 0, 1)`,
/// `exp param0 (v6, v7, 0, 1)`.
const FETCHED: [u32; 7] = [
    0x7E10_0280, // v_mov_b32 v8, 0
    0x7E12_02F2, // v_mov_b32 v9, 1.0
    0xF800_08CF, 0x0908_0504, // exp pos0 v4, v5, v8, v9 done
    0xF800_020F, 0x0908_0706, // exp param0 v6, v7, v8, v9
    0xBF81_0000, // s_endpgm
];

/// No inputs but the vertex id: vertex `base + c` is corner c of [`CORNERS`], exported as the
/// position and as param0 (any other id is the bottom-left corner). Not affine in the id: only
/// the corners' outputs complete the rectangle.
fn by_id(base: u32) -> Vec<u32> {
    vec![
        0x7E14_02F1, // v_mov_b32 v10, -0.5
        0x7E16_02F0, // v_mov_b32 v11, 0.5
        0x7D84_0080 | (base + 2), // v_cmp_eq_u32 vcc, base + 2, v0
        0x0204_170A, // v_cndmask_b32 v2, v10, v11, vcc
        0x7D84_0080 | base, // v_cmp_eq_u32 vcc, base, v0
        0x0206_170A, // v_cndmask_b32 v3, v10, v11, vcc
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0C_02F2, // v_mov_b32 v6, 1.0
        0xF800_08CF, 0x0604_0302, // exp pos0 v2, v3, v4, v6 done
        0xF800_020F, 0x0604_0302, // exp param0 v2, v3, v4, v6
        0xBF81_0000, // s_endpgm
    ]
}

/// The interpolated attr0.xy to mrt0 (x, y, 1, 1).
const INTERPOLATE: [u32; 9] = [
    0xBEFC_0300, // s_mov_b32 m0, s0
    0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
    0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
    0xC80C_0100, // v_interp_p1_f32 v3, v0, attr0.y
    0xC80D_0101, // v_interp_p2_f32 v3, v1, attr0.y
    0x7E08_02F2, // v_mov_b32 v4, 1.0
    0xF800_180F, 0x0404_0302, // exp mrt0 v2, v3, v4, v4 done vm
    0xBF81_0000, // s_endpgm
];

pub(super) fn words(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The stream container of [`FETCHED`] (`fetched`) or of [`by_id`].
pub(super) fn vertex_container(fetched: bool, base: u32) -> Vec<u8> {
    let param = [StreamElement { name: "TEXCOORD", index: 0, channels: 4, reg: 0 }];
    if fetched {
        let inputs = [
            StreamElement { name: "POSITION", index: 0, channels: 2, reg: 4 },
            StreamElement { name: "TEXCOORD", index: 0, channels: 2, reg: 6 },
        ];
        stream_vertex_container(&words(&FETCHED), &inputs, &param)
    } else {
        stream_vertex_container(&words(&by_id(base)), &[], &param)
    }
}

/// Subobjects of a stream, each a whole one at its own place, and the names its input elements
/// point at.
struct Stream {
    bytes: Vec<u8>,
    _elements: Vec<u8>,
}

/// A pipeline-state stream of `shaders` (subobject type, container), no culling, the input layout
/// POSITION and TEXCOORD0 (float2 each, slot 0, offsets 0 and 8) when `layout`, triangles and one
/// target of DXGI format `target`.
fn stream(shaders: &[(u32, &[u8])], layout: bool, target: u32) -> Stream {
    static NAMES: [&std::ffi::CStr; 2] = [c"POSITION", c"TEXCOORD"];
    let mut elements = Vec::new();
    for (i, n) in NAMES.iter().enumerate() {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(n.as_ptr() as u64).to_le_bytes());
        for (k, w) in [0u32, 16, 0, 8 * i as u32, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        elements.extend(e);
    }
    let mut bytes = Vec::new();
    let put = |b: &mut Vec<u8>, w: &[u64]| w.iter().for_each(|w| b.extend(w.to_le_bytes()));
    for &(kind, code) in shaders {
        put(&mut bytes, &[u64::from(kind), code.as_ptr() as u64, code.len() as u64]);
    }
    // D3D12_RASTERIZER_DESC: solid, no culling, depth clip; 48 bytes in all.
    let words32 = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    bytes.extend(words32(&[10, 3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]));
    if layout {
        put(&mut bytes, &[12, elements.as_ptr() as u64, 2]);
    }
    put(&mut bytes, &[14 | 3 << 32]);
    bytes.extend(words32(&[15, target, 0, 0, 0, 0, 0, 0, 0, 1]));
    Stream { bytes, _elements: elements }
}

/// The described state of [`stream`] (what the title's stream pipeline holds), for one Rgba32Float
/// target.
fn described_state(layout: bool) -> Graphics {
    let s = stream(&[], layout, 2);
    let mut g = Graphics::default();
    let mut at = 0;
    for (kind, size) in [(10u32, 48usize), (12, 24), (14, 8), (15, 40)] {
        if kind == 12 && !layout {
            continue;
        }
        // SAFETY: whole subobjects over live elements and names.
        unsafe { g.read(kind, s.bytes[at..].as_ptr()) };
        at += size;
    }
    assert!(!g.is_guessed());
    g
}

pub(super) struct Rects {
    t: Title<Metal>,
    pub(super) pool: Pool,
    color: Arc<<Metal as ResourceBackend>::Texture>,
    ps: victory_shader::emit::HostShader,
}

pub(super) type Made = (Arc<<Metal as GraphicsBackend>::RenderPipeline>, Option<Arc<Binding>>);

impl Rects {
    pub(super) fn new() -> Option<Rects> {
        Self::with_pixel(&INTERPOLATE)
    }

    /// With the pixel shader `code` (hand-assembled GFX10) in place of [`INTERPOLATE`].
    pub(super) fn with_pixel(code: &[u32]) -> Option<Rects> {
        let h = host()?;
        let pool = Pool::new(&h, 1);
        let memory = h.memory();
        let t = Title::new(h.backend, memory);
        let ps = translate(HwStage::Ps, code, false);
        let mut desc = TextureDesc::d2(Format::Rgba32Float, SIDE, SIDE);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        Some(Rects { t, pool, color, ps })
    }

    /// The host pipeline of the described pipeline whose vertex shader is `container`: for
    /// rectangle-list draws (`rect`, as `glue::described_rects` makes it) or not.
    pub(super) fn pipeline(&mut self, container: &[u8], layout: bool, rect: bool) -> Made {
        let g = described_state(layout);
        let (vs, g) = if rect {
            let vs = shaders::translate_rect(container).unwrap();
            let reads = state::vertex_inputs(&vs.dxil).unwrap();
            let g = g.for_rect(&[STRIDE as u32], &reads);
            (vs, g)
        } else {
            (shaders::translate(container).unwrap(), g)
        };
        let Pipe::Render(pso, binding) = self.t.render_pipe(&vs, Some(&self.ps), &g, "described rectangle list") else {
            panic!("{:?}", self.t.shaders);
        };
        (pso, binding)
    }

    /// Draws with `made` and `topology` what `draw` records, the vertices at 0; each pixel's
    /// (x, y) as drawn, `CLEAR` where nothing was.
    pub(super) fn draw(&self, made: &Made, topology: Topology, draw: impl FnOnce(&mut NativeList<Metal>)) -> Vec<[f32; 2]> {
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&self.color), None);
        l.clear_render_target(&self.color, [CLEAR; 4]);
        l.set_graphics_pipeline(&made.0, topology);
        l.set_graphics_binding(made.1.clone());
        l.set_vertex_buffer(0, self.pool.va(0));
        draw(&mut l);
        super::run(&self.t.host, &[&l]);
        let mut pixels = vec![0u8; SIDE * SIDE * 16];
        self.t.host.backend.read_texture(&self.color, 0, 0, &mut pixels, SIDE * 16, 0);
        let f = |p: &[u8], k: usize| f32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap());
        pixels.as_chunks::<16>().0.iter().map(|p| [f(p, 0), f(p, 1)]).collect()
    }

    /// Rectangle `k` of [`CORNERS`] at vertex `3 * k`, moved by `k` whole targets to the right
    /// (off the target) unless `k` is `shown`.
    fn write_rects(&self, n: usize, shown: usize) {
        for k in 0..n {
            for (c, xy) in CORNERS.into_iter().enumerate() {
                let xy = [xy[0] + if k == shown { 0.0 } else { 4.0 }, xy[1]];
                let [u, v] = uv(xy);
                self.pool.write((3 * k + c) * STRIDE, &[xy[0], xy[1], u, v]);
            }
        }
    }
}

/// Pixel (x, y)'s centre in clip space.
pub(super) fn centre(x: usize, y: usize) -> [f32; 2] {
    [(x as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / SIDE as f32 * 2.0]
}

/// Whether pixel (x, y) is in the rectangle of [`CORNERS`] and its fourth corner.
fn in_rect(x: usize, y: usize) -> bool {
    let [cx, cy] = centre(x, y);
    cx.abs() < 0.5 && cy.abs() < 0.5
}

/// Every pixel of the whole rectangle (the triangle of the three corners and the fourth
/// corner's), and nothing else, holds `varying` of its centre.
fn assert_whole(pixels: &[[f32; 2]], varying: impl Fn([f32; 2]) -> [f32; 2], what: &str) {
    for y in 0..SIDE {
        for x in 0..SIDE {
            let got = pixels[y * SIDE + x];
            if in_rect(x, y) {
                let want = varying(centre(x, y));
                assert!(
                    (got[0] - want[0]).abs() < 1e-4 && (got[1] - want[1]).abs() < 1e-4,
                    "{what}: pixel {x},{y} holds {got:?}, not {want:?}"
                );
            } else {
                assert_eq!(got, [CLEAR; 2], "{what}: pixel {x},{y} outside the rectangle");
            }
        }
    }
    // The pixel at the fourth corner (top right), which the three vertices' triangle leaves out.
    let corner = varying(centre(11, 4));
    assert!((pixels[4 * SIDE + 11][0] - corner[0]).abs() < 1e-4, "{what}: the fourth corner");
}

/// What the host drew before: the three vertices as one triangle covers the bottom-left half,
/// and not the fourth corner.
fn assert_half(pixels: &[[f32; 2]]) {
    let drawn = pixels.iter().filter(|p| p[0] != CLEAR).count();
    assert!(drawn > 0 && drawn < 8 * 8, "{drawn} pixels");
    assert_eq!(pixels[4 * SIDE + 11], [CLEAR; 2], "the fourth corner");
    assert_ne!(pixels[11 * SIDE + 4], [CLEAR; 2], "the right angle's corner");
}

/// A described vertex shader reading POSITION and TEXCOORD0 from the title's input layout: each
/// rectangle of a rectangle-list draw covers all its pixels, the varying interpolated over the
/// fourth corner's half as over the others', from the first rectangle and from a later one (its
/// corners `first` vertices on, the other rectangles off the target).
#[test]
fn a_described_rectangle_list_with_vertex_buffers_draws_the_whole_rectangle() {
    let Some(mut r) = Rects::new() else { return };
    let c = vertex_container(true, 0);
    let rect = r.pipeline(&c, true, true);
    for (n, shown, vertices, first) in [(1, 0, 3u32, 0u32), (3, 1, 9, 0), (3, 2, 3, 6)] {
        r.write_rects(n, shown);
        let got = r.draw(&rect, Topology::TriangleStrip, |l| l.draw_rects(vertices, 1, first, true).unwrap());
        assert_whole(&got, uv, &format!("{vertices} vertices from {first}"));
    }
    r.write_rects(1, 0);
    let plain = r.pipeline(&c, true, false);
    assert_half(&r.draw(&plain, Topology::Triangles, |l| l.draw_instanced(3, 1, 0, 0).unwrap()));
}

/// A described vertex shader that makes its corners from the vertex id alone (no vertex buffer,
/// not affine in the id): the corners run the shader with the console's vertex ids (from 0
/// whatever the draw's first vertex, then three a rectangle: D3D's `SV_VertexID`, and v0 on the
/// console, whose fetch adds the base vertex itself) and the fourth corner completes their outputs,
/// the position and the varying. The rectangle of ids 0 to 2 is drawn whole from vertex 0 and from
/// vertex 3; that of ids 3 to 5 as the second rectangle of a draw, from either. With
/// `VICTORY_VERTEX_ID_BASE=0` the ids start at the draw's first vertex and the draw of ids 0 to 2
/// from vertex 3 draws nothing.
#[test]
fn a_described_rectangle_list_by_vertex_id_draws_the_whole_rectangle() {
    let Some(mut r) = Rects::new() else { return };
    let first = r.pipeline(&vertex_container(false, 0), false, true);
    let second = r.pipeline(&vertex_container(false, 3), false, true);
    for (made, vertices, ids) in [(&first, 3u32, "ids 0 to 2"), (&second, 6, "ids 3 to 5")] {
        for from in [0u32, 3] {
            let got = r.draw(made, Topology::TriangleStrip, |l| l.draw_rects(vertices, 1, from, true).unwrap());
            assert_whole(&got, |xy| xy, &format!("{ids}, {vertices} vertices from {from}"));
        }
    }
    let plain = r.pipeline(&vertex_container(false, 0), false, false);
    assert_half(&r.draw(&plain, Topology::Triangles, |l| l.draw_instanced(3, 1, 0, 0).unwrap()));
}

/// An indirect rectangle-list draw of a described pipeline: its record is rewritten on the GPU
/// into the strip instances of the direct draw, from the record's first rectangle, for the vertex
/// id and for vertex buffers alike. (shortcut: the record's corners read ids from its first vertex,
/// 3 here, not from 0 as the direct draw's do: the first rectangle is on the GPU.)
#[test]
fn an_indirect_described_rectangle_list_draws_the_whole_rectangle() {
    const RECORD: usize = 4096;
    let Some(mut r) = Rects::new() else { return };
    let by_id = r.pipeline(&vertex_container(false, 3), false, true);
    r.pool.write(RECORD, &[3u32, 1, 3, 0]);
    let got = r.draw(&by_id, Topology::TriangleStrip, |l| {
        l.draw_rects_indirect(r.pool.va(RECORD), false, None, &[STRIDE as u32], true).unwrap()
    });
    assert_whole(&got, |xy| xy, "by vertex id");
    let fetched = r.pipeline(&vertex_container(true, 0), true, true);
    r.write_rects(3, 2);
    r.pool.write(RECORD, &[3u32, 1, 6, 0]);
    let got = r.draw(&fetched, Topology::TriangleStrip, |l| {
        l.draw_rects_indirect(r.pool.va(RECORD), false, None, &[STRIDE as u32], true).unwrap()
    });
    assert_whole(&got, uv, "with vertex buffers");
}

/// The draws the title's calls record for a stream pipeline (device method 0x2b0) of the fetched
/// vertex shader: a rectangle list is four-vertex strip instances of a pipeline of its own, given
/// the host's rectangle indices (direct and indirect); a triangle list of the same pipeline is drawn as before
/// (its own pipeline, its vertices as they are); a direct indexed rectangle list is dropped, as for
/// guessed pipelines.
#[test]
fn the_draws_of_a_described_pipeline_by_topology() {
    if with_title(|_| ()).is_none() {
        return;
    }
    // Kept mapped to the end of the process: the title's texture scanner may still read the
    // target's memory after the test.
    let mem = std::mem::ManuallyDrop::new(Alias::new(4 * page_size().max(16384)).unwrap());
    let info = PoolInfo { id: 9301, base: mem.primary as usize, len: mem.len, memory_entry: None };
    let observer = glue::pool_observer();
    observer.pool_created(&info);
    observer.mapped(mem.alias as usize, mem.len, &info, 0);
    let va = |at: usize| mem.alias as u64 + at as u64;
    let rt = crate::resource::test_texture_at(va(0), (16, 16), 1, 28, victory_formats::texture::Swizzle::SW_64KB_R_X.0, 1);
    let vs = vertex_container(true, 0);
    let ps = victory_shader::emit::graphics::container(HwStage::Ps, &words(&INTERPOLATE), &{
        let mut meta = [0; 0x10];
        meta[12] = 0x40;
        meta
    })
    .unwrap();
    let s = stream(&[(1, &vs), (2, &ps)], true, 28);
    let pipeline = crate::pipeline::test_stream(&s.bytes);
    let list = crate::list::test_list(false, std::ptr::null());
    glue::set_pipeline(list, pipeline);
    let heap = crate::descriptor::test_heap(false, 4);
    let handle = slot::<extern "system" fn(This) -> u64>(heap, 0x48)(heap);
    crate::descriptor::create_rtv(std::ptr::null(), rt, std::ptr::null(), handle);
    slot::<extern "system" fn(This, u32, *const u64, i32, *const u64)>(list, 0x190)(list, 1, &handle, 0, std::ptr::null());
    glue::vertex_buffers(list, 0, 1, &[glue::VertexBufferView::new(va(0x10000), 96, STRIDE as u32)]);
    let cmds = || with_list(list, |_, l| l.list.cmds.len()).unwrap();
    // The last draw's pipeline, topology, call, and whether it is rewritten on the GPU and given
    // the host's rectangle indices.
    type Last = (usize, Topology, Option<(u32, u32, u32, u32)>, (bool, bool));
    let last = || -> Last {
        with_list(list, |_, l| match l.list.cmds.last() {
            Some(Cmd::Draw { pso, topology, call, rects, vertex, .. }) => {
                let call = match *call {
                    DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance } => {
                        Some((vertex_count, instance_count, first_vertex, first_instance))
                    }
                    _ => None,
                };
                let indices = vertex.iter().any(|&(s, a)| s == RECT_INDEX_SLOT && rect_index_back(a).is_some());
                (Arc::as_ptr(pso) as usize, *topology, call, (rects.is_some(), indices))
            }
            _ => panic!("no draw recorded"),
        })
        .unwrap()
    };
    // A pipeline Metal is still compiling is put off: the draw is asked for again.
    let record = |f: &dyn Fn()| {
        for _ in 0..3000 {
            let n = cmds();
            f();
            if cmds() > n {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("never drawn: {:?}", with_title(|t| t.shaders.clone()));
    };
    glue::topology(list, 17);
    record(&|| glue::draw(list, 3, 1, 3, 0));
    let (rect, topology, call, rects) = last();
    assert_eq!((topology, call, rects), (Topology::TriangleStrip, Some((4, 1, 0, 1)), (false, true)));
    glue::topology(list, 4);
    record(&|| glue::draw(list, 3, 1, 3, 0));
    let (plain, topology, call, rects) = last();
    assert_eq!((topology, call, rects), (Topology::Triangles, Some((3, 1, 3, 0)), (false, false)));
    assert_ne!(rect, plain, "a pipeline of its own for rectangle lists");
    glue::topology(list, 17);
    let n = cmds();
    glue::draw_indexed(list, 3, 1, 0, 0, 0);
    assert_eq!(cmds(), n, "a direct indexed rectangle list is dropped");
    record(&|| {
        glue::execute_indirect(list, crate::signature::Command::Draw, 16, 1, va(0x20000), None);
    });
    let (indirect, topology, _, rects) = last();
    assert_eq!((indirect, topology, rects), (rect, Topology::TriangleStrip, (true, true)));
}
