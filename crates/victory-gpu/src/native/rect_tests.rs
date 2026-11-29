//! Indirect rectangle-list draws (topology 17, `ExecuteIndirect`) on Metal: the title's records are
//! rewritten on the GPU into the host's four-vertex instances, so each must cover exactly the
//! pixels the direct rectangle-list draw of the same vertices covers.
use super::scaled_vertex_tests::{translate, vertex};
use super::{Pool, fixture_affine, host};
use crate::native::{
    list::NativeList,
    state,
    title::{Pipe, Title},
};
use std::sync::Arc;
use victory_backend::resources::{Format, GraphicsBackend, ResourceBackend, TextureDesc, Topology};
use victory_metal::metal::Metal;
use victory_shader::native::HwStage;

const SIDE: usize = 16;
const STRIDE: usize = 32;
const VERTICES: usize = 0;
const GATHERED: usize = 1024;
const INDICES: usize = 2048;
const RECORDS: usize = 4096;
const COUNT: usize = 4608;
const STAGED: usize = 8192;
const CLEAR: f32 = -999.0;

/// Three corners (right angle first) of rectangle `k`, in clip space, on pixel edges.
fn corners(k: usize) -> [[f32; 2]; 3] {
    let [x0, y0, x1, y1] = [[-1.0, -1.0, -0.5, -0.25], [0.0, 0.0, 0.5, 1.0], [-0.75, 0.5, 0.75, 0.75]][k % 3];
    let shift = (k / 3) as f32 * 0.125;
    [[x0 + shift, y0], [x1 + shift, y0], [x0 + shift, y1]]
}

/// One vertex: float4 position, float4 data (the rectangle's number, then constants).
fn write_vertex(pool: &Pool, at: usize, xy: [f32; 2], k: usize) {
    pool.write(at, &[xy[0], xy[1], 0.0, 1.0, k as f32 + 1.0, 2.0, 3.0, 4.0]);
}

/// Rectangles `0..n` as three vertices each, from vertex `first`.
fn write_rects(pool: &Pool, first: usize, n: usize) {
    for k in 0..n {
        for (c, xy) in corners(k).into_iter().enumerate() {
            write_vertex(pool, VERTICES + (first + 3 * k + c) * STRIDE, xy, k);
        }
    }
}

struct Rects {
    t: Title<Metal>,
    pool: Pool,
    color: Arc<<Metal as ResourceBackend>::Texture>,
    pso: Arc<<Metal as GraphicsBackend>::RenderPipeline>,
    binding: Option<Arc<crate::native::list::Binding>>,
}

impl Rects {
    fn new() -> Option<Rects> {
        let h = host()?;
        let pool = Pool::new(&h, 1);
        let memory = h.memory();
        let mut t = Title::new(h.backend, memory);
        // Flat attr0.xyzw to mrt0.
        let ps = translate(
            HwStage::Ps,
            &[0xBEFC_0300, 0xC806_0002, 0xC80A_0102, 0xC80E_0202, 0xC812_0302, 0xF800_180F, 0x0403_0201, 0xBF81_0000],
            false,
        );
        let vs = vertex(77, 4, true);
        let reads = state::vertex_inputs(&vs.dxil).unwrap();
        let g = state::Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![STRIDE as u32], &reads, true);
        let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &g, "rectangle list") else {
            panic!("{:?}", t.shaders);
        };
        let mut desc = TextureDesc::d2(Format::Rgba32Float, SIDE, SIDE);
        desc.render_target = true;
        let color = t.host.texture(&desc).unwrap();
        Some(Rects { t, pool, color, pso, binding })
    }

    /// A list that clears the target and binds the rectangle pipeline and the vertices at `at`.
    fn list(&self, at: usize) -> NativeList<Metal> {
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&self.color), None);
        l.clear_render_target(&self.color, [CLEAR; 4]);
        l.set_graphics_pipeline(&self.pso, Topology::TriangleStrip);
        l.set_graphics_binding(self.binding.clone());
        l.set_vertex_buffer(0, self.pool.va(at));
        l
    }

    /// Runs `l` and reads the target back (each pixel the first data float, `CLEAR` where nothing
    /// was drawn).
    fn run(&self, l: &NativeList<Metal>) -> Vec<f32> {
        super::run(&self.t.host, &[l]);
        let mut pixels = vec![0u8; SIDE * SIDE * 16];
        self.t.host.backend.read_texture(&self.color, 0, 0, &mut pixels, SIDE * 16, 0);
        pixels.as_chunks::<16>().0.iter().map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]])).collect()
    }

    /// The pixels of the direct rectangle-list draw of `vertices` vertices from `first`.
    fn direct(&self, vertices: u32, first: u32) -> Vec<f32> {
        let mut l = self.list(VERTICES);
        l.draw_rects(vertices, 1, first, false).unwrap();
        self.run(&l)
    }
}

/// Pixels drawn (not `CLEAR`).
fn covered(pixels: &[f32]) -> usize {
    pixels.iter().filter(|&&p| p != CLEAR).count()
}

/// An indirect record of one and of several rectangles, from vertex 0 and from a later rectangle,
/// draws exactly the pixels of the direct draw of the same counts.
#[test]
fn an_indirect_rectangle_list_covers_the_pixels_of_the_direct_draw() {
    let Some(r) = Rects::new() else { return };
    write_rects(&r.pool, 0, 6);
    for (vertices, first) in [(3u32, 0u32), (9, 0), (12, 3), (18, 0)] {
        let want = r.direct(vertices, first);
        assert!(covered(&want) > 0, "the direct draw of {vertices} from {first} drew nothing");
        r.pool.write(RECORDS, &[vertices, 1, first, 0]);
        let mut l = r.list(VERTICES);
        l.draw_rects_indirect(r.pool.va(RECORDS), false, None, &[STRIDE as u32], false).unwrap();
        assert_eq!(r.run(&l), want, "{vertices} vertices from {first}");
    }
}

/// An indexed record has its vertices gathered through the index buffer (16- and 32-bit, a base
/// vertex, a start index): it draws the pixels of the direct draw of the vertices it names.
#[test]
fn an_indexed_indirect_rectangle_list_draws_the_vertices_its_indices_name() {
    let Some(r) = Rects::new() else { return };
    write_rects(&r.pool, 0, 4);
    let want = r.direct(12, 0);
    // The same twelve vertices, reversed, after two unused ones; index i names vertex 11 - i.
    let base = 2;
    for v in 0..12 {
        let src: Vec<f32> = r.pool.read(VERTICES + v * STRIDE, 8);
        r.pool.write(GATHERED + (base + 11 - v) * STRIDE, &src);
    }
    for wide in [false, true] {
        let start = 5u32;
        let indices: Vec<u32> = (0..12).map(|i| 11 - i).collect();
        if wide {
            r.pool.write(INDICES + 4 * start as usize, &indices);
        } else {
            let narrow: Vec<u16> = indices.iter().map(|&i| i as u16).collect();
            r.pool.write(INDICES + 2 * start as usize, &narrow);
        }
        r.pool.write(RECORDS, &[12u32, 1, start, base as u32, 0]);
        let mut l = r.list(GATHERED);
        let width = if wide { 4 } else { 2 };
        l.set_index_buffer_view(r.pool.va(INDICES), (start + 12) * width, wide);
        l.draw_rects_indirect(r.pool.va(RECORDS), true, None, &[STRIDE as u32], false).unwrap();
        assert_eq!(r.run(&l), want, "wide={wide}");
    }
}

/// A record written by a compute dispatch earlier in the same list (as a culling pass would) is the
/// one drawn: the record in memory before the list draws nothing.
#[test]
fn an_indirect_rectangle_list_reads_a_record_a_dispatch_wrote() {
    let Some(r) = Rects::new() else { return };
    write_rects(&r.pool, 0, 3);
    let want = r.direct(9, 0);
    let mut staged = [0u32; 64];
    staged[..4].copy_from_slice(&[9, 1, 0, 0]);
    r.pool.write(STAGED, &staged);
    r.pool.write(RECORDS, &[0u32; 64]);
    let pso = r.t.host.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();
    let mut l = r.list(VERTICES);
    // dst[i] = src[i] * 1 + 0, 64 words.
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[1, 0]);
    l.set_compute_root_view(1, r.pool.va(STAGED));
    l.set_compute_root_view(2, r.pool.va(RECORDS));
    l.dispatch(1, 1, 1).unwrap();
    l.draw_rects_indirect(r.pool.va(RECORDS), false, None, &[STRIDE as u32], false).unwrap();
    let got = r.run(&l);
    assert_eq!(r.pool.read::<u32>(RECORDS, 4), [9, 1, 0, 0], "the dispatch wrote the record");
    assert_eq!(got, want);
}

/// With a count buffer only the records below the count draw (indexed or not); the others, and
/// records of no vertices or no instances, draw nothing, while a later record still draws.
#[test]
fn a_counted_indirect_rectangle_list_draws_only_the_records_below_the_count() {
    let Some(r) = Rects::new() else { return };
    write_rects(&r.pool, 0, 3);
    let one = |k: u32| [3u32, 1, 3 * k, 0];
    // Records 0 and 1 run (rectangles 0 and 1); record 2 (rectangle 2) is past the count.
    let mut records: Vec<u32> = (0..3).flat_map(one).collect();
    r.pool.write(RECORDS, &records);
    r.pool.write(COUNT, &[2u32]);
    let want = r.direct(6, 0);
    let mut l = r.list(VERTICES);
    for i in 0..3 {
        l.draw_rects_indirect(r.pool.va(RECORDS + 16 * i as usize), false, Some((r.pool.va(COUNT), i)), &[STRIDE as u32], false)
            .unwrap();
    }
    assert_eq!(r.run(&l), want, "count 2");

    // No vertices, two vertices (no whole rectangle), no instances: nothing; then rectangle 2.
    records = [[0u32, 1, 0, 0], [2, 1, 0, 0], [3, 0, 0, 0], one(2)].concat();
    r.pool.write(RECORDS, &records);
    r.pool.write(COUNT, &[4u32]);
    let mut l = r.list(VERTICES);
    for i in 0..4 {
        l.draw_rects_indirect(r.pool.va(RECORDS + 16 * i as usize), false, Some((r.pool.va(COUNT), i)), &[STRIDE as u32], false)
            .unwrap();
    }
    let got = r.run(&l);
    let mut want = r.direct(3, 6);
    assert!(covered(&want) > 0);
    assert_eq!(got, want, "zero records draw nothing");

    // An indexed record past a count of 0 draws nothing; one below a count of 1 draws.
    r.pool.write(INDICES, &[0u16, 1, 2]);
    r.pool.write(RECORDS, &[3u32, 1, 0, 0, 0]);
    for (count, draws) in [(0u32, false), (1, true)] {
        r.pool.write(COUNT, &[count]);
        let mut l = r.list(VERTICES);
        l.set_index_buffer_view(r.pool.va(INDICES), 6, false);
        l.draw_rects_indirect(r.pool.va(RECORDS), true, Some((r.pool.va(COUNT), 0)), &[STRIDE as u32], false).unwrap();
        want = if draws { r.direct(3, 0) } else { vec![CLEAR; SIDE * SIDE] };
        assert_eq!(r.run(&l), want, "indexed, count {count}");
    }
}
