//! Indirect records bounded on the GPU before Metal reads them (`victory_metal::indirect`): an
//! unwritten record (`0xffffffff`) runs empty instead of hanging the GPU, a record above the ceiling
//! is cut to it, a normal record runs as it is, and the GPU counts what it cut.
//!
//! No test executes an unbounded `0xffffffff` record: each checks first that sanitizing is on, so a
//! build without it (or `VICTORY_INDIRECT_SANITIZE=0`) fails before it could hang a shared GPU. The
//! cases that show the bound working on executed work use a low ceiling and small records instead.
use super::mesh_tests::{RED, TRIANGLE, list_into, pixels, translate};
use super::scaled_vertex_tests::vertex;
use super::{N, Pool, fixture_affine, host, run};
use crate::native::list::NativeList;
use crate::native::state::{self, Graphics};
use crate::native::title::{Pipe, Title};
use victory_backend::resources::{Format, ResourceBackend, TextureDesc, Topology};
use victory_metal::indirect::{AXIS, CEILING, IndirectCounts, Kind};
use victory_metal::metal::Metal;
use victory_shader::native::HwStage;

const GARBAGE: u32 = 0xffff_ffff;

/// Refuses to go on unless the backend bounds indirect records (so nothing below can run a grid of
/// four billion groups).
fn sanitizing(m: &Metal) {
    assert!(m.indirect_sanitizing(), "indirect records are not sanitized: not running unbounded records");
}

fn since(m: &Metal, before: IndirectCounts) -> (u32, u32) {
    let now = m.indirect_sanitized();
    (now.cut - before.cut, now.emptied - before.emptied)
}

/// The kernel itself, record by record: normal records unchanged bit for bit, unwritten ones
/// empty, those above the ceiling cut (dispatches) or empty (mesh dispatches), and the counters.
#[test]
fn the_sanitizer_bounds_each_kind_of_record() {
    let Some(h) = host() else { return };
    let m = &h.backend;
    sanitizing(m);
    assert_eq!(m.indirect_ceiling(), CEILING);
    assert!(u64::from(AXIS) * u64::from(AXIS) > u64::from(m.mesh_grid_limit()));
    let cases: &[(Kind, [u32; 5], [u32; 5], &str)] = &[
        // Unchanged, every word (base vertex -2 as its bits).
        (Kind::Draw, [3, 2, 5, 7, 0], [3, 2, 5, 7, 0], "draw"),
        (Kind::Indexed, [6, 2, 1, (-2i32) as u32, 3], [6, 2, 1, (-2i32) as u32, 3], "indexed draw"),
        (Kind::Dispatch, [7, 4, 2, 0, 0], [7, 4, 2, 0, 0], "dispatch"),
        (Kind::Dispatch, [CEILING, 1, 1, 0, 0], [CEILING, 1, 1, 0, 0], "dispatch at the ceiling"),
        (Kind::Mesh, [100, 1, 1, 0, 0], [100, 1, 1, 0, 0], "mesh"),
        // The title's widest tile list (cool_fox's measurement at 2560x1440).
        (Kind::Dispatch, [67_440, 1, 1, 0, 0], [67_440, 1, 1, 0, 0], "a tile list of 67,440 groups"),
        (Kind::Mesh, [AXIS, 1, 1, 0, 0], [AXIS, 1, 1, 0, 0], "mesh at the axis bound"),
        (Kind::Mesh, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], "empty mesh"),
        // Unwritten: empty, the rest of a draw's record kept.
        (Kind::Draw, [GARBAGE, GARBAGE, 9, 4, 0], [0, 0, 9, 4, 0], "unwritten draw"),
        (Kind::Indexed, [GARBAGE, 1, 2, 3, 4], [0, 0, 2, 3, 4], "unwritten indexed draw"),
        (Kind::Dispatch, [GARBAGE, 1, 1, 0, 0], [0; 5], "unwritten dispatch"),
        (Kind::Dispatch, [1, GARBAGE, GARBAGE, 0, 0], [0; 5], "unwritten dispatch, y and z"),
        (Kind::Mesh, [GARBAGE, 1, 1, 0, 0], [0; 5], "unwritten mesh"),
        (Kind::Mesh, [GARBAGE; 5], [0; 5], "unwritten mesh, every word"),
        // Above the bounds.
        (Kind::Draw, [4, (1 << 24) + 1, 0, 0, 0], [4, 1 << 24, 0, 0, 0], "draw of too many instances"),
        (Kind::Dispatch, [CEILING + 1, 1, 1, 0, 0], [0; 5], "dispatch just above the ceiling"),
        (Kind::Dispatch, [2, 3, AXIS + 1, 0, 0], [2, 3, AXIS, 0, 0], "dispatch just above, z"),
        (Kind::Dispatch, [4096, 4096, 1, 0, 0], [0; 5], "dispatch of over 2^20 groups"),
        (Kind::Mesh, [AXIS + 1, 1, 1, 0, 0], [0; 5], "mesh just above the axis bound"),
        // 65,535^2 groups: above every device's mesh-grid limit.
        (Kind::Mesh, [AXIS, AXIS, 1, 0, 0], [0; 5], "mesh grid over the limit"),
    ];
    let before = m.indirect_sanitized();
    let records: Vec<_> = cases.iter().map(|c| (c.0, c.1)).collect();
    let got = m.sanitize_records(&records).unwrap();
    for (c, g) in cases.iter().zip(&got) {
        let words = match c.0 {
            Kind::Draw => 4,
            Kind::Indexed => 5,
            _ => 3,
        };
        assert_eq!(g[..words], c.2[..words], "{}", c.3);
    }
    // Cut: too many instances, a dispatch above the bound in z. Empty: the six unwritten, the
    // dispatch of over 2^20 groups, the one above the ceiling in x, the mesh above the axis bound
    // and the mesh grid over the limit (not the empty mesh record, which ran nothing already).
    assert_eq!(since(m, before), (2, 10));

    // A lower ceiling, for experiments (`VICTORY_INDIRECT_CEILING`).
    m.set_indirect_sanitizing(true, 1000);
    let got = m
        .sanitize_records(&[
            (Kind::Dispatch, [1001, 1, 1, 0, 0]),
            (Kind::Mesh, [1001, 1, 1, 0, 0]),
            (Kind::Mesh, [1000, 1, 1, 0, 0]),
        ])
        .unwrap();
    assert_eq!(got.iter().map(|g| g[..3].to_vec()).collect::<Vec<_>>(), [vec![1000, 1, 1], vec![0, 0, 0], vec![1000, 1, 1]]);
}

type Pso = std::sync::Arc<<Metal as victory_backend::resources::GraphicsBackend>::RenderPipeline>;

/// A mesh pipeline of the triangle program and a red pixel program, with its title.
fn mesh() -> Option<(Title<Metal>, Pso, Option<std::sync::Arc<crate::native::list::Binding>>)> {
    let (ms, ps) = (translate(HwStage::Vs, TRIANGLE), translate(HwStage::Ps, RED));
    let mut t = super::addr_tests::title()?;
    let state = Graphics::guess_base().for_draw(vec![Format::Rgba8Unorm], None, vec![], &[], false);
    let Pipe::Render(pso, binding) = t.render_pipe(&ms, Some(&ps), &state, "mesh") else {
        panic!("{:?}", t.shaders);
    };
    Some((t, pso, binding))
}

const LIT: [u8; 4] = [255, 128, 128, 255];

/// An indirect mesh dispatch whose record was never written (`0xffffffff` groups) runs empty: the
/// command buffer completes, nothing is drawn, the GPU counts it, and the queue still runs the
/// next list. A normal record draws exactly what the direct dispatch of its counts draws.
#[test]
fn an_unwritten_indirect_mesh_dispatch_runs_empty() {
    let Some((t, pso, binding)) = mesh() else { return };
    sanitizing(&t.host.backend);
    let pool = Pool::new(&t.host, 1);
    let before = t.host.backend.indirect_sanitized();
    pool.write(0, &[GARBAGE, 1, 1]);
    let (color, mut list) = list_into(&t, &pso, binding.clone());
    list.dispatch_mesh_indirect(pool.va(0), None).unwrap();
    super::run(&t.host, &[&list]);
    assert!(pixels(&t, &color).iter().all(|p| *p == [0; 4]), "{:?}", pixels(&t, &color));
    assert_eq!(since(&t.host.backend, before), (0, 1));

    let (color, mut list) = list_into(&t, &pso, binding.clone());
    list.dispatch_mesh(1, 1, 1).unwrap();
    super::run(&t.host, &[&list]);
    let want = pixels(&t, &color);
    assert!(want.iter().all(|p| *p == LIT));
    pool.write(0, &[1u32, 1, 1]);
    let (color, mut list) = list_into(&t, &pso, binding);
    list.dispatch_mesh_indirect(pool.va(0), None).unwrap();
    super::run(&t.host, &[&list]);
    assert_eq!(pixels(&t, &color), want, "a normal record draws as the direct dispatch");
    assert_eq!(pool.read::<u32>(0, 3), [1, 1, 1], "the title's record is left as it was");
    assert_eq!(since(&t.host.backend, before), (0, 1));
}

/// With a low ceiling a small mesh record above it runs empty on the GPU (without sanitizing it
/// would draw): the bound applies to executed work, not only to the kernel's output.
#[test]
fn a_mesh_dispatch_above_the_ceiling_runs_empty() {
    let Some((t, pso, binding)) = mesh() else { return };
    let pool = Pool::new(&t.host, 1);
    pool.write(0, &[2u32, 1, 1, 1, 1, 1]);
    t.host.backend.set_indirect_sanitizing(true, 1);
    for (at, want) in [(0, [0; 4]), (12, LIT)] {
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        list.dispatch_mesh_indirect(pool.va(at), None).unwrap();
        super::run(&t.host, &[&list]);
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "record at {at}: {:?}", pixels(&t, &color));
    }
}

/// A record written by a compute dispatch earlier in the same list (a culling pass) is sanitized
/// after that write: written as `0xffffffff` over a record that would draw, it runs empty; written
/// as one group over an unwritten record, it draws. Counted, it is also gated by its count.
#[test]
fn a_mesh_record_a_dispatch_wrote_is_sanitized_after_the_write() {
    let Some((t, pso, binding)) = mesh() else { return };
    sanitizing(&t.host.backend);
    let pool = Pool::new(&t.host, 1);
    let (staged, record, count) = (0, 1024, 2048);
    let cull = t.host.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();
    pool.write(count, &[1u32]);
    for (written, before, counted, want) in [
        ([GARBAGE, 1, 1], [1u32, 1, 1], false, [0; 4]),
        ([1, 1, 1], [GARBAGE, 1, 1], false, LIT),
        ([1, 1, 1], [GARBAGE, 1, 1], true, LIT),
    ] {
        let mut words = [0u32; 64];
        words[..3].copy_from_slice(&written);
        pool.write(staged, &words);
        let mut rest = [0u32; 64];
        rest[..3].copy_from_slice(&before);
        pool.write(record, &rest);
        let (color, mut list) = list_into(&t, &pso, binding.clone());
        // record[i] = staged[i] * 1 + 0, 64 words.
        list.set_compute_pipeline(&cull);
        list.set_compute_root_constants(0, &[1, 0]);
        list.set_compute_root_view(1, pool.va(staged));
        list.set_compute_root_view(2, pool.va(record));
        list.dispatch(1, 1, 1).unwrap();
        list.dispatch_mesh_indirect(pool.va(record), counted.then(|| (pool.va(count), 0))).unwrap();
        super::run(&t.host, &[&list]);
        assert_eq!(pool.read::<u32>(record, 3), written, "the dispatch wrote the record");
        assert!(pixels(&t, &color).iter().all(|p| *p == want), "written {written:x?}: {:?}", pixels(&t, &color));
    }
}

/// An indirect compute dispatch of an unwritten record runs no group; a normal one runs exactly
/// its groups; one above a low ceiling runs the ceiling's; and a record a dispatch earlier in the
/// same pass wrote is sanitized after that write.
#[test]
fn indirect_dispatches_are_bounded_on_the_gpu() {
    let Some(h) = host() else { return };
    sanitizing(&h.backend);
    let pool = Pool::new(&h, 4);
    let (src, dst, record, staged) = (0, 16384, 32768, 33024);
    pool.write(src, &(0..N as u32).collect::<Vec<_>>());
    let pso = h.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();
    let affine = |l: &mut NativeList<Metal>| {
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[5, 7]);
        l.set_compute_root_view(1, pool.va(src));
        l.set_compute_root_view(2, pool.va(dst));
    };
    let ran = || pool.read::<u32>(dst, N).iter().enumerate().take_while(|&(i, v)| *v == i as u32 * 5 + 7).count();
    let before = h.backend.indirect_sanitized();
    for (groups, ceiling, want) in [([GARBAGE, 1, 1], CEILING, 0), ([8, 1, 1], CEILING, 512), ([8, 1, 1], 4, 256)] {
        h.backend.set_indirect_sanitizing(true, ceiling);
        pool.write(dst, &[0u32; N]);
        pool.write(record, &groups);
        let mut l = NativeList::default();
        affine(&mut l);
        l.dispatch_indirect(pool.va(record)).unwrap();
        run(&h, &[&l]);
        assert_eq!(ran(), want, "{groups:x?} under a ceiling of {ceiling}");
        assert!(pool.read::<u32>(dst + 4 * want, N - want).iter().all(|&v| v == 0), "only {want} values");
    }
    assert_eq!(since(&h.backend, before), (1, 1));

    // The record is written by a dispatch of the same pass, just before.
    h.backend.set_indirect_sanitizing(true, CEILING);
    for (written, want) in [([GARBAGE, 1, 1], 0), ([4, 1, 1], 256)] {
        pool.write(dst, &[0u32; N]);
        let mut words = [0u32; 64];
        words[..3].copy_from_slice(&written);
        pool.write(staged, &words);
        pool.write(record, &[2u32, 1, 1]);
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[1, 0]);
        l.set_compute_root_view(1, pool.va(staged));
        l.set_compute_root_view(2, pool.va(record));
        l.dispatch(1, 1, 1).unwrap();
        affine(&mut l);
        l.dispatch_indirect(pool.va(record)).unwrap();
        run(&h, &[&l]);
        assert_eq!(pool.read::<u32>(record, 3), written);
        assert_eq!(ran(), want, "written {written:x?}");
    }
}

const SIDE: usize = 16;
const STRIDE: usize = 32;

/// An indirect draw of an unwritten record (`0xffffffff` vertices and instances) draws nothing and
/// its command buffer completes; a normal record draws the pixels of the direct draw.
#[test]
fn an_unwritten_indirect_draw_runs_empty() {
    let Some(h) = host() else { return };
    sanitizing(&h.backend);
    let pool = Pool::new(&h, 1);
    let memory = h.memory();
    let mut t = Title::new(h.backend, memory);
    // Flat attr0.xyzw to mrt0.
    let ps = super::scaled_vertex_tests::translate(
        HwStage::Ps,
        &[0xBEFC_0300, 0xC806_0002, 0xC80A_0102, 0xC80E_0202, 0xC812_0302, 0xF800_180F, 0x0403_0201, 0xBF81_0000],
        false,
    );
    let vs = vertex(77, 4, false);
    let reads = state::vertex_inputs(&vs.dxil).unwrap();
    let g = Graphics::guess_base().for_draw(vec![Format::Rgba32Float], None, vec![STRIDE as u32], &reads, false);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &g, "triangles") else {
        panic!("{:?}", t.shaders);
    };
    let mut desc = TextureDesc::d2(Format::Rgba32Float, SIDE, SIDE);
    desc.render_target = true;
    let color = t.host.texture(&desc).unwrap();
    for (v, xy) in [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0]].into_iter().enumerate() {
        pool.write(v * STRIDE, &[xy[0], xy[1], 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }
    let draw = |f: &dyn Fn(&mut NativeList<Metal>)| {
        let mut l = NativeList::default();
        l.set_render_targets(std::slice::from_ref(&color), None);
        l.clear_render_target(&color, [-1.0; 4]);
        l.set_graphics_pipeline(&pso, Topology::Triangles);
        l.set_graphics_binding(binding.clone());
        l.set_vertex_buffer(0, pool.va(0));
        f(&mut l);
        run(&t.host, &[&l]);
        let mut pixels = vec![0u8; SIDE * SIDE * 16];
        t.host.backend.read_texture(&color, 0, 0, &mut pixels, SIDE * 16, 0);
        pixels
    };
    let cleared = draw(&|_| {});
    let want = draw(&|l| l.draw_instanced(3, 1, 0, 0).unwrap());
    assert_ne!(want, cleared, "the direct draw drew");
    let record = 1024;
    let before = t.host.backend.indirect_sanitized();
    pool.write(record, &[GARBAGE, GARBAGE, 0, 0]);
    assert_eq!(draw(&|l| l.draw_indirect(pool.va(record), false).unwrap()), cleared, "unwritten record");
    assert_eq!(since(&t.host.backend, before), (0, 1));
    pool.write(record, &[3u32, 1, 0, 0]);
    assert_eq!(draw(&|l| l.draw_indirect(pool.va(record), false).unwrap()), want, "normal record");
}
