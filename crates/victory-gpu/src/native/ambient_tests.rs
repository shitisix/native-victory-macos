//! The indirect light's estimate (`native::ambient`, `victory_metal::ambient`) on Metal: after a
//! dispatch of a pipeline that runs the title's resolve, the image at its table entry (1, 176) is
//! raised to the estimate made from the radiance a pipeline of the radiance program left at
//! (1, 16), with the depth at (0, 464). Our own fixture shader stands for the title's programs.
use super::{Host, host, run};
use crate::native::ambient::set_for_tests;
use crate::native::list::{ComputePso, NativeHeap, NativeList};
use std::sync::Arc;
use victory_backend::resources::*;
use victory_metal::ambient::{from_rgb9e5, rgb9e5};
use victory_metal::metal::Metal;

type Tex = Arc<<Metal as ResourceBackend>::Texture>;

const W: usize = 32;
const H: usize = 16;
const L: [f32; 3] = [0.375, 0.25, 0.125];

struct Scene {
    heap: Arc<NativeHeap<Metal>>,
    light: Tex,
    radiance: Tex,
    resolve: Arc<ComputePso<Metal>>,
    keep: Arc<ComputePso<Metal>>,
    _records: Vec<u32>,
}

/// Entry 0: what the fixture writes; entry 2 (1, 16): the radiance; entry 22 (1, 176): the light;
/// entry 58 (0, 464): the depth, a plane 10 m away.
fn scene(h: &Host, light: &[u32]) -> Scene {
    let records = vec![0u32; 8 * 64];
    let start = records.as_ptr() as u64;
    let heap = h.heap(HeapKind::Resource, start, 64).unwrap();
    let view = |key: usize, tex: &Tex, entry: u64, dxgi: u32, unordered: bool| {
        h.register_texture(key, tex);
        let slot = start + 32 * entry;
        let mut d = [0u32; 10];
        (d[0], d[1]) = (dxgi, 4);
        if unordered {
            // No description (D3D12's null one: mip 0 in the texture's format): with one, the
            // host would look for a depth twin through the key as a title object.
            crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), std::ptr::null(), slot);
        } else {
            d[5] = 1;
            crate::descriptor::create_srv(std::ptr::null(), key as _, &d, slot);
        }
        assert!(h.mirror(slot).unwrap());
    };
    let uav = |format, w, h_| {
        let mut d = TextureDesc::d2(format, w, h_);
        d.unordered_access = true;
        h.texture(&d).unwrap()
    };
    let target = uav(Format::Rgba8Unorm, 16, 16);
    view(0xA3B1_0000, &target, 0, 28, true);
    let radiance = uav(Format::Rgba16Float, 64, 36);
    let half = |v: f32| half_bits(v).to_le_bytes();
    let texel: Vec<u8> = [L[0], L[1], L[2], 1.0].iter().flat_map(|&v| half(v)).collect();
    h.backend.upload_texture(&radiance, 0, 0, &texel.repeat(64 * 36), 64 * 8, 0);
    view(0xA3B1_0002, &radiance, 2, 10, true);
    let light_tex = uav(Format::R32Uint, W, H);
    let bytes: Vec<u8> = light.iter().flat_map(|w| w.to_le_bytes()).collect();
    h.backend.upload_texture(&light_tex, 0, 0, &bytes, W * 4, 0);
    view(0xA3B1_0016, &light_tex, 22, 42, true);
    let depth = h.texture(&TextureDesc::d2(Format::R32Float, W, H)).unwrap();
    let plane: Vec<u8> = [0.01f32; W * H].iter().flat_map(|v| v.to_le_bytes()).collect();
    h.backend.upload_texture(&depth, 0, 0, &plane, W * 4, 0);
    view(0xA3B1_003A, &depth, 58, 41, false);
    let dxil = include_bytes!("../../../victory-metal/tests/fixtures/tex_fill.dxil");
    let pso = |role| {
        let p = h.compute_pipeline(dxil, [8, 8, 1]).unwrap();
        p.ambient.set(Some(role));
        p
    };
    Scene {
        heap,
        light: light_tex,
        radiance,
        resolve: pso(AmbientRole::Resolve),
        keep: pso(AmbientRole::Radiance),
        _records: records,
    }
}

fn half_bits(v: f32) -> u16 {
    // The test's values are exact in half precision: 2^-3 steps between 0.125 and 1.
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    ((exp as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// One list: the radiance program's dispatch (if `keep`), then the resolve's.
fn frame(h: &Host, s: &Scene, keep: bool) {
    let mut l = NativeList::default();
    l.set_heaps(Some(&s.heap), None);
    for pso in keep.then_some(&s.keep).into_iter().chain([&s.resolve]) {
        l.set_compute_pipeline(pso);
        l.set_compute_root_table(0, &s.heap, 0);
        l.set_compute_root_table(1, &s.heap, 0);
        l.dispatch(2, 2, 1).unwrap();
    }
    run(h, &[&l]);
}

fn light(h: &Host, s: &Scene) -> Vec<u32> {
    let mut out = vec![0u8; W * H * 4];
    h.backend.read_texture(&s.light, 0, 0, &mut out, W * 4, 0);
    out.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn near(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance * y.abs().max(0.01))
}

fn settings(level: f32, constant: f32) -> Option<AmbientSettings> {
    Some(AmbientSettings { level, constant, shade: [0.0, 0.6], air: 1.5, cube_hue: false, alpha: 0.0, reflect: 0.0 })
}

/// beloooo's constant: every texel of the resolve's light holds it (no creases on a plane).
#[test]
fn a_constant_fills_the_resolve_output() {
    let Some(h) = host() else { return };
    set_for_tests(settings(0.0, 0.5));
    let s = scene(&h, &[0; W * H]);
    frame(&h, &s, false);
    let want = rgb9e5([1.0f32 * 0.5, 0.98f32 * 0.5, 0.94f32 * 0.5]);
    let got = light(&h, &s);
    assert!(got.iter().all(|&w| w == want), "{:x?} want {want:x}", &got[..4]);
}

/// Radiance of one colour everywhere: the estimate is that colour at every texel the program left
/// black; a texel the program left brighter keeps its light up to 4 times the estimate's
/// luminance; a magenta texel of stale probe memory counts for nothing; a dimmer grey one stays.
#[test]
fn the_estimate_raises_black_and_bounds_stale_blocks() {
    let Some(h) = host() else { return };
    set_for_tests(settings(1.0, 0.0));
    h.backend.ambient_reset();
    let mut start = vec![0u32; W * H];
    let at = |x: usize, y: usize| y * W + x;
    start[at(5, 5)] = rgb9e5([100.0, 100.0, 100.0]);
    start[at(7, 3)] = rgb9e5([1.0, 0.0, 1.0]);
    start[at(10, 4)] = rgb9e5([0.5, 0.5, 0.5]);
    let s = scene(&h, &start);
    let before = h.backend.ambient_encoded();
    frame(&h, &s, true);
    let after = h.backend.ambient_encoded();
    assert_eq!((after[0] - before[0], after[1] - before[1]), (1, 1), "a radiance pass, then a resolve pass");
    let got: Vec<[f32; 3]> = light(&h, &s).into_iter().map(from_rgb9e5).collect();
    for (i, c) in got.iter().enumerate() {
        let want = match (i % W, i / W) {
            (5, 5) => {
                let luma = 0.2126 * L[0] + 0.7152 * L[1] + 0.0722 * L[2];
                [4.0 * luma; 3]
            }
            (10, 4) => [0.5; 3],
            _ => L,
        };
        assert!(near(*c, want, 0.01), "texel {} {}: {c:?}, want {want:?}", i % W, i / W);
    }
    let _ = &s.radiance;
}

/// `VICTORY_AMBIENT=0`: no pass runs and the resolve's output is the title's, bit for bit.
#[test]
fn with_the_switch_at_zero_the_frame_is_untouched() {
    let Some(h) = host() else { return };
    set_for_tests(crate::native::ambient::parse(Some("0"), None, None));
    let start: Vec<u32> = (0..(W * H) as u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let s = scene(&h, &start);
    let before = h.backend.ambient_encoded();
    frame(&h, &s, true);
    assert_eq!(h.backend.ambient_encoded(), before);
    assert_eq!(light(&h, &s), start);
}

/// The title's ambient map gives the estimate its hue: grey radiance under a warm map comes out
/// warm, with the luminance the grey estimate had; `VICTORY_AMBIENT_HUE=frame` keeps it grey.
#[test]
fn the_ambient_map_gives_the_estimate_its_hue() {
    let Some(h) = host() else { return };
    let grey = [0.25f32; 3];
    let warm = [1.0f32, 0.5, 0.25];
    let half = |v: [f32; 3]| -> Vec<u8> { v.iter().chain([1.0f32].iter()).flat_map(|&x| half_bits(x).to_le_bytes()).collect() };
    let uav = |format, w, h_| {
        let mut d = TextureDesc::d2(format, w, h_);
        d.unordered_access = true;
        h.texture(&d).unwrap()
    };
    let cube = uav(Format::Rgba16Float, 128, 128);
    h.backend.upload_texture(&cube, 0, 0, &half(warm).repeat(128 * 128), 128 * 8, 0);
    let radiance = uav(Format::Rgba16Float, 64, 36);
    h.backend.upload_texture(&radiance, 0, 0, &half(grey).repeat(64 * 36), 64 * 8, 0);
    let depth = h.texture(&TextureDesc::d2(Format::R32Float, W, H)).unwrap();
    let plane: Vec<u8> = [0.01f32; W * H].iter().flat_map(|v| v.to_le_bytes()).collect();
    h.backend.upload_texture(&depth, 0, 0, &plane, W * 4, 0);
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for cube_hue in [true, false] {
        h.backend.ambient_reset();
        let light = uav(Format::R32Uint, W, H);
        h.backend.upload_texture(&light, 0, 0, &[0u8; W * H * 4], W * 4, 0);
        let settings = AmbientSettings { level: 1.0, constant: 0.0, shade: [0.0, 0.6], air: 0.0, cube_hue, alpha: 0.0, reflect: 0.0 };
        let passes = [
            AmbientPass { role: AmbientRole::Cube, image: &*cube, depth: None, settings },
            AmbientPass { role: AmbientRole::Radiance, image: &*radiance, depth: None, settings },
            AmbientPass { role: AmbientRole::Resolve, image: &*light, depth: Some(&*depth), settings },
        ];
        h.backend.ambient_run(&passes).unwrap();
        let mut out = vec![0u8; W * H * 4];
        h.backend.read_texture(&light, 0, 0, &mut out, W * 4, 0);
        let c = from_rgb9e5(u32::from_le_bytes([out[0], out[1], out[2], out[3]]));
        let want = if cube_hue { warm.map(|v| v * luma(grey) / luma(warm)) } else { grey };
        assert!(near(c, want, 0.02), "cube_hue {cube_hue}: {c:?}, want {want:?}");
    }
}
