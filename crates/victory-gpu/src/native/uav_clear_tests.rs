//! `ClearUnorderedAccessView*` on Metal: texture views (a mip, slices, rectangles, the format the
//! value is written in) and buffer ranges are cleared on the GPU in order with the list's other
//! work. Each fails with `VICTORY_UAV_CLEARS=0`, where the clears do nothing.
use super::{Host, Pool, host, run};
use crate::native::list::NativeList;
use crate::native::uav_clear::texture_value;
use std::sync::Arc;
use victory_backend::resources::*;
use victory_metal::metal::Metal;

type Tex = Arc<<Metal as ResourceBackend>::Texture>;

fn texture(h: &Host, desc: TextureDesc) -> Tex {
    h.texture(&desc).unwrap()
}

fn view(h: &Host, t: &Tex, format: Format, mip: usize, slices: (usize, usize)) -> Tex {
    Arc::new(h.backend.create_texture_view(t, &ViewDesc { cube: false, format, mips: (mip, 1), slices }).unwrap())
}

fn read(h: &Host, t: &Tex, mip: usize, slice: usize, w: usize, h_: usize, texel: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h_ * texel];
    h.backend.read_texture(t, mip, slice, &mut out, w * texel, 0);
    out
}

/// A 16x16 RGBA8 texture that `tex_fill` writes through a UAV (texel (x, y) = (x, y, 64, 255)),
/// then a `...Uint` clear of it, in the same list: every texel holds the value's low 8 bits.
#[test]
fn a_uint_clear_after_a_compute_write_leaves_the_value() {
    let Some(h) = host() else { return };
    let dxil = include_bytes!("../../../victory-metal/tests/fixtures/tex_fill.dxil");
    let mut desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16);
    desc.unordered_access = true;
    let tex = texture(&h, desc);
    let key = 0x7AC0_0100;
    h.register_texture(key, &tex);
    let slots = vec![0u32; 8 * 8];
    let handle = slots.as_ptr() as u64;
    // DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_UAV_DIMENSION_TEXTURE2D, mip 0.
    let uav = [28u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &uav, handle);
    let heap = h.heap(HeapKind::Resource, handle, 8).unwrap();
    assert!(h.mirror(handle).unwrap());
    let pso = h.compute_pipeline(dxil, [8, 8, 1]).unwrap();
    let values = [0x1_0011, 0x22, 0x333, 0x44];
    let (format, value) = texture_value(Format::Rgba8Unorm, values, false).unwrap();
    assert_eq!(format, Format::Rgba8Uint);
    for clear in [false, true] {
        let mut l = NativeList::default();
        l.set_heaps(Some(&heap), None);
        l.set_compute_pipeline(&pso);
        l.set_compute_root_table(0, &heap, 0);
        l.dispatch(2, 2, 1).unwrap();
        if clear {
            l.clear_unordered_texture(&view(&h, &tex, format, 0, (0, 1)), value, &[]);
        }
        run(&h, &[&l]);
        let texels = read(&h, &tex, 0, 0, 16, 16, 4);
        if clear {
            assert!(texels.chunks(4).all(|t| t == [0x11, 0x22, 0x33, 0x44]), "{:?}", &texels[..16]);
        } else {
            assert_eq!(&texels[4 * 17..4 * 18], [1, 1, 64, 255], "the dispatch wrote the texture");
        }
    }
    drop(slots);
}

/// A `...Float` clear of mip 1 of an RGBA16F texture writes that mip alone.
#[test]
fn a_float_clear_of_an_rgba16f_view_writes_its_mip() {
    let Some(h) = host() else { return };
    let mut desc = TextureDesc::d2(Format::Rgba16Float, 8, 8);
    (desc.mips, desc.unordered_access) = (2, true);
    let tex = texture(&h, desc);
    h.backend.upload_texture(&tex, 0, 0, &[0u8; 8 * 8 * 8], 64, 0);
    h.backend.upload_texture(&tex, 1, 0, &[0u8; 4 * 4 * 8], 32, 0);
    let (format, value) = texture_value(Format::Rgba16Float, [1.0f32, -2.0, 0.5, 0.0].map(f32::to_bits), true).unwrap();
    assert_eq!(value, ClearValue::Float([1.0, -2.0, 0.5, 0.0]));
    let mut l = NativeList::default();
    l.clear_unordered_texture(&view(&h, &tex, format, 1, (0, 1)), value, &[]);
    run(&h, &[&l]);
    let half = |b: &[u8]| -> Vec<u16> { b.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    let mip1 = half(&read(&h, &tex, 1, 0, 4, 4, 8));
    assert!(mip1.chunks(4).all(|t| t == [0x3C00, 0xC000, 0x3800, 0]), "{:?}", &mip1[..8]);
    assert!(read(&h, &tex, 0, 0, 8, 8, 8).iter().all(|&b| b == 0), "mip 0 is not the view's");
}

/// A clear with rectangles writes only the texels inside them (exclusive right and bottom), and
/// a slice range of an array view only those slices.
#[test]
fn a_rectangle_clear_writes_inside_its_rectangles_and_slices() {
    let Some(h) = host() else { return };
    let mut desc = TextureDesc::d2(Format::R32Uint, 8, 8);
    (desc.dim, desc.depth_or_layers, desc.unordered_access) = (TexDim::D2Array, 3, true);
    let tex = texture(&h, desc);
    for s in 0..3 {
        h.backend.upload_texture(&tex, 0, s, &[0u8; 8 * 8 * 4], 32, 0);
    }
    let rects = [ClearRect { left: 1, top: 2, right: 4, bottom: 3 }, ClearRect { left: 6, top: 6, right: 20, bottom: 20 }];
    let mut l = NativeList::default();
    l.clear_unordered_texture(&view(&h, &tex, Format::R32Uint, 0, (1, 2)), ClearValue::Uint([7, 0, 0, 0]), &rects);
    run(&h, &[&l]);
    let inside = |x: i32, y: i32| rects.iter().any(|r| x >= r.left && x < r.right && y >= r.top && y < r.bottom);
    for s in 0..3 {
        let texels: Vec<u32> = read(&h, &tex, 0, s, 8, 8, 4).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        for (i, &t) in texels.iter().enumerate() {
            let want = if s > 0 && inside(i as i32 % 8, i as i32 / 8) { 7 } else { 0 };
            assert_eq!(t, want, "slice {s} texel {i}");
        }
    }
}

/// A buffer view's range takes the element's dwords repeated (a kernel), or a byte fill when the
/// element is one byte repeated; the bytes around it keep theirs.
#[test]
fn a_buffer_view_clear_writes_its_range() {
    let Some(h) = host() else { return };
    let pool = Pool::new(&h, 1);
    pool.write(0, &[0xAAAA_AAAAu32; 64]);
    let mut l = NativeList::default();
    // R32G32_UINT elements 2 to 9 (bytes 16 to 80), then a raw range of zeros (bytes 128 to 192).
    l.clear_unordered_buffer(pool.va(16), 64, [0x1234_5678, 0x9ABC_DEF0, 0, 0], 2);
    l.clear_unordered_buffer(pool.va(128), 64, [0; 4], 1);
    run(&h, &[&l]);
    let words: Vec<u32> = pool.read(0, 64);
    for (i, &w) in words.iter().enumerate() {
        let want = match i {
            4..20 if i % 2 == 0 => 0x1234_5678,
            4..20 => 0x9ABC_DEF0,
            32..48 => 0,
            _ => 0xAAAA_AAAA,
        };
        assert_eq!(w, want, "dword {i}");
    }
}
