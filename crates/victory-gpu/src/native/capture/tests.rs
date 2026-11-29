//! The capture's layout read back as written, and a synthetic frame captured whole (Metal).

use super::pages::{PAGE, Pages, PagesRead, Phase};
use super::rec::*;
use super::wire::{self, Bytes, Wire, from_bytes, to_bytes};
use super::*;
use crate::native::memory::{PoolInfo, PoolObserver, PoolTable};
use victory_backend::resources::{ClearRect, DrawCall, DrawState, Format, RectList, TextureDesc, Topology, Viewport};

fn round_trip<T: Wire + PartialEq + std::fmt::Debug>(v: &T) {
    let bytes = to_bytes(v);
    let back: T = from_bytes(&bytes).unwrap_or_else(|e| panic!("{v:?}: {e}"));
    assert_eq!(&back, v);
    // Every prefix is refused, never read as something else.
    for n in 0..bytes.len() {
        assert!(from_bytes::<T>(&bytes[..n]).is_err(), "{v:?} read from {n} of {} bytes", bytes.len());
    }
}

fn tex(key: u64) -> TexRef {
    TexRef { key, view: Some(ViewDesc { cube: false, format: Format::Rgba8UnormSrgb, mips: (1, 2), slices: (0, usize::MAX) }), unknown: 0 }
}

/// One command of every kind, with every optional part present (and one draw without).
fn every_command() -> Vec<CmdRec> {
    let root = vec![Some(RootRec::Constants(vec![1, 2, 3])), None, Some(RootRec::View(0x1_0000_0040)), Some(RootRec::Table(0x2000_0000, 17))];
    vec![
        CmdRec::Dispatch {
            pipe: 3,
            root: root.clone(),
            heaps: (Some(0x2000_0000), Some(0x3000_0000)),
            groups: [4, 5, 6],
            threads: [u32::MAX; 3],
            indirect: Some(0x4000),
            count: Some((0x5000, 7)),
        },
        CmdRec::Copy { dst: 1, src: 2, len: 3 },
        CmdRec::Fill { dst: 4, len: 5, value: 0xab },
        CmdRec::CopyTexture {
            src: tex(0x10),
            src_mip: 1,
            src_slice: 2,
            src_origin: [3, 4, 5],
            size: [6, 7, 8],
            dst: TexRef { key: 0, view: None, unknown: 2 },
            dst_mip: 9,
            dst_slice: 10,
            dst_origin: [11, 12, 13],
        },
        CmdRec::CopyBufferToTexture { src: 1, len: 2, row_pitch: 3, slice_pitch: 4, size: [5, 6, 7], dst: tex(8), dst_mip: 9, dst_slice: 10, dst_origin: [11, 12, 13] },
        CmdRec::CopyTextureToBuffer { src: tex(1), src_mip: 2, src_slice: 3, src_origin: [4, 5, 6], size: [7, 8, 9], dst: 10, len: 11, row_pitch: 12, slice_pitch: 13 },
        CmdRec::Clear {
            color: Some((tex(1), [0.5, -1.0, f32::INFINITY, 0.0])),
            depth: Some((tex(2), Some(1.0), Some(3))),
            rects: Some(vec![ClearRect { left: -1, top: 2, right: 3, bottom: 4 }]),
        },
        CmdRec::Draw {
            pipe: 0,
            binding: true,
            topology: Topology::TriangleStrip,
            root: root.clone(),
            heaps: (Some(1), None),
            color: vec![tex(1), tex(2)],
            depth: Some(tex(3)),
            vertex: vec![(0, 0x100), (3, 0x200)],
            index: Some((0x300, true)),
            state: DrawState {
                viewport: Some(Viewport { x: 0.0, y: 1.0, width: 2.0, height: 3.0, min_depth: 0.0, max_depth: 1.0 }),
                scissor: Some([1, 2, 3, 4]),
                stencil_ref: 5,
                blend_factor: [0.1, 0.2, 0.3, 0.4],
            },
            call: DrawCall::Indexed { index_count: 1, instance_count: 2, first_index: 3, base_vertex: -4, first_instance: 5, wide: true },
            indirect: Some(0x600),
            count: Some((0x700, 1)),
            rects: Some(RectList { max_indices: 9, view_indices: 10, strides: [7; 32] }),
        },
        CmdRec::ClearTexture { texture: tex(4), value: victory_backend::resources::ClearValue::Uint([1, 2, 3, 4]), rects: Some(vec![ClearRect { left: 0, top: 1, right: 2, bottom: 3 }]) },
        CmdRec::ClearTexture { texture: tex(5), value: victory_backend::resources::ClearValue::Sint([-1, 0, 1, 2]), rects: None },
        CmdRec::ClearTexture { texture: tex(5), value: victory_backend::resources::ClearValue::Float([0.5; 4]), rects: None },
        CmdRec::ClearBuffer { dst: 0x1000, len: 64, pattern: [1, 2, 3, 4], words: 2 },
        CmdRec::Refused {
            pipe: 2,
            root: vec![Some(RootRec::Constants(vec![9])), None, Some(RootRec::Table(0x2000_0000, 3))],
            heaps: (Some(0x2000_0000), None),
            groups: [0; 3],
            indirect: Some(0x8000),
            count: Some((0x9000, 2)),
        },
        CmdRec::Draw {
            pipe: 1,
            binding: false,
            topology: Topology::Triangles,
            root: Vec::new(),
            heaps: (None, None),
            color: Vec::new(),
            depth: None,
            vertex: Vec::new(),
            index: None,
            state: DrawState::default(),
            call: DrawCall::Mesh { groups: [1, 2, 3] },
            indirect: None,
            count: None,
            rects: None,
        },
    ]
}

#[test]
fn every_command_kind_reads_back_as_written() {
    let all = every_command();
    let kinds: std::collections::BTreeSet<usize> = all.iter().map(CmdRec::kind).collect();
    assert_eq!(kinds, (0..CMD_KINDS).collect(), "a command kind without a sample here");
    for c in &all {
        round_trip(c);
    }
    round_trip(&DrawCall::Arrays { vertex_count: 1, instance_count: 2, first_vertex: 3, first_instance: 4 });
}

#[test]
fn every_format_and_event_reads_back_as_written() {
    for i in 0..=u8::MAX {
        let Ok(f) = from_bytes::<Format>(&[i]) else { continue };
        assert_eq!(wire::format_index(&f), i);
    }
    assert!(from_bytes::<Format>(&[200]).is_err());
    let pipe = PipeRec {
        title: 0x1234,
        variant: Variant::Guess { under: Box::new(Variant::Console { color: vec![Format::Bgra8Unorm], depth: Some(Format::D32Float) }), key: "[16, 32]true".into() },
        kind: "render".into(),
        origin: Some("console".into()),
        stages: vec![StageRec { stage: "vertex".into(), hash: "0123456789abcdef".into(), blake3: [9; 32], size: 77 }],
        graphics: Some(Bytes(vec![1, 2, 3])),
        name: "vertex 0123456789abcdef".into(),
        threads: [64, 1, 1],
        memory: true,
    };
    round_trip(&pipe);
    let texture = TexRec {
        key: 1 << 63 | 5,
        origin: TexOrigin::Placed { address: 0x1000, desc: [3; 14] },
        format: 28,
        size: [64, 32, 1],
        flags: 1,
        mips: 1,
        memory: 0x1000,
        bytes: 8192,
        desc: Some(TextureDesc::d2(Format::Rgba8Unorm, 64, 32)),
        gpu: true,
        in_pool: true,
        uploads: 0,
    };
    let events = vec![
        Event::Execute { index: 1, queue: 2, lists: vec![every_command(), Vec::new()], signals: vec![(3, 4)], completed: true, gpu_ms: 1.5 },
        Event::Submit { queue: 2, segments: 3 },
        Event::Present { key: 9 },
        Event::Pools { added: vec![PoolRec { id: 1, len: 2 }], removed: vec![3] },
        Event::Mappings { added: vec![MapRec { at: 1, len: 2, pool: 3, offset: 4 }], removed: Vec::new() },
        Event::Heaps { added: vec![HeapRec { start: 1, kind: victory_backend::resources::HeapKind::Sampler, count: 2, in_pool: false }], removed: vec![4] },
        Event::Textures { added: vec![texture.clone(), TexRec { origin: TexOrigin::Object { desc: [1; 14], memory: 2 }, desc: None, ..texture.clone() }, TexRec { origin: TexOrigin::Summary, ..texture }], removed: vec![1] },
        Event::Resources { added: vec![(1, ResRec::Buffer(2, 3)), (4, ResRec::Texture)], removed: vec![5] },
        Event::Views {
            added: vec![
                (1, 1, ViewRec::Constant(0x100, 256)),
                (2, 1, ViewRec::Shader(5, Some([1; 10]))),
                (3, 2, ViewRec::Unordered(5, 6, None)),
                (4, 1, ViewRec::Sampler([2; 13])),
                (5, 1, ViewRec::ConsoleSampler([3; 27])),
                (6, 1, ViewRec::Placed(true, [4; 14], [5; 16])),
            ],
        },
        Event::Aliases { pairs: vec![(1, 2), (3, 2)] },
        Event::Digests { index: 3, textures: vec![(1, 0, 7), (1, 1, u128::MAX)] },
    ];
    for e in &events {
        round_trip(e);
    }
    let file = FrameFile {
        settings: "dir,w20".into(),
        trigger: "World(20)".into(),
        present: 5,
        world: true,
        seconds: 1.25,
        console: "series-s".into(),
        translator: "abc".into(),
        events,
        pipes: vec![pipe],
        records: vec![RecordRec { address: 1, kind: "mesh".into(), end: Some(Bytes(vec![0; 12])) }, RecordRec { address: 2, kind: "count".into(), end: None }],
        presented: 9,
        page: PAGE as u64,
    };
    let bytes = frame_bytes(&file);
    assert_eq!(read_frame(&bytes).unwrap(), file);
    let mut other = bytes.clone();
    other[8] ^= 1;
    assert!(read_frame(&other).is_err(), "another layout version is refused");
}

#[test]
fn every_view_kind_survives_the_record() {
    use crate::descriptor::View;
    for v in [
        View::Constant(1, 2),
        View::Shader(3, None),
        View::Unordered(4, 5, Some([6; 10])),
        View::Sampler([7; 13]),
        View::ConsoleSampler([8; 27]),
        View::Placed(false, [9; 14], [10; 16]),
    ] {
        let r = ViewRec::of(&v);
        round_trip(&r);
        assert_eq!(r.view(), v);
    }
}

#[test]
fn graphics_states_read_back_as_written() {
    use crate::native::state::Graphics;
    let guessed = Graphics::guess_base().for_draw(
        vec![Format::Rgba16Float, Format::Bgra8Unorm],
        Some(Format::D32Float),
        vec![16, 0, 32],
        &[("VBF0".into(), 2 << 16 | 4), ("VBU1".into(), 1 << 28 | 8)],
        true,
    );
    for g in [Graphics::default(), Graphics::guess_base(), guessed, Graphics::default().with_targets(vec![Format::R32Uint], None)] {
        let bytes = to_bytes(&g);
        assert_eq!(from_bytes::<Graphics>(&bytes).unwrap(), g);
        // The conservative mode (the last 4 bytes) came after the first captures: without it the
        // state reads as mode 0; every shorter prefix is refused.
        let older = from_bytes::<Graphics>(&bytes[..bytes.len() - 4]).expect("a state of an older capture");
        assert_eq!(to_bytes(&older)[..bytes.len() - 4], bytes[..bytes.len() - 4]);
        for n in 0..bytes.len() - 4 {
            assert!(from_bytes::<Graphics>(&bytes[..n]).is_err(), "read from {n} of {} bytes", bytes.len());
        }
    }
}

#[test]
fn settings_name_the_folder_and_the_trigger() {
    let s = Settings::parse("/x/y").unwrap();
    assert_eq!((s.dir.to_str(), s.trigger, s.all), (Some("/x/y"), Trigger::World(20), false));
    assert_eq!(Settings::parse("/x,f7").unwrap().trigger, Trigger::Frame(7));
    assert_eq!(Settings::parse("/x,w3,all").unwrap(), Settings { dir: "/x".into(), trigger: Trigger::World(3), all: true, text: "/x,w3,all".into() });
    assert_eq!(Settings::parse("/x, 90.5s").unwrap().trigger, Trigger::Seconds(90.5));
    assert!(Settings::parse("").is_none());
    assert!(Settings::parse("/x,soon").is_none());
    assert!(Settings::parse("/x,fz").is_none());
}

#[test]
fn bulk_records_read_back_packed_or_stored() {
    let mut bytes = wire::BULK_MAGIC.to_vec();
    wire::VERSION.put(&mut bytes);
    let zeros = vec![0u8; 100_000];
    let noise: Vec<u8> = (0..5000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    bytes.extend(bulk_record(REC_HEAP, b"head", &zeros));
    bytes.extend(bulk_record(REC_TEXTURE, b"", &noise));
    bytes.extend(bulk_record(REC_CONTAINER, b"x", &[]));
    assert!(bytes.len() < 20_000, "zeros are deflated");
    let read = read_bulk(&bytes).unwrap();
    assert_eq!(read.iter().map(|r| (r.kind, r.head.clone(), r.raw.clone())).collect::<Vec<_>>(), vec![
        (REC_HEAP, b"head".to_vec(), zeros),
        (REC_TEXTURE, Vec::new(), noise),
        (REC_CONTAINER, b"x".to_vec(), Vec::new()),
    ]);
    assert!(read_bulk(&bytes[..bytes.len() - 1]).is_err());
}

/// Memory of `pages` pages aligned as a pool's own mapping is (16 KiB), zeroed.
struct Aligned(*mut u8, std::alloc::Layout);

impl Aligned {
    fn new(pages: usize) -> Aligned {
        let layout = std::alloc::Layout::from_size_align(pages * PAGE, PAGE).unwrap();
        // SAFETY: a non-zero size.
        Aligned(unsafe { std::alloc::alloc_zeroed(layout) }, layout)
    }
    fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.1.size());
        // SAFETY: inside the allocation.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.0.add(at), bytes.len()) };
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { std::alloc::dealloc(self.0, self.1) };
    }
}

/// Scans the pool, returning every page record's pages by `(phase, offset)`.
/// A page a scan wrote: its phase, its offset in the pool, its bytes (`None`: zero).
type Written = (Phase, u64, Option<Vec<u8>>);

fn scanned(p: &mut Pages, table: &PoolTable, phase: Phase) -> (pages::Scan, Vec<Written>) {
    let out = std::sync::Mutex::new(Vec::new());
    let (scan, _) = p.scan(table, phase, 3, &|r: Vec<u8>| out.lock().unwrap().push(r));
    let mut pages = Vec::new();
    for r in out.into_inner().unwrap() {
        let mut bytes = wire::BULK_MAGIC.to_vec();
        wire::VERSION.put(&mut bytes);
        bytes.extend(r);
        for rec in read_bulk(&bytes).unwrap() {
            assert_eq!(rec.kind, REC_PAGES);
            let read = PagesRead::parse(&rec.head, &rec.raw).unwrap();
            assert_eq!(read.pool, 4);
            pages.extend(read.pages.into_iter().map(|(o, b)| (read.phase, o, b)));
        }
    }
    pages.sort_by_key(|p| p.1);
    (scan, pages)
}

#[test]
fn a_scan_keeps_the_pages_that_are_not_zero_and_then_only_those_that_change() {
    let mem = Aligned::new(130);
    let table = PoolTable::default();
    let info = PoolInfo { id: 4, base: mem.0 as usize, len: 130 * PAGE, memory_entry: None };
    table.pool_created(&info);
    mem.write(3 * PAGE + 5, &[1, 2, 3]);
    mem.write(129 * PAGE, &[9]);
    let mut p = Pages::default();
    let (scan, base) = scanned(&mut p, &table, Phase::Base);
    assert_eq!(base.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>(), vec![(Phase::Base, 3 * PAGE as u64), (Phase::Base, 129 * PAGE as u64)]);
    assert_eq!(&base[0].2.as_ref().unwrap()[5..8], &[1, 2, 3]);
    assert_eq!((scan.changed, scan.zeroed, scan.raw), (2, 0, 2 * PAGE as u64));
    // Nothing changed: nothing written.
    assert!(scanned(&mut p, &table, Phase::Pre(0)).1.is_empty());
    // A write, and a page made zero again.
    mem.write(64 * PAGE, &[7; 10]);
    mem.write(3 * PAGE + 5, &[0, 0, 0]);
    let (_, delta) = scanned(&mut p, &table, Phase::Post(0));
    assert_eq!(delta.len(), 2);
    assert_eq!((delta[0].0, delta[0].1, delta[0].2.is_none()), (Phase::Post(0), 3 * PAGE as u64, true));
    assert_eq!((delta[1].1, &delta[1].2.as_ref().unwrap()[..10]), (64 * PAGE as u64, &[7u8; 10][..]));
    // A pool gone is forgotten; one made again under the id starts from zero.
    table.pool_released(&info);
    assert!(scanned(&mut p, &table, Phase::End).1.is_empty());
    table.pool_created(&info);
    assert_eq!(scanned(&mut p, &table, Phase::End).1.len(), 2);
}

#[cfg(target_os = "macos")]
mod frame {
    //! A frame of our own work through a `Title` on Metal (the affine HLSL fixture of
    //! `victory-metal/tests`, our own data), captured and read back.

    use super::*;
    use crate::native::title::{Pipe, Title};
    use std::sync::Arc;
    use victory_metal::mem::Alias;
    use victory_metal::metal::Metal;

    fn affine() -> Option<Vec<u8>> {
        if !std::path::Path::new(victory_metal::msc::DEFAULT_DYLIB).exists() && std::env::var_os("VICTORY_MSC_DYLIB").is_none() {
            eprintln!("skipped: Metal Shader Converter not installed");
            return None;
        }
        Some(std::fs::read(format!("{}/../victory-metal/tests/affine.dxil", env!("CARGO_MANIFEST_DIR"))).unwrap())
    }

    /// A folder of this test's in the build's own target folder (not a temporary folder).
    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/capture-tests").join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn manifest(dir: &std::path::Path) -> std::collections::HashMap<String, String> {
        std::fs::read_to_string(dir.join("manifest.txt"))
            .unwrap()
            .lines()
            .filter_map(|l| l.split_once(" = ").map(|(k, v)| (k.to_owned(), v.to_owned())))
            .collect()
    }

    const N: usize = 1024;

    /// A pool told to `table`, which forgets it before its memory goes: the texture scanner
    /// (`textures::start_scanner`, a thread of the process) still reads the target's memory
    /// through the table after the test.
    struct Pool {
        table: Arc<PoolTable>,
        info: PoolInfo,
        mem: Alias,
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            self.table.pool_released(&self.info);
        }
    }

    #[test]
    fn a_synthetic_frame_is_captured_whole() {
        let Some(dxil) = affine() else { return };
        let Ok(metal) = Metal::new() else { return };
        let table = Arc::new(PoolTable::default());
        let mut t = Title::new(metal, table.clone());
        let root = folder("synthetic");
        t.capture_with(Settings::parse(&format!("{},f1", root.display())).unwrap());

        // Title memory: one pool of 8 pages seen at an alias, as the title sees its own.
        let mem = Alias::new(8 * PAGE).unwrap();
        let info = PoolInfo { id: 7, base: mem.primary as usize, len: mem.len, memory_entry: None };
        table.pool_created(&info);
        table.mapped(mem.alias as usize, mem.len, &info, 0);
        let pool = Pool { table: table.clone(), info, mem };
        let mem = &pool.mem;
        let va = |at: usize| mem.alias as u64 + at as u64;
        let write = |at: usize, words: &[u32]| {
            // SAFETY: inside the mapping; the GPU is idle.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), mem.alias.add(at).cast(), words.len()) }
        };
        let (before, src, dst, target) = (0, PAGE, 2 * PAGE, 4 * PAGE);
        write(before, &[0x5eed; 16]);

        // A title compute pipeline (its container: any bytes) and the host pipeline made of it.
        let container = b"a synthetic container, not a shader".to_vec();
        let key = crate::pipeline::test_compute(&container) as usize;
        let pso = t.host.compute_pipeline(&dxil, [64, 1, 1]).unwrap();
        t.pipelines.insert(key, Pipe::Compute(pso.clone()));
        // A render target in the pool.
        let res = crate::resource::test_texture_at(va(target), (64, 64), 1, 28, victory_formats::texture::Swizzle::LINEAR.0, 1);
        let tkey = res as usize;
        t.texture_created(tkey, crate::resource::texture_info(res).unwrap());
        let texture = t.texture_of(tkey).unwrap();
        // And a depth target (DXGI D32_FLOAT, ALLOW_DEPTH_STENCIL) after it.
        let res = crate::resource::test_texture_at(va(6 * PAGE), (16, 16), 1, 40, victory_formats::texture::Swizzle::LINEAR.0, 2);
        let dkey = res as usize;
        t.texture_created(dkey, crate::resource::texture_info(res).unwrap());
        let depth = t.texture_of(dkey).unwrap();

        // The frame before: the target cleared green. Then the captured frame.
        let q = 1;
        t.ensure_queue(q).unwrap();
        let mut l = NativeList::default();
        l.clear_render_target(&texture, [0.0, 1.0, 0.0, 1.0]);
        l.clear_depth(&depth, 1.0);
        t.submit(q, vec![(l, Vec::new())]);
        t.present(q, tkey).unwrap();
        // What the CPU writes in the frame, before its work.
        write(src, &(0..N as u32).collect::<Vec<_>>());
        let mut l = NativeList::default();
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[5, 7]);
        l.set_compute_root_view(1, va(src));
        l.set_compute_root_view(2, va(dst));
        l.dispatch((N / 64) as u32, 1, 1).unwrap();
        // And one the host refused (its pipeline object, with the arguments set now).
        l.note_refused(key, [2, 3, 4], None, None);
        l.clear_render_target(&texture, [1.0, 0.0, 0.0, 1.0]);
        l.clear_depth(&depth, 0.25);
        t.submit(q, vec![(l, Vec::new())]);
        t.present(q, tkey).unwrap();
        let r = t.capture.get_mut().as_mut().unwrap();
        assert!(r.done());
        r.wait_written();
        let dir = root.join("capture-1");

        let m = manifest(&dir);
        assert_eq!(m["complete"], "true");
        assert_eq!(m["version"], wire::VERSION.to_string());
        for (k, v) in [("executes", "1"), ("commands", "4"), ("commands_by_kind", "dispatch:1 clear:2 refused:1"), ("refused_dispatches", "1"), ("pipelines", "2"), ("pipelines_unknown", "0"), ("containers", "1"), ("gpu_textures", "2"), ("textures", "2"), ("pools", "1"), ("gpu_timeouts", "0"), ("drained", "true"), ("present", "1"), ("world_frame", "false"), ("presented_read_back", "true")] {
            assert_eq!((k, m[k].as_str()), (k, v));
        }
        let frame_bytes = std::fs::read(dir.join("frame.bin")).unwrap();
        assert_eq!(m["frame_bin_blake3"], blake3::hash(&frame_bytes).to_hex().to_string());
        let f = read_frame(&frame_bytes).unwrap();
        assert_eq!((f.present, f.presented, f.page), (1, tkey as u64, PAGE as u64));

        // The starting state, then the work.
        assert!(f.events.contains(&Event::Pools { added: vec![PoolRec { id: 7, len: mem.len as u64 }], removed: Vec::new() }));
        assert!(f.events.contains(&Event::Mappings { added: vec![MapRec { at: mem.alias as u64, len: mem.len as u64, pool: 7, offset: 0 }], removed: Vec::new() }));
        let textures: Vec<&TexRec> = f.events.iter().filter_map(|e| if let Event::Textures { added, .. } = e { Some(added) } else { None }).flatten().collect();
        assert_eq!(textures.len(), 2);
        let textures: Vec<&TexRec> = textures.into_iter().filter(|r| r.key == tkey as u64).collect();
        assert_eq!((textures[0].key, textures[0].gpu, textures[0].in_pool, textures[0].format), (tkey as u64, true, true, 28));
        assert!(matches!(textures[0].origin, TexOrigin::Object { memory, .. } if memory == va(target)));
        let executes: Vec<&Event> = f.events.iter().filter(|e| matches!(e, Event::Execute { .. })).collect();
        assert_eq!(executes.len(), 1);
        let Event::Execute { index: 0, queue: 1, lists, completed: true, .. } = executes[0] else { panic!("{:?}", executes[0]) };
        assert_eq!(lists.len(), 1);
        assert_eq!(lists[0][0], CmdRec::Dispatch {
            pipe: 0,
            root: vec![Some(RootRec::Constants(vec![5, 7])), Some(RootRec::View(va(src))), Some(RootRec::View(va(dst)))],
            heaps: (None, None),
            groups: [(N / 64) as u64, 1, 1],
            threads: [u32::MAX; 3],
            indirect: None,
            count: None,
        });
        assert_eq!(lists[0][1], CmdRec::Refused {
            pipe: 1,
            root: vec![Some(RootRec::Constants(vec![5, 7])), Some(RootRec::View(va(src))), Some(RootRec::View(va(dst)))],
            heaps: (None, None),
            groups: [2, 3, 4],
            indirect: None,
            count: None,
        });
        assert_eq!((f.pipes[1].title, f.pipes[1].kind.as_str(), f.pipes[1].stages.len()), (key as u64, "refused compute", 1));
        assert_eq!(lists[0][2], CmdRec::Clear { color: Some((TexRef { key: tkey as u64, view: None, unknown: 0 }, [1.0, 0.0, 0.0, 1.0])), depth: None, rects: None });
        assert!(f.events.iter().any(|e| matches!(e, Event::Submit { queue: 1, segments: 1 })));
        assert_eq!(f.pipes.len(), 2);
        let p = &f.pipes[0];
        assert_eq!((p.title, &p.variant, p.kind.as_str(), p.threads), (key as u64, &Variant::Plain, "compute", [64, 1, 1]));
        assert_eq!(p.stages.len(), 1);
        assert_eq!((p.stages[0].stage.as_str(), p.stages[0].blake3, p.stages[0].size), ("compute", *blake3::hash(&container).as_bytes(), container.len() as u64));

        // The bytes: the memory at the start, the CPU's write before the work, the GPU's after it,
        // the container, and the target as it was before (green) and after (red).
        let bulk = std::fs::read(dir.join("bulk.bin")).unwrap();
        assert_eq!(m["bulk_bin_blake3"], blake3::hash(&bulk).to_hex().to_string());
        let mut pages: Vec<Written> = Vec::new();
        let (mut containers, mut targets) = (Vec::new(), Vec::new());
        for r in read_bulk(&bulk).unwrap() {
            match r.kind {
                REC_PAGES => {
                    let read = PagesRead::parse(&r.head, &r.raw).unwrap();
                    assert_eq!(read.pool, 7);
                    pages.extend(read.pages.into_iter().map(|(o, b)| (read.phase, o, b)));
                }
                REC_CONTAINER => containers.push(r.raw),
                REC_TEXTURE => {
                    let mut d = wire::Dec::new(&r.head);
                    let phase = u8::get(&mut d).unwrap();
                    let key = u64::get(&mut d).unwrap();
                    assert_eq!(<[u32; 2]>::get(&mut d).unwrap(), [0, 0]);
                    let size = if key == tkey as u64 { 64 } else { 16 };
                    assert_eq!(<[u32; 3]>::get(&mut d).unwrap(), [size, size, 1]);
                    targets.push((key, phase, r.raw));
                }
                k => panic!("a record of kind {k}"),
            }
        }
        assert_eq!(containers, vec![container]);
        let words = |b: &[u8]| -> Vec<u32> { b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect() };
        let page = |phase: Phase, at: usize| pages.iter().find(|p| p.0 == phase && p.1 == at as u64).and_then(|p| p.2.clone());
        assert_eq!(words(&page(Phase::Base, before).expect("the page written before the frame"))[..16], [0x5eed; 16]);
        assert!(page(Phase::Base, src).is_none() && page(Phase::Base, dst).is_none());
        assert_eq!(words(&page(Phase::Pre(0), src).expect("the CPU's write"))[..N], (0..N as u32).collect::<Vec<_>>()[..]);
        assert!(page(Phase::Pre(0), dst).is_none());
        let out = words(&page(Phase::Post(0), dst).expect("the GPU's write"));
        assert!(out[..N].iter().enumerate().all(|(i, v)| *v == i as u32 * 5 + 7), "{:?}", &out[..8]);
        assert!(!pages.iter().any(|p| p.0 == Phase::Post(0) && p.1 == src as u64), "the source did not change while the GPU ran");
        targets.sort_by_key(|t| (t.0 != tkey as u64, t.1));
        assert_eq!(targets.len(), 4);
        assert!(targets[0].2.as_chunks::<4>().0.iter().all(|p| *p == [0, 255, 0, 255]), "green at the start");
        assert!(targets[1].2.as_chunks::<4>().0.iter().all(|p| *p == [255, 0, 0, 255]), "red at the end");
        let depths = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<_>>();
        assert!(depths(&targets[2].2).iter().all(|&d| d == 1.0), "depth 1 at the start: {:?}", &depths(&targets[2].2)[..4]);
        assert!(depths(&targets[3].2).iter().all(|&d| d == 0.25), "depth 0.25 at the end: {:?}", &depths(&targets[3].2)[..4]);
        // Digests of the GPU's textures after the execution, for a replay to compare with.
        let digests: Vec<&Event> = f.events.iter().filter(|e| matches!(e, Event::Digests { .. })).collect();
        assert!(matches!(digests[..], [Event::Digests { index: 0, textures }] if textures.len() == 2), "{digests:?}");

        // And the frame replayed from the files reproduces it, in a process of its own (a replay
        // sets process-wide state: the view table, the resource descriptions).
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["native::capture::tests::frame::a_captured_frame_replays_as_captured", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
            .env("VICTORY_TEST_REPLAY", &dir)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&run.stdout).into_owned() + &String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success() && said.contains("1 passed"), "{said}");

        t.texture_released(tkey);
        t.texture_released(dkey);
        drop(pool);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The capture `a_synthetic_frame_is_captured_whole` wrote, replayed (run by it, alone).
    #[test]
    #[ignore = "run by a_synthetic_frame_is_captured_whole in a process of its own"]
    fn a_captured_frame_replays_as_captured() {
        let Some(dir) = std::env::var_os("VICTORY_TEST_REPLAY").map(std::path::PathBuf::from) else { return };
        let out = dir.join("replay");
        let o = super::super::replay::replay(&dir, &super::super::replay::Options { out: Some(out.clone()), apply_post: false, per_execution: true, scrub_written: false, passes: 1, oracle: None, extract: None, ..Default::default() }).unwrap();
        assert_eq!(o.gpu_errors, 0, "{}", o.summary);
        let tsv = std::fs::read_to_string(out.join("result.tsv")).unwrap();
        let targets: Vec<&str> = tsv.lines().filter(|l| l.starts_with("target\t")).collect();
        assert_eq!(targets.len(), 2, "{tsv}");
        assert!(targets.iter().all(|l| l.split('\t').nth(7) == Some("true")), "{tsv}");
        assert!(tsv.lines().any(|l| l == "first_divergence\tnone"), "{tsv}");
    }
}
