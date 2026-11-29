//! Compute programs that read descriptors' dwords as numbers (`victory_shader::emit`, "View
//! addresses"): hand-assembled GFX10 run on Metal with the heap's view-address table bound
//! (`NativeHost::view_addresses`). Both were refused before the table ("needs view addresses or
//! write marks") and their dispatches dropped.

use super::addr_tests::{CANARY, Fixture, VA_A, halves, title};
use crate::native::list::{NativeHeap, NativeList};
use crate::native::shaders;
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use victory_backend::resources::*;
use victory_metal::metal::Metal;
use victory_shader::emit::HostShader;

/// A used-resource record of the title's metadata: `kind` (0 SRV, 3 UAV) in the table at user
/// data 4, `offset` dwords into it, `dwords` long, root slot `slot`.
fn record(kind: u8, offset: u8, dwords: u8, slot: u8) -> [u8; 32] {
    let mut r = [0u8; 32];
    r[0] = 0x41;
    r[4..6].copy_from_slice(&[kind, 3]);
    r[8] = offset;
    r[16] = 1;
    r[20..23].copy_from_slice(&[dwords, 4, slot]);
    r
}

/// Entry 0 of a heap: a raw buffer UAV of 64 dwords at `VA_A` (pool offset 0x2_0000), the
/// programs' output.
fn output_view(slot: u64) {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[8]) = (1, 64, 1);
    [view[10], view[11]] = halves(VA_A);
    crate::descriptor::create_placed_uav(std::ptr::null_mut(), &resource, &view, slot);
}

/// A placed 2D RGBA8 texture SRV of one level, `width` by `height`, at `slot`.
fn texture_view(slot: u64, width: u32, height: u32) {
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[9]) = (3, width, height, 1 | 1 << 16, 1);
    let mut view = [0u32; 16];
    (view[0], view[1], view[4], view[5]) = (28, 4, 0, 1);
    [view[10], view[11]] = halves(VA_A + 0x4_0000);
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, slot);
}

/// What the host's view addresses hold for a 2D texture of one level: dwords 1-3 of its console
/// image descriptor as far as its size goes (width - 1 in dword 1 bits 30-31 and dword 2 bits
/// 0-13, height - 1 in dword 2 bits 14-29, levels 0 to 0 and type 2D in dword 3).
fn size_words(width: u32, height: u32) -> [u32; 3] {
    let (w, h) = (width - 1, height - 1);
    [(w & 3) << 30, (w >> 2) | h << 14, 0xFAC | 9 << 28]
}

fn dispatch(t: &Title<Metal>, heap: &Arc<NativeHeap<Metal>>, pso: &Arc<crate::native::list::ComputePso<Metal>>) {
    let mut l = NativeList::default();
    l.set_heaps(Some(heap), None);
    l.set_compute_pipeline(pso);
    l.set_compute_root_table(0, heap, 0);
    l.dispatch(1, 1, 1).unwrap();
    super::run(&t.host, &[&l]);
    assert_eq!((t.host.unset_roots(), t.host.failed()), (0, 0), "the dispatch ran");
}

fn translate(code: &[u32], records: &[[u8; 32]]) -> HostShader {
    let c = crate::pipeline::test_compute_container(code, records, 7);
    shaders::translate(&c).unwrap()
}

/// A program that loads the image descriptor at table entry 1 whole but never samples it, and
/// stores its dwords 1-3 (the size fields, as a texture-size query compiled to bit extracts reads
/// them) to the output at table entry 0.
const CS_SIZE_AS_DATA: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF40C_0405, 0xFA00_0020, // s_load_dwordx8 s[16:23], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E08_0211, // v_mov_b32 v4, s17
    0x7E0A_0212, // v_mov_b32 v5, s18
    0x7E0C_0213, // v_mov_b32 v6, s19
    0xE070_0000, 0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0
    0xE070_0004, 0x8003_0500, // buffer_store_dword v5, off, s[12:15], 0 offset:4
    0xE070_0008, 0x8003_0600, // buffer_store_dword v6, off, s[12:15], 0 offset:8
    0xBF81_0000, // s_endpgm
];

/// The size fields a program reads from a texture's descriptor are the texture's (16x8, then
/// 32x4 once the title writes another view there: the mirrored write updates the table).
#[test]
fn a_compute_shader_reads_a_texture_size_from_its_descriptor() {
    let cs = translate(CS_SIZE_AS_DATA, &[record(3, 0, 4, 0), record(0, 8, 8, 1)]);
    assert!(cs.view_addresses && !cs.memory, "reads the view addresses only");
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    output_view(start);
    assert!(t.host.mirror(start).unwrap());
    texture_view(start + 32, 16, 8);
    let _ = t.host.mirror(start + 32);
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "size as data") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    dispatch(&t, &heap, &pso);
    assert_eq!(f.get(0x2_0000, 4), [size_words(16, 8).as_slice(), &[CANARY]].concat());
    texture_view(start + 32, 32, 4);
    let _ = t.host.mirror(start + 32);
    dispatch(&t, &heap, &pso);
    assert_eq!(f.get(0x2_0000, 3), size_words(32, 4), "the view written since");
    drop(records);
}

/// A program that takes the title address of the raw buffer view at table entry 1 from its
/// descriptor's dwords 0-1 (as the BVH tracers take their structure's) and stores through it at
/// byte 0x10, and stores the address's low dword to the output at entry 0.
const CS_STORE_AT_VIEW_ADDRESS: &[u32] = &[
    0xBE8A_0304, // s_mov_b32 s10, s4
    0xBE8B_0380, // s_mov_b32 s11, 0
    0xF408_0305, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[10:11], 0x0
    0xF404_0405, 0xFA00_0020, // s_load_dwordx2 s[16:17], s[10:11], 0x20
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E02_0280, // v_mov_b32 v1, 0
    0x7E0E_02FF, 0xCAFE_F00D, // v_mov_b32 v7, 0xcafef00d
    0xDC70_8010, 0x0010_0701, // global_store_dword v1, v7, s[16:17] offset:0x10
    0x7E0A_0210, // v_mov_b32 v5, s16
    0xE070_0000, 0x8003_0500, // buffer_store_dword v5, off, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

/// The store lands in the title memory the view names (`VA_A + 0x1100`, from element 0x40 of a
/// raw view at `VA_A + 0x1000`), found through the page table at the address the view-address
/// table gives.
#[test]
fn a_compute_shader_stores_at_the_address_of_a_view_from_its_descriptor() {
    let cs = translate(CS_STORE_AT_VIEW_ADDRESS, &[record(3, 0, 4, 0), record(0, 8, 4, 1)]);
    assert!(cs.view_addresses && cs.memory, "reads the view addresses and title memory");
    let Some(mut t) = title() else { return };
    let f = Fixture::new(&t);
    let records = vec![0u32; 8 * 2];
    let start = records.as_ptr() as u64;
    let heap = t.host.heap(HeapKind::Resource, start, 2).unwrap();
    output_view(start);
    assert!(t.host.mirror(start).unwrap());
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let mut view = [0u32; 16];
    (view[1], view[4], view[6], view[8]) = (1, 0x40, 64, 1);
    [view[10], view[11]] = halves(VA_A + 0x1000);
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, start + 32);
    assert!(t.host.mirror(start + 32).unwrap());
    let Pipe::Compute(pso) = t.compute_pipe(&cs, "store at view address") else { panic!("{:?}", t.shaders) };
    assert_eq!(t.shaders.refusals(), 0, "{:?}", t.shaders.refused);
    dispatch(&t, &heap, &pso);
    let at = VA_A + 0x1100;
    assert_eq!(f.get(0x2_0000, 2), [at as u32, CANARY], "the view's address");
    assert_eq!(f.get(0x2_1100, 6), [CANARY, CANARY, CANARY, CANARY, 0xCAFE_F00D, CANARY], "the store");
    drop(records);
}

/// Offline check on a captured corpus (game data, outside the repo): `VICTORY_VIEW_CORPUS=<folder>
/// VICTORY_VIEW_LIST=<file of container names>`. Each compute container is translated with the
/// host's options and made a pipeline; each graphics one is checked against what the host refuses.
/// Prints the counts. `cargo test --release -p victory-gpu corpus_view_addresses -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn corpus_view_addresses() {
    let (Some(dir), Some(list)) = (std::env::var_os("VICTORY_VIEW_CORPUS"), std::env::var_os("VICTORY_VIEW_LIST")) else {
        return;
    };
    let Some(mut t) = title() else { return };
    let names = std::fs::read_to_string(list).unwrap();
    let (mut made, mut refused, mut graphics_ok, mut graphics_refused) = (0, 0, 0, 0);
    for name in names.lines().filter(|n| !n.is_empty()) {
        let bytes = std::fs::read(std::path::Path::new(&dir).join(name)).unwrap();
        let s = match shaders::translate(&bytes) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{name}: translation: {e}");
                refused += 1;
                continue;
            }
        };
        if name.starts_with("compute_") {
            let before = t.shaders.refusals();
            match t.compute_pipe(&s, name) {
                Pipe::Compute(_) => made += 1,
                _ => {
                    refused += 1;
                    eprintln!("{name}: refused ({} new) {:?}", t.shaders.refusals() - before, t.shaders.refused.last());
                }
            }
        } else {
            match shaders::unsupported(&s, true) {
                None => graphics_ok += 1,
                Some(why) => {
                    graphics_refused += 1;
                    eprintln!("{name}: {why}");
                }
            }
        }
    }
    eprintln!("compute: {made} pipelines, {refused} refused; graphics: {graphics_ok} accepted, {graphics_refused} refused");
}
