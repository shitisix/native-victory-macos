//! The pixel judge: the GFX10 reference interpreter (`victory-gfx10-interp`'s `pixel`) against
//! the translation of a pixel shader on Metal, over a fixed 16 x 16 pixel grid.
//!
//! Each 2 x 2 quad of the grid is drawn alone (a scissor of the quad) as a triangle of side 4
//! (`pixel::quad_triangle`; w = 1, z = 0.25, clockwise = front on both sides), so every pixel is
//! fully covered and there are no helper lanes; each quad has attribute values of its own. The
//! weights i and j are multiples of 1/8, and the attribute values at the three vertices are
//! multiples of 1/16 with small magnitude: `P0 + P10 * i + P20 * j` is exact in f32 whatever the rounding
//! of the multiply-add, so the GPU's interpolation and the console's agree bit for bit when both
//! are right. (Not so for one triangle over the whole grid, nor for triangles that leave the
//! viewport: Metal's interpolation is then 1 ULP off in most seeds; `oracle_pixel_calibration_sweep`
//! counts it.) The GPU draws with a vertex shader of ours (one `exp param<attr>` a pixel-shader input,
//! fetched from a vertex buffer holding the three vertices' values) and the translated pixel
//! shader; one RGBA32 target per `SV_Target` of its signature (float or uint), no blending, no
//! depth. Resources (constant buffers, buffers, textures) are the corpus harness's
//! (`oracle_corpus_tests`): regions of title memory filled from a seed.
//!
//! Ignored by default: `VICTORY_PS_DIR=<folder of pixel_<hash>.bin> [VICTORY_PS_LIST=<hash>,...]
//! VICTORY_PS_OUT=<tsv> cargo test --release -p victory-gpu --lib oracle_pixels -- --ignored
//! --nocapture`. One line a container: `hash 1 gpu VERDICT detail` (the snapshot judge's columns,
//! so `tools/oracle/gate.py` reads it).
use super::addr_tests::title;
use crate::native::capture::snapshot::{self, Snapshot};
use crate::native::capture::wire::Bytes;
use super::oracle_corpus_tests::*;
use crate::native::list::NativeList;
use crate::native::shaders;
use crate::native::state::Graphics;
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use victory_backend::resources::{Format, GraphicsBackend, HeapKind, ResourceBackend, TextureDesc, Topology};
use victory_gfx10_interp as oracle;
use victory_gfx10_interp::pixel::{self, Plane};
use victory_metal::metal::Metal;
use victory_shader::emit::graphics::{StreamElement, stream_vertex_container_typed};
use victory_shader::native::{NativeProgram, ResourceType, RootType, StageIo, Usage};
use victory_shader::{Container, FourCC};

const SIDE: usize = 16;
const QUADS: usize = SIDE * SIDE / 4;
/// The clip-space position of the quad `q`'s three vertices.
fn quad_clip(q: usize) -> [[f32; 4]; 3] {
    let tri = pixel::quad_triangle((q % (SIDE / 2)) as u32, (q / (SIDE / 2)) as u32, SIDE as u32, SIDE as u32);
    tri.map(|[px, py]| [px / 8.0 - 1.0, 1.0 - py / 8.0, 0.25, 1.0])
}

/// A row of an `ISG1`/`OSG1` part.
#[derive(Debug, Clone)]
struct Sig {
    name: String,
    index: u32,
    /// The system value (0 none, 3 position, 64 target...).
    sys: u32,
    /// 1 uint, 2 sint, 3 float.
    comp: u32,
    reg: u32,
    mask: u8,
}
fn sig(container: &[u8], part: FourCC) -> Vec<Sig> {
    let Ok(c) = Container::parse(container) else { return vec![] };
    let Some(p) = c.part(part) else { return vec![] };
    let d = p.data;
    let u = |at: usize| d.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let (count, base) = (u(0) as usize, u(4) as usize);
    (0..count)
        .map(|i| {
            let at = base + 32 * i;
            let name_at = u(at + 4) as usize;
            let name = d[name_at..].split(|&b| b == 0).next().map(|n| String::from_utf8_lossy(n).into_owned()).unwrap_or_default();
            Sig { name, index: u(at + 8), sys: u(at + 12), comp: u(at + 16), reg: u(at + 20), mask: d.get(at + 24).copied().unwrap_or(0) }
        })
        .collect()
}

/// A tiny generator for the attribute values.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}
thread_local! {
    /// Test hooks: values every attribute takes at the three vertices (the LOD micro test), and
    /// the compared pixels of target 0 as (pixel, channel, interpreter, GPU).
    static FORCED: std::cell::RefCell<Option<[[f32; 4]; 3]>> = Default::default();
    static GRID: std::cell::RefCell<Option<Vec<(usize, usize, u32, u32)>>> = Default::default();
    /// Real-input mode: the semantic name and component type of the element each value key feeds.
    static SEM: std::cell::RefCell<std::collections::HashMap<u8, (String, u32)>> = Default::default();
}
/// Plausible values of an interpolant by its semantic (real-input mode): texture coordinates in
/// [0, 1) with a small gradient, direction vectors of about unit length, colours in [0.25, 1],
/// integers small. All multiples of 1/64, so the interpolation stays exact.
fn plausible(name: &str, comp: u32, key: u8, quad: usize, flat: bool, seed: u64) -> [[f32; 4]; 3] {
    // : one value a quad on both sides (all three vertices equal, p10 = p20 = 0),
    // so Metals rasterizer interpolation and the interpreters barycentrics cannot differ.
    let flat = flat || std::env::var_os("VICTORY_PS_EXACT").is_some();
    let mut r = Lcg(u64::from(key) * 7919 + quad as u64 * 15485863 + seed * 104729 + 13);
    let up = name.to_ascii_uppercase();
    let mut v = [[0f32; 4]; 3];
    if comp != 3 {
        let k = (r.next() % 8) as u32;
        v = [[f32::from_bits(k); 4]; 3];
        return v;
    }
    const DIRS: [[f32; 3]; 6] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.6875, 0.5], [-0.5, 0.5, 0.6875], [0.6875, -0.5, 0.5]];
    if ["NORMAL", "TANGENT", "BINORMAL", "BITANGENT"].iter().any(|k| up.contains(k)) {
        for k in 0..3 {
            let d = DIRS[(r.next() % 6) as usize];
            v[k] = [d[0], d[1], d[2], 1.0];
        }
    } else if up.contains("TEX") || up.contains("UV") {
        let base: Vec<f32> = (0..4).map(|_| (r.next() % 16) as f32 / 16.0).collect();
        for k in 0..3 {
            for c in 0..4 {
                // Off the texel boundaries of any texture up to 4096 wide: on one, the rasterizer's
                // last-bit interpolation error picks the neighbouring texel of a point sampler.
                v[k][c] = base[c] + (r.next() % 4) as f32 / 64.0 + 5.0 / 8192.0;
            }
        }
    } else if up.contains("COLOR") {
        for k in 0..3 {
            for c in 0..4 {
                v[k][c] = (4 + r.next() % 13) as f32 / 16.0;
            }
        }
    } else {
        for k in 0..3 {
            for c in 0..4 {
                v[k][c] = (r.next() % 16) as f32 / 16.0;
            }
        }
    }
    if flat {
        v[1] = v[0];
        v[2] = v[0];
    }
    v
}
/// The attribute's value at each of the three vertices: multiples of 1/16 in [-4, 4).
fn vertex_values(attr: u8, quad: usize, mut flat: bool, seed: u64) -> [[f32; 4]; 3] {
    // `VICTORY_PS_ONEVALUE=1`: every quad of the draw gets the same interpolants, as the pixels of one
    // console wave do for a value the program branches on wave-wide (`s_cbranch_vccnz` on a compare of
    // an input); the console wave holds 16 quads, the GPU draw below one a quad.
    let quad = if std::env::var_os("VICTORY_PS_ONEVALUE").is_some() { 0 } else { quad };
    if let Some(v) = FORCED.with(|f| *f.borrow()) {
        return v;
    }
    if let Some((name, comp)) = SEM.with(|m| m.borrow().get(&attr).cloned()) {
        return plausible(&name, comp, attr, quad, flat, seed);
    }
    // `VICTORY_PS_SCHEME=flatquad`: one value a quad (no gradient inside it).
    flat |= std::env::var("VICTORY_PS_SCHEME").is_ok_and(|v| v == "flatquad");
    let mut r = Lcg(u64::from(attr) * 7919 + quad as u64 * 15485863 + seed * 104729 + 13);
    let mut v = [[0f32; 4]; 3];
    for k in 0..3 {
        for c in 0..4 {
            v[k][c] = ((r.next() % 129) as i32 - 64) as f32 / 16.0;
        }
    }
    if flat {
        v[1] = v[0];
        v[2] = v[0];
    }
    v
}

/// The key of the values of a row only a packed parameter holds (ordinary rows use their attribute).
fn half_key(row: u8) -> u8 {
    200u8.saturating_add(row)
}

fn words(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The vertex shader: `exp pos0` from v4-v7, then `exp param<k>` of each output from v(8 + 4k),
/// `channels[k]` components.
fn vertex_code(channels: &[u8]) -> Vec<u32> {
    let mut c = vec![0xF800_08CF, 0x0706_0504];
    for (k, &n) in channels.iter().enumerate() {
        let v = 8 + 4 * k as u32;
        c.push(0xF800_0200 + 0x10 * k as u32 + ((1u32 << n) - 1));
        c.push(v | (v + 1) << 8 | (v + 2) << 16 | (v + 3) << 24);
    }
    c.push(0xBF81_0000);
    c
}

/// What Metal needs about the draw's state: one stream of the subobjects the title's pipeline
/// description has, no culling, the input layout (`names`: POSITION, then ATTR<k>, float4 each),
/// triangles and `targets` (DXGI formats).
fn described_state(names: &[(std::ffi::CString, u32)], targets: &[u32]) -> (Graphics, Vec<u8>) {
    let mut elements = Vec::new();
    for (i, (n, idx)) in names.iter().enumerate() {
        let mut e = [0u8; 32];
        e[..8].copy_from_slice(&(n.as_ptr() as u64).to_le_bytes());
        for (k, w) in [*idx, 2, 0, 16 * i as u32, 0, 0].into_iter().enumerate() {
            e[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        elements.extend(e);
    }
    let mut bytes = Vec::new();
    let put = |b: &mut Vec<u8>, w: &[u64]| w.iter().for_each(|w| b.extend(w.to_le_bytes()));
    let words32 = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    bytes.extend(words32(&[10, 3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]));
    put(&mut bytes, &[12, elements.as_ptr() as u64, names.len() as u64]);
    put(&mut bytes, &[14 | 3 << 32]);
    let mut f = [15u32, 0, 0, 0, 0, 0, 0, 0, 0, targets.len() as u32];
    for (k, t) in targets.iter().enumerate() {
        f[1 + k] = *t;
    }
    bytes.extend(words32(&f));
    let mut g = Graphics::default();
    let mut at = 0;
    for (kind, size) in [(10u32, 48usize), (12, 24), (14, 8), (15, 40)] {
        // SAFETY: whole subobjects over live elements and names.
        unsafe { g.read(kind, bytes[at..].as_ptr()) };
        at += size;
    }
    (g, elements)
}

/// What the GPU side made of a program's resources: title memory, the heap and its views.
struct Made {
    pool: Pool,
    heap: Arc<crate::native::list::NativeHeap<Metal>>,
    roots: std::collections::BTreeSet<u8>,
    spans: std::collections::BTreeMap<u8, u32>,
    textures: Vec<(u64, u32, u32, Arc<<Metal as ResourceBackend>::Texture>)>,
    _records: Vec<u32>,
}
fn make_resources(t: &mut Title<Metal>, p: &NativeProgram, slots: &[Slot], pool_bytes: &[u8]) -> Result<Made, (String, String)> {
    let poison: Option<u32> = None;
    let pool = Pool::new(&t, &pool_bytes);
    // Each root table its own 128 entries of one heap.
    let roots: std::collections::BTreeSet<u8> = slots.iter().filter(|s| !s.view).map(|s| s.root).chain(p.layout.iter().filter(|l| l.root == RootType::Table).map(|l| l.slot)).collect();
    // Each root table its own range, as long as its last entry.
    let mut spans = std::collections::BTreeMap::new();
    let mut next = 0u32;
    for &r in &roots {
        let len = slots.iter().filter(|s| s.root == r && !s.view).map(|s| s.entry + 1).max().unwrap_or(1).max(8);
        spans.insert(r, next);
        next += len;
    }
    let first = |root: u8| spans[&root];
    let n = next as usize + 8;
    let records = vec![poison.unwrap_or(0); 8 * n];
    let start = records.as_ptr() as u64;
    let heap = match t.host.heap(HeapKind::Resource, start, n) {
        Ok(h) => h,
        Err(e) => return Err(("HARNESS".into(), format!("heap: {e}"))),
    };
    let mut textures = Vec::new();
    for s in slots.iter().filter(|s| !s.view) {
        let key = 0x0C1E_0000 + s.region as usize;
        let handle = start + 32 * u64::from(first(s.root) + s.entry);
        let mut v = [0u32; 10];
        match (s.kind, s.buf) {
            (_, Buf::Texture(dxgi, _, bytes)) => {
                use victory_backend::resources::{Format, TextureDesc};
                let format = match dxgi {
                    41 => Format::R32Float,
                    16 => Format::Rg32Float,
                    _ => Format::Rgba32Float,
                };
                use victory_backend::resources::TexDim;
                let (tw, th, td) = tex_size(s.tdim);
                let mut desc = TextureDesc::d2(format, tw as usize, th as usize);
                desc.dim = match s.tdim {
                    oracle::image::IMG_3D => TexDim::D3,
                    oracle::image::IMG_2D_ARRAY => TexDim::D2Array,
                    _ => TexDim::D2,
                };
                desc.depth_or_layers = td as usize;
                desc.unordered_access = s.kind == ResourceType::Uav;
                let tex = match t.host.texture(&desc) {
                    Ok(x) => x,
                    Err(e) => return Err(("HARNESS".into(), format!("texture: {e}"))),
                };
                let at = (s.region * REGION) as usize;
                let (row, slice) = ((tw * bytes) as usize, (tw * th * bytes) as usize);
                if s.tdim == oracle::image::IMG_3D {
                    t.host.backend.upload_texture(&tex, 0, 0, &pool_bytes[at..at + slice * td as usize], row, slice);
                } else {
                    for z in 0..td as usize {
                        t.host.backend.upload_texture(&tex, 0, z, &pool_bytes[at + z * slice..at + (z + 1) * slice], row, slice);
                    }
                }
                t.host.register_texture(key, &tex);
                // D3D12 view words: dimension 4 2D, 5 2D array, 8 3D; SRV mips at [5], array size
                // at [7]; UAV array size or depth at [4].
                let vdim = match s.tdim {
                    oracle::image::IMG_3D => 8,
                    oracle::image::IMG_2D_ARRAY => 5,
                    _ => 4,
                };
                if s.kind == ResourceType::Uav {
                    (v[0], v[1], v[2], v[4]) = (dxgi, vdim, 0, if vdim == 4 { 0 } else { td });
                    crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
                } else {
                    (v[0], v[1], v[5], v[7]) = (dxgi, vdim, 1, if vdim == 5 { td } else { 0 });
                    crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
                }
                textures.push((s.region, bytes, s.tdim, tex));
            }
            (_, Buf::Constant) => {
                t.host.register_buffer(key, base_of(s), REGION);
                let b = base_of(s);
                crate::descriptor::create_cbv(std::ptr::null(), &[b as u32, (b >> 32) as u32, 8192, 0], handle);
            }
            (ResourceType::Srv, b) => {
                t.host.register_buffer(key, base_of(s), REGION);
                let (fmt, stride, count, flags) = view_words(b);
                (v[0], v[1], v[6], v[7], v[8]) = (fmt, 1, count, stride, flags);
                crate::descriptor::create_srv(std::ptr::null(), key as _, &v, handle);
            }
            (_, b) => {
                t.host.register_buffer(key, base_of(s), REGION);
                let (fmt, stride, count, flags) = view_words(b);
                (v[0], v[1], v[4], v[5], v[8]) = (fmt, 1, count, stride, flags);
                crate::descriptor::create_uav(std::ptr::null(), key as _, std::ptr::null(), &v, handle);
            }
        }
        match t.host.mirror(handle) {
            Ok(true) => {}
            Ok(false) => return Err(("HARNESS".into(), format!("view of entry {} not mirrored", s.entry))),
            Err(e) => return Err(("HARNESS".into(), format!("view: {e}"))),
        }
    }
    Ok(Made { pool, heap, roots, spans, textures, _records: records })
}

/// The console's exports as a grid: per target, per pixel, the channels and what is known of them.
type Grid = Vec<Option<([u32; 4], u8, [bool; 4])>>;

fn console_grid(o: &pixel::PixelOutcome, target: u8) -> Grid {
    let mut g: Grid = vec![None; SIDE * SIDE];
    for e in o.exports.iter().filter(|e| e.target == target) {
        for lane in 0..e.vals.len() {
            if e.exec >> lane & 1 == 0 {
                continue;
            }
            let px = o.pixel_of[e.wave as usize][lane];
            if px != u32::MAX {
                let old = g[px as usize].map(|x| x.0).unwrap_or([0; 4]);
                let mut v = old;
                for c in 0..4 {
                    if e.en >> c & 1 != 0 {
                        v[c] = e.vals[lane][c];
                    }
                }
                let en = e.en | g[px as usize].map_or(0, |x| x.1);
                g[px as usize] = Some((v, en, e.approx[lane]));
            }
        }
    }
    g
}

/// Field widths of an R11G11B10 float dword (r, g, b from bit 0).
const RG11B10: [u32; 3] = [11, 11, 10];
/// Whether a program packs an R11G11B10 float itself (masks 0xffc00000 and 0x003ff000 on f16-converted
/// values): the target it exports through is an integer one, but its fields are small floats.
fn packs_rg11b10(code: &[u32]) -> bool {
    let has = |lit: u32| code.contains(&lit);
    has(0xffc0_0000) && has(0x003f_f000)
}
/// Distance of two packed dwords in units of their fields (an unsigned small float's integer order
/// is its float order, so one unit is one ULP of the field), the largest over the fields.
fn field_units(bits: &[u32], a: u32, b: u32) -> u32 {
    let mut at = 0;
    bits.iter()
        .map(|&n| {
            let m = (1u32 << n) - 1;
            let d = (a >> at & m).abs_diff(b >> at & m);
            at += n;
            d
        })
        .max()
        .unwrap_or(0)
}
/// The judge's verdict on one container: (verdict, detail).
fn judge_pixel(container: &[u8], code_override: Option<&[u32]>, real: Option<&Snapshot>) -> (String, String) {
    let _ = code_override;
    let p = match oracle::container_program(container) {
        Ok(p) => p,
        Err(e) => return ("HARNESS".into(), format!("no program: {e}")),
    };
    let StageIo::Ps { inputs, input_addr, db_shader_control, .. } = p.io.clone() else {
        return ("HARNESS".into(), format!("stage {:?}", p.stage));
    };
    let _ = db_shader_control;
    if std::env::var_os("VICTORY_PS_VERBOSE").is_some() {
        eprintln!("  inputs {inputs:?} input_addr {input_addr:#x}");
    }
    // Inputs the harness can feed.
    if inputs.iter().any(|i| i.usage != Usage::Generic) {
        return ("UNSUPPORTED".into(), "a clip distance input".into());
    }
    let isg = sig(container, FourCC::ISG1);
    let osg = sig(container, FourCC::OSG1);
    let targets: Vec<&Sig> = osg.iter().filter(|s| s.sys == 64 || s.name.starts_with("SV_Target")).collect();
    if osg.iter().any(|s| s.name.starts_with("SV_StencilRef")) {
        return ("UNSUPPORTED".into(), "a stencil reference export".into());
    }
    // The rows the pixel shader reads, each with the key of its values and whether it is flat: a
    // row of an ordinary input (also a non-packed 16-bit one, whose low halves are its f32
    // values) is its attribute's; the rows a packed (pack2) parameter takes its halves from are
    // the translator's (`packed_input_halves`), each with values of its own.
    let packed = victory_shader::emit::packed_input_halves(container);
    let mut rows: Vec<(u32, u8, bool)> = Vec::new();
    for i in &inputs {
        let mut add = |r: u32, key: u8| {
            if !rows.iter().any(|x| x.0 == r) {
                rows.push((r, key, i.flat));
            }
        };
        if i.pack2 {
            let Some((_, halves)) = packed.iter().find(|x| x.0 == i.row) else {
                return ("HARNESS".into(), format!("packed input row {} has no 16-bit signature elements", i.row));
            };
            for &(r, _) in halves.iter().flatten() {
                add(u32::from(r), half_key(r));
            }
        } else {
            add(u32::from(i.row), i.attr);
        }
    }
    // Every signature element on those rows gets an output of our vertex shader (a row may hold
    // several: packed rows), its values the row's.
    let mut elements: Vec<(&Sig, u8, bool)> = Vec::new();
    for &(r, key, flat) in &rows {
        let on_row: Vec<&Sig> = isg.iter().filter(|s| s.sys == 0 && s.reg == r).collect();
        if on_row.is_empty() {
            return ("HARNESS".into(), format!("no signature element for input row {r}"));
        }
        elements.extend(on_row.into_iter().map(|e| (e, key, flat)));
    }
    SEM.with(|m| {
        let mut m = m.borrow_mut();
        m.clear();
        if real.is_some() {
            for (e, key, _) in &elements {
                m.entry(*key).or_insert((e.name.clone(), e.comp));
            }
        }
    });
    if std::env::var_os("VICTORY_PS_DUMP").is_some() {
        let txt: Vec<String> = victory_shader::gfx10::decode(&p.patched_code()).unwrap().iter().map(|i| i.text(p.wave64)).collect();
        let half = txt.iter().filter(|t| t.contains("f16") || t.contains("pk_") || t.contains("i16") || t.contains("u16")).count();
        let imgs: Vec<&String> = txt.iter().filter(|t| t.starts_with("image_")).collect();
        eprintln!("PROG n={} half_ops={half} dmask/d16/a16 images={:?}", txt.len(), imgs);
        if let (Ok(dir), Ok(h)) = (std::env::var("VICTORY_PS_DUMP_DIR"), std::env::var("VICTORY_PS_CUR")) {
            let _ = std::fs::write(format!("{dir}/{h}.txt"), txt.join("\n"));
            if std::env::var_os("VICTORY_PS_DUMP_ONLY").is_some() {
                return ("DUMPED".into(), String::new());
            }
        }
    }
    let ops = approx_ops(&p);
    let cube = snapshot::uses_cube(&p);
    let program = match oracle::Program::new(&p.patched_code(), p.wave64) {
        Ok(x) => x,
        Err(e) => return ("HARNESS".into(), e.to_string()),
    };
    let mode = oracle::container_mode(container).unwrap_or(oracle::Mode::CONSOLE);
    let seed: u64 = std::env::var("VICTORY_PS_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    // Attribute planes (console) and vertex values (GPU).
    let top = inputs.iter().map(|i| usize::from(i.attr) + 1).max().unwrap_or(0);
    let mut planes = vec![vec![Plane::default(); top]; QUADS];
    for i in &inputs {
        let plane = |v: [[f32; 4]; 3]| if i.flat { Plane::flat(v[0]) } else { Plane::of_vertices(v[0], v[1], v[2]) };
        for q in 0..QUADS {
            planes[q][usize::from(i.attr)] = if i.pack2 {
                // Half h of dword c (low h = 2c, high 2c + 1) is the value of the element channel
                // `packed_input_halves` says; padding is 0.
                let (_, halves) = packed.iter().find(|x| x.0 == i.row).unwrap();
                let (mut lo, mut hi) = ([[0f32; 4]; 3], [[0f32; 4]; 3]);
                for c in 0..4 {
                    for (h, dst) in [(2 * c, &mut lo), (2 * c + 1, &mut hi)] {
                        if let Some((r, ch)) = halves[h] {
                            let v = vertex_values(half_key(r), q, i.flat, seed);
                            for k in 0..3 {
                                dst[k][c] = v[k][usize::from(ch)];
                            }
                        }
                    }
                }
                plane(lo).with_high(plane(hi))
            } else {
                plane(vertex_values(i.attr, q, i.flat, seed))
            };
        }
    }
    // Resources.
    let mut slots = if real.is_some() {
        Vec::new()
    } else {
        match slots(&p) {
            Ok(s) => s,
            Err(e) => return ("HARNESS".into(), e),
        }
    };
    let (mut pool_bytes, cb) = super::oracle_corpus_tests::inputs(seed);
    for s in slots.iter().filter(|s| s.buf == Buf::Constant) {
        let at = (s.region * REGION) as usize;
        for (k, w) in cb.iter().cycle().take(2048).enumerate() {
            pool_bytes[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let launch = |user: Vec<u32>| pixel::PixelLaunch {
        program: program.clone(),
        user_sgprs: user,
        input_addr,
        vgprs: usize::from(p.vgprs).max(16),
        mode,
        width: SIDE as u32,
        height: SIDE as u32,
        z: 0.25,
        // `VICTORY_PS_BACK=1`: the console says back-facing (to check the GPU's winding convention).
        front_face: std::env::var_os("VICTORY_PS_BACK").is_none(),
        planes: planes.clone(),
    };
    let steps: u64 = std::env::var("VICTORY_ORACLE_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2_000_000);
    if real.is_none() {
        let (mut m, user) = match console_memory(&p, &slots, &pool_bytes, &cb) {
            Ok(x) => x,
            Err(e) => return ("HARNESS".into(), e),
        };
        match pixel::run_pixels(&launch(user), &mut m, &mut oracle::LinearImages, steps) {
            Ok(o) => learn(&mut slots, &o.log.uses, &o.log.channels),
            Err(oracle::Stop::Unsupported { pc, what }) => return ("UNSUPPORTED".into(), format!("{what} at {pc:#x}")),
            Err(e) => return ("HARNESS".into(), format!("probe: {e}")),
        }
    }
    let mut uav_bases = std::collections::HashMap::new();
    let (mut mem, user): (Box<dyn oracle::Memory>, Vec<u32>) = match real {
        Some(snap) => match snapshot::pixel_console_bases(snap, &p, &mut uav_bases) {
            Ok(x) => x,
            Err(e) => return ("HARNESS".into(), e),
        },
        None => match console_memory(&p, &slots, &pool_bytes, &cb) {
            Ok((m, u)) => (Box::new(m), u),
            Err(e) => return ("HARNESS".into(), e),
        },
    };
    let outcome = match pixel::run_pixels(&launch(user.clone()), &mut *mem, &mut oracle::LinearImages, steps) {
        Ok(o) => o,
        Err(oracle::Stop::Unsupported { pc, what }) => return ("UNSUPPORTED".into(), format!("{what} at {pc:#x}")),
        Err(e) => return ("HARNESS".into(), format!("{e}")),
    };
    if real.is_some() && !outcome.log.missed.is_empty() {
        if let Ok(dir) = std::env::var("VICTORY_PS_NEED") {
            // The resource-heap entries (HEAP_BASE 0x8000_0000, 32 bytes each) the console read
            // outside the snapshot: the extractor takes them on the next round.
            let mut idx: Vec<u64> = outcome.log.missed.iter().filter(|m| (0x8000_0000..0x9000_0000).contains(&m.1)).map(|m| (m.1 - 0x8000_0000) / 32).collect();
            idx.sort_unstable();
            idx.dedup();
            if let (false, Ok(h)) = (idx.is_empty(), std::env::var("VICTORY_PS_CUR")) {
                let _ = std::fs::write(format!("{dir}/{h}.heap"), idx.iter().map(|i| format!("{i}\n")).collect::<String>());
            }
        }
        if std::env::var_os("VICTORY_PS_MISSED").is_some() {
            let snap = real.unwrap();
            let mut pg: Vec<u64> = outcome.log.missed.iter().map(|m| m.1 >> 12).collect();
            pg.sort_unstable();
            pg.dedup();
            let views: Vec<String> = snap.views.iter().map(|v| format!("{:#x}", v.1)).collect();
            let mem: Vec<String> = snap.memory.iter().map(|m| format!("{:#x}+{:#x}", m.0, m.1.0.len())).collect();
            eprintln!("MISSED {} pages {:x?} views {views:?} mem {mem:?}", std::env::var("VICTORY_PS_CUR").unwrap_or_default(), &pg[..pg.len().min(8)]);
        }
        return ("HARNESS".into(), format!("{} console reads outside what the snapshot took", outcome.log.missed.len()));
    }
    // mrtz (target 8): channel 0 depth, 2 coverage mask; a stencil channel (1) or alpha-to-mask (3) is not compared.
    if outcome.exports.iter().any(|e| e.compr || e.target >= 10 || (e.target == 8 && e.en & 0b1010 != 0)) {
        return ("UNSUPPORTED".into(), "a compressed export or a stencil/alpha-to-mask export".into());
    }
    let has_z = outcome.exports.iter().any(|e| e.target == 8);
    // Stores to memory (UAV writes) are compared on real inputs, resource by resource.
    let uav = !outcome.log.stores.is_empty();
    if uav && real.is_none() {
        return ("UNSUPPORTED".into(), format!("{} stores to memory (UAV writes are compared on real inputs only)", outcome.log.stores.len()));
    }
    let used_targets: Vec<u8> = {
        let mut t: Vec<u8> = outcome.exports.iter().map(|e| e.target).filter(|&t| t < 8).collect();
        t.sort_unstable();
        t.dedup();
        t
    };
    // A shader that only stores to memory still needs a target for the draw: a dummy one it never writes.
    let used_targets = if used_targets.is_empty() && (uav || has_z) { vec![0] } else { used_targets };
    if used_targets.is_empty() {
        return ("MATCH".into(), "no render target export on either side (nothing to compare)".into());
    }
    // Targets the GPU pipeline declares: the signature's, each as its component type says.
    let mut rt_format: Vec<(u8, u32)> = Vec::new();
    for &k in &used_targets {
        let comp = targets.iter().find(|s| s.reg == u32::from(k)).map_or(3, |s| s.comp);
        match comp {
            1 => rt_format.push((k, 3)),
            3 => rt_format.push((k, 2)),
            c => return ("UNSUPPORTED".into(), format!("target {k} of component type {c}")),
        }
    }
    if rt_format.iter().enumerate().any(|(i, (k, _))| usize::from(*k) != i) {
        return ("UNSUPPORTED".into(), format!("targets {used_targets:?} are not 0..n"));
    }
    // The GPU.
    let Some(mut t) = title() else { return ("HARNESS".into(), "no Metal Shader Converter".into()) };
    crate::native::capture::replaying();
    let ps = match victory_shader::emit::translate_with(container, shaders::options()) {
        Ok(s) => s,
        Err(e) => return ("REFUSED".into(), e.to_string()),
    };
    // Our vertex shader: output k is element k, `exp param<k>`, fed from ATTR<k>: as many components
    // as the element's mask has bits (component j is the row's j-th channel the mask names), of the
    // element's type (float, uint, sint; the 16-bit types as 32-bit).
    let attrs: Vec<u8> = (0..elements.len() as u8).collect();
    let chans: Vec<Vec<usize>> = elements.iter().map(|(e, _, _)| (0..4).filter(|c| e.mask >> c & 1 != 0).collect()).collect();
    let vs_elements: Vec<(String, u32, u8)> =
        elements.iter().zip(&chans).map(|((e, _, _), c)| (e.name.clone(), e.index, c.len().clamp(1, 4) as u8)).collect();
    let comps: Vec<u8> = elements.iter().map(|(e, _, _)| match e.comp { 1 | 4 => 5, 2 | 5 => 4, _ => 9 }).collect();
    let params: Vec<StreamElement> =
        vs_elements.iter().zip(&attrs).map(|((n, i, c), a)| StreamElement { name: n, index: *i, channels: *c, reg: *a }).collect();
    let mut ins = vec![StreamElement { name: "POSITION", index: 0, channels: 4, reg: 4 }];
    let in_names: Vec<String> = (0..attrs.len()).map(|_| "ATTR".to_string()).collect();
    for (k, n) in in_names.iter().enumerate() {
        ins.push(StreamElement { name: n, index: k as u32, channels: 4, reg: 8 + 4 * k as u8 });
    }
    let out_channels: Vec<u8> = vs_elements.iter().map(|x| x.2).collect();
    let vs_container = stream_vertex_container_typed(&words(&vertex_code(&out_channels)), &ins, &params, &comps);
    let vs = match victory_shader::emit::translate_with(&vs_container, shaders::options()) {
        Ok(s) => s,
        Err(e) => return ("HARNESS".into(), format!("our vertex shader: {e}")),
    };
    let names: Vec<(std::ffi::CString, u32)> = std::iter::once((std::ffi::CString::new("POSITION").unwrap(), 0))
        .chain((0..attrs.len()).map(|k| (std::ffi::CString::new("ATTR").unwrap(), k as u32)))
        .collect();
    let formats: Vec<u32> = rt_format.iter().map(|x| x.1).collect();
    let (mut g, _keep) = described_state(&names, &formats);
    if has_z {
        // Depth32Float with the test off (always) and writes on: the buffer then holds the exported
        // depth (or the rasterised z where the program exports none) wherever a fragment survives.
        let mut ds = vec![11u32, 1, 1, 8, 0, 0xff | 0xff << 8];
        ds.resize(16, 0);
        let b: Vec<u8> = ds.iter().flat_map(|w| w.to_le_bytes()).collect();
        // SAFETY: whole subobjects of the sizes `Graphics::read` takes.
        unsafe {
            g.read(11, b.as_ptr());
            g.read(16, [16u32, 40].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>().as_ptr());
        }
    }
    // The vertex buffer, in the last region of the pool: per vertex, POSITION then each attribute's value.
    const VB_REGION: u64 = REGIONS - 1;
    let mut vbytes = Vec::new();
    for q in 0..QUADS {
        let clip = quad_clip(q);
        for v in 0..3 {
            vbytes.extend(clip[v].iter().flat_map(|f| f.to_le_bytes()));
            for ((_, key, flat), chans) in elements.iter().zip(&chans) {
                let all = vertex_values(*key, q, *flat, seed)[v];
                let mut data = [0f32; 4];
                for (j, &c) in chans.iter().enumerate() {
                    data[j] = all[c];
                }
                vbytes.extend(data.iter().flat_map(|f| f.to_le_bytes()));
            }
        }
    }
    if slots.iter().any(|s| s.region == VB_REGION) {
        return ("HARNESS".into(), "too many resources".into());
    }
    let (res, gpu) = if let Some(snap) = real {
        match snapshot::pixel_gpu(snap, &mut t, cube, &vbytes, &uav_bases) {
            Ok(g) => (None, Some(g)),
            Err(e) => return ("HARNESS".into(), e),
        }
    } else {
        let at = (VB_REGION * REGION) as usize;
        pool_bytes[at..at + vbytes.len()].copy_from_slice(&vbytes);
        match make_resources(&mut t, &p, &slots, &pool_bytes) {
            Ok(r) => (Some(r), None),
            Err(e) => return e,
        }
    };
    let vb_va = gpu.as_ref().map_or(POOL_VA + VB_REGION * REGION, |g| g.extra_va);
    let Pipe::Render(pso, binding) = t.render_pipe(&vs, Some(&ps), &g, "oracle pixel") else {
        return ("REFUSED".into(), format!("no pipeline: {:?}", t.shaders.refused));
    };
    let colors: Vec<_> = rt_format
        .iter()
        .map(|(_, d)| {
            let mut desc = TextureDesc::d2(if *d == 3 { Format::Rgba32Uint } else { Format::Rgba32Float }, SIDE, SIDE);
            desc.render_target = true;
            t.host.texture(&desc).unwrap()
        })
        .collect();
    let depth = has_z.then(|| {
        let mut desc = TextureDesc::d2(Format::D32Float, SIDE, SIDE);
        desc.render_target = true;
        t.host.texture(&desc).unwrap()
    });
    let mut l = NativeList::default();
    match (&res, &gpu) {
        (Some(r), _) => l.set_heaps(Some(&r.heap), None),
        (_, Some(g)) => l.set_heaps(g.resource.as_ref(), g.sampler.as_ref()),
        _ => {}
    }
    l.set_render_targets(&colors, depth.as_ref());
    for c in &colors {
        l.clear_render_target(c, [0.0; 4]);
    }
    if let Some(d) = &depth {
        l.clear_depth(d, 1.0);
    }
    l.set_graphics_pipeline(&pso, Topology::Triangles);
    l.set_graphics_binding(binding.clone());
    l.set_vertex_buffer(0, vb_va);
    if let Some(res) = &res {
        let first = |root: u8| res.spans[&root];
        for &r in &res.roots {
            l.set_graphics_root_table(usize::from(r), &res.heap, first(r) as usize);
        }
        for d in p.layout.iter().filter(|l| l.root == RootType::Descriptor) {
            let at = slots.iter().find(|s| s.view && s.root == d.slot).map_or(POOL_VA, base_of);
            l.set_graphics_root_view(usize::from(d.slot), at);
        }
        for c in p.layout.iter().filter(|l| l.root == RootType::Constants) {
            let w: Vec<u32> = (0..c.sgprs).map(|k| user[usize::from(c.user_data) + k as usize]).collect();
            l.set_graphics_root_constants(usize::from(c.slot), &w);
        }
    } else if let (Some(snap), Some(g)) = (real, &gpu) {
        for (s, c) in &snap.constants {
            l.set_graphics_root_constants(*s as usize, c);
        }
        for (s, a) in &snap.views {
            l.set_graphics_root_view(*s as usize, *a);
        }
        for (slot, heap, at) in &g.tables {
            l.set_graphics_root_table(*slot as usize, heap, *at as usize);
        }
    }
    for q in 0..QUADS {
        let (x, y) = (2 * (q % (SIDE / 2)) as i32, 2 * (q / (SIDE / 2)) as i32);
        l.set_scissor(Some([x, y, x + 2, y + 2]));
        if let Err(e) = l.draw_instanced(3, 1, 3 * q as u32, 0) {
            return ("HARNESS".into(), format!("draw: {e}"));
        }
    }
    super::run(&t.host, &[&l]);
    if t.shaders.refusals() != 0 {
        return ("HARNESS".into(), format!("host refused: {:?}", t.shaders.refused));
    }
    if uav && !gpu.as_ref().is_some_and(|g| g.has_uav()) {
        return ("UNSUPPORTED".into(), format!("{} stores to memory outside the writable resources of the tables", outcome.log.stores.len()));
    }
    // The writable resources of the draw on both sides.
    let uav_res = gpu.as_ref().filter(|g| uav && g.has_uav()).map(|g| {
        let want = g.uav_console(&mut *mem);
        let mut got = g.uav_gpu(&mut t);
        // `VICTORY_PS_UAV_TAMPER=1`: flips a bit in the GPU's first dword (the judge must then fail).
        if std::env::var_os("VICTORY_PS_UAV_TAMPER").is_some() {
            if let Some(b) = got.iter_mut().find_map(|r| r.first_mut()) {
                *b ^= 1;
            }
            if let Some(w) = got.iter_mut().find_map(|r| r.get_mut(2)) {
                *w ^= 0x80;
            }
        }
        (g, want, got)
    });
    // Interval mode (real inputs only): the program rerun with every approximate result moved
    // -2/+2 ULP, and with filtered taps of half-class textures left unrounded (nominal, -2, +2):
    // the console may or may not round them to f16, Metal does. Lazy: only a differing value needs them.
    let interval_on = real.is_some() && oracle::interval::enabled();
    let mut extra: Option<Option<Vec<pixel::PixelOutcome>>> = None;
    let make_extra = || -> Option<Vec<pixel::PixelOutcome>> {
        let snap = real?;
        let mut v = Vec::new();
        for (bias, unrounded) in [(-2, false), (2, false), (0, true), (-2, true), (2, true)] {
            let (mut m, user) = snapshot::pixel_console(snap, &p).ok()?;
            oracle::set_bias(bias);
            oracle::set_f16_unrounded(unrounded);
            let r = pixel::run_pixels(&launch(user), &mut *m, &mut oracle::LinearImages, steps);
            oracle::set_bias(0);
            oracle::set_f16_unrounded(false);
            v.push(r.ok()?);
        }
        Some(v)
    };
    // The console's writable resources after each biased rerun (-2, +2 ULP, then the f16-sample runs).
    let uav_runs = |g: &snapshot::PixelGpu| -> Vec<Vec<Vec<u8>>> {
        let Some(snap) = real else { return vec![] };
        let mut v = Vec::new();
        for (bias, unrounded) in [(-2, false), (2, false), (0, true), (-2, true), (2, true)] {
            let Ok((mut m, user)) = snapshot::pixel_console(snap, &p) else { return vec![] };
            oracle::set_bias(bias);
            oracle::set_f16_unrounded(unrounded);
            let r = pixel::run_pixels(&launch(user), &mut *m, &mut oracle::LinearImages, steps);
            oracle::set_bias(0);
            oracle::set_f16_unrounded(false);
            if r.is_err() {
                return vec![];
            }
            v.push(g.uav_console(&mut *m));
        }
        v
    };
    let uav_v = uav_res.as_ref().map(|(g, want, got)| {
        let first = g.uav_judge(want, got, &outcome.log, &outcome.taint, &[]);
        if first.strict || !interval_on {
            first
        } else {
            g.uav_judge(want, got, &outcome.log, &outcome.taint, &uav_runs(g))
        }
    });
    // Planes compared: the colour targets, then (a program with an mrtz export) the depth plane,
    // whose channel 0 is the depth and channel 1 the coverage bit 0 (GPU: a fragment survived,
    // seen as the depth buffer no longer holding its clear value 1.0; the rasterised z is 0.25).
    let nplanes = colors.len() + usize::from(depth.is_some());
    let tgt = |k: usize| if k < colors.len() { k as u8 } else { 8 };
    let near_nominal: Vec<Vec<bool>> = (0..nplanes).map(|k| near_grid(&outcome, tgt(k))).collect();
    // Per gate: values it fails, values it passes only by a near compare, worst ULP of the failures.
    let (mut iv_fail, mut iv_near, mut f16_fail, mut f16_near) = (0usize, 0usize, 0usize, 0usize);
    let (mut rem_ulp, mut n_all) = (0u32, 0usize);
    // Compare.
    let packed11 = packs_rg11b10(&p.patched_code().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u32>>());
    let mut parts = Vec::new();
    let (mut approx_only, mut denormal_only, mut nan_only) = (true, true, true);
    let (mut maxulp, mut tolerated, mut compared) = (0u32, 0usize, 0usize);
    for k in 0..nplanes {
        let zp = k >= colors.len();
        let gpu: Vec<u32> = if zp {
            let mut raw = vec![0u8; SIDE * SIDE * 4];
            t.host.backend.read_texture(depth.as_ref().unwrap(), 0, 0, &mut raw, SIDE * 4, 0);
            raw.chunks(4)
                .flat_map(|b| {
                    let z = u32::from_le_bytes(b.try_into().unwrap());
                    [z, u32::from(z != 1.0f32.to_bits()), 0, 0]
                })
                .collect()
        } else {
            let mut raw = vec![0u8; SIDE * SIDE * 16];
            t.host.backend.read_texture(&colors[k], 0, 0, &mut raw, SIDE * 16, 0);
            raw.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let want = plane_grid(&outcome, k, colors.len());
        let (mut n, mut first) = (0usize, None);
        for px in 0..SIDE * SIDE {
            let (vals, en, mut ap) = want[px].unwrap_or(([0; 4], if zp { 0 } else { 0xF }, [false; 4]));
            if zp {
                ap[1] = false;
            }
            for ch in 0..4 {
                if en >> ch & 1 == 0 {
                    continue;
                }
                // A fragment the coverage mask drops writes no depth.
                if zp && ch == 0 && en & 2 != 0 && vals[1] == 0 {
                    continue;
                }
                compared += 1;
                let (a, b) = (vals[ch], gpu[4 * px + ch]);
                if k == 0 && !zp {
                    GRID.with(|g| g.borrow_mut().as_mut().map(|v| v.push((px, ch, a, b))));
                }
                if a == b {
                    continue;
                }
                // An integer target the program packs R11G11B10 into: compared per field, in field units.
                let int_ch = if zp { ch == 1 } else { rt_format[k].1 == 3 };
                let packed = !zp && packed11 && int_ch;
                let f_near = packed && field_units(&RG11B10, a, b) <= 2;
                maxulp = maxulp.max(if packed { field_units(&RG11B10, a, b) } else { oracle::compare::ulps(a, b) });
                if std::env::var_os("VICTORY_PS_DUMP").is_some() {
                    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
                    static SEEN: AtomicUsize = AtomicUsize::new(0);
                    if SEEN.fetch_add(1, Relaxed) < 20 {
                        let h = |x: u32| f32::from_bits(x).to_bits() & 0x1FFF == 0;
                        eprintln!("DUMP t{k} px{px} ch{ch} interp {a:#010x} gpu {b:#010x} interp_f16={} gpu_f16={}", h(a), h(b));
                    }
                }
                // The strict tolerance of an approximate value: 2 ULP, or both zero/denormal (the
                // legacy `close` below adds 2^-8 of the magnitude for filtered texels).
                if !(ap[ch] && (f_near || !packed && oracle::compare::ulps(a, b) <= oracle::compare::ULPS || a & 0x7F80_0000 == 0 && b & 0x7F80_0000 == 0)) {
                    n_all += 1;
                if interval_on {
                    let ex = extra.get_or_insert_with(make_extra).as_ref();
                    let at = |o: &pixel::PixelOutcome| plane_grid(o, k, colors.len())[px].map_or(a, |x| x.0[ch]);
                    let (mut r_i, mut r_f, mut near) = (vec![a], vec![a], near_nominal[k][px]);
                    if let Some(ex) = ex {
                        for (j, o) in ex.iter().enumerate() {
                            let v = at(o);
                            r_f.push(v);
                            if j < 2 {
                                r_i.push(v);
                            }
                            near |= near_grid(o, tgt(k))[px];
                        }
                    }
                    let units = if packed {
                        RG11B10.iter().scan(0, |at, &w| { let u = oracle::interval::Unit { shift: *at, width: w, float: false }; *at += w; Some(u) }).collect()
                    } else if int_ch {
                        vec![oracle::interval::Unit { shift: 0, width: 32, float: false }]
                    } else {
                        oracle::interval::F32.to_vec()
                    };
                    let judge = |runs: &[u32], fail: &mut usize, by_near: &mut usize| {
                        if ex.is_none() || !oracle::interval::passes(ap[ch], &units, runs, false, b) {
                            if ex.is_some() && oracle::interval::passes(ap[ch], &units, runs, near, b) {
                                *by_near += 1;
                            } else {
                                *fail += 1;
                                return false;
                            }
                        }
                        true
                    };
                    judge(&r_i, &mut iv_fail, &mut iv_near);
                    if !judge(&r_f, &mut f16_fail, &mut f16_near) {
                        rem_ulp = rem_ulp.max(oracle::compare::ulps(a, b));
                    }
                }
                }
                if ap[ch] && (f_near || !packed && oracle::compare::close(a, b)) {
                    tolerated += 1;
                    continue;
                }
                n += 1;
                if std::env::var_os("VICTORY_PS_VERBOSE").is_some() && n <= 24 {
                    eprintln!("  target {k} pixel ({}, {}) ch {ch}: console {a:#010x} ({}) GPU {b:#010x} ({}){}", px % SIDE, px / SIDE, f32::from_bits(a), f32::from_bits(b), if ap[ch] { " approx" } else { "" });
                }
                approx_only &= ap[ch];
                denormal_only &= oracle::compare::denormal_only(a, b);
                nan_only &= f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan();
                first.get_or_insert((px, ch, a, b));
            }
        }
        if let Some((px, ch, a, b)) = first {
            parts.push(format!(
                "target {k}: {n} values differ, first pixel ({}, {}) channel {ch}: console {a:#010x} ({}) GPU {b:#010x} ({})",
                px % SIDE,
                px / SIDE,
                f32::from_bits(a),
                f32::from_bits(b)
            ));
        }
    }
    if let Some(u) = &uav_v {
        // Not strict, but every differing dword approximate and within the legacy tolerance: tolerated.
        if !u.strict && u.legacy {
            tolerated += u.dwords;
        } else if !u.strict {
            parts.push(format!("UAV {}", u.detail));
            approx_only &= u.verdict == "MISMATCH-APPROX";
            denormal_only &= u.verdict == "MISMATCH-DENORMAL";
            nan_only &= u.verdict == "MISMATCH-NAN";
        }
    }
    let uav_gate = |f: fn(&snapshot::UavVerdict) -> bool| uav_v.as_ref().is_none_or(f);
    let cover = format!(
        "{} waves, {} steps, targets {used_targets:?}, {compared} values compared, {} inputs{}",
        outcome.waves,
        outcome.steps,
        inputs.len(),
        uav_v.as_ref().map_or(String::new(), |u| format!(", uav {} stores {} dwords differ, {} console dwords not zero", outcome.log.stores.len(), u.dwords, uav_res.as_ref().map_or(0, |r| r.1.iter().map(|b| b.chunks(4).filter(|c| c.iter().any(|&x| x != 0)).count()).sum::<usize>())))
    );
    // Gates: strict (every differing value within the strict tolerance), interval, interval + the
    // f16-sample bias. A near compare may excuse at most 1% of the differing values (16 always).
    let near_ok = |by: usize| by <= 16 || by * 100 <= n_all;
    let legacy_ok = parts.is_empty();
    let strict_ok = n_all == 0 && uav_gate(|u| u.strict);
    let iv_ok = (n_all == 0 || interval_on && iv_fail == 0 && near_ok(iv_near)) && uav_gate(|u| u.interval);
    let f16_ok = (n_all == 0 || interval_on && f16_fail == 0 && near_ok(f16_near)) && uav_gate(|u| u.interval16);
    let gates = format!("gate strict={} interval={} iv16={} legacy={} remulp={rem_ulp} ops={ops}", strict_ok as u8, iv_ok as u8, f16_ok as u8, legacy_ok as u8);
    let cover = format!("{cover}; {gates}");
    if parts.is_empty() {
        if tolerated > 0 {
            return ("MISMATCH-APPROX".into(), format!("{tolerated} approximate values within tolerance; maxulp {maxulp}; {cover}"));
        }
        return ("MATCH".into(), cover);
    }
    let v = if nan_only {
        "MISMATCH-NAN"
    } else if denormal_only {
        "MISMATCH-DENORMAL"
    } else if approx_only {
        "MISMATCH-APPROX"
    } else {
        "MISMATCH"
    };
    let tail = if v == "MISMATCH-APPROX" { format!("; maxulp {maxulp}") } else { String::new() };
    (v.into(), format!("{}{tail}; {cover}", parts.join("; ")))
}

#[test]
#[ignore]
fn oracle_pixels() {
    let Ok(dir) = std::env::var("VICTORY_PS_DIR") else { return };
    let out = std::env::var("VICTORY_PS_OUT").expect("VICTORY_PS_OUT");
    let only: Option<Vec<String>> = std::env::var("VICTORY_PS_LIST").ok().map(|l| l.split(',').map(|h| h.trim().to_string()).collect());
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    names.sort();
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).unwrap();
    for path in names {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let hash = stem.trim_start_matches("pixel_").to_string();
        if only.as_ref().is_some_and(|o| !o.iter().any(|h| hash.starts_with(h.as_str()))) {
            continue;
        }
        let c = std::fs::read(&path).unwrap();
        let (v, d) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| judge_pixel(&c, None, None)))
            .unwrap_or_else(|_| ("HARNESS".into(), "panic".into()));
        let line = format!("{hash}\t1\tgpu\t{v}\t{}", d.replace(['\t', '\n'], " "));
        println!("{line}");
        writeln!(f, "{line}").unwrap();
    }
}

/// A pixel shader of ours (guessed container, hand-assembled GFX10): attr0.xyzw interpolated
/// into mrt0, attr1.xy into mrt1: the judge's own plumbing, which must MATCH bit for bit.
#[test]
#[ignore]
fn oracle_pixel_calibration() {
    let code: [u32; 14] = [
        0xBEFC_0300, // s_mov_b32 m0, s0
        0xC808_0000, 0xC809_0001, // v_interp_p1/p2 v2, v0/v1, attr0.x
        0xC80C_0100, 0xC80D_0101, // v3 attr0.y
        0xC810_0200, 0xC811_0201, // v4 attr0.z
        0xC814_0300, 0xC815_0301, // v5 attr0.w
        0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
        0xBF81_0000, 0xBF81_0000, 0xBF81_0000,
    ];
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    let c = victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &words(&code), &meta).unwrap();
    let (v, d) = judge_pixel(&c, None, None);
    println!("calibration\t{v}\t{d}");
    assert_eq!(v, "MATCH", "{d}");
}

/// A container's pixel program, disassembled (`VICTORY_PS_FILE=<container>`), one instruction a
/// line with its offset, after the program's inputs and the signatures.
#[test]
#[ignore]
fn oracle_pixel_asm() {
    let Ok(path) = std::env::var("VICTORY_PS_FILE") else { return };
    let c = std::fs::read(path).unwrap();
    let p = oracle::container_program(&c).unwrap();
    println!("# {:?} wave64={} vgprs={} io={:?}", p.stage, p.wave64, p.vgprs, p.io);
    println!("# used {:?}", p.used);
    println!("# layout {:?}", p.layout);
    println!("# ISG1 {:?}", sig(&c, FourCC::ISG1));
    println!("# OSG1 {:?}", sig(&c, FourCC::OSG1));
    for i in victory_shader::gfx10::decode(&p.patched_code()).unwrap() {
        println!("{:04x}: {}", i.offset, i.text(p.wave64));
    }
}

/// How often Metal's interpolation is not exact for the judge's data: the calibration shader over
/// seeds 1..=`VICTORY_PS_SEEDS` (default 30) under the current `VICTORY_PS_SCHEME`.
#[test]
#[ignore]
fn oracle_pixel_calibration_sweep() {
    let n: u64 = std::env::var("VICTORY_PS_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    let code: [u32; 14] = [
        0xBEFC_0300, 0xC808_0000, 0xC809_0001, 0xC80C_0100, 0xC80D_0101, 0xC810_0200, 0xC811_0201, 0xC814_0300, 0xC815_0301,
        0xF800_180F, 0x0504_0302, 0xBF81_0000, 0xBF81_0000, 0xBF81_0000,
    ];
    let mut meta = [0u8; 0x10];
    meta[12] = 0x40;
    let c = victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &words(&code), &meta).unwrap();
    let mut bad = 0;
    for seed in 1..=n {
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("VICTORY_PS_SEED", seed.to_string()) };
        let (v, d) = judge_pixel(&c, None, None);
        if v != "MATCH" {
            bad += 1;
            println!("seed {seed}: {v} {d}");
        }
    }
    println!("calibration sweep: {bad} of {n} seeds not exact");
}

/// The pixel judge over the REAL bindings of draws (`victory replay --oracle-extract` of pixel
/// hashes): `VICTORY_PS_SNAPS=<folder of <hash>-1.snap> VICTORY_PS_OUT=<tsv> [VICTORY_PS_LIST=<hash>,..]`.
#[test]
#[ignore]
fn oracle_pixels_real() {
    let Ok(dir) = std::env::var("VICTORY_PS_SNAPS") else { return };
    let out = std::env::var("VICTORY_PS_OUT").expect("VICTORY_PS_OUT");
    let only: Option<Vec<String>> = std::env::var("VICTORY_PS_LIST").ok().map(|l| l.split(',').map(|h| h.trim().to_string()).collect());
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "snap")).collect();
    names.sort();
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).unwrap();
    let (mut tally, mut legacy) = ((0usize, 0usize, 0usize, 0usize), 0usize);
    let mut fails: Vec<(u32, String)> = Vec::new();
    for path in names {
        let hash = path.file_stem().unwrap().to_string_lossy().trim_end_matches("-1").to_string();
        if only.as_ref().is_some_and(|o| !o.iter().any(|h| hash.starts_with(h.as_str()))) {
            continue;
        }
        if std::env::var_os("VICTORY_PS_FMTS").is_some() {
            if let Ok(snap) = snapshot::load(&path) {
                for (slot, _, entries) in &snap.tables {
                    for (e, entry) in entries {
                        match entry {
                            snapshot::Entry::Image { format, dim, width, height, layers, depth, .. } => println!("FMT {hash} t{slot}[{e}] image {format:?} dim{dim} {width}x{height} l{layers} d{depth}"),
                            snapshot::Entry::Sampler(w) => println!("FMT {hash} t{slot}[{e}] sampler {:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3]),
                            _ => {}
                        }
                    }
                }
            }
            continue;
        }
        // SAFETY: single-threaded test.
        unsafe { std::env::set_var("VICTORY_PS_CUR", &hash) };
        let (v, d) = match snapshot::load(&path) {
            Err(e) => ("HARNESS".to_string(), format!("unreadable: {e}")),
            Ok(snap) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| judge_pixel(&snap.container.0.clone(), None, Some(&snap))))
                .unwrap_or_else(|_| ("HARNESS".into(), "panic".into())),
        };
        let gate = |key: &str| d.split("gate ").nth(1).is_some_and(|g| g.contains(&format!("{key}=1")));
        if d.contains("gate strict=") {
            tally.0 += 1;
            tally.1 += usize::from(gate("strict"));
            tally.2 += usize::from(gate("interval"));
            tally.3 += usize::from(gate("iv16"));
            legacy += usize::from(gate("legacy"));
            if !gate("iv16") {
                let num = d.split("remulp=").nth(1).and_then(|x| x.split(' ').next()?.parse::<u32>().ok()).unwrap_or(0);
                let ops = d.split("ops=").nth(1).unwrap_or("?").split([' ', ';']).next().unwrap_or("?").to_string();
                fails.push((num, ops));
            }
        }
        let line = format!("{hash}\t1\tgpu\t{v}\t{}", d.replace(['\t', '\n'], " "));
        println!("{line}");
        writeln!(f, "{line}").unwrap();
    }
    let n = tally.0;
    println!("PS GATE strict {}/{n}", tally.1);
    println!("PS GATE legacy-close(2^-8 filtered tolerance) {legacy}/{n}");
    println!("PS GATE interval {}/{n}", tally.2);
    println!("PS GATE interval+f16sample {}/{n}", tally.3);
    let mut ulps: Vec<u32> = fails.iter().map(|x| x.0).collect();
    ulps.sort_unstable();
    println!("PS FAIL {} still failing, median maxulp {}", ulps.len(), ulps.get(ulps.len() / 2).copied().unwrap_or(0));
    let mut groups: std::collections::BTreeMap<&str, usize> = Default::default();
    for (_, g) in &fails {
        *groups.entry(g).or_default() += 1;
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1));
    for (g, c) in groups.iter().take(6) {
        println!("PS FAIL group {g}: {c}");
    }
}

/// Dumps one real texture per format from the snapshots (`VICTORY_PS_SNAPS`) to `VICTORY_TEXEL_DIR`
/// (`<fmt>.bin`: width, height, the first 4 rows of the layer-0 blocks) and the interpreter's decode of its
/// first 16 x 4 texels (`<fmt>.interp`: one line per texel, four f32 bit patterns).
#[test]
#[ignore]
fn oracle_texel_dump() {
    let Ok(dir) = std::env::var("VICTORY_PS_SNAPS") else { return };
    let out = std::path::PathBuf::from(std::env::var("VICTORY_TEXEL_DIR").expect("VICTORY_TEXEL_DIR"));
    let mut seen = std::collections::HashSet::new();
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    names.sort();
    for path in names {
        let Ok(snap) = snapshot::load(&path) else { continue };
        for (_, _, entries) in &snap.tables {
            for (_, entry) in entries {
                let snapshot::Entry::Image { format, width, height, layers, depth, bytes, .. } = entry else { continue };
                let name = format!("{format:?}");
                if *width < 16 || *height < 4 || seen.contains(&name) {
                    continue;
                }
                let Some((fmt, _)) = crate::native::capture::oracle::image_format(*format) else { continue };
                let data = &bytes.0;
                let row = format.row_bytes(*width as usize);
                let stride = data.len() / (*layers).max(1) as usize;
                let _ = depth;
                if stride < row * (4usize.div_ceil(format.block().0)) {
                    continue;
                }
                let brows = 4usize.div_ceil(format.block().0);
                let head = &data[..row * brows];
                seen.insert(name.clone());
                let mut bin = Vec::new();
                bin.extend_from_slice(&width.to_le_bytes());
                bin.extend_from_slice(&height.to_le_bytes());
                bin.extend_from_slice(head);
                std::fs::write(out.join(format!("{name}.bin")), bin).unwrap();
                let mut txt = String::new();
                let bb = oracle::image::texel_bytes(fmt).unwrap() as usize;
                let b = oracle::image::block_size(fmt) as usize;
                for y in 0..4usize {
                    for x in 0..16usize {
                        let at = ((y / b) * (*width as usize / b).max(1) + x / b) * bb;
                        let v = oracle::image::decode_raw(fmt, &head[at..], x as u32, y as u32).unwrap();
                        txt += &format!("{x} {y} {:08x} {:08x} {:08x} {:08x}\n", v[0], v[1], v[2], v[3]);
                    }
                }
                std::fs::write(out.join(format!("{name}.interp")), txt).unwrap();
                println!("dumped {name} fmt {fmt} {width}x{height}");
            }
        }
    }
}

/// Per pixel: whether its lane had decided a compare of near-equal approximate values.
/// The console's plane `k`: colour target `k` below `ncolor`, else the depth plane built from the mrtz
/// export (channel 0: depth clamped to 0..1; channel 1: bit 0 of the coverage mask).
fn plane_grid(o: &pixel::PixelOutcome, k: usize, ncolor: usize) -> Grid {
    if k < ncolor {
        return console_grid(o, k as u8);
    }
    let mut g: Grid = vec![None; SIDE * SIDE];
    for e in o.exports.iter().filter(|e| e.target == 8) {
        for lane in 0..e.vals.len() {
            let px = o.pixel_of[e.wave as usize][lane];
            if e.exec >> lane & 1 == 0 || px == u32::MAX {
                continue;
            }
            let (mut v, mut en, mut ap) = g[px as usize].unwrap_or(([0; 4], 0, [false; 4]));
            if e.en & 1 != 0 {
                v[0] = f32::from_bits(e.vals[lane][0]).clamp(0.0, 1.0).to_bits();
                en |= 1;
                ap[0] = e.approx[lane][0];
            }
            if e.en & 4 != 0 {
                v[1] = e.vals[lane][2] & 1;
                en |= 2;
                ap[1] = e.approx[lane][2];
            }
            g[px as usize] = Some((v, en, ap));
        }
    }
    g
}
fn near_grid(o: &pixel::PixelOutcome, target: u8) -> Vec<bool> {
    let mut g = vec![false; SIDE * SIDE];
    for e in o.exports.iter().filter(|e| e.target == target) {
        for lane in 0..e.vals.len() {
            let px = o.pixel_of[e.wave as usize][lane];
            if e.exec >> lane & 1 != 0 && px != u32::MAX {
                g[px as usize] = e.near >> lane & 1 != 0;
            }
        }
    }
    g
}
/// The approximate operation kinds a pixel shader contains, for grouping what still fails.
fn approx_ops(p: &victory_shader::native::NativeProgram) -> String {
    let Ok(ins) = victory_shader::gfx10::decode(&p.patched_code()) else { return "?".into() };
    let txt: Vec<String> = ins.iter().map(|i| i.text(p.wave64)).collect();
    let mut found = Vec::new();
    for k in ["image_sample", "image_load", "v_rcp", "v_rsq", "v_sqrt", "v_exp", "v_log", "v_sin", "v_cos"] {
        if txt.iter().any(|t| t.starts_with(k)) {
            found.push(k);
        }
    }
    if found.is_empty() { "none".into() } else { found.join("+") }
}

#[cfg(test)]
mod packed_tests {
    use super::*;
    #[test]
    fn packed_fields_are_compared_in_their_own_units() {
        // The measured pair: the 10-bit blue field differs by 1 (bit 22), red and green equal.
        assert_eq!(field_units(&RG11B10, 0x50d3_a508, 0x5113_a508), 1);
        assert_eq!(field_units(&RG11B10, 0x5b56_55b0, 0x5b96_55b0), 1);
        // One unit in green (bit 11) and 3 in red: the largest counts.
        assert_eq!(field_units(&RG11B10, 0x0000_0000, 0x0000_0803), 3);
        assert_eq!(field_units(&RG11B10, 0x7ff, 0x7ff), 0);
        assert!(packs_rg11b10(&[1, 0xffc0_0000, 2, 0x003f_f000]));
        assert!(!packs_rg11b10(&[0xffc0_0000]));
    }
}
/// The implicit level of detail, against the analytic one. Takes a snapshot of a real pixel
/// shader whose first `image_sample` reads its coordinates straight from `attr2.xy`
/// (`VICTORY_LOD_SNAP=<snapshot>`; game data, never committed), keeps the code up to that sample,
/// exports the sampled colour, gives the sampler no bias and a linear mip filter, and the
/// texture four mips of constant colours (R 32, 96, 160, 224 per level). The coordinates are
/// `u0 + 4 g (i, j)` per quad, i.e. `g` a pixel: g = k / 64 on a 64-texel texture is k texels a
/// pixel, level of detail log2 k (D3D). Prints, per k, the interpreter's and the GPU's mean R and
/// the analytic one; asserts both within 2^-6 of it.
#[test]
#[ignore]
fn oracle_pixel_lod_micro() {
    let Ok(path) = std::env::var("VICTORY_LOD_SNAP") else { return };
    let mut snap = snapshot::load(std::path::Path::new(&path)).unwrap();
    let p = oracle::container_program(&snap.container.0).unwrap();
    let ins = victory_shader::gfx10::decode(&p.patched_code()).unwrap();
    let at = ins.iter().position(|i| i.text(p.wave64).starts_with("image_sample ")).expect("a sample");
    let end = ins.get(at + 1).map_or(p.code.len(), |i| i.offset);
    let mut new: Vec<u8> = p.code[..end].to_vec();
    // The sampler: bias 0 (the literal's low 14 bits), mip filter linear, both filters linear.
    for w in new.chunks_exact_mut(4) {
        if u32::from_le_bytes(w.try_into().unwrap()) == 0x1850_3f80 {
            w.copy_from_slice(&0x1850_0000u32.to_le_bytes());
        }
    }
    // s_waitcnt vmcnt(0); exp mrt0 v5, v6, v7, v5 done vm; s_endpgm.
    new.extend(words(&[0xBF8C_0F70, 0xF800_180F, 0x0507_0605, 0xBF81_0000]));
    // A guessed-pipeline container of the shortened code with the original's resource records
    // (the real container holds the code zlib-packed).
    let mut meta = vec![0u8; 0x10];
    meta[12] = 0x40;
    for u in &p.used {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4] = match u.kind {
            ResourceType::Srv => 0,
            ResourceType::Sampler => 1,
            ResourceType::Cbv => 2,
            ResourceType::Uav => 3,
            ResourceType::Other(n) => n,
        };
        r[5] = match u.root {
            RootType::Constants => 0,
            RootType::Descriptor => 1,
            RootType::Table => 3,
            RootType::ImmediateSampler => 4,
            _ => panic!("root {:?}", u.root),
        };
        r[8..12].copy_from_slice(&u.table_offset_dwords.to_le_bytes());
        r[12..16].copy_from_slice(&u.lower_bound.to_le_bytes());
        (r[20], r[21], r[22]) = (u.dwords, u.user_data, u.slot);
        meta.extend(r);
    }
    let mut end = [0u8; 32];
    end[0] = 0x43;
    meta.extend(end);
    snap.container = Bytes(victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &new, &meta).unwrap());
    // The texture of the sample: s[0:7] is entry 3 of the table s9 points at (0x60 / 32).
    let mut levels_bytes = Vec::new();
    for (l, r) in [32u8, 96, 160, 224].into_iter().enumerate() {
        let side = 64usize >> l;
        for _ in 0..side * side {
            levels_bytes.extend([r, 255 - r, 128, 255]);
        }
    }
    let image = snapshot::Entry::Image {
        format: Format::Rgba8Unorm,
        dim: 0,
        width: 64,
        height: 64,
        layers: 1,
        depth: 1,
        unordered: false,
        levels: 4,
        bytes: Bytes(levels_bytes),
    };
    let mut replaced = 0;
    for (_, sampler, entries) in snap.tables.iter_mut().filter(|t| !t.1) {
        let _ = sampler;
        for (e, entry) in entries.iter_mut() {
            if *e == 3 && matches!(entry, snapshot::Entry::Image { .. }) {
                *entry = image.clone();
                replaced += 1;
            }
        }
    }
    assert_eq!(replaced, 1, "the table of the sample: {:?}", snap.tables.iter().map(|t| (t.0, t.1, t.2.iter().map(|e| e.0).collect::<Vec<_>>())).collect::<Vec<_>>());
    let mean_r = |v: &[(usize, usize, u32, u32)], side: usize| -> f64 {
        let r: Vec<f64> = v.iter().filter(|x| x.1 == 0).map(|x| f64::from(f32::from_bits(if side == 0 { x.2 } else { x.3 }))).collect();
        r.iter().sum::<f64>() / r.len().max(1) as f64
    };
    let mut bad = Vec::new();
    for k in [1.0f32, 1.5, 2.0, 3.0, 4.0, 8.0] {
        let g = k / 64.0;
        let u = |a: f32| [a, a, 0.0, 0.0];
        let _ = u;
        FORCED.with(|f| *f.borrow_mut() = Some([[0.25, 0.25, 0.25, 1.0], [0.25 + 4.0 * g, 0.25, 0.25, 1.0], [0.25, 0.25 + 4.0 * g, 0.25, 1.0]]));
        GRID.with(|g| *g.borrow_mut() = Some(Vec::new()));
        let (v, d) = judge_pixel(&snap.container.0.clone(), None, Some(&snap));
        let grid = GRID.with(|g| g.borrow_mut().take().unwrap());
        let lam = f64::from(k).log2();
        let (l0, fr) = (lam.floor() as usize, lam.fract());
        let level_r = |l: usize| f64::from([32u8, 96, 160, 224][l.min(3)]) / 255.0;
        let want = if fr == 0.0 { level_r(l0) } else { level_r(l0) * (1.0 - fr) + level_r(l0 + 1) * fr };
        let (i, gp) = (mean_r(&grid, 0), mean_r(&grid, 1));
        println!("LOD k={k} lod={lam:.3} expected R {want:.4} interp {i:.4} gpu {gp:.4} ({v})");
        if (i - want).abs() > 1.0 / 64.0 || (gp - want).abs() > 1.0 / 64.0 {
            bad.push(format!("k={k}: expected {want:.4}, interp {i:.4}, gpu {gp:.4} ({v}: {d})"));
        }
    }
    FORCED.with(|f| *f.borrow_mut() = None);
    assert!(bad.is_empty(), "{bad:#?}");
}
/// Which pixel of a quad is which lane, and the sign and order of the quad derivatives, on both
/// sides (interpreter and GPU) against the analytic values. A tiny pixel shader (no resources)
/// reads SV_Position (v2, v3 behind one barycentric pair) and exports four values per variant:
///  0: x, y, lane id & 3 (`v_mbcnt`), x of lane 1 of the quad (`quad_perm:[1,1,1,1]`);
///  1: x and y of lane 1, x and y of lane 2 (`quad_perm:[2,2,2,2]`);
///  2: ddx(x), ddy(x), ddx(8 y), ddy(8 y), as the compiler writes them (`quad_perm` minus lane 0).
/// Expected for the pixel (x, y) of the quad (x0, y0): lane = (x - x0) + 2 (y - y0).
#[test]
#[ignore]
fn oracle_pixel_quad_micro() {
    let nop = 0xBF80_0000u32;
    let dpp = |dst: u32, src: u32, q: u32| [0x7E00_02FA | dst << 17, 0xFF08_0000 | q << 8 | src];
    let q = |a: u32, b: u32, c: u32, d: u32| a | b << 2 | c << 4 | d << 6;
    let (l1, l2, l0) = (q(1, 1, 1, 1), q(2, 2, 2, 2), q(0, 0, 0, 0));
    let exp = [0xF800_180Fu32, 0x0706_0504];
    let end = 0xBF81_0000u32;
    // SPI_PS_INPUT_ADDR is inferred from the registers read: v0..v3 = SV_Position x, y, z, w (no barycentrics).
    let head = [0x0614_0702u32];
    // ds_swizzle_b32 in quad-perm mode (offset 0x8000 | perm), the form the compiler uses for derivatives.
    let sw = |dst: u32, src: u32, q: u32| [0xD8D4_8000 | q, src | dst << 24];
    let wait = 0xBF8C_C07Fu32;
    let mut variants: Vec<Vec<u32>> = Vec::new();
    // 0
    let mut c = head.to_vec();
    // v4 = v2 (x); v5 = v3 (y): v_mov_b32 v4, v2 = 0x7E000200|4<<17|0x102; v_mov_b32 v5, v3
    c.extend([0x7E00_0200 | 4 << 17 | 0x100, 0x7E00_0200 | 5 << 17 | 0x101]);
    // lane id: mbcnt lo/hi, and 3, to float
    c.extend([0xD765_0006, 0x0001_00C1, 0xD766_0006, 0x0002_0CC1, 0x360C_0C83, 0x7E0C_0D06]);
    c.push(nop);
    c.extend(dpp(7, 0, l1));
    c.extend(exp);
    c.push(end);
    variants.push(c);
    // 1
    let mut c = head.to_vec();
    c.push(nop);
    c.extend(dpp(4, 0, l1));
    c.extend(dpp(5, 1, l1));
    c.extend(dpp(6, 0, l2));
    c.extend(dpp(7, 1, l2));
    c.extend(exp);
    c.push(end);
    variants.push(c);
    // 2: v8/v9 lane 1 and lane 2 of x, v10 lane 0 of x; v11 = 8 y; v12.. likewise
    let mut c = head.to_vec();
    c.push(nop);
    c.extend(dpp(8, 0, l1));
    c.extend(dpp(9, 0, l2));
    c.extend(dpp(10, 0, l0));
    // v11 = 4.0 * v3 (v_mul_f32 = op 8), v11 = 2.0 * v11
    c.extend([0x1000_0000 | 11 << 17 | 1 << 9 | 0xF6, 0x1000_0000 | 11 << 17 | 11 << 9 | 0xF4]);
    c.push(nop);
    c.extend(dpp(12, 11, l1));
    c.extend(dpp(13, 11, l2));
    c.extend(dpp(14, 11, l0));
    // v4 = v8 - v10 (v_sub_f32 op 4), v5 = v9 - v10, v6 = v12 - v14, v7 = v13 - v14
    let sub = |d: u32, a: u32, b: u32| 0x0800_0000 | d << 17 | b << 9 | (0x100 + a);
    c.extend([sub(4, 8, 10), sub(5, 9, 10), sub(6, 12, 14), sub(7, 13, 14)]);
    c.extend(exp);
    c.push(end);
    variants.push(c);
    // 3: as 1 through ds_swizzle
    let mut c = head.to_vec();
    c.extend(sw(4, 0, l1));
    c.extend(sw(5, 1, l1));
    c.extend(sw(6, 0, l2));
    c.extend(sw(7, 1, l2));
    c.push(wait);
    c.extend(exp);
    c.push(end);
    variants.push(c);
    // 4: as 2 through ds_swizzle
    let mut c = head.to_vec();
    c.extend(sw(8, 0, l1));
    c.extend(sw(9, 0, l2));
    c.extend(sw(10, 0, l0));
    c.extend([0x1000_0000 | 11 << 17 | 1 << 9 | 0xF6, 0x1000_0000 | 11 << 17 | 11 << 9 | 0xF4]);
    c.extend(sw(12, 11, l1));
    c.extend(sw(13, 11, l2));
    c.extend(sw(14, 11, l0));
    c.push(wait);
    c.extend([sub(4, 8, 10), sub(5, 9, 10), sub(6, 12, 14), sub(7, 13, 14)]);
    c.extend(exp);
    c.push(end);
    variants.push(c);
    // 5: attribute interpolation with an anisotropic plane (FORCED below: P10 = 1, P20 = 8, so the
    // value is 0.25 + i + 8 j): the lane classes tell whether i and j mean the same on both sides.
    let mut c = vec![0xC810_0000u32, 0xC811_0001];
    c.extend([0x7E00_0200 | 5 << 17 | 4 | 0x100, 0x7E00_0200 | 6 << 17 | 4 | 0x100, 0x7E00_0200 | 7 << 17 | 4 | 0x100]);
    c.extend(exp);
    c.push(end);
    variants.push(c);
    for (n, code) in variants.iter().enumerate() {
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        let mut e = [0u8; 32];
        e[0] = 0x43;
        meta.extend(e);
        if std::env::var_os("VICTORY_PS_DUMP").is_some() {
            let ins = victory_shader::gfx10::decode(&words(code)).unwrap();
            println!("{:?}", ins.iter().map(|i| i.text(true)).collect::<Vec<_>>());
        }
        let container =
            victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &words(code), &meta).unwrap();
        GRID.with(|g| *g.borrow_mut() = Some(Vec::new()));
        FORCED.with(|f| *f.borrow_mut() = Some([[0.25; 4], [1.25; 4], [8.25; 4]]));
        let (v, d) = judge_pixel(&container, None, None);
        FORCED.with(|f| *f.borrow_mut() = None);
        let grid = GRID.with(|g| g.borrow_mut().take().unwrap_or_default());
        println!("QUAD variant {n}: verdict {v} {d} ({} values)", grid.len());
        // Per lane of the quad (px & 1, py & 1), the mean of each channel on both sides.
        for lane in 0..4usize {
            let mut sums = [[0f64; 4]; 2];
            let mut cnt = 0f64;
            for &(px, ch, a, b) in &grid {
                let (x, y) = (px % SIDE, px / SIDE);
                // Interior quads only: the grid's right and bottom edges mirror the triangle.
                if x >= SIDE - 4 || y >= SIDE - 4 || (x & 1) + 2 * (y & 1) != lane {
                    continue;
                }
                if ch == 0 {
                    cnt += 1.0;
                }
                sums[0][ch] += f64::from(f32::from_bits(a));
                sums[1][ch] += f64::from(f32::from_bits(b));
            }
            let m = |s: &[f64; 4]| s.map(|x| (x / cnt.max(1.0) * 100.0).round() / 100.0);
            println!("  lane {lane}: interp {:?} gpu {:?}", m(&sums[0]), m(&sums[1]));
        }
    }
}

/// Kill/live-mask micro: the sequence the real shader uses for a discard (`s_mov_b64 live, exec;
/// s_wqm_b64 exec, exec` at entry; `v_cmpx_gt_f32; s_andn2_b64 live, live, exec; s_cbranch_scc0 end;
/// s_wqm_b64; s_and_b64 exec`), with per-lane operands built from the lane id so the kill pattern is
/// known. Exports (lane + 1, 1, 1, 1): a killed lane must stay at the background value 0.
/// Variants: 0 kill none, 1 kill lane 0, 2 kill lanes 0 and 3, 3 kill all, 4 kill lane 3, 5 no kill code.
#[test]
#[ignore]
fn oracle_pixel_kill_micro() {
    let end = 0xBF81_0000u32;
    let head = [0x0614_0702u32];
    let exp = [0xF800_180Fu32, 0x0706_0504];
    let mut variants: Vec<Vec<u32>> = Vec::new();
    for case in 0..6u32 {
        let mut c = vec![0xBEC4_047Eu32, 0xBE7E_0808 | 0x0000_0000]; // s_mov_b64 s[68:69], exec; s_wqm_b64 exec, exec
        c[1] = 0xBE80_0000 | 126 << 16 | 0x0A << 8 | 126; // s_wqm_b64 exec, exec
        c.extend(head);
        c.push(0xBE80_0400 | 126); // s_mov_b64 s[0:1], exec
        // v12 = float(lane id & 3)
        c.extend([0xD765_000C, 0x0001_00C1, 0xD766_000C, 0x0002_18C1]);
        c.push(0x3600_0000 | 12 << 17 | 12 << 9 | 0x83);
        c.push(0x7E00_0000 | 12 << 17 | 0x06 << 9 | 0x10C);
        let sub_lit = |d: u32, v: u32, lit: f32| [0x0800_0000 | d << 17 | v << 9 | 0xFF, lit.to_bits()]; // d = lit - v
        let mov_lit = |d: u32, lit: f32| [0x7E00_0000 | d << 17 | 0x01 << 9 | 0xFF, lit.to_bits()];
        let (a, b): ([u32; 0], [u32; 0]) = ([], []);
        let _ = (a, b);
        match case {
            0 | 3 | 4 | 5 => {
                c.push(0x7E00_0000 | 13 << 17 | 0x01 << 9 | 0x10C); // v13 = v12
                let thr = [4.0f32, 0.0, 0.0, -1.0, 2.5][case as usize % 5];
                let thr = if case == 0 { 4.0 } else if case == 3 { -1.0 } else { thr };
                c.extend(mov_lit(14, thr));
            }
            1 => {
                c.extend(sub_lit(13, 12, 3.0));
                c.extend(mov_lit(14, 2.5));
            }
            2 => {
                c.extend(sub_lit(13, 12, 1.5));
                c.push(0x1000_0000 | 13 << 17 | 13 << 9 | 0x100 + 13); // v13 *= v13
                c.push(0x7E00_0000 | 14 << 17 | 0x01 << 9 | 0xF2); // v14 = 1.0
            }
            _ => unreachable!(),
        }
        if case != 5 {
            c.push(0x7C00_0000 | 0x14 << 17 | 14 << 9 | (0x100 + 13)); // v_cmpx_gt_f32 exec, v13, v14
            c.push(0x8000_0000 | 0x15 << 23 | 68 << 16 | 126 << 8 | 68); // s_andn2_b64 s[68:69], s[68:69], exec
            c.push(0xBF84_000A); // s_cbranch_scc0 +10 (to the null export below)
            c.push(0xBE80_0000 | 4 << 16 | 0x0A << 8 | 68); // s_wqm_b64 s[4:5], s[68:69]
            c.push(0x8700_0000 | 0x0F << 23 | 126 << 16 | 4 << 8); // s_and_b64 exec, s[0:1], s[4:5]
        } else {
            c.extend([0xBF80_0000; 3]); // keep the layout simple
            c.extend([0xBF80_0000; 2]);
        }
        if case != 5 {
            c.push(0x8000_0000 | 0x0F << 23 | 126 << 16 | 68 << 8 | 126); // s_and_b64 exec, exec, s[68:69]
        } else {
            c.push(0xBF80_0000);
        }
        // v4 = v12 + 1.0, v5..v7 = 1.0
        c.push(0x0600_0000 | 4 << 17 | 12 << 9 | 0xF2);
        for d in 5..8 {
            c.push(0x7E00_0000 | d << 17 | 0x01 << 9 | 0xF2);
        }
        c.extend(exp);
        c.push(end);
        c.extend([0xF800_0890, 0, end]); // kill exit: exp null done
        variants.push(c);
    }
    for (n, code) in variants.iter().enumerate() {
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        let mut e = [0u8; 32];
        e[0] = 0x43;
        meta.extend(e);
        if std::env::var_os("VICTORY_PS_DUMP").is_some() {
            let ins = victory_shader::gfx10::decode(&words(code)).unwrap();
            println!("{:?}", ins.iter().map(|i| i.text(true)).collect::<Vec<_>>());
        }
        let container =
            victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &words(code), &meta).unwrap();
        GRID.with(|g| *g.borrow_mut() = Some(Vec::new()));
        FORCED.with(|f| *f.borrow_mut() = Some([[0.25; 4], [1.25; 4], [8.25; 4]]));
        let (v, d) = judge_pixel(&container, None, None);
        FORCED.with(|f| *f.borrow_mut() = None);
        let grid = GRID.with(|g| g.borrow_mut().take().unwrap_or_default());
        println!("KILL variant {n}: verdict {v} {d} ({} values)", grid.len());
        for lane in 0..4usize {
            let mut sums = [[0f64; 4]; 2];
            let mut cnt = 0f64;
            for &(px, ch, a, b) in &grid {
                let (x, y) = (px % SIDE, px / SIDE);
                if x >= SIDE - 4 || y >= SIDE - 4 || (x & 1) + 2 * (y & 1) != lane {
                    continue;
                }
                if ch == 0 {
                    cnt += 1.0;
                }
                sums[0][ch] += f64::from(f32::from_bits(a));
                sums[1][ch] += f64::from(f32::from_bits(b));
            }
            let m = |s: &[f64; 4]| s.map(|x| (x / cnt.max(1.0) * 100.0).round() / 100.0);
            println!("  lane {lane}: interp {:?} gpu {:?}", m(&sums[0]), m(&sums[1]));
        }
    }
}

/// A pixel shader that exports a known depth (`lane id & 3` times 0.1875: 0, .1875, .375, .5625 per
/// quad lane) next to colour (1, 1, 1, 1): the judge must compare the depth buffer with the
/// interpreter's mrtz export. (A coverage mask is not tested here: the signature the container
/// builder infers has no SV_Coverage output; real shaders carry it.)
#[test]
#[ignore]
fn oracle_pixel_depth_micro() {
    let end = 0xBF81_0000u32;
    for case in 0..1u32 {
        let mut c = vec![0xBE80_0000 | 126 << 16 | 0x0A << 8 | 126]; // s_wqm_b64 exec, exec
        c.extend([0xD765_000C, 0x0001_00C1, 0xD766_000C, 0x0002_18C1]); // v12 = lane id
        c.push(0x3600_0000 | 12 << 17 | 12 << 9 | 0x83); // v12 &= 3
        c.push(0x7E00_0000 | 10 << 17 | 0x01 << 9 | 0x10C); // v10 = v12 (the mask)
        c.push(0x7E00_0000 | 12 << 17 | 0x06 << 9 | 0x10C); // v12 = float(v12)
        c.extend([0x1000_0000 | 9 << 17 | 12 << 9 | 0xFF, 0.1875f32.to_bits()]); // v9 = v12 * 0.1875
        for d in 4..8 {
            c.push(0x7E00_0000 | d << 17 | 0x01 << 9 | 0xF2); // v4..v7 = 1.0
        }
        c.extend([0xF800_100F, 0x0706_0504]); // exp mrt0 (not done)
        if case == 0 {
            c.extend([0xF800_1881, 0x0909_0909]); // exp mrtz depth, done
        } else {
            c.extend([0xF800_1885, 0x0A0A_0909]); // exp mrtz depth + mask, done
        }
        c.push(end);
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        let mut e = [0u8; 32];
        e[0] = 0x43;
        meta.extend(e);
        let container =
            victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &words(&c), &meta).unwrap();
        let (v, d) = judge_pixel(&container, None, None);
        println!("DEPTH variant {case}: {v} {d}");
        assert!(v == "MATCH", "variant {case}: {v} {d}");
    }
}

/// Truncation bisect on a real pixel shader: `VICTORY_TR_SNAP=<snapshot>`,
/// `VICTORY_TR_CUTS=<hex offset>:<v>,<v>,<v>,<v>;...` (judge aid; game data is never committed).
/// For each cut keeps the code up to the end of the instruction starting at that offset, exports the
/// four VGPRs as the colour, and prints the interpreter's and the GPU's mrt0 bits for the quad whose
/// left column is `VICTORY_TR_QUAD` (default 6), rows 0 and 1.
#[test]
#[ignore]
fn oracle_pixel_trunc() {
    let Ok(path) = std::env::var("VICTORY_TR_SNAP") else { return };
    let cuts = std::env::var("VICTORY_TR_CUTS").expect("VICTORY_TR_CUTS");
    let quad: usize = std::env::var("VICTORY_TR_QUAD").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    for cut in cuts.split(';') {
        let (off, regs) = cut.split_once(':').unwrap();
        let off = usize::from_str_radix(off.trim_start_matches("0x"), 16).unwrap();
        let r: Vec<u32> = regs.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let mut snap = snapshot::load(std::path::Path::new(&path)).unwrap();
        let p = oracle::container_program(&snap.container.0).unwrap();
        let ins = victory_shader::gfx10::decode(&p.patched_code()).unwrap();
        let at = ins.iter().position(|i| i.offset == off).expect("instruction at offset");
        let end = ins.get(at + 1).map_or(p.code.len(), |i| i.offset);
        let mut new: Vec<u8> = p.code.clone();
        // s_waitcnt 0; exp mrt0 done vm; s_endpgm, in place (the code keeps its length, branches stay valid).
        let tail = words(&[0xBF8C_0000, 0xF800_180F, r[0] | r[1] << 8 | r[2] << 16 | r[3] << 24, 0xBF81_0000]);
        new[end..end + 16].copy_from_slice(&tail);
        let mut meta = vec![0u8; 0x10];
        meta[12] = 0x40;
        for u in &p.used {
            let mut rr = [0u8; 32];
            rr[0] = 0x41;
            rr[4] = match u.kind {
                ResourceType::Srv => 0,
                ResourceType::Sampler => 1,
                ResourceType::Cbv => 2,
                ResourceType::Uav => 3,
                ResourceType::Other(n) => n,
            };
            rr[5] = match u.root {
                RootType::Constants => 0,
                RootType::Descriptor => 1,
                RootType::Table => 3,
                RootType::ImmediateSampler => 4,
                _ => panic!("root {:?}", u.root),
            };
            rr[8..12].copy_from_slice(&u.table_offset_dwords.to_le_bytes());
            rr[12..16].copy_from_slice(&u.lower_bound.to_le_bytes());
            (rr[20], rr[21], rr[22]) = (u.dwords, u.user_data, u.slot);
            meta.extend(rr);
        }
        let mut e = [0u8; 32];
        e[0] = 0x43;
        meta.extend(e);
        snap.container = Bytes(victory_shader::emit::graphics::container(victory_shader::native::HwStage::Ps, &new, &meta).unwrap());
        GRID.with(|g| *g.borrow_mut() = Some(Vec::new()));
        let (v, d) = judge_pixel(&snap.container.0.clone(), None, Some(&snap));
        let grid = GRID.with(|g| g.borrow_mut().take().unwrap_or_default());
        println!("CUT {cut} ({v}: {})", d.chars().take(80).collect::<String>());
        for (lane, (x, y)) in [(quad, 0), (quad + 1, 0), (quad, 1), (quad + 1, 1)].into_iter().enumerate() {
            let px = y * SIDE + x;
            let f = |ch: usize, gpu: bool| grid.iter().find(|g| g.0 == px && g.1 == ch).map(|g| if gpu { g.3 } else { g.2 });
            for (c, reg) in r.iter().enumerate() {
                let (a, b) = (f(c, false), f(c, true));
                println!(
                    "  lane {lane} ({x},{y}) v{reg}: interp {:?} gpu {:?}{}",
                    a.map(f32::from_bits),
                    b.map(f32::from_bits),
                    if a == b { "" } else { "  DIFF" }
                );
            }
        }
    }
}
