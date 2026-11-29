//! The oracle over real containers: each compute program run by the GFX10 reference
//! interpreter (`victory-gfx10-interp`) and, translated as the native host translates it, on
//! Metal, from the same generated inputs; every byte the two leave in title memory compared.
//!
//! Ignored by default; `cargo test --release -p victory-gpu --lib oracle_corpus -- --ignored
//! --nocapture` with `VICTORY_ORACLE_CORPUS=<folder of containers>`, `VICTORY_ORACLE_LIST=<hash>,...`
//! (default: every `compute_*.bin`), `VICTORY_ORACLE_OUT=<tsv>` (outside the repo: the corpus is
//! game data, and so is anything derived from it). One line per container, mode and seed:
//! `hash  mode  seed  verdict  detail`, verdict MATCH, MISMATCH, UNSUPPORTED, REFUSED, HARNESS.
//!
//! Inputs: each resource the program's root layout names gets its own 1 MiB of title memory,
//! filled from a seed; constants are small integers (they are counts, offsets and flags more
//! often than not). How the program uses each buffer (typed and its channels, structured, raw)
//! is learnt by a first run of the interpreter with raw descriptors; the views and the console
//! descriptors made from that agree with each other, which is all a comparison needs (they
//! need not be the title's).

use super::addr_tests::title;
use crate::native::list::NativeList;
use crate::native::memory::{PoolInfo, PoolObserver};
use crate::native::shaders;
use crate::native::title::{Pipe, Title};
use victory_backend::resources::{HeapKind, ResourceBackend};
use victory_gfx10_interp as oracle;
use victory_metal::mem::Alias;
use victory_metal::metal::Metal;
use victory_shader::native::{NativeProgram, ResourceType, RootType, StageIo};

/// Title address of the pool every resource lives in, and its size.
pub(super) const POOL_VA: u64 = 0x30_0000_0000;
pub(super) const REGION: u64 = 1 << 19;
pub(super) const REGIONS: u64 = 256;
/// Where the interpreter's descriptor tables are (a 32-bit address: tables arrive as one SGPR).
pub(super) const TABLE_VA: u64 = 0x1000_0000;

/// The seed choice is a function of the container and of these three numbers only (the scoring
/// run is the interpreter's, with no clock, thread or hash order in it). They were once the
/// defaults here (96, 3, 5M steps) and the sweep scripts' environment (16, 2, 2M), so a judge
/// run by hand and one run by the script picked different seeds: one set, here.
const DEFAULT_SCORE_SEEDS: u64 = 16;
const DEFAULT_GPU_SEEDS: usize = 2;
const DEFAULT_STEPS: u64 = 2_000_000;

/// (hash, seed, why): the GPU's result differs between passes in a few of them only.
const KNOWN_RARE_RACES: &[(&str, u64, &str)] = &[(
    "c309eb1b2234e63c",
    14,
    "the GPU result differs between passes in about one run in several (28 Nov, 32 and 256 passes): group or atomic order the program does not fix",
)];

pub(super) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

pub(super) struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// What a buffer slot is made as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Buf {
    Raw,
    /// DXGI format, GFX10 buffer format, element bytes.
    Typed(u32, u32, u32),
    Structured(u32),
    Constant,
    /// A 2D texture of TEX x TEX texels: DXGI format, GFX10 format, texel bytes.
    Texture(u32, u32, u32),
}

/// Texture sides: TEX * TEX * 16 bytes fills a region.
pub(super) const TEX: u32 = 128;

#[derive(Debug, Clone)]
pub(super) struct Slot {
    /// Root parameter index and entry in its table.
    pub(super) root: u8,
    pub(super) entry: u32,
    pub(super) kind: ResourceType,
    pub(super) region: u64,
    pub(super) buf: Buf,
    /// The used-resource table's stride: a structured buffer's element bytes (as the stores
    /// of 0c028454b58543f0 to its 100-byte and 8-byte structures show).
    pub(super) stride: u32,
    /// The image type a texture slot is made as (`oracle::image::IMG_*`), from the dimension
    /// its instructions name.
    pub(super) tdim: u32,
    /// A root descriptor (the buffer's address sits in two user SGPRs, no table entry).
    pub(super) view: bool,
}

/// (width, height, depth or slices) of a texture slot: 256 x 256, or 128 x 128 x 4.
pub(super) fn tex_size(tdim: u32) -> (u32, u32, u32) {
    if tdim == oracle::image::IMG_2D { (TEX, TEX, 1) } else { (TEX / 2, TEX / 2, 4) }
}

/// The slots a program's root layout and used-resource table name.
pub(super) fn slots(p: &NativeProgram) -> Result<Vec<Slot>, String> {
    let mut out: Vec<Slot> = Vec::new();
    // Root constants the used table lists are user SGPRs already; immediate samplers are the
    // program's own literals.
    for u in p.used.iter().filter(|u| !matches!(u.root, RootType::ImmediateSampler | RootType::Constants)) {
        if !matches!(u.root, RootType::Table | RootType::Descriptor) {
            return Err(format!("a resource of root type {:?}", u.root));
        }
        let view = u.root == RootType::Descriptor;
        let entry = if view { 0 } else { u.table_offset_dwords / 8 };
        if out.iter().any(|s| s.root == u.slot && s.entry == entry && s.view == view) {
            continue;
        }
        if view && u.dwords == 8 {
            return Err("a root descriptor of an image".into());
        }
        if !matches!(u.kind, ResourceType::Srv | ResourceType::Uav | ResourceType::Cbv) {
            return Err(format!("a resource of kind {:?}", u.kind));
        }
        let region = out.len() as u64;
        if region >= REGIONS {
            return Err(format!("too many resources: {}+", u.table_offset_dwords / 8));
        }
        let buf = if u.kind == ResourceType::Cbv {
            Buf::Constant
        } else if u.dwords == 8 {
            // Until the first run says how many channels: RGBA32_FLOAT.
            Buf::Texture(2, 77, 16)
        } else {
            Buf::Raw
        };
        out.push(Slot { root: u.slot, entry, kind: u.kind, region, buf, stride: u.stride, tdim: oracle::image::IMG_2D, view });
    }
    Ok(out)
}

pub(super) fn base_of(s: &Slot) -> u64 {
    POOL_VA + s.region * REGION
}

/// A console buffer descriptor (V#, RDNA2 ISA 8.1.5) for a slot: base, stride, records, then
/// word 3 with the channel selects x y z w, the format and OOB_SELECT (1 structured, 3 raw).
pub(super) fn vsharp(s: &Slot) -> [u32; 4] {
    let base = base_of(s);
    let sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let (stride, records, format, oob) = match s.buf {
        Buf::Raw | Buf::Constant => (0, REGION as u32, 22, 3),
        Buf::Typed(_, f, e) => (e, (REGION / u64::from(e)) as u32, f, 1),
        Buf::Structured(st) => (st, (REGION / u64::from(st)) as u32, 22, 0),
        Buf::Texture(..) => unreachable!("an image slot"),
    };
    [base as u32, (base >> 32) as u32 & 0xFFFF | stride << 16, records, sel | format << 12 | oob << 28]
}

/// What the interpreter's first run says each slot is.
pub(super) fn learn(slots: &mut [Slot], uses: &std::collections::BTreeSet<(u64, &'static str)>, channels: &std::collections::BTreeMap<u64, u32>) {
    for s in slots.iter_mut().filter(|s| matches!(s.buf, Buf::Texture(..))) {
        let names: Vec<&str> = uses.iter().filter(|u| u.0 == base_of(s)).map(|u| u.1).collect();
        s.tdim = if names.contains(&"dim3d") {
            oracle::image::IMG_3D
        } else if names.contains(&"dim2darray") {
            oracle::image::IMG_2D_ARRAY
        } else {
            oracle::image::IMG_2D
        };
        // R32_FLOAT, RG32_FLOAT, RGBA32_FLOAT (DXGI 41, 16, 2; GFX10 22, 64, 77).
        s.buf = match channels.get(&base_of(s)).copied().unwrap_or(4) {
            1 => Buf::Texture(41, 22, 4),
            2 => Buf::Texture(16, 64, 8),
            _ => Buf::Texture(2, 77, 16),
        };
    }
    for s in slots.iter_mut().filter(|s| !matches!(s.buf, Buf::Constant | Buf::Texture(..))) {
        let names: Vec<&str> = uses.iter().filter(|u| u.0 == base_of(s)).map(|u| u.1).collect();
        let typed: Vec<&&str> = names.iter().filter(|n| n.contains("format")).collect();
        if !typed.is_empty() {
            let chans = typed
                .iter()
                .map(|n| match n.rsplit('_').next() {
                    Some("x") => 1,
                    Some("xy") => 2,
                    _ => 4,
                })
                .max()
                .unwrap_or(4);
            let half = typed.iter().any(|n| n.contains("d16"));
            // DXGI R16_FLOAT 54, R16G16_FLOAT 34, R16G16B16A16_FLOAT 10; R32_FLOAT 41,
            // R32G32_FLOAT 16, R32G32B32A32_FLOAT 2. GFX10 formats from LLVM's UfmtGFX10.
            s.buf = match (half, chans) {
                (true, 1) => Buf::Typed(54, 13, 2),
                (true, 2) => Buf::Typed(34, 29, 4),
                (true, _) => Buf::Typed(10, 71, 8),
                (false, 1) => Buf::Typed(41, 22, 4),
                (false, 2) => Buf::Typed(16, 64, 8),
                (false, _) => Buf::Typed(2, 77, 16),
            };
        }
        // Indexed without a format: structured, of the used table's stride (GUESS: that field
        // is the element size; 4 when it says 0).
        else if names.contains(&"idxen") {
            s.buf = Buf::Structured(if s.stride == 0 { 4 } else { s.stride });
        }
    }
}

/// The interpreter's view of title memory and the user SGPRs for `slots`.
pub(super) fn console_memory(p: &NativeProgram, slots: &[Slot], pool: &[u8], cb: &[u32]) -> Result<(oracle::FlatMemory, Vec<u32>), String> {
    let mut m = oracle::FlatMemory::new();
    m.put(POOL_VA, pool);
    let mut user = vec![0u32; 40];
    let mut table_at = std::collections::BTreeMap::new();
    for (i, s) in slots.iter().enumerate().filter(|(_, s)| !s.view) {
        let _ = i;
        let t = *table_at.entry(s.root).or_insert(TABLE_VA + 0x1_0000 * u64::from(s.root));
        let mut entry = [0u32; 8];
        if let Buf::Texture(_, f, _) = s.buf {
            let (w, h, d) = tex_size(s.tdim);
            entry = oracle::Tsharp::encode(s.tdim, base_of(s), f, w, h, d);
        } else {
            entry[..4].copy_from_slice(&vsharp(s));
        }
        m.put_u32s(t + 32 * u64::from(s.entry), &entry);
    }
    if !matches!(p.io, StageIo::Cs(_) | StageIo::Ps { .. }) {
        return Err("not compute or pixel".into());
    }
    let mut ci = 0;
    for l in &p.layout {
        match l.root {
            RootType::Table => {
                let t = *table_at.entry(l.slot).or_insert(TABLE_VA + 0x1_0000 * u64::from(l.slot));
                // Tables the program reads but the used list does not name: mapped, empty.
                m.map(t, 32 * 64);
                user[usize::from(l.user_data)] = t as u32;
            }
            RootType::Constants => {
                for k in 0..l.sgprs {
                    user[usize::from(l.user_data) + k as usize] = cb.get(ci).copied().unwrap_or(0);
                    ci += 1;
                }
            }
            // The resource heap's address for dynamic resources. GUESS-free only while the
            // program does not read it (an empty heap is mapped: a descriptor read there is
            // zeros, and the run will not match the host's real heap).
            RootType::ResourceHeap | RootType::SamplerHeap => {
                let t = TABLE_VA + 0x80_0000;
                m.map(t, 0x1_0000);
                user[usize::from(l.user_data)] = t as u32;
            }
            // A sampler the root signature fixes: its words in user SGPRs. GUESS-free only while
            // nothing samples (image sampling is not modelled; a sample stops as unsupported).
            RootType::ImmediateSampler => {}
            // A root descriptor: the buffer's address in two SGPRs (the shader builds its own
            // view); one nothing in the used list names points at region 0, unread.
            RootType::Descriptor => {
                let at = slots.iter().find(|s| s.view && s.root == l.slot).map_or(POOL_VA, base_of);
                let u = usize::from(l.user_data);
                if user.len() < u + 2 {
                    user.resize(u + 2, 0);
                }
                user[u] = at as u32;
                user[u + 1] = (at >> 32) as u32;
            }
            r => return Err(format!("a root parameter of type {r:?}")),
        }
    }
    Ok((m, user))
}

/// A pool shown to the title at POOL_VA.
pub(super) struct Pool {
    pub(super) mem: Alias,
    _info: PoolInfo,
}

impl Pool {
    pub(super) fn new(t: &Title<Metal>, bytes: &[u8]) -> Pool {
        let len = (REGION * REGIONS) as usize;
        let mem = Alias::new(len).unwrap();
        let info = PoolInfo { id: 7, base: mem.primary as usize, len, memory_entry: None };
        // SAFETY: inside the new pool; the GPU is idle.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mem.primary, len) };
        let m = t.host.memory();
        m.pool_created(&info);
        m.mapped(POOL_VA as usize, len, &info, 0);
        Pool { mem, _info: info }
    }
    pub(super) fn bytes(&self) -> Vec<u8> {
        // SAFETY: read after the fence wait.
        unsafe { std::slice::from_raw_parts(self.mem.primary, (REGION * REGIONS) as usize).to_vec() }
    }
}

/// The inputs of a seed: the pool's bytes and the root constants.
pub(super) fn inputs(seed: u64) -> (Vec<u8>, Vec<u32>) {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let len = (REGION * REGIONS) as usize;
    let mut pool = vec![0u8; len];
    for c in pool.chunks_mut(4) {
        let w: u32 = match seed % 4 {
            0 => 0,
            // Two halves in [-2, 2).
            1 => {
                let h = |r: &mut Rng| u32::from(victory_f16((r.next() % 4096) as f32 / 1024.0 - 2.0));
                h(&mut r) | h(&mut r) << 16
            }
            // An f32 in [-8, 8).
            2 => ((r.next() % 65536) as f32 / 4096.0 - 8.0).to_bits(),
            _ => (r.next() % 256) as u32,
        };
        c.copy_from_slice(&w.to_le_bytes());
    }
    // Constants and constant buffers: counts, offsets and flags.
    // Counts, offsets and flags as integers, and the floats sizes, scales and limits often are
    // (1.0, 0.5, 2.0, 64.0, 256.0, 1024.0, 0.25, 4096.0); odd seeds weigh the floats more.
    const SMALL: [u32; 22] = [
        0, 1, 2, 3, 4, 16, 64, 256, 1024, 7, 4096, 65535, 8, 32,
        0x3F80_0000, 0x3F00_0000, 0x4000_0000, 0x4280_0000, 0x4380_0000, 0x4480_0000, 0x3E80_0000, 0x4580_0000,
    ];
    let cb: Vec<u32> = (0..64)
        .map(|_| {
            let k = r.next() as usize;
            if seed % 2 == 1 && k % 3 == 0 { SMALL[14 + k / 3 % 8] } else { SMALL[k % 22] }
        })
        .collect();
    (pool, cb)
}

fn victory_f16(x: f32) -> u16 {
    oracle::float::f32_to_f16(oracle::Mode::CONSOLE, x) as u16
}

/// One container in one mode and seed: (verdict, detail).
fn run_one(container: &[u8], mode: &str, seed: u64, score_only: bool) -> (String, String) {
    let p = match oracle::container_program(container) {
        Ok(p) => p,
        Err(e) => return ("HARNESS".into(), format!("no program: {e}")),
    };
    let StageIo::Cs(cs) = p.io.clone() else { return ("HARNESS".into(), format!("stage {:?}", p.stage)) };
    let options = match mode {
        "halves" => shaders::options(),
        // The 32-lane mode without the LDS slot merges of `SLOT_MERGES`.
        "unaware-plain" => shaders::unaware_waves(shaders::options()),
        _ => shaders::unaware_for(container, shaders::options()),
    };
    let shader = if score_only {
        None
    } else {
        match victory_shader::emit::translate_with(container, options) {
            Ok(s) => {
                // `VICTORY_FORM_LOG=<file>`: the translation's form, as the host's cache-miss log.
                if let Some(path) = std::env::var_os("VICTORY_FORM_LOG") {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        let _ = writeln!(f, "{}\t{}", shaders::hash_of(container), victory_shader::emit::last_form());
                    }
                }
                Some(s)
            }
            Err(e) => return ("REFUSED".into(), e.to_string()),
        }
    };
    let mut slots = match slots(&p) {
        Ok(s) => s,
        Err(e) => return ("HARNESS".into(), e),
    };
    let (pool_bytes, cb) = inputs(seed);
    let program = match oracle::Program::new(&p.code, p.wave64) {
        Ok(x) => x,
        Err(e) => return ("HARNESS".into(), e.to_string()),
    };
    let groups = if cs.threads[1] > 1 { [2, 2, 1] } else { [4, 1, 1] };
    if env("VICTORY_ORACLE_DISASM").is_some() {
        for d in &program.insts {
            if env("VICTORY_ORACLE_DISASM").as_deref() == Some("full") {
                eprintln!("  {:#06x} {} {:?}", d.inst.offset, d.name, d.fields);
            } else {
                eprintln!("  {:#06x} {}", d.inst.offset, d.name);
            }
        }
        eprintln!("  threads {:?} groups {groups:?} lds {} vgprs {}", cs.threads, cs.rsrc2, p.vgprs);
    }
    // The program's own float mode where the container gives it.
    let mode = oracle::container_mode(container).unwrap_or(oracle::Mode::CONSOLE);
    let dispatch = |user: Vec<u32>| oracle::Dispatch {
        program: program.clone(),
        user_sgprs: user,
        rsrc2: cs.rsrc2,
        threads: cs.threads,
        groups,
        thread_limit: None,
        vgprs: usize::from(p.vgprs).max(16),
        mode,
        lds_bytes: None,
    };
    // Constant buffers hold the small integers.
    let mut pool_bytes = pool_bytes;
    for s in slots.iter().filter(|s| s.buf == Buf::Constant) {
        let at = (s.region * REGION) as usize;
        for (k, w) in cb.iter().cycle().take(2048).enumerate() {
            pool_bytes[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    // First run: learn how each buffer is used.
    let limits = oracle::Limits { steps: env("VICTORY_ORACLE_STEPS").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_STEPS) };
    {
        let (mut m, user) = match console_memory(&p, &slots, &pool_bytes, &cb) {
            Ok(x) => x,
            Err(e) => return ("HARNESS".into(), e),
        };
        match oracle::run(&dispatch(user), &mut m, &mut oracle::LinearImages, oracle::Schedule::Lockstep, limits, false) {
            Ok(o) => learn(&mut slots, &o.log.uses, &o.log.channels),
            Err(oracle::Stop::Unsupported { pc, what }) => return ("UNSUPPORTED".into(), format!("{what} at {pc:#x}")),
            Err(e) => return ("HARNESS".into(), format!("probe: {e}")),
        }
    }
    // The console's result, under every schedule.
    let (mem, user) = match console_memory(&p, &slots, &pool_bytes, &cb) {
        Ok(x) => x,
        Err(e) => return ("HARNESS".into(), e),
    };
    let d = dispatch(user.clone());
    if score_only {
        let mut m = mem.clone();
        return match oracle::run(&d, &mut m, &mut oracle::LinearImages, oracle::Schedule::Lockstep, limits, true) {
            Ok(o) => ("SCORE".into(), format!("{} {}", o.log.stores.len(), o.log.pcs.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(","))),
            Err(e) => ("HARNESS".into(), e.to_string()),
        };
    }
    let shader = shader.expect("translated");
    let runs = oracle::races(&d, &mem, &mut oracle::LinearImages, &oracle::Schedule::CHECK, limits);
    let mut console: Option<(oracle::FlatMemory, oracle::Outcome)> = None;
    let mut racy = None;
    for ran in runs {
        match ran.result {
            Err(oracle::Stop::Unsupported { pc, what }) => return ("UNSUPPORTED".into(), format!("{what} at {pc:#x}")),
            Err(e) => return ("HARNESS".into(), format!("{e}")),
            Ok((mut m, o)) => match &mut console {
                None => console = Some((m, o)),
                Some((c, _)) => {
                    if let Some(at) = oracle::first_difference(c, &mut m) {
                        racy.get_or_insert(format!("{:?} differs from lockstep at {at:#x}", ran.schedule));
                    }
                }
            },
        }
    }
    let (mut want, outcome) = console.expect("ran");
    // A program that reads LDS before any instruction wrote it has no console result to match:
    // the interpreter's zero is a choice, the hardware's is whatever the last group left.
    if outcome.lds_undefined {
        return ("UNDEFINED".into(), "the program reads LDS no instruction wrote: undefined on the console, whatever the threadgroup memory held on the GPU".into());
    }
    // The GPU.
    let digest = std::cell::Cell::new(0u64);
    let status = std::cell::Cell::new(0u8);
    let mut pass = |poison: Option<u32>| -> (String, String) {
    digest.set(0);
    status.set(0);
    let Some(mut t) = title() else { return ("HARNESS".into(), "no Metal Shader Converter".into()) };
    crate::native::capture::replaying();
    // The GPU's copy of everything the console run never reads or writes (regions no slot names,
    // the unused descriptor records) holds the poison word instead of zeros.
    let pool_bytes = {
        let mut b = pool_bytes.clone();
        if let Some(w) = poison {
            let used: std::collections::BTreeSet<u64> = slots.iter().map(|s| s.region).collect();
            for r in (0..REGIONS).filter(|r| !used.contains(r)) {
                let at = (r * REGION) as usize;
                for c in b[at..at + REGION as usize].chunks_mut(4) {
                    c.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        b
    };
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
        Err(e) => return ("HARNESS".into(), format!("heap: {e}")),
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
                    Err(e) => return ("HARNESS".into(), format!("texture: {e}")),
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
            Ok(false) => return ("HARNESS".into(), format!("view of entry {} not mirrored", s.entry)),
            Err(e) => return ("HARNESS".into(), format!("view: {e}")),
        }
    }
    let Pipe::Compute(pso) = t.compute_pipe(&shader, "oracle") else {
        return ("HARNESS".into(), format!("no pipeline: {:?}", t.shaders.refused));
    };
    let mut l = NativeList::default();
    l.set_heaps(Some(&heap), None);
    l.set_compute_pipeline(&pso);
    for &r in &roots {
        l.set_compute_root_table(usize::from(r), &heap, first(r) as usize);
    }
    for d in p.layout.iter().filter(|l| l.root == RootType::Descriptor) {
        let at = slots.iter().find(|s| s.view && s.root == d.slot).map_or(POOL_VA, base_of);
        l.set_compute_root_view(usize::from(d.slot), at);
    }
    for c in p.layout.iter().filter(|l| l.root == RootType::Constants) {
        let words: Vec<u32> = (0..c.sgprs).map(|k| user[usize::from(c.user_data) + k as usize]).collect();
        l.set_compute_root_constants(usize::from(c.slot), &words);
    }
    if let Err(e) = l.dispatch(groups[0], groups[1], groups[2]) {
        return ("HARNESS".into(), format!("dispatch: {e}"));
    }
    super::run(&t.host, &[&l]);
    if t.shaders.refusals() != 0 {
        return ("HARNESS".into(), format!("host refused: {:?}", t.shaders.refused));
    }
    let mut got = pool.bytes();
    for (region, bytes, tdim, tex) in &textures {
        let at = (region * REGION) as usize;
        let (tw, th, td) = tex_size(*tdim);
        let (row, slice) = ((tw * bytes) as usize, (tw * th * bytes) as usize);
        if *tdim == oracle::image::IMG_3D {
            t.host.backend.read_texture(tex, 0, 0, &mut got[at..at + slice * td as usize], row, slice);
        } else {
            for z in 0..td as usize {
                t.host.backend.read_texture(tex, 0, z, &mut got[at + z * slice..at + (z + 1) * slice], row, slice);
            }
        }
    }
    drop(records);
    // Compare every dword of every region.
    let mut gpu = oracle::FlatMemory::new();
    gpu.put(POOL_VA, &got);
    let mut differing = Vec::new();
    let mut all_denormal = true;
    let mut all_contended = true;
    let mut all_approximate = true;
    // Dwords the console run stored different values to from different lanes: which value is
    // left is the order of those stores (an overflow slot, say), not fixed by the program.
    let mut values: std::collections::HashMap<u64, std::collections::BTreeSet<u32>> = std::collections::HashMap::new();
    for st in &outcome.log.stores {
        for (k, chunk) in st.bytes.chunks(4).enumerate() {
            if chunk.len() == 4 {
                values.entry((st.addr + 4 * k as u64) / 4).or_default().insert(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
    }
    for s in &slots {
        let w = want.get_u32s(base_of(s), (REGION / 4) as usize);
        let g = gpu.get_u32s(base_of(s), (REGION / 4) as usize);
        let mut count = 0usize;
        let mut first = None;
        let mut tolerated = 0usize;
        for (i, (a, b)) in w.iter().zip(&g).enumerate() {
            if a == b {
                continue;
            }
            let at = base_of(s) + 4 * i as u64;
            if outcome.taint.contains(&(at / 4)) && super::oracle_hook::close(*a, *b) {
                tolerated += 1;
                continue;
            }
            count += 1;
            all_denormal &= super::oracle_hook::denormal_only(*a, *b);
            all_contended &= values.get(&(at / 4)).is_some_and(|v| v.len() > 1);
            all_approximate &= outcome.taint.contains(&(at / 4));
            first.get_or_insert((i, *a, *b));
            if env("VICTORY_ORACLE_VERBOSE").is_some() && count <= 16 {
                let h = |x: u32| (oracle::float::f16_to_f32(x & 0xFFFF), oracle::float::f16_to_f32(x >> 16));
                let pc = outcome.log.stores.iter().rev().find(|st| st.addr <= at && at < st.addr + st.bytes.len() as u64).map(|st| (st.pc, st.group, st.wave));
                eprintln!("  entry {} dword {i}: console {a:#010x} {:?} GPU {b:#010x} {:?} store {pc:?}", s.entry, h(*a), h(*b));
            }
        }
        if let Some((i, a, b)) = first {
            let store = outcome.log.stores.iter().rev().find(|st| {
                let at = base_of(s) + 4 * i as u64;
                st.addr <= at && at < st.addr + st.bytes.len() as u64
            });
            differing.push(format!(
                "{:?} u/t/b entry {} ({:?}): {count} dwords differ{}, first dword {i}: console {a:#010x} GPU {b:#010x}{}",
                s.kind,
                s.entry,
                s.buf,
                if tolerated > 0 { format!(" ({tolerated} approximate ones within tolerance)") } else { String::new() },
                store.map_or(" (the console did not store there)".into(), |st| format!(
                    " (console store: group {:?} wave {} lane {} pc {:#x}{})",
                    st.group,
                    st.wave,
                    st.lane,
                    st.pc,
                    if st.approximate { ", approximate" } else { "" }
                ))
            ));
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in &slots {
        let at = (s.region * REGION) as usize;
        for b in &got[at..at + REGION as usize] {
            h = (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    digest.set(h);
    let stores = outcome.log.stores.len();
    // Slots that differ only in the order of their records (the stride, or the element size):
    // atomic slot reservation, appends. Same multiset in every differing slot is not a difference.
    let mut unordered = !differing.is_empty();
    for s in &slots {
        let w = want.get_u32s(base_of(s), (REGION / 4) as usize);
        let g = gpu.get_u32s(base_of(s), (REGION / 4) as usize);
        if w == g {
            continue;
        }
        let rec = match s.buf {
            Buf::Structured(st) => st as usize,
            Buf::Texture(_, _, bytes) => bytes as usize,
            Buf::Typed(_, _, e) => e as usize,
            _ => 4,
        }
        .max(4);
        let bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (wb, gb) = (bytes(&w), bytes(&g));
        let n = wb.len() / rec * rec;
        fn sorted(b: &[u8], n: usize, rec: usize) -> Vec<&[u8]> {
            let mut r: Vec<&[u8]> = b[..n].chunks_exact(rec).collect();
            r.sort_unstable();
            r
        }
        unordered &= wb[n..] == gb[n..] && sorted(&wb, n, rec) == sorted(&gb, n, rec);
    }
    status.set(if differing.is_empty() { 0 } else if unordered { 1 } else { 2 });
    let race = racy.clone().map(|r| format!("; RACE: {r}")).unwrap_or_default();
    if unordered {
        ("MATCH-UNORDERED".into(), format!("every differing slot holds the console's records as a multiset; {}", coverage(&program, &outcome)))
    } else if differing.is_empty() {
        ("MATCH".into(), format!("{stores} stores, {} steps, {}{race}", outcome.steps, coverage(&program, &outcome)))
    } else {
        let verdict = if all_contended {
            "MISMATCH-RACE"
        } else if all_denormal {
            "MISMATCH-DENORMAL"
        } else if all_approximate {
            // Every differing dword derives from an approximate operation, past the tolerance:
            // a difference the transcendental unit or a filter started and the program grew.
            "MISMATCH-APPROX"
        } else {
            "MISMATCH"
        };
        (verdict.into(), format!("{}; {}{race}", differing.join("; "), coverage(&program, &outcome)))
    }
    };
    // The GPU runs `VICTORY_ORACLE_PASSES` times (default 32) from the same inputs, half with the
    // unused memory zeroed and half with it poisoned (`VICTORY_ORACLE_POISON`, hex, default
    // deadbeef). Same bytes every time: the verdict of the first pass. Bytes that differ between
    // passes of the same poison: RACE (group or atomic order, not fixed by the program). Bytes
    // that are constant per poison word but differ between words: HARNESS (the shader reads
    // memory the harness leaves undefined).
    let passes: usize = env("VICTORY_ORACLE_PASSES").and_then(|v| v.parse().ok()).unwrap_or(32).max(1);
    let word: u32 = env("VICTORY_ORACLE_POISON").and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0xDEAD_BEEF);
    let mut first = pass(None);
    if first.0 == "MISMATCH-RACE" {
        // The console itself stored different values to one dword from different lanes.
        first.0 = "RACE".into();
    }
    if passes == 1 || !first.0.starts_with("MISMATCH") && !first.0.starts_with("MATCH") && first.0 != "RACE" {
        return first;
    }
    let mut seen = vec![(None, digest.get())];
    let mut worst = status.get();
    for k in 1..passes {
        let poison = if k >= passes / 2 { Some(word) } else { None };
        pass(poison);
        worst = worst.max(status.get());
        seen.push((poison, digest.get()));
    }
    let distinct = |poison: Option<u32>| -> std::collections::BTreeSet<u64> { seen.iter().filter(|s| s.0 == poison).map(|s| s.1).collect() };
    let (plain, poisoned) = (distinct(None), distinct(Some(word)));
    let all: std::collections::BTreeSet<u64> = plain.union(&poisoned).copied().collect();
    if all.len() == 1 {
        first
    } else if worst <= 1 {
        ("MATCH-UNORDERED".into(), "the GPU's order differs between passes; every pass holds the console's records as a multiset".into())
    } else if plain.len() > 1 || poisoned.len() > 1 {
        ("RACE".into(), "the GPU left different results in passes of the same inputs, with the same unused memory: group or atomic order, not fixed by the program".into())
    } else {
        ("HARNESS".into(), format!("the GPU result follows the poison word {word:#x} of the unused memory: the shader reads memory the harness leaves undefined"))
    }
}

/// "covered n/m instructions" of the console run, and the first offsets it never reached.
fn coverage(p: &oracle::Program, o: &oracle::Outcome) -> String {
    let missed: Vec<String> = p.insts.iter().map(|d| d.inst.offset).filter(|pc| !o.log.pcs.contains(pc)).map(|pc| format!("{pc:#x}")).collect();
    format!("covered {}/{} instructions{}", p.insts.len() - missed.len(), p.insts.len(), if missed.is_empty() { String::new() } else { format!(" (not: {}{})", missed.iter().take(6).cloned().collect::<Vec<_>>().join(" "), if missed.len() > 6 { " ..." } else { "" }) })
}

/// D3D view words for a buffer: (DXGI format, stride, element count, flags).
pub(super) fn view_words(b: Buf) -> (u32, u32, u32, u32) {
    match b {
        // R32_TYPELESS, raw.
        Buf::Raw | Buf::Constant => (39, 0, (REGION / 4) as u32, 1),
        Buf::Typed(dxgi, _, e) => (dxgi, 0, (REGION / u64::from(e)) as u32, 0),
        Buf::Structured(st) => (0, st, (REGION / u64::from(st)) as u32, 0),
        Buf::Texture(..) => unreachable!("a texture"),
    }
}

#[test]
#[ignore]
fn oracle_corpus() {
    let Some(dir) = env("VICTORY_ORACLE_CORPUS") else { return };
    let out = env("VICTORY_ORACLE_OUT").expect("VICTORY_ORACLE_OUT");
    let mut names: Vec<String> = match env("VICTORY_ORACLE_LIST") {
        Some(l) => l.split(',').map(|h| format!("compute_{}.bin", h.trim())).collect(),
        None => std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("compute_") && n.ends_with(".bin"))
            .collect(),
    };
    names.sort();
    // Resumable: containers the output already has a line for are skipped.
    let done: std::collections::BTreeSet<String> = std::fs::read_to_string(&out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split('\t').next().map(String::from))
        .collect();
    names.retain(|n| !done.contains(n.trim_start_matches("compute_").trim_end_matches(".bin")));
    let modes: Vec<String> = env("VICTORY_ORACLE_MODES").unwrap_or("halves,unaware".into()).split(',').map(String::from).collect();
    let fixed: Option<Vec<u64>> = env("VICTORY_ORACLE_SEEDS").map(|v| v.split(',').map(|s| s.parse().unwrap()).collect());
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).unwrap();
    for n in &names {
        let Ok(bytes) = std::fs::read(format!("{dir}/{n}")) else {
            let line = format!("{}\t-\t-\tMISSING\tnot in the corpus", n.trim_start_matches("compute_").trim_end_matches(".bin"));
            println!("{line}");
            writeln!(f, "{line}").unwrap();
            continue;
        };
        let hash = n.trim_start_matches("compute_").trim_end_matches(".bin");
        // Inputs shaped by the program: of 48 seeds, the three whose console run stores the most
        // (then runs longest); the data kinds cycle with the seed (zeros, halves, floats, bytes).
        let seeds = fixed.clone().unwrap_or_else(|| {
            let tries: u64 = env("VICTORY_ORACLE_SCORE_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_SCORE_SEEDS);
            // Each seed's stores and covered instructions; then, greedily, the seed adding the
            // most instructions not yet covered (ties: more stores), so different paths of the
            // program each get a seed.
            let scored: Vec<(usize, std::collections::BTreeSet<usize>, u64)> = (1..=tries)
                .filter_map(|seed| {
                    let (v, d) = std::panic::catch_unwind(|| run_one(&bytes, "halves", seed, true)).ok()?;
                    if v != "SCORE" {
                        return None;
                    }
                    let (stores, pcs) = d.split_once(' ')?;
                    Some((stores.parse().ok()?, pcs.split(',').filter_map(|p| p.parse().ok()).collect(), seed))
                })
                .collect();
            let keep: usize = env("VICTORY_ORACLE_GPU_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_GPU_SEEDS);
            let mut covered = std::collections::BTreeSet::new();
            let mut v: Vec<u64> = Vec::new();
            for _ in 0..keep {
                let best = scored
                    .iter()
                    .filter(|x| !v.contains(&x.2))
                    .max_by_key(|x| (x.1.difference(&covered).count(), x.0));
                let Some(b) = best else { break };
                if !v.is_empty() && b.1.difference(&covered).count() == 0 && b.0 == 0 {
                    break;
                }
                covered.extend(b.1.iter().copied());
                v.push(b.2);
            }
            if v.is_empty() {
                v.push(1);
            }
            v
        });
        for mode in &modes {
            for &seed in &seeds {
                let r = std::panic::catch_unwind(|| run_one(&bytes, mode, seed, false));
                let (verdict, detail) = r.unwrap_or_else(|e| {
                    let m = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
                    ("HARNESS".into(), format!("panic: {}", m.unwrap_or_default()))
                });
                // Races too rare for the passes to show every time: marked, so the verdict is the same on every run.
                let (verdict, detail) = match KNOWN_RARE_RACES.iter().find(|r| r.0 == hash && r.1 == seed) {
                    Some(r) if verdict.starts_with("MATCH") || verdict == "RACE" => ("RACE".to_string(), format!("known rare race: {}", r.2)),
                    _ => (verdict, detail),
                };
                let line = format!("{hash}\t{mode}\t{seed}\t{verdict}\t{}", detail.replace(['\t', '\n'], " "));
                println!("{line}");
                writeln!(f, "{line}").unwrap();
                // A refusal or an unsupported program is the same for every seed.
                if verdict == "REFUSED" || verdict == "UNSUPPORTED" || verdict == "HARNESS" {
                    break;
                }
            }
        }
    }
}

/// The f16 wave sum of b22a16a178976e1b's shape (hand-assembled, our own; see the
/// interpreter's `a_wave_sum_of_halves_reaches_all_64_lanes`) translated in the 32-lane mode:
/// what each lane reads as the console wave's sum of the lane numbers (the console: 2016).
#[test]
fn oracle_f16_wave_sum_in_the_32_lane_mode() {
    use super::addr_tests::{Fixture, VA_A, dispatch, halves, translate_io};
    let sum: &[u32] = &[
        0x7E02_A100, 0xBE84_25C1, 0xD501_0001, 0x0012_0280, 0x6402_02E9, 0xDE54_C101, 0x6402_02E9, 0x9360_1201,
        0x6402_02E9, 0x0009_2401, 0x6402_02FA, 0xFF09_4001, 0xD778_0002, 0x0201_0101, 0x6402_0302, 0xD760_0007,
        0x0201_4101, 0x6402_0207, 0xD760_0007, 0x0201_0101,
    ];
    let mut w = sum.to_vec();
    w.extend([0xBEFE_0404, 0x7E04_0207, 0x3402_0082, 0xDC70_8000, 0x0002_0201, 0xBF81_0000]);
    for (name, o) in [("halves", shaders::options()), ("unaware", shaders::unaware_waves(shaders::options()))] {
        let Some(mut t) = title() else { return };
        let f = Fixture::new(&t);
        let cs = match super::addr_tests::try_translate_wave(&w, 5, 0, 64, true, o) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{name}: refused: {e}");
                continue;
            }
        };
        let _ = translate_io;
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut t, &cs, &[0, 0, c, d, 0], false);
        let got: Vec<f32> = f.get(0x6_0000, 64).iter().map(|&x| oracle::float::f16_to_f32(x & 0xFFFF)).collect();
        eprintln!("{name}: lanes 0, 31, 32, 63 read {} {} {} {}", got[0], got[31], got[32], got[63]);
    }
}
