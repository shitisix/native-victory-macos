//! Title textures on the native host: the console's tiled layouts (`victory_formats::texture`)
//! detiled from title memory into backend textures.
//!
//! A title texture lives in title memory in the console's swizzled layout; the backend's texture is
//! Apple's own. Each texture the host samples is detiled into a linear staging buffer and uploaded,
//! mip by mip and slice by slice, when the memory's content changed since the last time (a hash of
//! the memory, taken when work is submitted). Render targets and depth targets are the GPU's: they
//! start empty and are not read from memory. With `VICTORY_TEXTURE_BACK=1`, textures compute writes
//! are retiled back into title memory ([`Back`]).
//!
//! shortcut: the detile runs on the CPU (`Layout::detile`, the code the D3D12 host uses too) and
//! a thread hashes the memory of every sampled texture round after round (see `Watch`); a compute detile that reads the
//! pool buffer directly and a per-page change test (what `watch.rs` gives the D3D12 host) are the
//! next step. A change detiles the whole texture.
//!
//! A submission's textures are read, hashed and detiled on a few threads without the host's lock
//! ([`prepare`]); only the probes that pick them ([`Title::sync_jobs`]) and the uploads
//! ([`Title::sync_apply`]) hold it. Under the lock that work stopped every thread of a title that
//! streams (hundreds of MiB of textures a second), for most of each second.

use super::descriptors::format;
use super::digest::{Digest, Digester, digest};
use super::host::NativeHost;
use super::memory::PoolTable;
use super::texture_churn::{self as churn, Switch, Why};
use super::title::Title;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_backend::resources::*;
use victory_formats::texture::{Dimension, Layout};

/// `D3D12_RESOURCE_FLAGS`.
const RENDER_TARGET: u32 = 1;
const DEPTH_STENCIL: u32 = 2;
const UNORDERED_ACCESS: u32 = 4;

/// A title texture as the title made it: its description and where its memory is.
#[derive(Clone)]
pub struct TextureInfo {
    pub dimension: Dimension,
    /// DXGI format number, the console's (before `pc_format`).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    /// Array length, or depth for 3D.
    pub depth_or_layers: u32,
    pub flags: u32,
    /// The layout of plane 0 (depth, for depth and stencil).
    pub layout: Layout,
    pub memory: *const u8,
    pub size: usize,
    /// The title gave no layout (its description's layout word is 0): the host chose the swizzle
    /// from the flags (`resource::texture_layout`), so a render target and a view of its memory
    /// without the render-target flag get different swizzles for one memory ([`alias_target`]).
    pub default_layout: bool,
}

impl TextureInfo {
    /// A packed 16-bit texture the title writes from compute: Metal cannot write those formats, so
    /// the host keeps it as RGBA8 (see [`widen`]).
    pub fn widened(&self) -> bool {
        self.flags & UNORDERED_ACCESS != 0 && is_packed16(self.format)
    }

    pub fn render_target(&self) -> bool {
        self.flags & (RENDER_TARGET | DEPTH_STENCIL) != 0
    }

    /// The backend's description of it; `None` for formats or shapes the host does not know.
    pub fn desc(&self) -> Option<TextureDesc> {
        let depth = self.flags & DEPTH_STENCIL != 0;
        let mut format = if self.widened() { Format::Rgba8Unorm } else { format(self.format)? };
        // A typeless 32-bit float is a depth target when the texture is one.
        if depth && format == Format::R32Float {
            format = Format::D32Float;
        }
        if depth && format == Format::R16Unorm {
            format = Format::D16Unorm;
        }
        let (dim, d) = match self.dimension {
            Dimension::Tex3d => (TexDim::D3, self.depth_or_layers as usize),
            _ if self.depth_or_layers > 1 => (TexDim::D2Array, self.depth_or_layers as usize),
            _ => (TexDim::D2, 1),
        };
        Some(TextureDesc {
            dim,
            format,
            width: self.width as usize,
            height: self.height.max(1) as usize,
            depth_or_layers: d,
            mips: self.layout.mips.len().max(1),
            render_target: self.render_target(),
            unordered_access: self.flags & UNORDERED_ACCESS != 0,
        })
    }
}

/// The scanner skips a texture a submission read whole since its last round: that reading set the
/// digest the scanner compares with (`Watch::seen`), so the round would only find a write made
/// since, which the next round finds too. `VICTORY_TEXTURE_SCAN_SKIP_FRESH=0` reads them as before.
pub(super) static SCAN_SKIP_FRESH: Switch = Switch::new("VICTORY_TEXTURE_SCAN_SKIP_FRESH", true);
/// The scanner stops watching a texture once it is no longer filled from title memory (a GPU
/// copy wrote it: [`Tracked::kept_from_memory`]); what it found there was never read.
/// `VICTORY_TEXTURE_SCAN_SKIP_KEPT=0` keeps watching them as before.
pub(super) static SCAN_SKIP_KEPT: Switch = Switch::new("VICTORY_TEXTURE_SCAN_SKIP_KEPT", true);
/// A placed texture another description took the address of is kept aside ([`Parked`]) instead
/// of released, and taken back if its description is placed there again: its memory is read
/// once and compared with what its host texture holds, instead of uploaded as a new texture.
/// `VICTORY_TEXTURE_PARK_PLACED=0` releases it as before.
pub(super) static PARK_PLACED: Switch = Switch::new("VICTORY_TEXTURE_PARK_PLACED", true);
/// A render target, or a texture uploaded before, whose memory GPU work wrote through a buffer
/// (a copy, a fill, an unordered-access buffer view) since its last upload is not uploaded for
/// the change found next: guess, off by default (`VICTORY_TEXTURE_SKIP_GPU_WRITTEN=1`), for the
/// case where that memory is another resource's in turn (aliased) and the upload would replace
/// what the GPU drew with that resource's bytes.
pub(super) static SKIP_GPU_WRITTEN: Switch = Switch::new("VICTORY_TEXTURE_SKIP_GPU_WRITTEN", false);
/// Experiment (`VICTORY_TEXTURE_KEEP_TARGETS=1`, off by default): a render target is never filled
/// from title memory, and an unordered-access texture only once. In the world three quarters of
/// the uploaded bytes went into such textures, each with a digest never seen before, found by the
/// scanner: memory other work reuses, uploaded over what the GPU drew.
pub(super) static KEEP_TARGETS: Switch = Switch::new("VICTORY_TEXTURE_KEEP_TARGETS", false);
thread_local! {
    /// [`Title::realize_as`] makes a texture of its own.
    static NO_ALIAS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A texture made over exactly the memory of a texture the GPU writes (a render target, an
/// unordered-access texture, a copy destination), with the same shape, layout and texel size, is
/// a Metal view of that texture's host texture in its own format ([`alias_target`]) instead of a
/// texture of its own filled from title memory, which the GPU never writes (the title's placed
/// R9G9B9E5 views over R32_UINT textures compute writes). `VICTORY_TEXTURE_ALIAS=0` makes them
/// textures of their own as before.
pub(super) static ALIAS: Switch = Switch::new("VICTORY_TEXTURE_ALIAS", true);
/// A render target drawn or cleared into, or an unordered-access texture a dispatch bound for
/// writing, holds what the GPU made: from then on it is not filled from title memory, as a GPU
/// copy's destination is not ([`Tracked::kept_from_memory`]). `VICTORY_TEXTURE_KEEP_VIEW_WRITTEN=0`
/// uploads changes found in their memory as before.
pub(super) static KEEP_VIEW_WRITTEN: Switch = Switch::new("VICTORY_TEXTURE_KEEP_VIEW_WRITTEN", true);
/// The D3D12 host's rule for what title memory fills (`texture.rs` `title_written`, checked at
/// `draw.rs:1859`, `bindless.rs:159`, `list.rs:733,845,975`): a host texture made with the
/// render-target, depth or unordered-access flag is never filled from title memory. It starts
/// as the host made it (zeros: a committed resource there, a new shared texture here) and holds
/// only what the GPU writes; title memory is read only for textures without those flags, and
/// for those only until a host copy wrote them (`host_written`). So a render target or an
/// unordered-access texture is not watched, probed or uploaded at all, however its memory
/// changes and whether or not a host view was seen writing it (a UAV a shader reaches by heap
/// index was never seen). `VICTORY_TEXTURE_FILL_POLICY=legacy` fills them as before: render
/// targets when their memory changes, unordered-access textures once and then on change, both
/// until a host view is seen writing them ([`KEEP_VIEW_WRITTEN`], [`KEEP_TARGETS`]).
pub(super) static FILL_LEGACY: Switch = Switch::when("VICTORY_TEXTURE_FILL_POLICY", "legacy");

/// Placed textures are kept per (address, description), as the D3D12 host keeps them
/// (`resource.rs` `texture_at`: one placed resource per address and description, for the run,
/// all of one memory sharing its host texture): another description placed at the same address
/// does not release the one there before, which lives on until its pool is released. A
/// GPU-written placed texture keeps what the GPU wrote, and its alias views stay views of it
/// (a ping-pong pair of history targets, or a target described anew each frame, lost its contents
/// at each placement), and a description placed over a GPU writer's memory is a view of it
/// ([`alias_target`]) rather than a texture filled from memory. A superseded placement filled
/// from title memory alone is still parked ([`PARK_PLACED`]): its memory gives it back.
/// `VICTORY_TEXTURE_PLACED_PER_ADDRESS=1` keeps one per address as before.
pub(super) static ONE_PER_ADDRESS: Switch = Switch::new("VICTORY_TEXTURE_PLACED_PER_ADDRESS", false);

/// Whether a texture of this description is never filled from title memory ([`FILL_LEGACY`]
/// off): the GPU's alone, as the D3D12 host's `title_written` is false for it.
fn gpu_owned(info: &TextureInfo) -> bool {
    !FILL_LEGACY.on() && info.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0
}

/// Bytes a second the scanner thread reads at most (`VICTORY_TEXTURE_SCAN_MIB_S=<MiB>`; unset or
/// 0: as fast as it can, as before).
fn scan_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_SCAN_MIB_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Spreads the scanner's reads over time: at most `per_s` bytes a second (0: no limit). Time not
/// used while it is idle is not saved up beyond a second.
pub(super) struct Pacer {
    per_s: u64,
    start: Option<std::time::Instant>,
    spent: u64,
}

impl Pacer {
    pub(super) fn new(per_s: u64) -> Pacer {
        Pacer { per_s, start: None, spent: 0 }
    }

    /// How long to wait at `now` before reading `bytes` more.
    pub(super) fn wait(&mut self, bytes: u64, now: std::time::Instant) -> std::time::Duration {
        if self.per_s == 0 {
            return std::time::Duration::ZERO;
        }
        let start = *self.start.get_or_insert(now);
        let elapsed = now.saturating_duration_since(start);
        let due = std::time::Duration::from_secs_f64(self.spent as f64 / self.per_s as f64);
        if elapsed > due + std::time::Duration::from_secs(1) {
            (self.start, self.spent) = (Some(now), bytes);
            return std::time::Duration::ZERO;
        }
        self.spent += bytes;
        due.saturating_sub(elapsed)
    }
}

/// Whether texture memory is read through the kernel only (`VICTORY_TEXTURE_KERNEL_READS=1`), as
/// it was before reads straight from the pools ([`read_texture_bytes_known`]).
fn kernel_reads() -> bool {
    env_set!("VICTORY_TEXTURE_KERNEL_READS")
}

/// For the trace: bytes of texture memory copied straight from the pools, bytes read through the
/// kernel, and reads whose mappings changed under them (probes and the scanner included).
static READS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads and change probes must see the same bytes, including across holes in title memory.
/// False if they could not be read at once (a hole: zeros there).
fn read_texture_bytes(table: Option<&PoolTable>, at: *const u8, out: &mut [u8]) -> bool {
    read_texture_bytes_known(table, at, out, false)
}

/// [`read_texture_bytes`] when `known_partial` says an earlier whole read of this texture met an
/// unmapped or protected range: skips the initial whole-range kernel read that would copy the
/// readable prefix and then fail at the hole, and returns `true` again once every page is readable.
///
/// What the pool table `table` maps is copied straight from the pool's own mapping (the title's
/// memory is ours: the pools are mapped in this process, and the GPU reads them zero copy). Only
/// what no mapping shows goes to the kernel, which reads the title's address and zero-fills what
/// is not readable there, as every read did before: a hole the table knows (a fine mip not
/// mapped yet) costs a region query, not a failed read of the whole texture. Without a table, or
/// with `VICTORY_TEXTURE_KERNEL_READS=1`, the kernel reads it all.
///
/// Why not a plain load from the title's address: that address is the title's alias of a pool
/// page, which the title may unmap (no access) or protect at any time, also while the read runs
/// (the first reads, 982e0488, were "only an address, checked by the kernel when read"). A load
/// there would fault on a host thread. The pool's own mapping is never protected or unmapped
/// while the table lists the pool, and [`PoolTable::read`] holds the pool listed while it copies.
fn read_texture_bytes_known(table: Option<&PoolTable>, at: *const u8, out: &mut [u8], known_partial: bool) -> bool {
    let Some(table) = table.filter(|_| !kernel_reads() && !out.is_empty()) else {
        READS[1].fetch_add(out.len() as u64, Relaxed);
        return kernel_read(at, out, known_partial);
    };
    let read = table.read(at.addr(), out);
    READS[0].fetch_add(read.direct as u64, Relaxed);
    READS[2].fetch_add(u64::from(read.moved), Relaxed);
    READS[1].fetch_add((out.len() - read.direct) as u64, Relaxed);
    if read.direct == 0 {
        // In no pool at all (or moving all the time): read as before.
        return kernel_read(at, out, known_partial);
    }
    let mut whole = true;
    for (off, len) in read.holes {
        // Mostly a range the title has not mapped: skip the read of it that would fail.
        whole &= kernel_read(at.wrapping_add(off), &mut out[off..off + len], true);
    }
    whole
}

/// Reads title memory through the kernel: zeros where it cannot be read, and false then.
fn kernel_read(at: *const u8, out: &mut [u8], known_partial: bool) -> bool {
    #[cfg(target_os = "macos")]
    return read_texture_chunk(
        at,
        out,
        known_partial,
        super::safe_read,
        victory_platform::mem::next_region,
    );
    #[cfg(not(target_os = "macos"))]
    {
        let _ = known_partial;
        let read = super::safe_read(at, out);
        if !read {
            out.fill(0);
        }
        read
    }
}

#[cfg(target_os = "macos")]
fn read_texture_chunk(
    at: *const u8,
    out: &mut [u8],
    known_partial: bool,
    mut read: impl FnMut(*const u8, &mut [u8]) -> bool,
    mut next_region: impl FnMut(usize) -> Option<victory_platform::mem::Region>,
) -> bool {
    use victory_platform::mem::{Protect, page_size};

    if out.is_empty() {
        return true;
    }
    let base = at.addr();
    let page = page_size();
    let single_page = out.len() <= page - base % page;
    if (!known_partial || single_page) && read(at, out) {
        return true;
    }
    if single_page {
        out.fill(0);
        return false;
    }
    let Some(end) = base.checked_add(out.len()) else {
        out.fill(0);
        return false;
    };
    let mut cur = base;
    let mut whole = true;
    while cur < end {
        let Some(region) = next_region(cur) else {
            break;
        };
        let start = cur.max(region.base);
        let stop = end.min(region.base.saturating_add(region.len));
        if start >= stop {
            break;
        }
        if cur < start {
            out[cur - base..start - base].fill(0);
            whole = false;
        }
        if region.protect.0 & Protect::READ.0 == 0 {
            out[start - base..stop - base].fill(0);
            whole = false;
        } else if !read(start as *const u8, &mut out[start - base..stop - base]) {
            whole = false;
            // The mapping may have changed after the query. Salvage this span page by page.
            let mut pos = start;
            while pos < stop {
                let n = (page - pos % page).min(stop - pos);
                let part = &mut out[pos - base..pos - base + n];
                if !read(pos as *const u8, part) {
                    part.fill(0);
                }
                pos += n;
            }
        }
        cur = stop;
    }
    if cur < end {
        out[cur - base..].fill(0);
        whole = false;
    }
    whole
}

/// Reads `len` bytes of title memory (zeros where it cannot be read: a page the title never mapped).
pub fn read_memory(at: *const u8, len: usize) -> Vec<u8> {
    read_memory_in(None, at, len)
}

/// [`read_memory`], straight from the pools `table` maps.
fn read_memory_in(table: Option<&PoolTable>, at: *const u8, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let _ = read_into(table, at as usize, &mut out, false);
    out
}

/// Fills `out` from title memory at `at`, with zeros where it cannot be read; whether some of it
/// could not be read at once (`VICTORY_TRACE_TEXTURE_SYNC=1` counts those textures).
fn read_into(table: Option<&PoolTable>, at: usize, out: &mut [u8], known_partial: bool) -> bool {
    !read_texture_bytes_known(table, at as *const u8, out, known_partial)
}

/// DXGI `B5G6R5_UNORM` (85), `B5G5R5A1_UNORM` (86) and `B4G4R4A4_UNORM` (115).
fn is_packed16(format: u32) -> bool {
    matches!(crate::resource::pc_format(format), 85 | 86 | 115)
}

/// A packed 16-bit texel as 8-bit channels, red first.
fn unpack16(format: u32, t: u16) -> [u8; 4] {
    let e = |v: u16, bits: u32| {
        let m = (1u32 << bits) - 1;
        ((u32::from(v) & m) * 255 / m) as u8
    };
    match crate::resource::pc_format(format) {
        85 => [e(t >> 11, 5), e(t >> 5, 6), e(t, 5), 255],
        86 => [e(t >> 10, 5), e(t >> 5, 5), e(t, 5), e(t >> 15, 1)],
        _ => [e(t >> 8, 4), e(t >> 4, 4), e(t, 4), e(t >> 12, 4)],
    }
}

fn pack16(format: u32, p: [u8; 4]) -> u16 {
    let q = |v: u8, bits: u32| u16::from(v) >> (8 - bits);
    match crate::resource::pc_format(format) {
        85 => q(p[0], 5) << 11 | q(p[1], 6) << 5 | q(p[2], 5),
        86 => q(p[3], 1) << 15 | q(p[0], 5) << 10 | q(p[1], 5) << 5 | q(p[2], 5),
        _ => q(p[3], 4) << 12 | q(p[0], 4) << 8 | q(p[1], 4) << 4 | q(p[2], 4),
    }
}

/// Title texels of a packed 16-bit format as the RGBA8 texels the host keeps.
fn widen(format: u32, texels: &[u8]) -> Vec<u8> {
    texels
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|t| unpack16(format, u16::from_le_bytes(*t)))
        .collect()
}

/// The reverse of [`widen`], to the title's packing.
fn narrow(format: u32, texels: &[u8]) -> Vec<u8> {
    texels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| pack16(format, *p).to_le_bytes())
        .collect()
}

/// Host texels as title memory holds them: the reverse of [`to_host`].
fn from_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_right(4).to_le_bytes();
        }
    }
}

/// Title texels as the host format holds them: DXGI `B4G4R4A4_UNORM` (115) has blue in the low
/// nibble and alpha in the top one, Metal's `ABGR4Unorm` alpha low and red top. The host's own
/// writes and reads agree with each other, so only bytes from title memory are converted.
pub fn to_host(format: u32, texels: &mut [u8]) {
    if format == 115 {
        for t in texels.as_chunks_mut::<2>().0 {
            *t = u16::from_le_bytes(*t).rotate_left(4).to_le_bytes();
        }
    }
}

/// One mip of one slice, detiled: what `ResourceBackend::upload_texture` takes.
struct Level {
    mip: usize,
    slice: usize,
    texels: Vec<u8>,
    row: usize,
    slice_pitch: usize,
}

/// Detiles every mip of every slice of `tiled` (a texture's whole memory): the levels detiled,
/// and the error that stopped it short if one did.
fn detile(layout: &Layout, dimension: Dimension, format: u32, widened: bool, tiled: &[u8]) -> (Vec<Level>, Result<(), String>) {
    let slices = if dimension == Dimension::Tex3d { 1 } else { layout.slices };
    let n = layout.desc.element_bytes as usize;
    let mut levels = Vec::new();
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        for slice in 0..slices {
            let mut texels = vec![0u8; slice_pitch * depth];
            if let Err(e) = layout.detile(tiled, mip, slice, &mut texels, row, slice_pitch) {
                return (levels, Err(format!("detile mip {mip} slice {slice}: {e:?}")));
            }
            let (texels, row, slice_pitch) = if widened {
                (widen(format, &texels), row * 2, slice_pitch * 2)
            } else {
                to_host(format, &mut texels);
                (texels, row, slice_pitch)
            };
            levels.push(Level { mip: mip as usize, slice: slice as usize, texels, row, slice_pitch });
        }
    }
    (levels, Ok(()))
}

/// An upload [`Title::sync_apply_with`] left to its caller: the texture (kept alive here) and what
/// to write into it.
pub(super) struct Deferred<B: ResourceBackend> {
    texture: Arc<B::Texture>,
    levels: Vec<Level>,
}

/// Makes the uploads `sync_apply_with` deferred. Needs no lock: a Metal texture takes
/// `replaceRegion` from any thread, and the `Arc` keeps the texture alive if the title releases
/// it meanwhile.
pub(super) fn upload_deferred<B: ResourceBackend>(backend: &B, uploads: Vec<Deferred<B>>) {
    for d in uploads {
        upload_levels(backend, &d.texture, &d.levels);
    }
}

fn upload_levels<B: ResourceBackend>(backend: &B, tex: &B::Texture, levels: &[Level]) {
    for l in levels {
        backend.upload_texture(tex, l.mip, l.slice, &l.texels, l.row, l.slice_pitch);
    }
}

/// Detiles every mip of every slice of `tiled` (the texture's whole memory) into `tex`.
pub fn upload<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &[u8],
) -> Result<(), String> {
    let (levels, result) = detile(&info.layout, info.dimension, info.format, info.widened(), tiled);
    upload_levels(backend, tex, &levels);
    result
}

/// The reverse of [`upload`]: every mip of every slice of `tex`, retiled into `tiled` (the
/// texture's whole memory; bytes between subresources stay as they are).
fn download<B: ResourceBackend>(
    backend: &B,
    tex: &B::Texture,
    info: &TextureInfo,
    tiled: &mut [u8],
) -> Result<(), String> {
    let layout = &info.layout;
    let slices = if info.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    };
    let n = layout.desc.element_bytes as usize;
    for mip in 0..layout.mips.len() as u32 {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * n;
        let slice_pitch = row * m.height as usize;
        let depth = layout.subresource_depth(mip).max(1) as usize;
        let mut linear = vec![0u8; slice_pitch * depth];
        for slice in 0..slices {
            if info.widened() {
                let mut wide = vec![0u8; linear.len() * 2];
                backend.read_texture(tex, mip as usize, slice as usize, &mut wide, row * 2, slice_pitch * 2);
                linear = narrow(info.format, &wide);
            } else {
                backend.read_texture(tex, mip as usize, slice as usize, &mut linear, row, slice_pitch);
                from_host(info.format, &mut linear);
            }
            layout
                .tile(tiled, mip, slice, &linear, row, slice_pitch)
                .map_err(|e| format!("tile mip {mip} slice {slice}: {e:?}"))?;
        }
    }
    Ok(())
}

/// The largest texture copied back (the ocean maps are small; a guess until a world run's
/// "copied back" lines show what is written).
const BACK_LIMIT: usize = 4 << 20;

/// Textures compute work wrote, to be copied back into title memory once it completes
/// (`VICTORY_TEXTURE_BACK=1`). Host textures are the GPU's own, so without this the title's CPU
/// reads what was there before (VIctory-macOS issue #46: boats sink).
///
/// shortcut: copied back before a fence value is shown to the title; a title that instead polls a
/// label the GPU writes into memory may read a frame late.
pub(super) struct Back<B: PresentBackend> {
    /// A fence of ours per title queue, and the last value queued on it.
    fences: HashMap<usize, (Arc<B::Fence>, u64)>,
    /// Submissions not yet copied back: reached when the fence has the value.
    pending: Vec<(Arc<B::Fence>, u64, Vec<usize>)>,
    /// Textures already logged.
    logged: std::collections::HashSet<usize>,
}

impl<B: PresentBackend> Default for Back<B> {
    fn default() -> Self {
        Back {
            fences: HashMap::new(),
            pending: Vec::new(),
            logged: Default::default(),
        }
    }
}

impl<B: PresentBackend> Back<B> {
    /// The signal the next work of title queue `key` carries (`None` with copy-back off): in the
    /// work's own command buffer, so it does not hang on the order command buffers complete in.
    pub(super) fn next(&mut self, host: &NativeHost<B>, key: usize) -> Option<(Arc<B::Fence>, u64)> {
        if !host.collecting_written() {
            return None;
        }
        let (fence, value) = match self.fences.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => match host.backend.create_fence(0) {
                Ok(f) => e.insert((Arc::new(f), 0)),
                Err(error) => {
                    tracing::warn!(%error, "no fence to copy textures back by");
                    return None;
                }
            },
        };
        *value += 1;
        Some((fence.clone(), *value))
    }

    /// That work went to the GPU: if it wrote textures, they are copied back once `signal` is
    /// reached.
    pub(super) fn submitted(&mut self, host: &NativeHost<B>, signal: Option<(Arc<B::Fence>, u64)>) {
        let written = host.take_written();
        if let Some((fence, value)) = signal
            && !written.is_empty()
        {
            self.pending.push((fence, value, written));
        }
    }
}

/// Textures whose memory the scanner thread watches, and those it found changed.
///
/// Hashing every sampled texture's memory on every submission (150 ms at 170 MiB, under the
/// title lock the title's other threads wait on) made a title that streams textures slow to a
/// crawl as they accumulated. A thread of its own hashes them in rounds, off the lock, and a
/// submission only looks at the textures it marked.
/// shortcut: a change is seen one round later (a round is as long as the hashing takes, about
/// 100 ms for 150 MiB), so a texture written just before it is sampled may show its old content
/// for a few frames; a per-page write test would make that exact.
#[derive(Default)]
struct Watch {
    /// Title texture key to (address, bytes, whether it is a render target: its first sight is
    /// its baseline, not a change; which texture of that key: [`Tracked::serial`]).
    entries: HashMap<usize, (usize, usize, bool, u64)>,
    dirty: std::collections::HashSet<usize>,
    /// The hash of each texture's memory as last read whole, by the scanner or by a submission.
    /// What a submission read, the host texture holds: the scanner does not report it again (it
    /// used to report every new texture and every write a probe had caught already, and each
    /// report is the whole texture read once more).
    seen: HashMap<usize, Digest>,
    /// Textures whose last whole read met an unmapped or protected range (fine mips not mapped yet).
    partial: std::collections::HashSet<usize>,
    /// The pool table each texture's memory is read through (none: through the kernel).
    tables: HashMap<usize, Arc<PoolTable>>,
    /// Textures a submission read whole since the scanner's last round began ([`SCAN_SKIP_FRESH`]).
    fresh: HashSet<usize>,
}

impl Watch {
    /// Texture `key` is gone. Its hash goes with it: the key (an object's address, a placement)
    /// names another texture later, and a render target compared with the old one's hash had
    /// its memory uploaded over what was drawn into it.
    fn released(&mut self, key: usize) {
        self.entries.remove(&key);
        self.dirty.remove(&key);
        self.seen.remove(&key);
        self.partial.remove(&key);
        self.tables.remove(&key);
        self.fresh.remove(&key);
    }
}

type Watched = std::sync::Mutex<Option<Watch>>;

static WATCH: Watched = std::sync::Mutex::new(None);

fn watch<R>(f: impl FnOnce(&mut Watch) -> R) -> R {
    watch_in(&WATCH, f)
}

fn watch_in<R>(watched: &Watched, f: impl FnOnce(&mut Watch) -> R) -> R {
    f(watched.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

/// One round of the scanner: hashes the memory of each texture `watched` lists, without holding
/// it, and marks those that changed since they were last read whole.
#[cfg(test)]
fn scan_round(watched: &Watched, buf: &mut [u8]) {
    scan_round_paced(watched, buf, &mut Pacer::new(0));
}

/// For tests: one scanner round now, on the calling thread.
#[cfg(all(test, target_os = "macos"))]
pub(super) fn scan_now() {
    scan_round(&WATCH, &mut vec![0; 1 << 20]);
}

/// For tests: held by the scanner thread for each round. A test that holds it knows no round is
/// hashing memory it writes meanwhile (a round that read half of a write marks the texture dirty
/// again after the submission that read all of it).
#[cfg(test)]
static SCAN_ROUND: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// For tests: no background scanner round runs, nor is under way, while the guard is held.
#[cfg(all(test, target_os = "macos"))]
pub(super) fn hold_scanner() -> std::sync::MutexGuard<'static, ()> {
    SCAN_ROUND.lock().unwrap_or_else(|e| e.into_inner())
}

/// For tests: whether the scanner watches texture `key`.
#[cfg(all(test, target_os = "macos"))]
pub(super) fn watching(key: usize) -> bool {
    watch(|w| w.entries.contains_key(&key))
}

/// [`scan_round`] within `pacer`'s budget, leaving out what a submission read since the last
/// round ([`SCAN_SKIP_FRESH`]).
fn scan_round_paced(watched: &Watched, buf: &mut [u8], pacer: &mut Pacer) {
    type Listed = (usize, (usize, usize, bool, u64), Option<Arc<PoolTable>>);
    let list: Vec<Listed> = watch_in(watched, |w| {
        let Watch { entries, seen, partial, tables, fresh, .. } = w;
        seen.retain(|k, _| entries.contains_key(k));
        partial.retain(|k| entries.contains_key(k));
        tables.retain(|k, _| entries.contains_key(k));
        let fresh = std::mem::take(fresh);
        let skip = SCAN_SKIP_FRESH.on();
        entries
            .iter()
            .filter(|(k, _)| !(skip && fresh.contains(k)))
            .map(|(&k, &v)| (k, v, tables.get(&k).cloned()))
            .collect()
    });
    for (key, entry, table) in &list {
        let (key, entry) = (*key, *entry);
        let (at, size, target, _) = entry;
        // What it is compared with; `None` (skipped) if it was released since the list.
        let known = |w: &Watch| (w.entries.get(&key) == Some(&entry)).then(|| w.seen.get(&key).copied());
        let Some((before, was_partial)) = watch_in(watched, |w| known(w).map(|b| (b, w.partial.contains(&key)))) else {
            continue;
        };
        let mut h = Digester::new();
        let mut unreadable = false;
        for off in (0..size).step_by(buf.len()) {
            let n = buf.len().min(size - off);
            let wait = pacer.wait(n as u64, std::time::Instant::now());
            if !wait.is_zero() {
                std::thread::sleep(wait);
            }
            churn::SCANNED.fetch_add(n as u64, Relaxed);
            unreadable |= !read_texture_bytes_known(table.as_deref(), (at + off) as *const u8, &mut buf[..n], was_partial);
            h.update(&buf[..n]);
        }
        let h = h.finish();
        watch_in(watched, |w| {
            // Released, or read by a submission while it was hashed here: this reading is the
            // older one, and the next round compares with the submission's.
            if known(w) != Some(before) {
                return;
            }
            if unreadable {
                w.partial.insert(key);
            } else {
                w.partial.remove(&key);
            }
            w.seen.insert(key, h);
            if before != Some(h) && !(target && before.is_none()) {
                w.dirty.insert(key);
            }
        });
    }
}

fn start_scanner() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("victory texture scan".into()).spawn(|| {
            let mut buf = vec![0u8; 1 << 20];
            let mut pacer = Pacer::new(scan_budget());
            loop {
                #[cfg(test)]
                let _round = SCAN_ROUND.lock().unwrap_or_else(|e| e.into_inner());
                scan_round_paced(&WATCH, &mut buf, &mut pacer);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
    });
}

/// A texture the host keeps for a title texture.
pub struct Tracked<B: ResourceBackend> {
    pub texture: Arc<B::Texture>,
    info: TextureInfo,
    /// Which texture this is: its key (an object's address, a placement) names another one later.
    serial: u64,
    /// The hash of the memory last uploaded; `None` for targets and before the first upload.
    last: Option<Digest>,
    /// Uploads of its memory so far.
    pub uploads: u64,
    /// Submission serial (`Title::sync_serial`) through which its memory is probed at submission
    /// rather than left to the scanner (0: cold), and the hash of its samples when it was last
    /// read whole (a probe that reads others reports a write).
    hot_until: u64,
    probe: Option<Digest>,
    /// Whether its last write showed in the sampled probe (a movie's planes, a streamed texture:
    /// written whole): then it is read whole only every `WHOLE_EVERY` probes (backing off across
    /// consecutive unchanged whole checks), and probes skipped since. Set at each upload
    /// (`sync_apply`), and returned to periodic checks once a follow-up whole read finds no write.
    sampled_sees_writes: bool,
    unchanged_whole: u8,
    skipped: u32,
    /// Whether its last whole read met an unmapped or protected range (fine mips not mapped yet).
    partial: bool,
    /// Its last upload was all zeros: it is probed (`Title::blank_keys`) until written, however
    /// long that takes (a movie's planes are made blank about 40 s before the movie decodes into
    /// them; once left to the scanner, their first frames showed green for a second or two).
    blank: bool,
    /// Render-target views already made, kept so the same attachment keeps its identity.
    #[cfg(target_os = "macos")]
    target_views: Vec<(ViewDesc, Arc<B::Texture>)>,
    /// A GPU copy wrote it: its host texture holds what title memory does not, and is never
    /// filled from that memory again.
    gpu_written: bool,
    /// The serial of GPU writes to title memory (`texture_churn::Ranges`) at its last upload (at
    /// its making before that): writes after it overlap its memory or not.
    gpu_mark: u64,
    /// The key of the GPU-written texture whose host texture this one is a view of ([`ALIAS`]):
    /// it is never filled from title memory.
    alias_of: Option<usize>,
    /// The pool its memory was in when it was made: a texture left over from a pool released
    /// since (a resource object the title never released) is not what a new one there aliases.
    pool: Option<usize>,
}

impl<B: ResourceBackend> Tracked<B> {
    /// The title texture it is made for (for a capture).
    pub(super) fn info(&self) -> &TextureInfo {
        &self.info
    }

    /// The GPU-written texture whose host texture this one is a view of (for a capture).
    pub(super) fn alias_of(&self) -> Option<usize> {
        self.alias_of
    }

    /// Whether a GPU copy wrote it (for a capture: its contents are then the GPU's).
    pub(super) fn gpu_written_now(&self) -> bool {
        self.gpu_written
    }

    /// The render-target views made over it (for a capture).
    pub(super) fn views(&self) -> Vec<(ViewDesc, &Arc<B::Texture>)> {
        let views: Vec<(ViewDesc, &Arc<B::Texture>)>;
        #[cfg(target_os = "macos")]
        {
            views = self.target_views.iter().map(|(v, t)| (*v, t)).collect();
        }
        #[cfg(not(target_os = "macos"))]
        {
            views = Vec::new();
        }
        views
    }

    /// Whether the host texture is no longer filled from title memory: a GPU copy wrote it
    /// ([`Title::gpu_written`]). One never uploaded and not a render target takes its first upload.
    fn kept_from_memory(&self) -> bool {
        self.alias_of.is_some() || gpu_owned(&self.info) || self.gpu_written && (self.uploads > 0 || self.info.render_target())
    }

    /// Whether the GPU writes it: a colour render target, an unordered-access texture, a copy's
    /// destination.
    fn gpu_writes(&self) -> bool {
        writes_on_gpu(&self.info) || self.gpu_written
    }
}

/// Whether a texture of this description is one the GPU writes through a host view.
fn writes_on_gpu(info: &TextureInfo) -> bool {
    info.flags & (RENDER_TARGET | UNORDERED_ACCESS) != 0 && info.flags & DEPTH_STENCIL == 0
}

/// Whether `reader` can be a view of `writer`'s host texture: the same memory, shape, mips, tiling
/// and texel size (only the format differs, or not even that), neither a depth texture, and
/// nothing asked of the reader that the writer's host texture was not made for (render target,
/// shader writes).
///
/// Guess: two descriptions of one memory that both left the layout to the host
/// ([`TextureInfo::default_layout`]) and differ only in the swizzle the host chose from their
/// flags have one layout on the console (the title writes a render target and reads its memory
/// through a placed view without the render-target flag: R32_UINT lighting targets read as
/// R9G9B9E5). The reader is a view of the writer, in the writer's layout.
fn alias_target(writer: &TextureInfo, reader: &TextureInfo) -> bool {
    let (Some(w), Some(r)) = (writer.desc(), reader.desc()) else { return false };
    let place = (writer.memory, writer.dimension, writer.width, writer.height, writer.depth_or_layers)
        == (reader.memory, reader.dimension, reader.width, reader.height, reader.depth_or_layers);
    let layout = (writer.size == reader.size && writer.layout.desc == reader.layout.desc)
        || (writer.default_layout
            && reader.default_layout
            && writer.layout.desc == victory_formats::texture::Desc { swizzle: writer.layout.desc.swizzle, ..reader.layout.desc.clone() });
    place && layout && !w.format.is_depth()
        && !r.format.is_depth()
        && w.format.block() == r.format.block()
        && w.format.block().0 == 1
        && (w.render_target || !r.render_target)
        && (w.unordered_access || !r.unordered_access)
}

/// The other format of an sRGB pair.
#[cfg(target_os = "macos")]
fn srgb_twin(f: Format) -> Option<Format> {
    Some(match f {
        Format::Rgba8Unorm => Format::Rgba8UnormSrgb,
        Format::Rgba8UnormSrgb => Format::Rgba8Unorm,
        Format::Bgra8Unorm => Format::Bgra8UnormSrgb,
        Format::Bgra8UnormSrgb => Format::Bgra8Unorm,
        _ => return None,
    })
}

/// Submissions a texture whose memory changed stays hot without a further change.
pub(super) const HOT: u32 = 600;
/// Time one submission spends probing hot textures, and again blank ones. Boot movies and UI
/// glyph caches have a few hot textures and a few hundred blank ones (the movie's planes among
/// them, blank until the title decodes into them), all of which a submission must reach: a count
/// limit left a plane's first frames unseen (solid green). When world streaming realizes thousands
/// of blank textures the time bounds the probing and the cursor resumes where the last submission
/// stopped, while the scanner thread catches the rest off the host lock.
///
/// shortcut: past a few thousand blank textures a write is noticed a few submissions late (unless
/// the scanner catches it first); at least `MIN_SYNC_HOT` of each are probed whatever the time.
const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(2);
/// [`PROBE_BUDGET`], or `VICTORY_PROBE_BUDGET_US=<microseconds>` for each of the two rounds (a
/// knob for measuring: the blank round uses its whole budget at every submission in the world).
fn probe_budget() -> std::time::Duration {
    static US: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    US.get_or_init(|| std::env::var("VICTORY_PROBE_BUDGET_US").ok().and_then(|v| v.parse().ok()))
        .map_or(PROBE_BUDGET, std::time::Duration::from_micros)
}
/// Hot textures a submission probes at least, however long the probes take.
const MIN_SYNC_HOT: usize = 32;
/// Pages of a large hot texture's memory a probe reads, spread over it.
const PROBE_PAGES: usize = 8;
/// Bytes sampled per page when probing a large hot texture.
const PROBE_SAMPLE: usize = 256;
/// Hot textures up to this size whose last write its samples missed are read whole at every probe
/// (a glyph cache gets a few glyphs at a time). Those written so that the samples showed it (a
/// streamed texture, written whole after its blank upload) are read whole now and then
/// (`WHOLE_EVERY`): in the world they are thousands, and read whole at every probe they were 2,000
/// textures and 500 MiB a second, most of what a submission read.
///
/// shortcut: an atlas whose first glyphs reach a sampled page gets its next ones up to
/// `WHOLE_EVERY` probes late, once (then its samples have missed a write); per-sample hashes
/// would tell a partial write from a whole one.
const PROBE_WHOLE: usize = 4 << 20;

/// A hot texture whose writes show in its samples (or whose follow-up whole check after a missed
/// write found nothing further) is read whole once in this many probes, doubling after each
/// further unchanged whole check up to `WHOLE_EVERY << WHOLE_BACKOFF_MAX`, to catch a write that
/// misses the samples (a glyph added to an atlas a movie-like rewrite went through). Reading the
/// movie's chroma planes whole at every submission cost 15 ms a submission, halving the movie's
/// frame rate.
pub(super) const WHOLE_EVERY: u32 = 8;
/// Maximum doubling steps (`WHOLE_EVERY << 5` = 256 probes) for repeated unchanged whole checks
/// while the background scanner continues to watch every texture (a guess).
const WHOLE_BACKOFF_MAX: u32 = 5;
/// Bytes of hot textures one submission reads whole to check them, once `MIN_SYNC_HOT` were
/// probed: the reading is off the host's lock but not free (a guess at what a submission can
/// spare: about 5 ms of one thread under Rosetta).
const WHOLE_BUDGET: usize = 8 << 20;
/// Of those, bytes of the ones read whole only now and then (`WHOLE_EVERY`: their samples showed
/// their last write). In the world they are nearly all of the hot textures and the title submits
/// some 30 times a frame; one that is due and not read stays due (a guess, as above: 1 ms).
const WHOLE_SPARE: usize = 1 << 20;

/// Digest of the bytes a probe of `size` bytes at `at` reads ([`probe_read`]).
fn probe_hash(table: Option<&PoolTable>, at: usize, size: usize, whole: bool, scratch: &mut Vec<u8>) -> Digest {
    let mut hasher = Digester::new();
    probe_read(table, at, size, whole, scratch, |b| {
        hasher.update(b);
    });
    hasher.finish()
}

/// Whether the `PROBE_SAMPLE` bytes in the middle of the `size` bytes at `at` are not all zero:
/// a blank texture's probe, one read (a few hundred blank textures are probed every submission).
///
/// shortcut: a first write that misses the middle (a glyph in a blank atlas) waits for the
/// scanner; textures written whole (streaming, a movie's planes) are seen at once.
fn probe_nonzero(table: Option<&PoolTable>, at: usize, size: usize, scratch: &mut Vec<u8>) -> bool {
    let off = (size / 2) & !4095;
    let n = PROBE_SAMPLE.min(size - off);
    if scratch.len() < n {
        scratch.resize(n, 0);
    }
    read_texture_bytes(table, (at + off) as *const u8, &mut scratch[..n]);
    scratch[..n].iter().any(|&b| b != 0)
}

/// Hands `seen` the bytes a probe of `size` bytes at `at` reads: all of them if `whole`, else
/// `PROBE_PAGES` samples of `PROBE_SAMPLE` bytes spread across the texture, reusing `scratch`.
///
/// shortcut: when sampled, a write that misses every sampled window goes unseen until the
/// scanner's next round; a texture the title rewrites whole (a movie's planes) is caught at once.
fn probe_read(table: Option<&PoolTable>, at: usize, size: usize, whole: bool, scratch: &mut Vec<u8>, mut seen: impl FnMut(&[u8])) {
    if whole || size <= PROBE_PAGES * PROBE_SAMPLE {
        const CHUNK: usize = 1 << 20;
        let cap = size.min(CHUNK);
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        for off in (0..size).step_by(CHUNK) {
            let n = CHUNK.min(size - off);
            read_texture_bytes(table, (at + off) as *const u8, &mut scratch[..n]);
            seen(&scratch[..n]);
        }
        return;
    }
    const PAGE: usize = 4096;
    let pages = size.div_ceil(PAGE);
    if scratch.len() < PROBE_SAMPLE {
        scratch.resize(PROBE_SAMPLE, 0);
    }
    for k in 0..PROBE_PAGES {
        let off = k * pages / PROBE_PAGES * PAGE;
        let n = PROBE_SAMPLE.min(size - off);
        read_texture_bytes(table, (at + off) as *const u8, &mut scratch[..n]);
        seen(&scratch[..n]);
    }
}

/// For the trace: hot textures a probe read whole, and their bytes.
static WHOLE_PROBES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// For the trace: placements that took the place of another at their address and released it
/// (parked ones are counted apart), and those of them that had been at that address before.
static REPLACED: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// What a probe round reads and changes of a texture: the host's own [`Tracked`] (a round under
/// the host's lock), or a [`ProbeCopy`] of it (a round without it, [`ProbePlan`]).
trait Probed {
    fn at(&self) -> usize;
    fn size(&self) -> usize;
    fn uploads(&self) -> u64;
    fn probe(&self) -> Option<Digest>;
    fn sees(&self) -> bool;
    fn unchanged_whole(&self) -> u8;
    fn hot_until(&mut self) -> &mut u64;
    fn skipped(&mut self) -> &mut u32;
    fn blank(&mut self) -> &mut bool;
}

impl<B: ResourceBackend> Probed for Tracked<B> {
    fn at(&self) -> usize {
        self.info.memory as usize
    }
    fn size(&self) -> usize {
        self.info.size
    }
    fn uploads(&self) -> u64 {
        self.uploads
    }
    fn probe(&self) -> Option<Digest> {
        self.probe
    }
    fn sees(&self) -> bool {
        self.sampled_sees_writes
    }
    fn unchanged_whole(&self) -> u8 {
        self.unchanged_whole
    }
    fn hot_until(&mut self) -> &mut u64 {
        &mut self.hot_until
    }
    fn skipped(&mut self) -> &mut u32 {
        &mut self.skipped
    }
    fn blank(&mut self) -> &mut bool {
        &mut self.blank
    }
}

/// What a probe round needs of one texture, copied under the host's lock, and the three fields
/// the round may change, as they were when copied ([`Title::probe_apply`] writes back a field
/// only if nothing else changed it meanwhile).
pub(super) struct ProbeCopy {
    serial: u64,
    at: usize,
    size: usize,
    uploads: u64,
    probe: Option<Digest>,
    sees: bool,
    unchanged_whole: u8,
    hot_until: u64,
    skipped: u32,
    blank: bool,
    was: (u64, u32, bool),
}

impl Probed for ProbeCopy {
    fn at(&self) -> usize {
        self.at
    }
    fn size(&self) -> usize {
        self.size
    }
    fn uploads(&self) -> u64 {
        self.uploads
    }
    fn probe(&self) -> Option<Digest> {
        self.probe
    }
    fn sees(&self) -> bool {
        self.sees
    }
    fn unchanged_whole(&self) -> u8 {
        self.unchanged_whole
    }
    fn hot_until(&mut self) -> &mut u64 {
        &mut self.hot_until
    }
    fn skipped(&mut self) -> &mut u32 {
        &mut self.skipped
    }
    fn blank(&mut self) -> &mut bool {
        &mut self.blank
    }
}

/// The hot and blank textures' probes taken out of the host's lock (`VICTORY_TEXTURE_PROBE_THREAD`,
/// on): [`Title::probe_plan`] copies what they need under it, [`ProbePlan::run`] probes without
/// it, and [`Title::probe_apply`] takes the results back under it. The textures found changed wait
/// in `Title::probed` for the next submission ([`Title::sync_jobs_probed`]).
pub(super) struct ProbePlan {
    table: Arc<PoolTable>,
    sync_serial: u64,
    copies: HashMap<usize, ProbeCopy>,
    hot: Vec<usize>,
    hot_cursor: usize,
    blank: Vec<usize>,
    blank_cursor: usize,
    dirty: HashMap<usize, Why>,
    /// The keys the run took off each list.
    left: [HashSet<usize>; 2],
    took: [std::time::Duration; 2],
}

/// Whether the hot and blank textures are probed on a thread of their own, off the host's lock and
/// off the submitting thread (`VICTORY_TEXTURE_PROBE_THREAD=0`: at each submission, under the
/// lock, as before).
pub(super) static PROBE_THREAD: Switch = Switch::new("VICTORY_TEXTURE_PROBE_THREAD", true);

impl ProbePlan {
    /// Probes the two lists as a submission's rounds do, each within `budget`, without the host's
    /// lock.
    pub(super) fn run(&mut self, budget: std::time::Duration, scratch: &mut Vec<u8>) {
        let before = [self.hot.iter().copied().collect::<HashSet<usize>>(), self.blank.iter().copied().collect()];
        let started = std::time::Instant::now();
        let probing = victory_platform::section!("submit.texture.probe_hot");
        let ProbePlan { table, sync_serial, copies, hot, hot_cursor, blank, blank_cursor, dirty, .. } = self;
        probe_round(table, copies, hot, hot_cursor, Some(started + budget), Some(*sync_serial), scratch, dirty);
        drop(probing);
        let mid = std::time::Instant::now();
        let probing = victory_platform::section!("submit.texture.probe_blank");
        probe_round(table, copies, blank, blank_cursor, Some(mid + budget), None, scratch, dirty);
        drop(probing);
        self.took = [mid - started, mid.elapsed()];
        let [hot_before, blank_before] = before;
        let hot_now: HashSet<usize> = self.hot.iter().copied().collect();
        let blank_now: HashSet<usize> = self.blank.iter().copied().collect();
        self.left = [&hot_before - &hot_now, &blank_before - &blank_now];
    }
}

/// Probes `keys` round-robin from `cursor`, each at most once. An expired deadline, or
/// `WHOLE_BUDGET` of whole reads, stops the round after at least `MIN_SYNC_HOT` probes (no deadline:
/// neither does). Those whose memory changed, and the hot ones to be read whole to tell, go to
/// `dirty`. Hot textures (`hot_serial = Some(sync_serial)`) that stay unchanged for `HOT`
/// submissions cool down and leave without spending a probe once expired; blank ones (`None`) stay
/// until they are written.
#[allow(clippy::too_many_arguments)]
fn probe_round<T: Probed>(
    table: &PoolTable,
    textures: &mut HashMap<usize, T>,
    keys: &mut Vec<usize>,
    cursor: &mut usize,
    until: Option<std::time::Instant>,
    hot_serial: Option<u64>,
    scratch: &mut Vec<u8>,
    dirty: &mut HashMap<usize, Why>,
) {
    if keys.is_empty() {
        *cursor = 0;
        return;
    }
    let remove = |keys: &mut Vec<usize>, idx: usize, start: &mut usize, wrapped: bool| {
        if wrapped {
            *start -= 1;
            keys.swap(idx, *start);
            keys.swap_remove(*start);
        } else {
            keys.swap_remove(idx);
        }
    };
    let mut start = *cursor % keys.len();
    let mut idx = start;
    let mut wrapped = false;
    let mut probed = 0;
    // Bytes of the textures to be read whole, and of those among them read so only now and then.
    let mut whole = 0;
    let mut spare = 0;
    loop {
        if !wrapped && idx >= keys.len() {
            idx = 0;
            wrapped = true;
        }
        if wrapped && idx >= start {
            break;
        }
        if probed >= MIN_SYNC_HOT && until.is_some_and(|until| std::time::Instant::now() >= until || whole >= WHOLE_BUDGET) {
            break;
        }
        let key = keys[idx];
        let Some(t) = textures.get_mut(&key) else {
            remove(keys, idx, &mut start, wrapped);
            continue;
        };
        if let Some(sync_serial) = hot_serial {
            if *t.hot_until() == 0 || *t.hot_until() < sync_serial {
                *t.hot_until() = 0;
                remove(keys, idx, &mut start, wrapped);
                continue;
            }
        } else if !*t.blank() {
            remove(keys, idx, &mut start, wrapped);
            continue;
        }
        probed += 1;
        let (at, size) = (t.at(), t.size());
        let leave = if let Some(sync_serial) = hot_serial {
            let sampled = probe_hash(Some(table), at, size, false, scratch);
            // Its samples at the last upload (`sync_apply` moves them on).
            let before = t.probe();
            let changed = before != Some(sampled);
            if !changed && t.uploads() >= 2 && size <= PROBE_WHOLE {
                let every = if t.sees() {
                    WHOLE_EVERY << u32::from(t.unchanged_whole().saturating_sub(1)).min(WHOLE_BACKOFF_MAX)
                } else {
                    1
                };
                *t.skipped() = t.skipped().saturating_add(1);
                if *t.skipped() >= every && !(t.sees() && spare >= WHOLE_SPARE) {
                    *t.skipped() = 0;
                    if t.sees() {
                        spare += size;
                    }
                    // Read whole with the textures the submission reads anyway, without the host's
                    // lock ([`prepare`]), and uploaded if that is not what the host texture holds
                    // (a write the samples missed: `sync_apply`). Hashed here, the hot textures
                    // of a title that streams were hundreds of MiB a second under the lock.
                    dirty.entry(key).or_insert(Why::HotWhole);
                    whole += size;
                    WHOLE_PROBES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    WHOLE_PROBES[1].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if changed {
                dirty.insert(key, Why::HotSample);
            } else if *t.hot_until() <= sync_serial {
                *t.hot_until() = 0;
            }
            *t.hot_until() == 0
        } else {
            // Written at last.
            let written = probe_nonzero(Some(table), at, size, scratch);
            if written {
                dirty.entry(key).or_insert(Why::Blank);
                *t.blank() = false;
            }
            written
        };
        if leave {
            remove(keys, idx, &mut start, wrapped);
        } else {
            idx += 1;
        }
    }
    *cursor = idx;
}

/// The key of a texture a view names by address and description (no resource object): a number no
/// object address has (the top bit is set).
pub fn placed_key(address: u64, description: &[u32; 14]) -> usize {
    let mut h = blake3::Hasher::new();
    h.update(&address.to_le_bytes());
    for (i, w) in description.iter().enumerate() {
        // Words 1 and 13 are padding (stack bytes in the title's records).
        h.update(&(if i == 1 || i == 13 { 0 } else { *w }).to_le_bytes());
    }
    let b = h.finalize();
    (u64::from_le_bytes(b.as_bytes()[..8].try_into().expect("8 bytes")) | 1 << 63) as usize
}

impl<B: PresentBackend> Title<B> {
    /// Turns copying GPU-written textures back into title memory on or off.
    pub fn set_texture_back(&mut self, on: bool) {
        self.host.collect_written(on);
    }

    /// Copies back what completed submissions wrote.
    pub(super) fn copy_back(&mut self) {
        let mut done = Vec::new();
        let backend = &self.host.backend;
        self.back.pending.retain(|(fence, value, keys)| {
            let reached = backend.completed(fence) >= *value;
            if reached {
                done.extend(keys.iter().copied());
            }
            !reached
        });
        done.sort_unstable();
        done.dedup();
        for key in done {
            self.write_back(key);
        }
    }

    /// Retiles the host texture of `key` into its title memory.
    fn write_back(&mut self, key: usize) {
        // Not a texture (a buffer view), or released since: nothing to copy.
        let Some(t) = self.textures.get_mut(&key) else { return };
        let info = &t.info;
        // Render and depth targets are left out: nothing says the title reads one.
        if info.flags & UNORDERED_ACCESS == 0 || info.render_target() {
            return;
        }
        let described = (info.format, info.width, info.height, info.depth_or_layers, info.size);
        if info.size > BACK_LIMIT {
            if self.back.logged.insert(key) {
                tracing::info!(texture = key, ?described, "a GPU-written texture is too large to copy back");
            }
            return;
        }
        let table = self.host.memory();
        let mut tiled = read_memory_in(Some(&table), info.memory, info.size);
        // The title wrote the memory since the host texture was filled from it: its bytes stay,
        // and the next submission uploads them. (Never filled from it: [`FILL_LEGACY`].)
        if t.last.is_some() && t.last != Some(digest(&tiled)) {
            return;
        }
        if let Err(error) = download(&self.host.backend, &t.texture, info, &mut tiled) {
            if self.back.logged.insert(key) {
                tracing::warn!(texture = key, ?described, %error, "a GPU-written texture was not copied back");
            }
            return;
        }
        let hash = digest(&tiled);
        if t.last == Some(hash) {
            return;
        }
        // Through the pool's own mapping; `None` when the title unmapped the memory meanwhile.
        let Ok((_buffer, at)) = self.host.resolve(info.memory as u64, info.size as u64) else { return };
        // SAFETY: `resolve` gives `size` mapped, writable bytes of the pool; the buffer is kept.
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), at.cast_mut(), tiled.len()) };
        // What the host texture holds, so the scanner's sighting of this write uploads nothing.
        t.last = Some(hash);
        if self.back.logged.insert(key) {
            tracing::info!(texture = key, ?described, layout = ?info.layout.desc, "a GPU-written texture is copied back into title memory");
        }
    }

    /// A title texture exists. Its host texture is made when a view, a render target or a clear
    /// first names it (most of a title's textures are never used), and filled from title memory
    /// when work next goes to the GPU.
    pub fn texture_created(&mut self, key: usize, info: TextureInfo) {
        self.pending.insert(key, info);
    }

    /// Makes the host texture of title texture `key` if it has none yet and registers it for
    /// views. `false` when there is none (not a title texture, or one the host cannot represent).
    pub fn realize(&mut self, key: usize) -> bool {
        if self.textures.contains_key(&key) {
            return true;
        }
        let Some(info) = self.pending.remove(&key) else {
            return false;
        };
        if let Some(t) = self.parked.take(key).filter(|t| same_texture(&t.info, &info)) {
            self.take_back(key, t);
            return true;
        }
        let Some(desc) = info.desc() else {
            // Loud once per format: views of it get no texture and their draws sample nothing.
            static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&info.format) {
                seen.push(info.format);
                tracing::warn!(format = info.format, w = info.width, h = info.height, flags = info.flags, "a title texture format the host does not represent (first of this format)");
            }
            return false;
        };
        if victory_platform::frame::enabled() {
            use victory_platform::frame::{Call, count};
            count(if crate::stats::ds_covers(info.memory as usize) { Call::TexFromDs } else { Call::TexFromCpu });
        }
        if ALIAS.on()
            && !NO_ALIAS.with(std::cell::Cell::get)
            && let Some((writer, tex)) = self.alias_for(key, &info)
        {
            self.host.register_texture(key, &tex);
            let t = self.tracked(tex, info, Some(writer));
            self.textures.insert(key, t);
            return true;
        }
        let tex = match self.host.texture(&desc) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(error = %e, ?desc, "no host texture");
                return false;
            }
        };
        self.host.register_texture(key, &tex);
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Depth-stencil textures are GPU-written depth targets whose CPU tile layout (e.g.
        // 4-byte or 2-byte plane 0) does not match Metal's combined depth-stencil texel layout,
        // so watching or uploading CPU memory cannot produce valid replaceRegion transfers.
        if !desc.format.is_depth() && !gpu_owned(&info) {
            // Render targets too (`VICTORY_TEXTURE_FILL_POLICY=legacy`): what the title (CPU, DMA) writes into their memory is uploaded
            // when it changes, as it is not otherwise seen (a GPU write never changes title memory).
            let table = self.host.memory();
            watch(|w| {
                w.entries.insert(key, (info.memory as usize, info.size, info.render_target(), serial));
                w.tables.insert(key, table);
            });
            start_scanner();
            // Debugging (VICTORY_MAGENTA=1): render targets start magenta, so a frame that stays so
            // was never drawn into, and a black one was drawn black.
            if info.render_target() && env_set!("VICTORY_MAGENTA") {
                let m = &info.layout.mips[0];
                let n = info.layout.desc.element_bytes as usize;
                let row = m.width as usize * n;
                let pixel = [0xffu8, 0, 0xff, 0xff];
                let linear: Vec<u8> = (0..row * m.height as usize).map(|i| pixel[i % 4]).collect();
                self.host.backend.upload_texture(&tex, 0, 0, &linear, row, row * m.height as usize);
            }
            if !info.render_target() {
                self.unloaded.insert(key);
            }
        }
        if gpu_owned(&info) && !desc.format.is_depth() {
            // Zeros, as the D3D12 host's committed resource starts: a new Metal texture may get
            // the pages of one released before, with what the GPU drew there.
            let (levels, _) = detile(&info.layout, info.dimension, info.format, info.widened(), &vec![0u8; info.size]);
            upload_levels(&self.host.backend, &tex, &levels);
        }
        if gpu_owned(&info) && info.render_target() && !desc.format.is_depth() && env_set!("VICTORY_MAGENTA") {
            let m = &info.layout.mips[0];
            let n = info.layout.desc.element_bytes as usize;
            let row = m.width as usize * n;
            let pixel = [0xffu8, 0, 0xff, 0xff];
            let linear: Vec<u8> = (0..row * m.height as usize).map(|i| pixel[i % 4]).collect();
            self.host.backend.upload_texture(&tex, 0, 0, &linear, row, row * m.height as usize);
        }
        let mut t = self.tracked(tex, info, None);
        t.serial = serial;
        let writes = t.gpu_writes();
        self.textures.insert(key, t);
        if writes && ALIAS.on() {
            self.adopt(key);
        }
        true
    }

    /// Makes title texture `key` as a frame capture says it was: a view of `writer`'s host
    /// texture, or (`None`) a texture of its own, whatever [`Self::realize`] would choose now
    /// (`victory replay`, which makes the textures in another order than the run did).
    pub(crate) fn realize_as(&mut self, key: usize, writer: Option<usize>) -> bool {
        if self.textures.contains_key(&key) {
            return true;
        }
        let Some(w) = writer else {
            NO_ALIAS.with(|n| n.set(true));
            let made = self.realize(key);
            NO_ALIAS.with(|n| n.set(false));
            return made;
        };
        if !self.textures.contains_key(&w) && !self.realize_as(w, None) {
            return self.realize_as(key, None);
        }
        let Some(info) = self.pending.remove(&key) else { return false };
        let Some(view) = self.alias_view(w, &info) else {
            self.pending.insert(key, info);
            return self.realize_as(key, None);
        };
        self.host.register_texture(key, &view);
        let t = self.tracked(view, info, Some(w));
        self.textures.insert(key, t);
        true
    }

    /// A new entry for a host texture made now.
    fn tracked(&self, texture: Arc<B::Texture>, info: TextureInfo, alias_of: Option<usize>) -> Tracked<B> {
        let info_memory = info.memory as u64;
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 62);
        Tracked {
            texture,
            info,
            serial: SERIAL.fetch_add(1, Relaxed),
            last: None,
            uploads: 0,
            hot_until: 0,
            probe: None,
            sampled_sees_writes: false,
            unchanged_whole: 0,
            skipped: 0,
            partial: false,
            blank: false,
            #[cfg(target_os = "macos")]
            target_views: Vec::new(),
            gpu_written: false,
            gpu_mark: if churn::tracking_gpu_writes() { churn::ranges(|r| r.now()) } else { 0 },
            alias_of,
            pool: self.host.memory().resolve(info_memory, 1).map(|(p, _)| p.id),
        }
    }

    /// The GPU-written texture over exactly `info`'s memory that texture `key` can be a view of
    /// ([`alias_target`]), and that view: one made already, or one made now from a description
    /// not realized yet (the object the title made, which no list has named yet).
    fn alias_for(&mut self, key: usize, info: &TextureInfo) -> Option<(usize, Arc<B::Texture>)> {
        let pool = self.host.memory().resolve(info.memory as u64, 1).map(|(p, _)| p.id);
        let found = |t: &Tracked<B>| t.alias_of.is_none() && t.pool == pool && t.gpu_writes() && alias_target(&t.info, info);
        let writer = match self.textures.iter().find(|&(&k, t)| k != key && found(t)) {
            Some((&k, _)) => k,
            None => {
                let k = self
                    .pending
                    .iter()
                    .find(|&(&k, w)| k != key && writes_on_gpu(w) && alias_target(w, info))
                    .map(|(&k, _)| k)?;
                // Its own realize adopts nothing yet: `key` is not tracked.
                if !self.realize(k) || self.textures.get(&k).is_none_or(|t| t.alias_of.is_some()) {
                    return None;
                }
                k
            }
        };
        let view = self.alias_view(writer, info)?;
        Some((writer, view))
    }

    /// A view of `writer`'s host texture in `info`'s format (the texture itself when the formats
    /// are one).
    fn alias_view(&self, writer: usize, info: &TextureInfo) -> Option<Arc<B::Texture>> {
        let w = self.textures.get(&writer)?;
        let (wd, rd) = (w.info.desc()?, info.desc()?);
        let view = if wd.format == rd.format {
            w.texture.clone()
        } else {
            let v = ViewDesc { cube: false, format: rd.format, mips: (0, usize::MAX), slices: (0, usize::MAX) };
            match self.host.backend.create_texture_view(&w.texture, &v) {
                Ok(v) => Arc::new(v),
                Err(error) => {
                    note_alias(wd.format, rd.format, Some(&error));
                    return None;
                }
            }
        };
        note_alias(wd.format, rd.format, None);
        Some(view)
    }

    /// GPU-written texture `writer` was made, or became one: the textures over exactly its memory
    /// made before it, filled from title memory, become views of its host texture. The heap
    /// entries that showed their old textures are written again when next bound.
    fn adopt(&mut self, writer: usize) {
        let Some(w) = self.textures.get(&writer).filter(|w| w.alias_of.is_none()) else { return };
        let (winfo, pool) = (w.info.clone(), w.pool);
        let readers: Vec<usize> = self
            .textures
            .iter()
            .filter(|&(&k, t)| k != writer && t.alias_of.is_none() && t.pool == pool && !t.gpu_writes() && alias_target(&winfo, &t.info))
            .map(|(&k, _)| k)
            .collect();
        for key in readers {
            let info = self.textures[&key].info.clone();
            let Some(view) = self.alias_view(writer, &info) else { continue };
            self.texture_released(key);
            self.host.replace_texture(key, &view);
            let t = self.tracked(view, info, Some(writer));
            self.textures.insert(key, t);
        }
    }

    /// GPU-written texture `writer` is released: the views of it become textures of their own
    /// again, filled from title memory.
    fn unalias(&mut self, writer: usize) {
        let readers: Vec<usize> = self.textures.iter().filter(|(_, t)| t.alias_of == Some(writer)).map(|(&k, _)| k).collect();
        for key in readers {
            let Some(t) = self.textures.remove(&key) else { continue };
            self.host.release_resource(key);
            self.pending.insert(key, t.info);
            self.realize(key);
        }
    }

    /// Texture `key` placed again as it was when parked ([`PARK_PLACED`]): its host texture is
    /// named again and its memory is read at the next submission like a new texture's, but
    /// uploaded only if it is not what the host texture holds.
    fn take_back(&mut self, key: usize, mut t: Tracked<B>) {
        self.host.register_texture(key, &t.texture);
        let table = self.host.memory();
        let (at, size, serial, partial) = (t.info.memory as usize, t.info.size, t.serial, t.partial);
        watch(|w| {
            w.entries.insert(key, (at, size, false, serial));
            w.tables.insert(key, table);
            if partial {
                w.partial.insert(key);
            }
        });
        t.hot_until = 0;
        self.unloaded.insert(key);
        self.textures.insert(key, t);
        PARKED[1].fetch_add(1, Relaxed);
    }

    /// The format of the host texture of title texture `key`.
    pub fn format_of(&self, key: usize) -> Option<Format> {
        self.textures.get(&key).and_then(|t| t.info.desc()).map(|d| d.format)
    }

    /// The host texture of title texture `key`.
    pub fn texture_of(&mut self, key: usize) -> Option<Arc<B::Texture>> {
        self.realize(key);
        self.textures.get(&key).map(|t| t.texture.clone())
    }

    /// Resolves a render-target view to its attachment and its effective format. The base
    /// attachment can use the texture itself. A narrowed view also supplies the mip's extent.
    #[cfg(target_os = "macos")]
    pub(crate) fn target_of(
        &mut self,
        record: crate::descriptor::RtvRecord,
    ) -> Option<(Arc<B::Texture>, Format)> {
        let key = record.resource as usize;
        self.realize(key);
        self.host.note_view_written(key);
        let t = self.textures.get_mut(&key)?;
        let desc = t.info.desc()?;
        let (mip, slice) = record.native_rtv_subresource(
            t.info.dimension,
            t.info.depth_or_layers,
            desc.mips,
            t.info.layout.desc.samples,
        )?;
        let base = (mip, slice) == (0, 0);
        let own = desc.format;
        let twin = format(record.format()).filter(|&f| srgb_twin(own) == Some(f));
        // A failed format reinterpretation can fall back to the resource format, but must
        // keep the same mip and slice.
        for format in twin.into_iter().chain([own]) {
            if base && format == own {
                return Some((t.texture.clone(), own));
            }
            let view = ViewDesc {
                cube: false,
                format,
                mips: if base { (0, usize::MAX) } else { (mip, 1) },
                slices: if base { (0, usize::MAX) } else { (slice, 1) },
            };
            if let Some((_, texture)) = t.target_views.iter().find(|(cached, _)| *cached == view) {
                return Some((texture.clone(), format));
            }
            match self.host.backend.create_texture_view(&t.texture, &view) {
                Ok(texture) => {
                    let texture = Arc::new(texture);
                    t.target_views.push((view, texture.clone()));
                    return Some((texture, format));
                }
                Err(e) => tracing::warn!(error = %e, ?view, "no host view for a render target view"),
            }
        }
        None
    }

    /// A GPU copy writes title texture `key` (made already): from now on the host texture is the
    /// GPU's, as a render target's is, and the CPU-side sync no longer fills it from title memory.
    /// A sampled texture not uploaded yet still takes its first upload, at the submission and so
    /// before the copy runs (a copy of a region keeps the rest).
    /// shortcut: what the title writes into its memory afterwards is not seen; when a title is
    /// found to refill a copy's destination from the CPU, upload a change again.
    pub fn gpu_written(&mut self, key: usize) {
        if let Some(t) = self.textures.get_mut(&key) {
            let new = !t.gpu_written && t.alias_of.is_none();
            t.gpu_written = true;
            (t.hot_until, t.blank) = (0, false);
            if t.kept_from_memory() && SCAN_SKIP_KEPT.on() {
                watch(|w| w.released(key));
            }
            if new && ALIAS.on() {
                self.adopt(key);
            }
        }
    }

    /// For tests: releases the textures left over `len` bytes at `at` by earlier tests (whose
    /// pools had these addresses before), all but `keep`. The shared title outlives every test, and
    /// a write into a new pool there changes them too.
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn release_textures_over(&mut self, at: usize, len: usize, keep: &[usize]) {
        let stale: Vec<usize> = self
            .textures
            .iter()
            .filter(|(k, t)| {
                let m = t.info.memory as usize;
                !keep.contains(k) && m < at + len && at < m + t.info.size
            })
            .map(|(&k, _)| k)
            .collect();
        for key in stale {
            self.texture_released(key);
        }
    }

    /// How many times title texture `key`'s memory was detiled into its host texture.
    pub fn uploads_of(&self, key: usize) -> u64 {
        self.textures.get(&key).map_or(0, |t| t.uploads)
    }

    pub fn texture_released(&mut self, key: usize) {
        let writer = self.textures.remove(&key).is_some_and(|t| t.alias_of.is_none() && t.gpu_writes());
        self.parked.take(key);
        self.pending.remove(&key);
        self.unloaded.remove(&key);
        self.hot_keys.retain(|&k| k != key);
        self.blank_keys.retain(|&k| k != key);
        watch(|w| w.released(key));
        if writer {
            self.unalias(key);
        }
    }

    /// Textures the GPU wrote through host views since the last call (render targets drawn or
    /// cleared into, unordered-access textures bound to a dispatch): from now on they hold what
    /// the GPU made and are not filled from title memory ([`KEEP_VIEW_WRITTEN`]).
    pub(super) fn views_written(&mut self) {
        // Work ticketed earlier has marked the textures it wrote through views by now.
        if super::title::encode_off_title() {
            self.outbox.flush();
        }
        let keys = self.host.take_view_written();
        if !KEEP_VIEW_WRITTEN.on() {
            return;
        }
        for key in keys {
            let Some(t) = self.textures.get(&key) else { continue };
            if t.alias_of.is_some() || !writes_on_gpu(&t.info) || t.gpu_written {
                continue;
            }
            self.gpu_written(key);
        }
    }

    /// A view placed texture `key` at title `address` (in pool `pool`). The title has no object to
    /// release for it: every texture placed in a pool goes when the pool is released
    /// ([`Self::sync_dirty`]). The one another description placed at that address before stays
    /// ([`ONE_PER_ADDRESS`]), unless it is filled from memory alone and can be parked; with the
    /// switch it goes now (guess: the title is done with it once it places another there).
    pub fn texture_placed(&mut self, address: u64, key: usize, pool: usize) {
        self.placed.insert(key, (address, pool));
        if let Some(old) = self.placed_at.insert(address, key)
            && old != key
            && let Some(&(_, old_pool)) = self.placed.get(&old)
        {
            let park = PARK_PLACED.on() && self.textures.get(&old).is_some_and(parkable);
            // What title memory cannot give back: what the GPU wrote, or a view of a GPU writer.
            let gpu = self.textures.get(&old).is_some_and(|t| t.alias_of.is_some() || t.gpu_writes());
            if !ONE_PER_ADDRESS.on() && gpu {
                // Kept beside the new one, with its host texture and what the GPU wrote there.
                KEPT_PLACED.fetch_add(1, Relaxed);
                return;
            }
            self.placed.remove(&old);
            if env_set!("VICTORY_TRACE_TEXTURE_SYNC") && !park {
                // Whether two descriptions keep taking one address from each other.
                static WERE: std::sync::Mutex<Option<std::collections::HashSet<(u64, usize)>>> = std::sync::Mutex::new(None);
                let mut were = WERE.lock().unwrap_or_else(|e| e.into_inner());
                let were = were.get_or_insert_default();
                were.insert((address, old));
                REPLACED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                REPLACED[1].fetch_add(u64::from(were.contains(&(address, key))), std::sync::atomic::Ordering::Relaxed);
            }
            self.host.forget_resource(old);
            let parked = park.then(|| self.textures.remove(&old)).flatten();
            self.texture_released(old);
            if let Some(t) = parked {
                self.parked.park(old, old_pool, t);
                PARKED[0].fetch_add(1, Relaxed);
            }
        }
    }

    /// Releases the textures placed in pools the title released since the last call.
    fn release_placed(&mut self) {
        let gone = self.host.released_pools();
        if gone.is_empty() {
            return;
        }
        self.parked.released_pools(&gone);
        let dead: Vec<usize> = self
            .placed
            .iter()
            .filter(|(_, (_, pool))| gone.contains(pool))
            .map(|(&k, _)| k)
            .collect();
        for key in dead {
            let (address, _) = self.placed.remove(&key).expect("listed above");
            if self.placed_at.get(&address) == Some(&key) {
                self.placed_at.remove(&address);
            }
            self.host.release_resource(key);
            self.texture_released(key);
        }
    }

    /// Brings the textures the host samples up to date with title memory: those whose memory
    /// changed since their last upload are detiled again.
    pub fn sync_textures(&mut self) {
        self.views_written();
        let keys: Vec<usize> = self
            .textures
            .iter()
            .filter(|(_, t)| !t.info.render_target())
            .map(|(&k, _)| k)
            .collect();
        let jobs = self.jobs(keys);
        self.sync(jobs);
    }

    /// What a submission does: the textures not uploaded yet, and those the scanner or hot probe
    /// found changed since. (`glue::submit` takes the same steps, the middle one without the
    /// host's lock.)
    pub fn sync_dirty(&mut self) {
        let jobs = self.sync_jobs();
        self.sync(jobs);
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn sync_dirty_without_probe_deadline(&mut self) {
        let jobs = self.sync_jobs_within(None);
        self.sync(jobs);
    }

    /// Reads `jobs` and uploads what changed.
    pub(super) fn sync(&mut self, jobs: Vec<Job>) {
        for batch in batches(jobs) {
            let prepared = prepare(&batch);
            self.sync_apply(prepared);
        }
    }

    /// The textures a submission must read: those not uploaded yet, and those the scanner or
    /// the probes of hot and blank textures found changed.
    pub(super) fn sync_jobs(&mut self) -> Vec<Job> {
        self.sync_jobs_within(Some(probe_budget()))
    }

    /// [`Self::sync_jobs`] with `budget` of time for each round of probes (none: every hot and
    /// blank texture is probed).
    pub(super) fn sync_jobs_within(&mut self, budget: Option<std::time::Duration>) -> Vec<Job> {
        self.sync_jobs_with(Some(budget))
    }

    /// [`Self::sync_jobs`] when the hot and blank textures are probed off the lock
    /// ([`ProbePlan`]): what those probes found since the last submission, with no probe here.
    pub(super) fn sync_jobs_probed(&mut self) -> Vec<Job> {
        self.sync_jobs_with(None)
    }

    /// The probes' copies of the hot and blank textures, for a round without the host's lock
    /// (`None`: there are none).
    pub(super) fn probe_plan(&mut self) -> Option<ProbePlan> {
        if self.hot_keys.is_empty() && self.blank_keys.is_empty() {
            return None;
        }
        let mut copies = HashMap::with_capacity(self.hot_keys.len() + self.blank_keys.len());
        for &key in self.hot_keys.iter().chain(&self.blank_keys) {
            let Some(t) = self.textures.get(&key) else { continue };
            copies.insert(
                key,
                ProbeCopy {
                    serial: t.serial,
                    at: t.info.memory as usize,
                    size: t.info.size,
                    uploads: t.uploads,
                    probe: t.probe,
                    sees: t.sampled_sees_writes,
                    unchanged_whole: t.unchanged_whole,
                    hot_until: t.hot_until,
                    skipped: t.skipped,
                    blank: t.blank,
                    was: (t.hot_until, t.skipped, t.blank),
                },
            );
        }
        Some(ProbePlan {
            table: self.host.memory(),
            sync_serial: self.sync_serial,
            copies,
            hot: self.hot_keys.clone(),
            hot_cursor: self.hot_cursor,
            blank: self.blank_keys.clone(),
            blank_cursor: self.blank_cursor,
            dirty: HashMap::new(),
            left: Default::default(),
            took: Default::default(),
        })
    }

    /// Takes back what a [`ProbePlan`] run found. A texture released or made again since the copy
    /// is left alone; a field an upload changed meanwhile keeps the upload's value; a key leaves a
    /// list only if its texture still belongs off it (not hot any more, not blank any more).
    pub(super) fn probe_apply(&mut self, plan: ProbePlan) {
        let ProbePlan { copies, hot_cursor, blank_cursor, dirty, left, took, hot, .. } = plan;
        for (key, c) in &copies {
            let Some(t) = self.textures.get_mut(key).filter(|t| t.serial == c.serial) else { continue };
            if t.hot_until == c.was.0 {
                t.hot_until = c.hot_until;
            }
            if t.skipped == c.was.1 {
                t.skipped = c.skipped;
            }
            if t.blank == c.was.2 {
                t.blank = c.blank;
            }
        }
        let textures = &self.textures;
        let [hot_left, blank_left] = &left;
        self.hot_keys.retain(|k| !hot_left.contains(k) || textures.get(k).is_some_and(|t| t.hot_until != 0));
        self.blank_keys.retain(|k| !blank_left.contains(k) || textures.get(k).is_some_and(|t| t.blank));
        (self.hot_cursor, self.blank_cursor) = (hot_cursor, blank_cursor);
        for (key, why) in dirty {
            if copies.get(&key).is_some_and(|c| self.textures.get(&key).is_some_and(|t| t.serial == c.serial)) {
                self.probed.entry(key).or_insert(why);
            }
        }
        if accounting() {
            SyncCost { probe: took, hot: hot.len() as u64, ..Default::default() }.account();
        }
    }

    /// [`Self::sync_jobs_within`] with `budget` for each probe round, or (`None`) the textures the
    /// probes without the lock found instead of rounds here.
    fn sync_jobs_with(&mut self, budget: Option<Option<std::time::Duration>>) -> Vec<Job> {
        self.sync_serial = self.sync_serial.wrapping_add(1);
        self.release_placed();
        self.views_written();
        let mut dirty: HashMap<usize, Why> = watch(|w| std::mem::take(&mut w.dirty)).into_iter().map(|k| (k, Why::Scanner)).collect();
        let Some(budget) = budget else {
            for (key, why) in std::mem::take(&mut self.probed) {
                dirty.entry(key).or_insert(why);
            }
            return self.sync_jobs_rest(dirty);
        };
        // Hot textures (a movie's planes, a glyph cache) are probed synchronously, round-robin within
        // a time budget so world streaming (thousands of blank textures) never stalls submissions;
        // the ones that changed lately first, then the blank ones.
        let table = self.host.memory();
        let started = std::time::Instant::now();
        let until = budget.map(|budget| started + budget);
        let probing = victory_platform::section!("submit.texture.probe_hot");
        probe_round(&table, &mut self.textures, &mut self.hot_keys, &mut self.hot_cursor, until, Some(self.sync_serial), &mut self.probe_buf, &mut dirty);
        drop(probing);
        // The blank ones get a budget of their own: a busy movie must not starve its next planes.
        let hot = std::time::Instant::now();
        let until = budget.map(|budget| hot + budget);
        let probing = victory_platform::section!("submit.texture.probe_blank");
        probe_round(&table, &mut self.textures, &mut self.blank_keys, &mut self.blank_cursor, until, None, &mut self.probe_buf, &mut dirty);
        drop(probing);
        if accounting() {
            SyncCost { probe: [hot - started, hot.elapsed()], hot: self.hot_keys.len() as u64, ..Default::default() }.account();
        }
        self.sync_jobs_rest(dirty)
    }

    /// The jobs of the textures not uploaded yet and of those in `dirty`.
    fn sync_jobs_rest(&mut self, dirty: HashMap<usize, Why>) -> Vec<Job> {
        let unloaded = std::mem::take(&mut self.unloaded);
        let mut keys = keys_to_sync(&unloaded, &dirty);
        if KEEP_TARGETS.on() {
            let textures = &self.textures;
            keys.retain(|&(key, _)| {
                let Some(t) = textures.get(&key) else { return true };
                let keep = t.info.render_target() || (t.info.flags & UNORDERED_ACCESS != 0 && t.uploads > 0);
                if keep {
                    SKIPPED_GPU[0].fetch_add(1, Relaxed);
                    SKIPPED_GPU[1].fetch_add(t.info.size as u64, Relaxed);
                }
                !keep
            });
        }
        if SKIP_GPU_WRITTEN.on() {
            let textures = &mut self.textures;
            churn::ranges(|r| {
                keys.retain(|&(key, _)| {
                    let Some(t) = textures.get_mut(&key) else { return true };
                    let skip = (t.uploads > 0 || t.info.render_target()) && r.written_since(t.info.memory as usize, t.info.size, t.gpu_mark);
                    if skip {
                        // The change after this one is uploaded unless GPU work writes it again.
                        t.gpu_mark = r.now();
                        SKIPPED_GPU[0].fetch_add(1, Relaxed);
                        SKIPPED_GPU[1].fetch_add(t.info.size as u64, Relaxed);
                    }
                    !skip
                })
            });
        }
        self.jobs_why(keys)
    }

    /// The jobs of `keys`, read because of the path each names ([`Why::All`]).
    pub(super) fn jobs(&self, keys: Vec<usize>) -> Vec<Job> {
        self.jobs_why(keys.into_iter().map(|k| (k, Why::All)).collect())
    }

    fn jobs_why(&self, keys: Vec<(usize, Why)>) -> Vec<Job> {
        let table = self.host.memory();
        let job = |(key, why)| {
            let t = self.textures.get(&key)?;
            // Depth-stencil memory is not laid out as the host's texels are (`realize`).
            if t.info.desc().is_some_and(|d| d.format.is_depth()) || t.kept_from_memory() {
                return None;
            }
            Some(Job {
                key,
                serial: t.serial,
                memory: t.info.memory as usize,
                size: t.info.size,
                format: t.info.format,
                widened: t.info.widened(),
                dimension: t.info.dimension,
                layout: t.info.layout.clone(),
                last: t.last,
                partial: t.partial,
                table: table.clone(),
                why,
            })
        };
        keys.into_iter().filter_map(job).collect()
    }

    /// Uploads what [`prepare`] detiled, into the textures that are still the ones it read.
    pub(super) fn sync_apply(&mut self, prepared: Prepared) {
        self.sync_apply_with(prepared, None);
    }

    /// [`Self::sync_apply`], the uploads handed back in `later` instead of made (to be made by
    /// the caller, off the lock, with [`upload_deferred`]).
    pub(super) fn sync_apply_with(&mut self, prepared: Prepared, mut later: Option<&mut Vec<Deferred<B>>>) {
        let Title {
            host,
            textures,
            sync_serial,
            hot_keys,
            blank_keys,
            stats,
            ..
        } = self;
        let started = std::time::Instant::now();
        let mut cost = SyncCost { batches: 1, prepare: prepared.took, ..Default::default() };
        let mut read = Vec::new();
        // Textures no longer filled from title memory once uploaded ([`SCAN_SKIP_KEPT`]).
        let mut unwatch = Vec::new();
        let counting = churn::counting();
        let tracking = churn::tracking_gpu_writes();
        for r in prepared.ready {
            cost.textures += 1;
            cost.bytes += r.bytes as u64;
            cost.read += r.cost[0];
            cost.hash += r.cost[1];
            cost.detile += r.cost[2];
            cost.unreadable += u64::from(r.unreadable);
            let detiled = if r.levels.is_some() { r.bytes as u64 } else { 0 };
            cost.detiled_bytes += detiled;
            cost.tally(r.mode, r.compressed, r.bytes as u64, detiled);
            // Released while it was read (its key may name another texture by now).
            // Or a copy into it was recorded while it was read: the GPU's from now on.
            let Some(t) = textures.get_mut(&r.key).filter(|t| t.serial == r.serial && !t.kept_from_memory()) else {
                continue;
            };
            let key = r.key;
            t.partial = r.unreadable;
            read.push((key, t.serial, r.hash, r.unreadable));
            cost.first += u64::from(t.last.is_none());
            // What a probe of this memory reads: the next one reports a write since, not this
            // content again (a texture's first probe used to, and that was a whole read wasted).
            let sampled = t.probe.replace(r.probe);
            // `last` again: a copy back into title memory may have moved it meanwhile.
            let Some((levels, detiled)) = r.levels.filter(|_| t.last != Some(r.hash)) else {
                // Nothing changed since the last upload: if its previous write missed the samples,
                // this follow-up whole read has checked for an immediate next write, and further
                // checks return to `WHOLE_EVERY` within `WHOLE_SPARE` with backoff.
                t.sampled_sees_writes = true;
                t.unchanged_whole = t.unchanged_whole.saturating_add(1);
                cost.unchanged += 1;
                cost.unchanged_bytes += r.bytes as u64;
                continue;
            };
            t.unchanged_whole = 0;
            if let Some(sampled) = sampled {
                // Whoever found this write: one its samples do not show has it read whole at
                // every probe while it is hot, one they show only now and then.
                t.sampled_sees_writes = sampled != r.probe;
            }
            cost.blank += u64::from(r.blank);
            if !t.info.render_target() {
                if r.blank && !t.blank {
                    blank_keys.push(key);
                } else if !r.blank && t.uploads > 0 {
                    // Written again after its first upload: hot for the next `HOT` submissions.
                    if t.hot_until == 0 {
                        hot_keys.push(key);
                    }
                    t.hot_until = sync_serial.wrapping_add(u64::from(HOT));
                }
                t.blank = r.blank;
            }
            let uploaded = levels.iter().map(|l| l.texels.len() as u64).sum::<u64>();
            match later.as_deref_mut() {
                Some(later) => later.push(Deferred { texture: t.texture.clone(), levels }),
                None => upload_levels(&host.backend, &t.texture, &levels),
            }
            cost.uploaded_bytes += uploaded;
            t.last = Some(r.hash);
            if counting {
                let (at, size) = (t.info.memory as usize, t.info.size);
                let mut kind = 0;
                for (on, bit) in [
                    (t.info.render_target(), churn::RENDER_TARGET),
                    (t.info.flags & UNORDERED_ACCESS != 0, churn::UNORDERED),
                    (key >> 63 == 1, churn::PLACED),
                    (r.unreadable, churn::PARTIAL),
                    (tracking && churn::view_written(key), churn::VIEW_WRITTEN),
                    (tracking && churn::ranges(|g| g.written_since(at, size, t.gpu_mark)), churn::GPU_RANGE),
                ] {
                    if on {
                        kind |= bit;
                    }
                }
                churn::uploaded(&churn::Upload {
                    key,
                    serial: t.serial,
                    at,
                    size,
                    format: t.info.format,
                    mode: r.mode,
                    width: t.info.width,
                    height: t.info.height,
                    kind,
                    why: r.why,
                    digest: r.hash,
                    bytes: uploaded,
                });
            }
            if tracking {
                t.gpu_mark = churn::ranges(|g| g.now());
            }
            if t.kept_from_memory() && SCAN_SKIP_KEPT.on() {
                unwatch.push(key);
            }
            match detiled {
                Ok(()) => {
                    t.uploads += 1;
                    stats.detiles += 1;
                }
                Err(e) => {
                    stats.undetilable += 1;
                    tracing::warn!(texture = key, error = %e, "a title texture was not detiled");
                }
            }
        }
        watch(|w| {
            for (key, serial, hash, unreadable) in read {
                if w.entries.get(&key).is_some_and(|e| e.3 == serial) {
                    if unreadable {
                        w.partial.insert(key);
                    } else {
                        w.partial.remove(&key);
                    }
                    // What the scanner reported while this was read is this same content.
                    if w.seen.insert(key, hash) == Some(hash) {
                        w.dirty.remove(&key);
                    }
                    w.fresh.insert(key);
                }
            }
            for key in unwatch {
                w.released(key);
            }
        });
        if accounting() {
            cost.upload = started.elapsed();
            cost.account();
        }
    }
}

/// A texture whose memory a submission reads: what the reading needs, taken under the host's lock
/// so that [`prepare`] runs without it.
pub(super) struct Job {
    pub(super) key: usize,
    serial: u64,
    memory: usize,
    size: usize,
    format: u32,
    widened: bool,
    dimension: Dimension,
    layout: Layout,
    /// The hash of what the host texture holds: memory that still hashes to it is not detiled.
    last: Option<Digest>,
    /// Whether an earlier whole read met an unmapped or protected range.
    partial: bool,
    /// The pool table its memory is read through.
    table: Arc<PoolTable>,
    /// Who asked for the reading (`VICTORY_TRACE_TEXTURE_CHURN`).
    why: Why,
}

/// What a [`Job`]'s memory held when [`prepare`] read it.
struct Ready {
    key: usize,
    serial: u64,
    bytes: usize,
    hash: Digest,
    /// What a sampled probe of that memory hashes to ([`probe_hash`]).
    probe: Digest,
    /// Some of it could not be read (and counts as zeros).
    unreadable: bool,
    /// All zeros.
    blank: bool,
    /// Detiled, and how that went; `None` when the host texture holds this content already.
    levels: Option<(Vec<Level>, Result<(), String>)>,
    /// Time reading, hashing and detiling.
    cost: [std::time::Duration; 3],
    /// Its swizzle mode and whether it is block compressed (for the trace).
    mode: u32,
    compressed: bool,
    why: Why,
}

/// What [`prepare`] made of a batch of jobs, and how long it took.
pub(super) struct Prepared {
    ready: Vec<Ready>,
    took: std::time::Duration,
}

/// Threads a submission's textures are read on (the submitting thread is one of them).
const SYNC_THREADS: usize = 6;
/// Texture memory read at a time: its detiled copy is held until it is uploaded.
const SYNC_BATCH: usize = 256 << 20;

/// `jobs` in runs of at most `SYNC_BATCH` bytes of texture memory (a larger texture alone).
pub(super) fn batches(jobs: Vec<Job>) -> Vec<Vec<Job>> {
    let mut out: Vec<Vec<Job>> = Vec::new();
    let mut bytes = 0;
    for job in jobs {
        if out.is_empty() || bytes + job.size > SYNC_BATCH {
            out.push(Vec::new());
            bytes = 0;
        }
        bytes += job.size;
        out.last_mut().expect("pushed above").push(job);
    }
    out
}

impl Job {
    /// Reads its memory into `tiled` (kept from job to job: a fresh buffer each time maps and
    /// faults in new pages) and detiles it unless it is what the host texture holds.
    fn read(&self, tiled: &mut Vec<u8>) -> Ready {
        let started = std::time::Instant::now();
        let reading = victory_platform::section!("submit.texture.read");
        // Sampled before the whole read: a write between the two is then a change to the next
        // probe, not part of what it compares with.
        let probe = probe_hash(Some(&self.table), self.memory, self.size, false, tiled);
        if tiled.len() < self.size {
            tiled.resize(self.size, 0);
        }
        let tiled = &mut tiled[..self.size];
        let unreadable = read_into(Some(&self.table), self.memory, tiled, self.partial);
        drop(reading);
        let read = started.elapsed();
        let hashing = victory_platform::section!("submit.texture.hash");
        let hash = digest(tiled);
        drop(hashing);
        let hashed = started.elapsed();
        let levels = (self.last != Some(hash)).then(|| {
            let _s = victory_platform::section!("submit.texture.detile");
            detile(&self.layout, self.dimension, self.format, self.widened, tiled)
        });
        Ready {
            key: self.key,
            serial: self.serial,
            bytes: self.size,
            hash,
            probe,
            unreadable,
            blank: levels.is_some() && tiled.iter().all(|&b| b == 0),
            levels,
            cost: [read, hashed - read, started.elapsed() - hashed],
            mode: self.layout.desc.swizzle.0,
            compressed: self.layout.desc.block > 1,
            why: self.why,
        }
    }
}

/// Reads, hashes and detiles the textures of `jobs`, in their order. This is the bulk of a texture
/// sync and needs nothing of the host, so it runs without the host's lock, on a few threads.
pub(super) fn prepare(jobs: &[Job]) -> Prepared {
    let started = std::time::Instant::now();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
    let work = || {
        let mut tiled = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break };
            let ready = job.read(&mut tiled);
            done.lock().unwrap_or_else(|e| e.into_inner()).push((i, ready));
        }
    };
    std::thread::scope(|s| {
        for _ in 1..SYNC_THREADS.min(jobs.len()) {
            // Without the thread, the others (this one at least) read its share.
            let _ = std::thread::Builder::new().name("victory texture read".into()).spawn_scoped(s, work);
        }
        work();
    });
    let mut done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    done.sort_by_key(|&(i, _)| i);
    Prepared { ready: done.into_iter().map(|(_, r)| r).collect(), took: started.elapsed() }
}

/// Whether texture syncs are accounted: logged with `VICTORY_TRACE_TEXTURE_SYNC=1`, or counted for
/// the statistics while they are on (`crate::stats`).
fn accounting() -> bool {
    env_set!("VICTORY_TRACE_TEXTURE_SYNC") || crate::stats::collecting()
}

/// What syncing textures cost: logged with `VICTORY_TRACE_TEXTURE_SYNC=1`, summed over each second.
#[derive(Default)]
struct SyncCost {
    batches: u64,
    textures: u64,
    /// Never uploaded before (a new texture, or a render target's memory written for the first time).
    first: u64,
    /// Read and hashed, and what the host texture holds already; and their bytes.
    unchanged: u64,
    unchanged_bytes: u64,
    /// All zeros (detiled and uploaded all the same).
    blank: u64,
    /// With memory that could not be read.
    unreadable: u64,
    /// Read whole (and hashed whole).
    bytes: u64,
    /// Of those, detiled (the texture's tiled bytes), and the linear bytes uploaded.
    detiled_bytes: u64,
    uploaded_bytes: u64,
    /// Hot textures at a submission (the last of the second is logged).
    hot: u64,
    /// Under the host's lock: probing hot textures and blank ones, and uploading.
    probe: [std::time::Duration; 2],
    upload: std::time::Duration,
    /// What the reading took the submission, without the host's lock.
    prepare: std::time::Duration,
    /// On the reading threads, summed: reading title memory, hashing it, detiling it.
    read: std::time::Duration,
    hash: std::time::Duration,
    detile: std::time::Duration,
    /// The textures read, by swizzle mode (`Swizzle` number) and by class (0: not block
    /// compressed, 1: block compressed): how many, bytes read, bytes detiled.
    modes: [[u64; 3]; MODES],
    classes: [[u64; 3]; 2],
}

/// Swizzle mode numbers the trace tells apart (GFX10's are below 28).
const MODES: usize = 32;

/// The name of swizzle mode `n` for the trace (addrlib's, without `ADDR_`).
pub(super) fn mode_name(n: usize) -> std::borrow::Cow<'static, str> {
    let name = match n {
        0 => "LINEAR",
        1 => "SW_256B_S",
        2 => "SW_256B_D",
        5 => "SW_4KB_S",
        6 => "SW_4KB_D",
        9 => "SW_64KB_S",
        10 => "SW_64KB_D",
        17 => "SW_64KB_S_T",
        18 => "SW_64KB_D_T",
        21 => "SW_4KB_S_X",
        22 => "SW_4KB_D_X",
        23 => "SW_4KB_R_X",
        24 => "SW_64KB_Z_X",
        25 => "SW_64KB_S_X",
        26 => "SW_64KB_D_X",
        27 => "SW_64KB_R_X",
        _ => return format!("mode {n}").into(),
    };
    name.into()
}

impl SyncCost {
    /// One texture read whole, of swizzle mode `mode`, block compressed or not, `detiled` bytes
    /// of it detiled.
    fn tally(&mut self, mode: u32, compressed: bool, bytes: u64, detiled: u64) {
        let row = [1, bytes, detiled];
        let m = &mut self.modes[(mode as usize).min(MODES - 1)];
        let c = &mut self.classes[usize::from(compressed)];
        for i in 0..3 {
            m[i] += row[i];
            c[i] += row[i];
        }
    }

    fn add(&mut self, o: &SyncCost) {
        let SyncCost {
            batches, textures, first, unchanged, unchanged_bytes, blank, unreadable, bytes, detiled_bytes,
            uploaded_bytes, hot: _, probe, upload, prepare, read, hash, detile, modes, classes,
        } = self;
        *batches += o.batches;
        *textures += o.textures;
        *first += o.first;
        *unchanged += o.unchanged;
        *unchanged_bytes += o.unchanged_bytes;
        *blank += o.blank;
        *unreadable += o.unreadable;
        *bytes += o.bytes;
        *detiled_bytes += o.detiled_bytes;
        *uploaded_bytes += o.uploaded_bytes;
        probe[0] += o.probe[0];
        probe[1] += o.probe[1];
        *upload += o.upload;
        *prepare += o.prepare;
        *read += o.read;
        *hash += o.hash;
        *detile += o.detile;
        for (a, b) in modes.iter_mut().flatten().zip(o.modes.iter().flatten()) {
            *a += b;
        }
        for (a, b) in classes.iter_mut().flatten().zip(o.classes.iter().flatten()) {
            *a += b;
        }
    }

    /// To the statistics while they are on, and to the log with the trace switch.
    fn account(self) {
        if crate::stats::collecting() {
            crate::stats::texture_sync(self.bytes, self.uploaded_bytes, self.probe[0] + self.probe[1] + self.upload + self.prepare);
        }
        if env_set!("VICTORY_TRACE_TEXTURE_SYNC") {
            self.log();
        }
    }

    fn log(self) {
        static SUM: std::sync::Mutex<Option<(std::time::Instant, SyncCost)>> = std::sync::Mutex::new(None);
        let mut sum = SUM.lock().unwrap_or_else(|e| e.into_inner());
        let (since, s) = sum.get_or_insert_with(|| (std::time::Instant::now(), SyncCost::default()));
        s.add(&self);
        static HOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if self.hot > 0 {
            HOT.store(self.hot, std::sync::atomic::Ordering::Relaxed);
        }
        if since.elapsed().as_secs() >= 1 {
            let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, std::sync::atomic::Ordering::Relaxed);
            let ms = |d: std::time::Duration| d.as_millis();
            let mib = |b: u64| b >> 20;
            // Modes by bytes read, largest first: textures/MiB read/MiB detiled.
            let mut modes: Vec<(usize, [u64; 3])> = s.modes.iter().copied().enumerate().filter(|(_, m)| m[0] > 0).collect();
            modes.sort_by_key(|(_, m)| std::cmp::Reverse(m[1]));
            let row = |m: [u64; 3]| format!("{}/{}/{}", m[0], mib(m[1]), mib(m[2]));
            let modes = if modes.is_empty() {
                "none".to_string()
            } else {
                modes.iter().map(|&(n, m)| format!("{} {}", mode_name(n), row(m))).collect::<Vec<_>>().join(", ")
            };
            tracing::info!(
                "texture sync in the last {:.1} s: {} batches, {} textures ({} for the first time, {} unchanged ({} MiB), {} blank, {} partly unreadable), {} MiB; under the lock: probes of {} hot textures {} ms ({} read whole, {} MiB), of blank ones {} ms, uploads {} MiB in {} ms; off it: {} ms (on its threads: read {} MiB in {} ms, hashed in {} ms, detiled {} MiB in {} ms); by mode (textures/MiB read/MiB detiled): {}; block-compressed {}, other {}; title memory read (probes and scanner too): {} MiB from the pools, {} MiB through the kernel, {} reads moved under; placements replaced (released) {} ({} by one that was there before), kept beside another {}, parked {}, taken back {}; changes left to the GPU's writes {} ({} MiB)",
                since.elapsed().as_secs_f32(), s.batches, s.textures, s.first, s.unchanged, mib(s.unchanged_bytes), s.blank, s.unreadable, mib(s.bytes),
                take(&HOT), ms(s.probe[0]), take(&WHOLE_PROBES[0]), take(&WHOLE_PROBES[1]) >> 20, ms(s.probe[1]), mib(s.uploaded_bytes), ms(s.upload),
                ms(s.prepare), mib(s.bytes), ms(s.read), ms(s.hash), mib(s.detiled_bytes), ms(s.detile),
                modes, row(s.classes[1]), row(s.classes[0]),
                take(&READS[0]) >> 20, take(&READS[1]) >> 20, take(&READS[2]),
                take(&REPLACED[0]), take(&REPLACED[1]), take(&KEPT_PLACED),
                take(&PARKED[0]), take(&PARKED[1]),
                take(&SKIPPED_GPU[0]), take(&SKIPPED_GPU[1]) >> 20
            );
            *sum = None;
        }
    }
}

/// The textures to read: those never uploaded first, then those found changed (each once), with
/// the path that asked.
fn keys_to_sync(unloaded: &HashSet<usize>, dirty: &HashMap<usize, Why>) -> Vec<(usize, Why)> {
    let rest = dirty.iter().filter(|(k, _)| !unloaded.contains(k)).map(|(&k, &w)| (k, w));
    unloaded.iter().map(|&k| (k, Why::First)).chain(rest).collect()
}

/// For the trace: placements kept beside another description at their address ([`ONE_PER_ADDRESS`]).
static KEPT_PLACED: AtomicU64 = AtomicU64::new(0);
/// For the trace: placements parked and taken back ([`PARK_PLACED`]).
static PARKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Logs once per pair of formats whether a texture became a view of the GPU-written texture at its
/// memory ([`ALIAS`]), or why not.
fn note_alias(writer: Format, reader: Format, error: Option<&str>) {
    static SEEN: std::sync::Mutex<Vec<(Format, Format, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&(writer, reader, error.is_none())) {
        return;
    }
    seen.push((writer, reader, error.is_none()));
    match error {
        None => tracing::info!(?writer, ?reader, "a texture over a GPU-written texture's memory is a view of it (first of these formats)"),
        Some(error) => tracing::warn!(?writer, ?reader, error, "a texture over a GPU-written texture's memory could not be a view of it, filled from memory (first of these formats)"),
    }
}

/// For the trace: changes not uploaded because GPU work wrote the memory, and their bytes
/// ([`SKIP_GPU_WRITTEN`]).
static SKIPPED_GPU: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a placed texture can wait aside for its description to come back: one filled from
/// title memory alone, so that its host texture holds what its last upload's digest says.
/// Render targets, unordered-access textures and copy destinations hold what the GPU made.
fn parkable<B: ResourceBackend>(t: &Tracked<B>) -> bool {
    t.alias_of.is_none()
        && !t.info.render_target()
        && t.info.flags & UNORDERED_ACCESS == 0
        && !t.gpu_written
        && !t.blank
        && t.uploads > 0
        && t.last.is_some()
}

/// Whether `a` and `b` describe one texture at one place.
fn same_texture(a: &TextureInfo, b: &TextureInfo) -> bool {
    (a.memory, a.size, a.format, a.width, a.height, a.depth_or_layers, a.flags, a.dimension, a.layout.desc)
        == (b.memory, b.size, b.format, b.width, b.height, b.depth_or_layers, b.flags, b.dimension, b.layout.desc)
}

/// Bytes of host textures kept parked at most, and how many; the oldest go first.
const PARK_BYTES: usize = 256 << 20;
const PARK_COUNT: usize = 4096;

/// Placed textures another description took the address of ([`PARK_PLACED`]), by key, with the
/// pool they are in.
pub(super) struct Parked<B: ResourceBackend> {
    map: HashMap<usize, (usize, Tracked<B>)>,
    order: std::collections::VecDeque<usize>,
    bytes: usize,
}

impl<B: ResourceBackend> Default for Parked<B> {
    fn default() -> Self {
        Parked { map: HashMap::new(), order: Default::default(), bytes: 0 }
    }
}

impl<B: ResourceBackend> Parked<B> {
    fn park(&mut self, key: usize, pool: usize, t: Tracked<B>) {
        self.bytes += t.info.size;
        if let Some((_, old)) = self.map.insert(key, (pool, t)) {
            self.bytes -= old.info.size;
        } else {
            self.order.push_back(key);
        }
        while self.bytes > PARK_BYTES || self.map.len() > PARK_COUNT {
            let Some(k) = self.order.pop_front() else { break };
            if let Some((_, t)) = self.map.remove(&k) {
                self.bytes -= t.info.size;
            }
        }
    }

    fn take(&mut self, key: usize) -> Option<Tracked<B>> {
        let (_, t) = self.map.remove(&key)?;
        self.bytes -= t.info.size;
        self.order.retain(|&k| k != key);
        Some(t)
    }

    /// Those in pools the title released go.
    fn released_pools(&mut self, gone: &[usize]) {
        let dead: Vec<usize> = self.map.iter().filter(|(_, (pool, _))| gone.contains(pool)).map(|(&k, _)| k).collect();
        for k in dead {
            self.take(k);
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn len(&self) -> usize {
        self.map.len()
    }
}

/// The textures of a title host, by title resource key.
pub type Textures<B> = HashMap<usize, Tracked<B>>;

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// A 2560x1440 R32_UINT render target with unordered access and a placed R9G9B9E5 view of
    /// its memory, both with layout word 0: the host gives them different swizzles (64 KiB R_X
    /// against 4 KiB S), and the view must still be a view of the target, or it is filled from
    /// title memory the GPU never wrote (stale lighting in the world).
    #[test]
    fn a_placed_view_of_a_default_layout_target_is_a_view_of_it() {
        let words = |format: u32, layout: u32, flags: u32| [3, 0, 0, 0, 2560, 0, 1440, 0x1_0001, format, 1, 0, layout, flags, 0];
        let at = 0xead_ce00_00;
        let writer = crate::resource::placed_info(at, &words(0x2a, 0, 0x30_0005)).unwrap();
        let reader = crate::resource::placed_info(at, &words(0x43, 0, 0x30_0000)).unwrap();
        assert_ne!(writer.layout.desc.swizzle, reader.layout.desc.swizzle);
        assert!(alias_target(&writer, &reader));
        // A layout the title chose itself is taken as given.
        let explicit = crate::resource::placed_info(at, &words(0x43, 0x105, 0x30_0000)).unwrap();
        assert!(!alias_target(&writer, &explicit));
        // Elsewhere, or another shape: not a view.
        let other = crate::resource::placed_info(at + 0x10000, &words(0x43, 0, 0x30_0000)).unwrap();
        assert!(!alias_target(&writer, &other));
        // The unordered-access-only pair (both layout 0x102) as before.
        let w = crate::resource::placed_info(at, &words(0x2a, 0x102, 0x30_0004)).unwrap();
        let r = crate::resource::placed_info(at, &words(0x43, 0x102, 0x30_0000)).unwrap();
        assert!(alias_target(&w, &r));
    }

    #[test]
    fn sync_keys_include_overlaps_once_and_keep_unloaded_first() {
        let unloaded = (0..20_000).collect();
        let dirty = (10_000..30_000).map(|k| (k, Why::Scanner)).collect();
        let keys = keys_to_sync(&unloaded, &dirty);
        assert!(keys[..20_000].iter().all(|&(_, w)| w == Why::First));
        assert!(keys[20_000..].iter().all(|&(_, w)| w == Why::Scanner));
        let mut keys: Vec<usize> = keys.into_iter().map(|(k, _)| k).collect();

        let (first, rest) = keys.split_at_mut(unloaded.len());
        first.sort_unstable();
        rest.sort_unstable();
        assert!(first.iter().copied().eq(0..20_000));
        assert!(rest.iter().copied().eq(20_000..30_000));
    }

    fn watched(entries: impl Into<HashMap<usize, (usize, usize, bool, u64)>>) -> Watched {
        Watched::new(Some(Watch { entries: entries.into(), ..Default::default() }))
    }

    fn dirty_this_round(watched: &Watched) -> std::collections::HashSet<usize> {
        scan_round(watched, &mut [0; 2]);
        watch_in(watched, |w| std::mem::take(&mut w.dirty))
    }

    fn seen(watched: &Watched) -> HashMap<usize, Digest> {
        watch_in(watched, |w| w.seen.clone())
    }

    #[test]
    fn scanner_forgets_removed_keys_and_reports_them_when_they_reappear() {
        let bytes = [1u8, 2, 3];
        let entry = (bytes.as_ptr() as usize, bytes.len(), false, 0);
        let w = watched([(1, entry), (2, entry)]);

        assert_eq!(dirty_this_round(&w), [1, 2].into());
        assert!(dirty_this_round(&w).is_empty());

        watch_in(&w, |w| w.entries.remove(&1));
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w), HashMap::from([(2, digest(&bytes))]));

        watch_in(&w, |w| w.entries.insert(1, entry));
        assert_eq!(dirty_this_round(&w), [1].into());
    }

    #[test]
    fn scanner_uses_the_first_render_target_hash_as_its_baseline() {
        let mut bytes = [3u8];
        let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), true, 0))]);
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w)[&1], digest(&bytes));

        bytes[0] = 4;
        assert_eq!(dirty_this_round(&w), [1].into());
        assert_eq!(seen(&w)[&1], digest(&bytes));
    }

    /// What a submission read whole is what the scanner compares with: it reports the write after
    /// it, not that content once more.
    #[test]
    fn scanner_compares_with_what_a_submission_read() {
        let mut bytes = [3u8];
        let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), false, 0))]);
        assert_eq!(dirty_this_round(&w), [1].into());
        bytes[0] = 4;
        // A submission read it meanwhile (`sync_apply`).
        watch_in(&w, |w| w.seen.insert(1, digest(&bytes)));
        assert!(dirty_this_round(&w).is_empty());
        bytes[0] = 5;
        assert_eq!(dirty_this_round(&w), [1].into());
    }

    /// A texture a submission read whole since the last round is not read by the next one (the
    /// submission's digest is what it would compare with); the round after reads it again, and
    /// finds a write made since. With `VICTORY_TEXTURE_SCAN_SKIP_FRESH=0` it is read at once.
    #[test]
    fn the_scanner_skips_what_a_submission_just_read() {
        for skip in [false, true] {
            SCAN_SKIP_FRESH.set(Some(skip));
            let mut bytes = [3u8; 64];
            let w = watched([(1, (bytes.as_ptr() as usize, bytes.len(), false, 0))]);
            assert_eq!(dirty_this_round(&w), [1].into());
            // A submission read it (`sync_apply`), then the title wrote it again.
            bytes[0] = 4;
            watch_in(&w, |w| {
                w.seen.insert(1, digest(&bytes));
                w.fresh.insert(1);
            });
            bytes[0] = 5;
            let read = dirty_this_round(&w);
            if skip {
                assert!(read.is_empty(), "skipped: not read this round");
                assert_eq!(seen(&w)[&1], digest(&[[4u8].as_slice(), &[3; 63]].concat()), "the submission's digest stays");
                assert_eq!(dirty_this_round(&w), [1].into(), "the next round reads it and finds the write");
            } else {
                assert_eq!(read, [1].into(), "read at once as before");
            }
        }
        SCAN_SKIP_FRESH.set(None);
    }

    /// The scanner's budget: reads beyond `per_s` bytes a second wait; idle time is not saved up
    /// beyond a second; no budget never waits.
    #[test]
    fn the_scanner_budget_spreads_reads_over_time() {
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mib = 1u64 << 20;
        let mut p = Pacer::new(10 * mib);
        assert_eq!(p.wait(mib, ms(0)), Duration::ZERO);
        assert_eq!(p.wait(mib, ms(0)), Duration::from_millis(100));
        assert_eq!(p.wait(mib, ms(200)), Duration::ZERO, "on time");
        assert_eq!(p.wait(mib, ms(200)), Duration::from_millis(100));
        // 10 MiB at once: the last one waits its share of the second.
        let waits: Vec<Duration> = (0..10).map(|_| p.wait(mib, ms(400))).collect();
        assert_eq!(waits[9], Duration::from_millis(900));
        // Idle for 10 s: starts over, no burst of 100 MiB allowed.
        assert_eq!(p.wait(mib, ms(11_400)), Duration::ZERO);
        assert_eq!(p.wait(mib, ms(11_400)), Duration::from_millis(100));
        let mut free = Pacer::new(0);
        assert!((0..100).all(|_| free.wait(1 << 30, ms(0)).is_zero()));
        // What a budget of 512 MiB/s makes of 2 GiB watched: a round of 4 s.
        let mut p = Pacer::new(512 * mib);
        let last = (0..2048).map(|_| p.wait(mib, ms(0))).last().unwrap();
        assert!(last >= Duration::from_millis(3990), "{last:?}");
    }

    /// A render target released and made again under the same key (an object's address is used
    /// again) starts over: its first sight is its baseline. Compared with the old texture's hash
    /// it counted as written, and its memory was uploaded over what the GPU had drawn into it.
    #[test]
    fn scanner_starts_over_for_a_render_target_made_again_under_a_released_key() {
        let mut bytes = [3u8];
        let entry = |serial| (bytes.as_ptr() as usize, bytes.len(), true, serial);
        let (old, new) = (entry(0), entry(1));
        let w = watched([(1, old)]);
        assert!(dirty_this_round(&w).is_empty());
        assert_eq!(seen(&w)[&1], digest(&bytes));

        // Released and made again between two rounds, its memory holding something else by then.
        watch_in(&w, |w| {
            w.released(1);
            w.entries.insert(1, new);
        });
        bytes[0] = 6;
        assert!(dirty_this_round(&w).is_empty(), "the new texture's first sight is not a change");
        assert_eq!(seen(&w)[&1], digest(&bytes));
        bytes[0] = 7;
        assert_eq!(dirty_this_round(&w), [1].into(), "a write into it after that is");
    }

    /// Every mip, array slice and depth slice goes up and comes back where it was: 1D, 2D and 3D,
    /// element sizes 1 to 8, the shapes a world run names (#46).
    #[test]
    fn download_undoes_upload_for_every_mip_and_slice() {
        use victory_formats::texture::{Desc, Swizzle};
        let Ok(metal) = victory_metal::metal::Metal::new() else { return };
        use Dimension::{Tex1d, Tex2d, Tex3d};
        // (dimension, DXGI format, element bytes, width, height, depth or layers, mips)
        let shapes = [
            (Tex1d, 28, 4, 256, 1, 1, 1),
            (Tex2d, 61, 1, 128, 64, 1, 5),
            (Tex2d, 10, 8, 256, 256, 1, 9),
            (Tex2d, 41, 4, 64, 64, 4, 6),
            (Tex3d, 41, 4, 256, 256, 16, 1),
            (Tex3d, 17, 8, 64, 64, 64, 1),
            (Tex3d, 28, 4, 32, 32, 32, 6),
        ];
        let mut ran = 0;
        for (dimension, format, element_bytes, width, height, depth, mips) in shapes {
            for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D_X] {
                let what = format!("{dimension:?} {format} {width}x{height}x{depth} mips {mips} {swizzle:?}");
                let desc = Desc { dimension, width, height, depth, mips, element_bytes, block: 1, samples: 1, swizzle };
                // Not every mode exists for every shape.
                let Ok(layout) = Layout::new(&desc) else { continue };
                let mut want = vec![0u8; layout.size as usize];
                let slices = if dimension == Tex3d { 1 } else { layout.slices };
                let tiled = (0..layout.mips.len() as u32).all(|mip| {
                    let m = &layout.mips[mip as usize];
                    let row = (m.width * element_bytes) as usize;
                    let pitch = row * m.height as usize;
                    (0..slices).all(|slice| {
                        let n = pitch * layout.subresource_depth(mip).max(1) as usize;
                        let linear: Vec<u8> = (0..n).map(|i| (i % 251) as u8 ^ (mip * 37 + slice * 11) as u8).collect();
                        layout.tile(&mut want, mip, slice, &linear, row, pitch).is_ok()
                    })
                });
                if !tiled {
                    continue;
                }
                let info = TextureInfo {
                    dimension,
                    format,
                    width,
                    height,
                    depth_or_layers: depth,
                    flags: UNORDERED_ACCESS,
                    size: want.len(),
                    layout,
                    memory: std::ptr::null(),
                    default_layout: false,
                };
                let tex = metal.create_texture(&info.desc().unwrap()).unwrap();
                upload(&metal, &tex, &info, &want).unwrap();
                let mut got = vec![0u8; want.len()];
                download(&metal, &tex, &info, &mut got).unwrap();
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                assert!(at.is_none(), "{what}: differs first at byte {at:?}");
                eprintln!("round trip: {what}");
                ran += 1;
            }
        }
        // Linear at least, for each shape.
        assert!(ran >= shapes.len(), "{ran}");
    }

    /// The trace's tally: each texture once under its mode and once under its class.
    #[test]
    fn the_sync_trace_tallies_textures_by_mode_and_class() {
        let mut a = SyncCost::default();
        a.tally(25, true, 1 << 20, 1 << 20);
        a.tally(25, false, 3 << 20, 0);
        let mut b = SyncCost::default();
        b.tally(0, false, 4096, 4096);
        b.tally(99, false, 1, 0);
        a.add(&b);
        assert_eq!(a.modes[25], [2, 4 << 20, 1 << 20]);
        assert_eq!(a.modes[0], [1, 4096, 4096]);
        assert_eq!(a.modes[MODES - 1], [1, 1, 0], "an unknown mode is counted, not dropped");
        assert_eq!(a.classes, [[3, (3 << 20) + 4097, 4096], [1, 1 << 20, 1 << 20]]);
        assert_eq!(mode_name(25), "SW_64KB_S_X");
        assert_eq!(mode_name(31), "mode 31");
    }

    #[test]
    fn packed_16_bit_texels_survive_widening() {
        let title: Vec<u8> = (0..=255).collect();
        for format in [85, 86, 115] {
            let wide = widen(format, &title);
            assert_eq!(wide.len(), title.len() * 2);
            assert_eq!(narrow(format, &wide), title, "{format}");
        }
        assert_eq!(widen(85, &0xFFFFu16.to_le_bytes()), [255; 4]);
        assert_eq!(widen(86, &0x7FFFu16.to_le_bytes()), [255, 255, 255, 0]);
    }

    #[test]
    fn from_host_undoes_to_host() {
        let title: Vec<u8> = (0..=255).collect();
        for format in [28, 115] {
            let mut texels = title.clone();
            to_host(format, &mut texels);
            from_host(format, &mut texels);
            assert_eq!(texels, title, "{format}");
        }
    }

    #[test]
    fn an_inaccessible_megabyte_takes_one_failed_read_and_one_region_query() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, protect};

        let len = 1 << 20;
        let memory = Region::new(len, None).unwrap();
        // SAFETY: the test owns this entire mapping until the reader finishes.
        unsafe { protect(memory.ptr, len, Protect::NO_ACCESS) }.unwrap();
        let mut out = vec![0xff; len];
        let (mut reads, mut queries) = (0, 0);
        read_texture_chunk(
            memory.ptr,
            &mut out,
            false,
            |at, out| {
                reads += 1;
                crate::native::safe_read(at, out)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(out.iter().all(|&b| b == 0));
        assert_eq!((reads, queries), (1, 1));
    }

    #[test]
    fn a_region_that_changes_after_the_query_still_preserves_readable_pages() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, page_size, protect};

        let page = page_size();
        let memory = Region::new(4 * page, None).unwrap();
        // SAFETY: the test owns all four pages and writes them before changing protection.
        unsafe {
            memory.ptr.write_bytes(0x72, 4 * page);
            protect(memory.ptr, page, Protect::NO_ACCESS).unwrap();
        }
        let mut out = vec![0xff; 4 * page - 2];
        read_texture_chunk(
            memory.ptr.wrapping_add(1),
            &mut out,
            false,
            crate::native::safe_read,
            |at| {
                let region = next_region(at);
                if at == memory.ptr.addr() + page {
                    // SAFETY: the third page is ours. Revoke access just after querying the span.
                    unsafe { protect(memory.ptr.add(2 * page), page, Protect::NO_ACCESS) }.unwrap();
                }
                region
            },
        );
        for (offset, &byte) in out.iter().enumerate() {
            let readable = matches!((offset + 1) / page, 1 | 3);
            assert_eq!(byte, if readable { 0x72 } else { 0 });
        }
    }

    #[test]
    fn a_texture_read_preserves_texels_on_both_sides_of_an_unreadable_page() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, page_size, protect};

        let page = page_size();
        let memory = Region::new(3 * page, None).unwrap();
        // SAFETY: all three pages belong to this test. Protect only the middle one after filling it.
        unsafe {
            memory.ptr.write_bytes(0x31, 2 * page);
            memory.ptr.add(2 * page).write_bytes(0x72, page);
            protect(memory.ptr.add(page), page, Protect::NO_ACCESS).unwrap();
        }
        let start = memory.ptr.wrapping_add(page - 7);
        let mut expected = vec![0; 7 + page + 11];
        expected[..7].fill(0x31);
        expected[7 + page..].fill(0x72);

        let bytes = read_memory(start, expected.len());
        assert_eq!(&bytes[..7], &expected[..7]);
        assert!(bytes[7..7 + page].iter().all(|&b| b == 0));
        assert_eq!(&bytes[7 + page..], &expected[7 + page..]);
        let mut scratch = vec![0xff; expected.len()];
        assert_eq!(
            probe_hash(None, start as usize, expected.len(), true, &mut scratch),
            digest(&expected)
        );
    }

    #[test]
    fn probe_hash_detects_writes_in_sampled_and_whole_modes() {
        let mut mem = vec![0u8; 16 * 4096];
        let mut scratch = Vec::new();
        let h0_sampled = probe_hash(None, mem.as_ptr() as usize, mem.len(), false, &mut scratch);
        let h0_whole = probe_hash(None, mem.as_ptr() as usize, mem.len(), true, &mut scratch);
        // Flip a byte in the first sampled window.
        mem[42] = 0xAB;
        let h1_sampled = probe_hash(None, mem.as_ptr() as usize, mem.len(), false, &mut scratch);
        let h1_whole = probe_hash(None, mem.as_ptr() as usize, mem.len(), true, &mut scratch);
        assert_ne!(h0_sampled, h1_sampled);
        assert_ne!(h0_whole, h1_whole);
        // Flip a byte outside sampled windows: whole mode catches it.
        mem[42] = 0;
        mem[1000] = 0xCD;
        assert_ne!(h0_whole, probe_hash(None, mem.as_ptr() as usize, mem.len(), true, &mut scratch));
    }

    #[test]
    fn a_known_partial_chunk_skips_the_whole_read_until_every_page_is_readable() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, next_region, page_size, protect};

        let page = page_size();
        let memory = Region::new(4 * page, None).unwrap();
        // SAFETY: the test owns all four pages; pages 0..2 hold coarse-mip data and 2..4 are unmapped/no-access.
        unsafe {
            memory.ptr.write_bytes(0x5a, 2 * page);
            protect(memory.ptr.add(2 * page), 2 * page, Protect::NO_ACCESS).unwrap();
        }

        let mut out = vec![0xff; 4 * page];
        let (mut reads, mut queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            false,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(!whole);
        assert_eq!((reads, queries), (2, 2));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0));

        // Once marked partial, the doomed whole-span read is skipped and only readable spans are read.
        out.fill(0xff);
        (reads, queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            true,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(!whole);
        assert_eq!((reads, queries), (1, 2));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0));

        // SAFETY: restore access to pages 2..4 (fine mips mapped) and fill them.
        unsafe {
            protect(memory.ptr.add(2 * page), 2 * page, Protect::READ_WRITE).unwrap();
            memory.ptr.add(2 * page).write_bytes(0xa5, 2 * page);
        }
        out.fill(0xff);
        (reads, queries) = (0, 0);
        let whole = read_texture_chunk(
            memory.ptr,
            &mut out,
            true,
            |at, buf| {
                reads += 1;
                crate::native::safe_read(at, buf)
            },
            |at| {
                queries += 1;
                next_region(at)
            },
        );
        assert!(whole, "once every page is readable again, the partial flag clears");
        assert_eq!((reads, queries), (1, 1));
        assert!(out[..2 * page].iter().all(|&b| b == 0x5a));
        assert!(out[2 * page..].iter().all(|&b| b == 0xa5));
    }

    use crate::native::memory::{PoolInfo, PoolObserver};
    use victory_metal::mem::Alias;

    /// A pool and its title alias, told to a table of its own one 64 KiB mapping at a time (as the
    /// title maps pages), filled with bytes that differ from page to page.
    struct Pooled {
        mem: Alias,
        info: PoolInfo,
        table: Arc<PoolTable>,
    }

    const MAP: usize = 64 << 10;

    impl Pooled {
        fn new(id: usize, len: usize) -> Pooled {
            let mem = Alias::new(len).unwrap();
            let info = PoolInfo { id, base: mem.primary as usize, len, memory_entry: None };
            let table = Arc::new(PoolTable::default());
            table.pool_created(&info);
            for off in (0..len).step_by(MAP) {
                table.mapped(mem.alias as usize + off, MAP.min(len - off), &info, off);
            }
            let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ id as u64;
            // SAFETY: the pool's own mapping, `len` bytes, ours.
            let bytes = unsafe { std::slice::from_raw_parts_mut(mem.primary, len) };
            for b in bytes.as_chunks_mut::<8>().0 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *b = x.to_le_bytes();
            }
            Pooled { mem, info, table }
        }

        fn title(&self, off: usize) -> *const u8 {
            self.mem.alias.wrapping_add(off)
        }

        /// What the old path reads at `off`: the kernel, from the title's alias.
        fn kernel(&self, off: usize, len: usize, known_partial: bool) -> (Vec<u8>, bool) {
            let mut out = vec![0xee; len];
            let whole = read_texture_bytes_known(None, self.title(off), &mut out, known_partial);
            (out, whole)
        }

        fn direct(&self, off: usize, len: usize, known_partial: bool) -> (Vec<u8>, bool) {
            let mut out = vec![0xee; len];
            let whole = read_texture_bytes_known(Some(&self.table), self.title(off), &mut out, known_partial);
            (out, whole)
        }
    }

    /// Straight from the pool: the bytes the kernel reads at the title's alias, across mappings
    /// and at unaligned ends, with no part left to the kernel.
    #[test]
    fn a_direct_read_gives_the_kernel_reads_bytes_for_a_mapped_span() {
        let p = Pooled::new(1, 8 * MAP);
        for (off, len) in [(0, 8 * MAP), (13, 3 * MAP + 77), (MAP - 1, 2), (5 * MAP + 100, 256), (0, 1)] {
            assert_eq!(p.direct(off, len, false), p.kernel(off, len, false), "{off} + {len}");
            let mut out = vec![0; len];
            let read = p.table.read(p.title(off).addr(), &mut out);
            assert_eq!((read.direct, read.holes, read.moved), (len, vec![], 0), "{off} + {len}");
        }
        // A probe and a whole read agree with the kernel's too.
        let mut scratch = Vec::new();
        let at = p.title(0).addr();
        for whole in [false, true] {
            assert_eq!(
                probe_hash(Some(&p.table), at, 8 * MAP, whole, &mut scratch),
                probe_hash(None, at, 8 * MAP, whole, &mut scratch)
            );
        }
    }

    /// A page the title unmapped (out of the table, no access at its alias, as `xmem_physical`
    /// leaves it): zeros there and "not read whole", as before, and the pool's bytes behind it are
    /// not read. The rest still comes from the pool.
    #[test]
    fn a_direct_read_leaves_an_unmapped_page_to_the_kernel_and_gets_its_old_result() {
        use victory_platform::mem::{Protect, protect};
        let p = Pooled::new(2, 8 * MAP);
        p.table.unmapped(p.mem.alias as usize + 3 * MAP, MAP);
        // SAFETY: the alias is ours; its fourth mapping is "unmapped" now.
        unsafe { protect(p.mem.alias.add(3 * MAP), MAP, Protect::NO_ACCESS) }.unwrap();
        for known_partial in [false, true] {
            let (bytes, whole) = p.direct(0, 8 * MAP, known_partial);
            assert_eq!((bytes.clone(), whole), p.kernel(0, 8 * MAP, known_partial));
            assert!(!whole);
            assert!(bytes[3 * MAP..4 * MAP].iter().all(|&b| b == 0));
            // SAFETY: the pool's own mapping is readable.
            let pool = unsafe { std::slice::from_raw_parts(p.mem.primary, 8 * MAP) };
            assert_eq!(&bytes[..3 * MAP], &pool[..3 * MAP]);
            assert_eq!(&bytes[4 * MAP..], &pool[4 * MAP..]);
        }
        let mut out = vec![0; 8 * MAP];
        let read = p.table.read(p.title(0).addr(), &mut out);
        assert_eq!((read.direct, read.holes), (7 * MAP, vec![(3 * MAP, MAP)]));
        // Mapped again: read whole, from the pool.
        p.table.mapped(p.mem.alias as usize + 3 * MAP, MAP, &p.info, 3 * MAP);
        // SAFETY: as above.
        unsafe { protect(p.mem.alias.add(3 * MAP), MAP, Protect::READ_WRITE) }.unwrap();
        let (bytes, whole) = p.direct(0, 8 * MAP, true);
        assert!(whole);
        assert_eq!((bytes, whole), p.kernel(0, 8 * MAP, false));
    }

    /// Memory in no pool the table knows (a protected page in the middle): the kernel reads it
    /// all, as before, and nothing faults.
    #[test]
    fn a_span_in_no_pool_with_a_protected_page_is_read_by_the_kernel_as_before() {
        use victory_metal::mem::Region;
        use victory_platform::mem::{Protect, page_size, protect};
        let p = Pooled::new(3, 2 * MAP);
        let page = page_size();
        let memory = Region::new(3 * page, None).unwrap();
        // SAFETY: the test owns the three pages; the middle one is made inaccessible.
        unsafe {
            memory.ptr.write_bytes(0x31, 3 * page);
            protect(memory.ptr.add(page), page, Protect::NO_ACCESS).unwrap();
        }
        let start = memory.ptr.wrapping_add(page - 7);
        let len = 7 + page + 11;
        let mut direct = vec![0xee; len];
        let mut kernel = vec![0xee; len];
        let d = read_texture_bytes_known(Some(&p.table), start, &mut direct, false);
        let k = read_texture_bytes_known(None, start, &mut kernel, false);
        assert_eq!((direct.clone(), d), (kernel, k));
        assert!(!d);
        assert!(direct[7..7 + page].iter().all(|&b| b == 0));
        assert!(direct[..7].iter().chain(&direct[7 + page..]).all(|&b| b == 0x31));
    }

    /// shortcut (documented at `PoolTable::read`): a page still mapped in the table whose title
    /// alias is protected (decommitted with its view kept) reads the pool's bytes, which is what
    /// the GPU reads there too; the kernel read zeros. `VICTORY_TEXTURE_KERNEL_READS=1` reads zeros.
    #[test]
    fn a_protected_alias_of_a_mapped_page_reads_the_pools_bytes() {
        use victory_platform::mem::{Protect, protect};
        let p = Pooled::new(4, 2 * MAP);
        // SAFETY: the alias is ours.
        unsafe { protect(p.mem.alias.add(MAP), MAP, Protect::NO_ACCESS) }.unwrap();
        let (bytes, whole) = p.direct(0, 2 * MAP, false);
        assert!(whole);
        // SAFETY: the pool's own mapping is readable.
        assert_eq!(bytes, unsafe { std::slice::from_raw_parts(p.mem.primary, 2 * MAP) });
        let (old, old_whole) = p.kernel(0, 2 * MAP, false);
        assert!(!old_whole && old[MAP..].iter().all(|&b| b == 0));
    }

    /// The title remaps the range after it was looked up and copied: it is copied again from
    /// what is mapped now. One that keeps moving is left to the kernel.
    #[test]
    fn a_remap_between_the_lookup_and_the_copy_is_read_again() {
        let p = Pooled::new(5, 2 * MAP);
        let q = Alias::new(2 * MAP).unwrap();
        let other = PoolInfo { id: 6, base: q.primary as usize, len: 2 * MAP, memory_entry: None };
        // SAFETY: the other pool's own mapping, ours.
        unsafe { q.primary.write_bytes(0x22, 2 * MAP) };
        p.table.pool_created(&other);
        let (at, len) = (p.mem.alias as usize, 2 * MAP);
        let table = Arc::downgrade(&p.table);
        let mut once = Some(other.clone());
        *p.table.after_copy.lock().unwrap() = Some(Box::new(move || {
            if let (Some(t), Some(other)) = (table.upgrade(), once.take()) {
                t.mapped(at, len, &other, 0);
            }
        }));
        let mut out = vec![0; len];
        let read = p.table.read(at, &mut out);
        assert_eq!((read.direct, read.holes, read.moved), (len, vec![], 1));
        assert!(out.iter().all(|&b| b == 0x22), "the bytes of what is mapped after the remap");

        // Moving at every look: after a few copies the kernel reads the title's address.
        let table = Arc::downgrade(&p.table);
        let (mine, flip) = (p.info.clone(), std::cell::Cell::new(false));
        let flip = std::sync::Mutex::new(flip);
        *p.table.after_copy.lock().unwrap() = Some(Box::new(move || {
            let f = flip.lock().unwrap();
            f.set(!f.get());
            if let Some(t) = table.upgrade() {
                t.mapped(at, len, if f.get() { &mine } else { &other }, 0);
            }
        }));
        let read = p.table.read(at, &mut out);
        assert_eq!((read.direct, read.holes), (0, vec![(0, len)]));
        assert!(read.moved >= 4);
        let (bytes, whole) = p.direct(0, len, false);
        *p.table.after_copy.lock().unwrap() = None;
        assert!(whole);
        assert_eq!(bytes, p.kernel(0, len, false).0, "the title's alias, read by the kernel");
    }

    /// A pool is not forgotten (and so not unmapped) while a copy from it is under way.
    #[test]
    fn a_pool_is_released_only_after_a_copy_from_it_ends() {
        let p = Pooled::new(7, MAP);
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (table, info, flag) = (Arc::downgrade(&p.table), p.info.clone(), released.clone());
        let releaser = std::sync::Mutex::new(None);
        let r = Arc::new(releaser);
        let r2 = r.clone();
        *p.table.after_copy.lock().unwrap() = Some(Box::new(move || {
            let Some(t) = table.upgrade() else { return };
            let (gone, done) = (info.clone(), flag.clone());
            let mut slot = r2.lock().unwrap();
            if slot.is_none() {
                *slot = Some(std::thread::spawn(move || {
                    t.pool_released(&gone);
                    done.store(true, Relaxed);
                }));
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert!(!flag.load(Relaxed), "released during the copy");
            }
        }));
        let mut out = vec![0; MAP];
        let read = p.table.read(p.mem.alias as usize, &mut out);
        assert_eq!(read.direct, MAP);
        r.lock().unwrap().take().unwrap().join().unwrap();
        assert!(released.load(Relaxed));
        *p.table.after_copy.lock().unwrap() = None;
        // Gone from the table: the kernel reads the alias.
        let mut out = vec![0; MAP];
        assert_eq!(p.table.read(p.mem.alias as usize, &mut out).direct, 0);
    }

    /// The scanner digests a texture 1 MiB at a time, a submission whole; both straight from the
    /// pool. They must agree on unchanged memory (`Watch::seen` is compared with either), and a
    /// one-bit write must show in both.
    #[test]
    fn the_scanner_and_a_whole_read_agree_on_the_digest_and_see_a_bit_flip() {
        let len = 3 * (1 << 20) + 5 * MAP + 3;
        let p = Pooled::new(8, (len).div_ceil(MAP) * MAP);
        let at = p.mem.alias as usize;
        let w = watched([(1, (at, len, false, 0))]);
        watch_in(&w, |w| w.tables.insert(1, p.table.clone()));
        let whole = |p: &Pooled| {
            let mut tiled = vec![0; len];
            assert!(!read_into(Some(&p.table), at, &mut tiled, false));
            digest(&tiled)
        };
        let mut buf = vec![0; 1 << 20];
        scan_round(&w, &mut buf);
        assert_eq!(seen(&w)[&1], whole(&p));
        // SAFETY: the pool's own mapping.
        unsafe { *p.mem.primary.add(len - 2 * MAP) ^= 0x10 };
        scan_round(&w, &mut buf);
        assert!(watch_in(&w, |w| w.dirty.contains(&1)));
        assert_eq!(seen(&w)[&1], whole(&p));
    }

    /// Old against new on 64 MiB of pool memory: the kernel's read of the title alias and blake3,
    /// against a copy from the pool and the digest. MiB/s, best of 5.
    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-gpu texture_read_bench -- --ignored --nocapture"]
    fn texture_read_bench() {
        const LEN: usize = 64 << 20;
        let p = Pooled::new(9, LEN);
        let mut out = vec![0u8; LEN];
        let best = |f: &mut dyn FnMut()| {
            f();
            (0..5)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed()
                })
                .min()
                .unwrap()
        };
        let mibs = |d: std::time::Duration| (LEN >> 20) as f64 / d.as_secs_f64();
        let kernel = best(&mut || assert!(read_texture_bytes_known(None, p.title(0), &mut out, false)));
        let direct = best(&mut || assert!(read_texture_bytes_known(Some(&p.table), p.title(0), &mut out, false)));
        let b3 = best(&mut || {
            std::hint::black_box(blake3::hash(&out));
        });
        let ours = best(&mut || {
            std::hint::black_box(digest(&out));
        });
        let old = kernel + b3;
        let new = direct + ours;
        println!(
            "{} 64 MiB: read kernel {:.0} MiB/s, direct {:.0} MiB/s; hash blake3 {:.0} MiB/s, digest {:.0} MiB/s; read and hash old {:.0} MiB/s, new {:.0} MiB/s ({:.1}x)",
            std::env::consts::ARCH,
            mibs(kernel),
            mibs(direct),
            mibs(b3),
            mibs(ours),
            mibs(old),
            mibs(new),
            old.as_secs_f64() / new.as_secs_f64()
        );
    }
}
