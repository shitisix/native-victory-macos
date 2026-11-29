//! Indirect records bounded on the GPU before Metal reads them.
//!
//! An `ExecuteIndirect` record is written on the GPU by the title's culling passes, often in the
//! same submission. When such a pass did not run (its shader refused or not compiled yet) the
//! record holds whatever the memory held, `0xffffffff` included, and Metal reads it as it is:
//! `drawMeshThreadgroups(indirectBuffer:)`, `dispatchThreadgroups(indirectBuffer:)` and the indirect
//! draws take their counts straight from the buffer. Nothing on the CPU or in Metal checks them.
//! Apple's Metal feature set tables (October 2026) limit the threadgroups of a mesh shader grid to
//! 1,024 (Apple7, Apple8), 1,048,575 (Apple9) and 4,194,303 (Apple10, Apple11), and state no limit
//! for compute grids or draw counts; a grid of four billion groups runs until macOS ends the
//! command buffer ("GPU Hang Error"), and after a few of those it ignores the process's work.
//!
//! So each record is copied, just before the work that reads it, into a buffer of the host's by a
//! small kernel (`SANITIZE`), which also applies a count buffer (as `GATE` does) and these bounds.
//! They are the ones of the Wine-route sibling's argument clamp (pragyaangaur/VIctory-macOS,
//! `crates/victory-gpu/src/indirect.rs` and `indirect-clamp.hlsl`, commit 71d02103), with
//! Metal's documented mesh-grid limit added:
//!
//! - Draws (`D3D12_DRAW_ARGUMENTS`, `D3D12_DRAW_INDEXED_ARGUMENTS`): a vertex or index count of
//!   2^23 or more is an unfilled record and runs empty; the instance count is cut to
//!   2^26 / count (2^26 vertex instances a draw).
//! - Dispatches: a group count above 2^20 on any axis runs empty; one in x above the ceiling
//!   (`VICTORY_INDIRECT_CEILING`, default 2^20, [`CEILING`]) is cut to it, one in y or z above
//!   65,535 (D3D12's `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`, or the ceiling if lower)
//!   is cut to that; more than 2^20 groups in all (or than the ceiling, if that is higher) runs
//!   empty.
//! - Mesh dispatches: a group count above 65,535 (or the ceiling if lower) on any axis runs empty,
//!   not cut (the sibling: unfilled slots, `0xffffffff`, must not run 65,535 groups of garbage);
//!   so does a grid larger than Metal's mesh-grid limit for the device (above).
//!
//! The rest of a record (first vertex, base vertex, first instance) is copied as it is. Records cut
//! and records run empty are counted on the GPU into a small shared buffer, which the frame log
//! reads without waiting (`Metal::indirect_sanitized`).
//!
//! shortcut: the bounds cut legitimate work beyond them (a dispatch of more than 2^20 groups, or
//! more than 65,535 in y or z); the title's widest seen is 67,440 in x. `VICTORY_INDIRECT_SANITIZE=0` reads the title's records directly again (count
//! buffers are then gated by `GATE` as before).

use crate::metal::{Buffer, Metal};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::sync::OnceLock;
use victory_platform::shared::Atom;
use std::ptr::NonNull;

/// Bytes of the host's buffer that one sanitized record takes (five words used).
pub(crate) const SLOT: usize = 32;

/// One record to sanitize: where it is, its count buffer if any, its index, its kind. Bound at 20
/// and up, apart from the converter's slots.
const SANITIZE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Job { device const uint *record; device const uint *count; uint index; uint kind; uint counted; uint pad; };
struct Limits { uint jobs; uint ceiling; uint mesh_grid; uint pad; };
constant uint MOST_DRAW = 1u << 23;
constant uint DRAW_BUDGET = 1u << 26;
constant uint GROUPS = 1u << 20;
// D3D12's most groups an axis: y and z of a dispatch and every axis of a mesh dispatch.
constant uint AXIS = 65535u;
// kind: 0 draw (4 words), 1 indexed draw (5), 2 dispatch (3), 3 mesh dispatch (3).
// tally[0]: records cut; tally[1]: records run empty.
kernel void sanitize(device const Job *jobs [[buffer(20)]],
                     device uint *out [[buffer(21)]],
                     device atomic_uint *tally [[buffer(22)]],
                     constant Limits &l [[buffer(23)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= l.jobs) return;
    Job j = jobs[i];
    uint words = j.kind == 0u ? 4u : (j.kind == 1u ? 5u : 3u);
    uint r[5] = {0u, 0u, 0u, 0u, 0u};
    bool run = j.counted == 0u || j.index < j.count[0];
    bool cut = false;
    bool emptied = false;
    if (run) {
        for (uint w = 0u; w < words; w++) r[w] = j.record[w];
        if (j.kind <= 1u) {
            if (r[0] >= MOST_DRAW) {
                emptied = r[1] != 0u;
                r[0] = 0u;
                r[1] = 0u;
            } else {
                uint most = DRAW_BUDGET / max(r[0], 1u);
                if (r[1] > most) {
                    r[1] = most;
                    cut = true;
                }
            }
        } else {
            bool any = r[0] != 0u && r[1] != 0u && r[2] != 0u;
            uint axis = min(l.ceiling, AXIS);
            uint top = j.kind == 2u ? max(GROUPS, l.ceiling) : axis;
            bool garbage = r[0] > top || r[1] > top || r[2] > top;
            if (!garbage && j.kind == 2u) {
                for (uint a = 0u; a < 3u; a++) {
                    uint most = a == 0u ? l.ceiling : axis;
                    if (r[a] > most) {
                        r[a] = most;
                        cut = true;
                    }
                }
            }
            ulong groups = ulong(r[0]) * ulong(r[1]) * ulong(r[2]);
            ulong most = j.kind == 2u ? ulong(max(GROUPS, l.ceiling)) : ulong(l.mesh_grid);
            if (garbage || groups > most) {
                emptied = any;
                cut = false;
                r[0] = 0u;
                r[1] = 0u;
                r[2] = 0u;
            }
        }
    }
    device uint *o = out + 8u * i;
    for (uint w = 0u; w < 5u; w++) o[w] = r[w];
    if (cut) atomic_fetch_add_explicit(&tally[0], 1u, memory_order_relaxed);
    if (emptied) atomic_fetch_add_explicit(&tally[1], 1u, memory_order_relaxed);
}
"#;

/// What a record is, for its bounds (the kernel's `kind`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Kind {
    Draw = 0,
    Indexed = 1,
    Dispatch = 2,
    Mesh = 3,
}

/// The kernel's `Job`: GPU addresses of the record and the count (0: none).
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Job {
    record: u64,
    count: u64,
    index: u32,
    kind: u32,
    counted: u32,
    pad: u32,
}

/// The kernel's `Limits`.
#[repr(C)]
struct Limits {
    jobs: u32,
    ceiling: u32,
    mesh_grid: u32,
    pad: u32,
}

/// Records sanitized so far: encoded (counted on the CPU), cut and run empty (counted on the GPU,
/// read without waiting, so the last command buffers may not be in them yet).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct IndirectCounts {
    pub records: u64,
    pub cut: u32,
    pub emptied: u32,
}

type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The sanitizer's switches, kernel and counters (one per `Metal`).
pub(crate) struct Sanitizer {
    on: victory_platform::shared::Flag,
    ceiling: Atom<u32>,
    mesh_grid: u32,
    pso: OnceLock<Result<Pso, String>>,
    tally: OnceLock<Option<Buf>>,
    records: victory_platform::shared::Counter,
}

/// The default ceiling of a dispatch's groups in x: 2^20, what the title's tile lists need.
/// Two of them are classes of the picture's 8x4 tiles (115,200 at 2560x1440), one dispatch of a
/// group per tile: cool_fox measured 67,440 and 47,760 groups (programs 2dc364df5d3278b8 and
/// 940c2635dc1312f4) and found that a cut to 65,535 drops the last 1,905 tiles, the bottom of the
/// picture (its `indirect.rs`, `widest`). The console's dispatch counts are 32 bits; Metal states
/// no per-axis limit for compute grids; a record above 2^20 groups in all still runs empty.
pub const CEILING: u32 = 1 << 20;
/// The most groups on y and z of a dispatch and on any axis of a mesh dispatch (D3D12's
/// `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`, the sibling's clamp), or the ceiling if
/// it is lower.
pub const AXIS: u32 = 65_535;

impl Sanitizer {
    pub(crate) fn new(dev: &ProtocolObject<dyn MTLDevice>) -> Sanitizer {
        let on = std::env::var("VICTORY_INDIRECT_SANITIZE").map_or(true, |v| v != "0");
        let ceiling = std::env::var("VICTORY_INDIRECT_CEILING")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(CEILING);
        // Metal feature set tables: "Maximum threadgroups per mesh shader grid".
        let mesh_grid = if dev.supportsFamily(MTLGPUFamily::Apple10) {
            4_194_303
        } else if dev.supportsFamily(MTLGPUFamily::Apple9) {
            1_048_575
        } else {
            1024
        };
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                on,
                ceiling,
                mesh_grid,
                "metal: indirect records sanitized on the GPU (VICTORY_INDIRECT_SANITIZE, VICTORY_INDIRECT_CEILING)"
            );
        });
        Sanitizer {
            on: victory_platform::shared::Flag::new(on),
            ceiling: Atom::new(ceiling),
            mesh_grid,
            pso: OnceLock::new(),
            tally: OnceLock::new(),
            records: victory_platform::shared::Counter::new(0),
        }
    }
}

impl Metal {
    /// Whether indirect records are sanitized (`VICTORY_INDIRECT_SANITIZE`, on unless `0`).
    pub fn indirect_sanitizing(&self) -> bool {
        self.indirect.on.get()
    }

    /// The per-axis group ceiling (`VICTORY_INDIRECT_CEILING`, default [`CEILING`]).
    pub fn indirect_ceiling(&self) -> u32 {
        self.indirect.ceiling.get()
    }

    /// The most threadgroups of a mesh grid on this device (Metal's feature set tables).
    pub fn mesh_grid_limit(&self) -> u32 {
        self.indirect.mesh_grid
    }

    /// Turns sanitizing on or off and sets the ceiling, for tests (the switches are read once).
    pub fn set_indirect_sanitizing(&self, on: bool, ceiling: u32) {
        self.indirect.on.set(on);
        self.indirect.ceiling.set(ceiling.max(1));
    }

    /// Records sanitized, cut and run empty so far. The GPU's counts are read from shared memory
    /// without waiting for any command buffer.
    pub fn indirect_sanitized(&self) -> IndirectCounts {
        let (cut, emptied) = match self.indirect.tally.get().and_then(Option::as_ref) {
            Some(t) => {
                let p = t.contents().as_ptr().cast::<u32>();
                // SAFETY: the buffer is 16 bytes of shared memory, live while `self` is; the GPU
                // only adds to its words.
                unsafe { (p.read_volatile(), p.add(1).read_volatile()) }
            }
            None => (0, 0),
        };
        IndirectCounts { records: self.indirect.records.get(), cut, emptied }
    }

    fn sanitize_pipeline(&self) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
        self.indirect
            .pso
            .get_or_init(|| {
                let lib = self
                    .dev
                    .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(SANITIZE), None)
                    .map_err(|e| e.localizedDescription().to_string())?;
                let f = lib
                    .newFunctionWithName(&objc2_foundation::NSString::from_str("sanitize"))
                    .ok_or("no sanitize function")?;
                self.dev
                    .newComputePipelineStateWithFunction_error(&f)
                    .map_err(|e| e.localizedDescription().to_string())
            })
            .as_deref()
            .map_err(Clone::clone)
    }

    /// The counters' buffer: shared, and untracked, so that no encoder waits for another because
    /// both add to it.
    pub(crate) fn indirect_tally(&self) -> Result<&ProtocolObject<dyn MTLBuffer>, String> {
        self.indirect
            .tally
            .get_or_init(|| {
                let b = self.dev.newBufferWithLength_options(
                    16,
                    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
                )?;
                // SAFETY: 16 fresh bytes of shared memory.
                unsafe { std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, 16) };
                Some(b)
            })
            .as_deref()
            .ok_or_else(|| "no buffer for the indirect counters".to_string())
    }

    /// A buffer of `n` sanitized records ([`SLOT`] bytes each), private to the GPU and tracked, so
    /// the work that reads a record waits for its write.
    pub(crate) fn sanitized_buffer(&self, n: usize) -> Result<Buf, String> {
        self.dev
            .newBufferWithLength_options((n * SLOT).max(SLOT), MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| "no buffer for sanitized indirect records".to_string())
    }

    /// The job of the record at `record` (`count`: its count buffer and index), with the buffers it
    /// reads named to `e`.
    pub(crate) fn sanitize_job(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        record: (&Buffer, *const u8),
        count: Option<(&Buffer, *const u8, u32)>,
        kind: Kind,
        set_on_queue: bool,
    ) -> Job {
        let address = |b: &Buffer, at: *const u8| b.buf.gpuAddress() + (at as usize - b.base as usize) as u64;
        for b in std::iter::once(record.0).chain(count.map(|c| c.0)) {
            if self.names(b, set_on_queue) {
                e.useResource_usage(ProtocolObject::from_ref(&*b.buf), MTLResourceUsage::Read);
            }
        }
        Job {
            record: address(record.0, record.1),
            count: count.map_or(0, |c| address(c.0, c.1)),
            index: count.map_or(0, |c| c.2),
            kind: kind as u32,
            counted: u32::from(count.is_some()),
            pad: 0,
        }
    }

    /// Encodes the sanitizing of `jobs` into `e`, record `i` written at `at + i * SLOT` of `out`,
    /// between memory barriers (what the work before wrote is seen; what reads `out` sees it).
    pub(crate) fn encode_sanitize(
        &self,
        e: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        jobs: &[Job],
        out: &ProtocolObject<dyn MTLBuffer>,
        at: usize,
    ) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        let pso = self.sanitize_pipeline()?;
        let tally = self.indirect_tally()?;
        let limits = Limits {
            jobs: jobs.len() as u32,
            ceiling: self.indirect.ceiling.get(),
            mesh_grid: self.indirect.mesh_grid,
            pad: 0,
        };
        let bytes = std::mem::size_of_val(jobs);
        // Up to 4 KB inline; more in a buffer of their own (the command buffer keeps it alive).
        let table = (bytes > 4096)
            .then(|| {
                // SAFETY: `jobs` is `bytes` long; Metal copies it.
                unsafe {
                    self.dev.newBufferWithBytes_length_options(
                        NonNull::new(jobs.as_ptr().cast_mut().cast()).unwrap(),
                        bytes,
                        MTLResourceOptions::StorageModeShared,
                    )
                }
                .ok_or("no buffer for the indirect records' table")
            })
            .transpose()?;
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        e.setComputePipelineState(pso);
        // SAFETY: the jobs name live buffers (named to `e` by `sanitize_job`); `out` holds
        // `at + jobs.len() * SLOT` bytes; inline bytes are copied before the calls return.
        unsafe {
            match &table {
                Some(t) => e.setBuffer_offset_atIndex(Some(t), 0, 20),
                None => e.setBytes_length_atIndex(NonNull::new(jobs.as_ptr().cast_mut().cast()).unwrap(), bytes, 20),
            }
            e.setBuffer_offset_atIndex(Some(out), at, 21);
            e.setBuffer_offset_atIndex(Some(tally), 0, 22);
            e.setBytes_length_atIndex(
                NonNull::new((&limits as *const Limits).cast_mut().cast()).unwrap(),
                std::mem::size_of::<Limits>(),
                23,
            );
        }
        e.useResource_usage(ProtocolObject::from_ref(tally), MTLResourceUsage::Read | MTLResourceUsage::Write);
        let threads = pso.threadExecutionWidth().min(jobs.len()).max(1);
        e.dispatchThreads_threadsPerThreadgroup(
            MTLSize { width: jobs.len(), height: 1, depth: 1 },
            MTLSize { width: threads, height: 1, depth: 1 },
        );
        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        self.indirect.records.update(|v| v + jobs.len() as u64);
        Ok(())
    }

    /// Runs the sanitizer on `records` (each of its kind, five words, the unused ones ignored) and
    /// returns what it writes, for tests: the records are copied to a buffer of their own and the
    /// GPU is waited for.
    #[doc(hidden)]
    pub fn sanitize_records(&self, records: &[(Kind, [u32; 5])]) -> Result<Vec<[u32; 5]>, String> {
        let words: Vec<u32> = records.iter().flat_map(|r| r.1).collect();
        // SAFETY: `words` is live for the call; Metal copies it.
        let input = unsafe {
            self.dev.newBufferWithBytes_length_options(
                NonNull::new(words.as_ptr().cast_mut().cast()).ok_or("no records")?,
                words.len() * 4,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or("no buffer for the records")?;
        let out = self
            .dev
            .newBufferWithLength_options(records.len().max(1) * SLOT, MTLResourceOptions::StorageModeShared)
            .ok_or("no buffer for the sanitized records")?;
        let jobs: Vec<Job> = records
            .iter()
            .enumerate()
            .map(|(i, r)| Job { record: input.gpuAddress() + 20 * i as u64, count: 0, index: 0, kind: r.0 as u32, counted: 0, pad: 0 })
            .collect();
        let queue = self.dev.newCommandQueue().ok_or("no queue")?;
        let cb = queue.commandBuffer().ok_or("no command buffer")?;
        let e = cb.computeCommandEncoder().ok_or("no compute encoder")?;
        e.useResource_usage(ProtocolObject::from_ref(&*input), MTLResourceUsage::Read);
        let encoded = self.encode_sanitize(&e, &jobs, &out, 0);
        e.endEncoding();
        encoded?;
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            return Err(err.localizedDescription().to_string());
        }
        let p = out.contents().as_ptr().cast::<u32>();
        Ok((0..records.len())
            .map(|i| {
                // SAFETY: slot `i` of the shared output, written by the finished command buffer.
                std::array::from_fn(|w| unsafe { p.add(i * SLOT / 4 + w).read() })
            })
            .collect())
    }
}
