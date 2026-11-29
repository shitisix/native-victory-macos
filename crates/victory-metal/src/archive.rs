//! Compiled pipeline states kept across runs in `MTLBinaryArchive` files (in the library cache's
//! folder, `disk::use_dir`). A pipeline is looked up in the archives first (failing on a miss); a
//! miss is compiled as before and added. New pipelines are written back every few seconds while
//! they are being added (on a thread of its own: the frame's thread used to wait for the write),
//! and when the backend is dropped, so a run that is killed loses at most the last few seconds'
//! pipelines. A file Metal refuses (another GPU or OS) is removed.
//!
//! Metal writes a whole archive each time, and one file grew to 721 MB (6 to 20 s a write, all of
//! it every few seconds). So the archive is a set of files, all loaded and searched together:
//! `pipelines-<gpu>.metalarchive` (the first, never rewritten once a later file exists) and
//! `pipelines-<gpu>.d<time>-<pid>-<n>.metalarchive` segments. Only the newest segment is added to
//! and rewritten; when it passes `SEGMENT_MAX` it is sealed and a new one starts, so a write is
//! at most about `SEGMENT_MAX`. shortcut: segments are never merged (Metal has no merge call), so
//! the file count grows with the pipelines kept.
//!
//! Also: one archive per file set in a process (the warm-up's check made one per thread); a write
//! comes at most once in `SAVE_SHARE` of the time since the last; and a compiled pipeline goes to
//! its caller at once and into the archive when no write holds it.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock, TryLockError, Weak};
use std::time::{Duration, Instant};

const SAVE_EVERY: Duration = Duration::from_secs(10);
/// A segment this big is sealed and the next pipelines go to a new one.
const SEGMENT_MAX: u64 = 8 << 20;
/// A write waits this many times its last write's length: writing takes at most 1/5 of the time.
const SAVE_SHARE: u32 = 4;

/// How long the writing thread waits after a write that took `took`.
fn next_save_wait(took: Duration) -> Duration {
    SAVE_EVERY.max(took * SAVE_SHARE)
}

/// A pipeline compiled and waiting to be added to the archive (a copy of its descriptor).
enum Pending {
    Render(Retained<MTLRenderPipelineDescriptor>),
    Mesh(Retained<MTLMeshRenderPipelineDescriptor>),
    Compute(Retained<MTLComputePipelineDescriptor>),
}

type Bin = Retained<ProtocolObject<dyn MTLBinaryArchive>>;

/// The archives of one set: `delta` takes the additions; `list` has it and every sealed one.
struct Segments {
    delta: Bin,
    delta_path: std::path::PathBuf,
    list: Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>,
    sealed: Vec<Bin>,
}

pub(crate) struct Archive {
    dev: Dev,
    dir: std::path::PathBuf,
    stem: String,
    added: AtomicU32,
    /// Held for writing to add a pipeline, for reading to look one up or to write the file.
    /// Guess: Apple does not say an archive may be added to while another thread uses it.
    changing: RwLock<Segments>,
    /// Compiled pipelines not yet added: added by whoever next gets `changing` for writing without
    /// waiting, and before each write of the file.
    pending: Mutex<Vec<Pending>>,
}

// SAFETY: Metal's devices and archives may be used from any thread; `changing` orders the adds.
unsafe impl Send for Archive {}
// SAFETY: as above.
unsafe impl Sync for Archive {}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    /// The archive for this GPU, if libraries are kept on disk.
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        Self::open_in(dev, crate::disk::dir()?)
    }

    /// The archive of `dir` for `dev`: the one already open in this process, if any.
    fn open_in(dev: &Dev, dir: &std::path::Path) -> Option<Arc<Archive>> {
        static OPEN: Mutex<Vec<(std::path::PathBuf, u64, Weak<Archive>)>> = Mutex::new(Vec::new());
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let path = dir.join(format!("pipelines-{}.metalarchive", &gpu[..8]));
        let id = dev.registryID();
        let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        open.retain(|(_, _, a)| a.strong_count() > 0);
        if let Some(a) = open.iter().find(|(p, i, _)| *p == path && *i == id).and_then(|(_, _, a)| a.upgrade()) {
            return Some(a);
        }
        let archive = Self::load(dev, path.clone())?;
        open.push((path, id, Arc::downgrade(&archive)));
        Some(archive)
    }

    fn load(dev: &Dev, path: std::path::PathBuf) -> Option<Arc<Archive>> {
        let dir = path.parent()?.to_path_buf();
        let stem = path.file_stem()?.to_string_lossy().into_owned();
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|e| e == "metalarchive")
                    && p.file_stem().is_some_and(|s| {
                        let s = s.to_string_lossy();
                        s == stem || s.starts_with(&format!("{stem}.d"))
                    })
            })
            .collect();
        files.sort();
        let mut sealed = Vec::new();
        for f in files {
            let d = MTLBinaryArchiveDescriptor::new();
            d.setUrl(Some(&url(&f)));
            match dev.newBinaryArchiveWithDescriptor_error(&d) {
                Ok(a) => sealed.push(a),
                Err(_) => {
                    let _ = std::fs::remove_file(&f);
                }
            }
        }
        let delta = dev.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new()).ok()?;
        let mut segments = Segments { delta, delta_path: delta_path(&dir, &stem), list: NSArray::new(), sealed };
        segments.relist();
        let archive = Arc::new(Archive {
            dev: dev.clone(),
            dir,
            stem,
            added: AtomicU32::new(0),
            changing: RwLock::new(segments),
            pending: Mutex::new(Vec::new()),
        });
        let weak = Arc::downgrade(&archive);
        let _ = std::thread::Builder::new().name("pipeline-archive".into()).spawn(move || {
            let mut wait = SAVE_EVERY;
            loop {
                std::thread::sleep(wait);
                let Some(a) = weak.upgrade() else { return };
                wait = next_save_wait(a.save());
            }
        });
        Some(archive)
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Segments> {
        self.changing.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues a compiled pipeline for the archive, and adds the queue now unless that would wait.
    fn add(&self, p: Pending) {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).push(p);
        self.add_pending(false);
    }

    /// Adds the queued pipelines, counting those Metal took; if `wait` is false, only when
    /// nothing holds `changing` (a write of the file holds it for seconds).
    fn add_pending(&self, wait: bool) {
        let changing = if wait {
            self.changing.write().unwrap_or_else(|e| e.into_inner())
        } else {
            match self.changing.try_write() {
                Ok(g) => g,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            }
        };
        loop {
            let Some(p) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).pop() else { return };
            let started = Instant::now();
            let archive = &changing.delta;
            let (what, added) = match &p {
                Pending::Render(d) => {
                    ("render pipeline added to the archive", archive.addRenderPipelineFunctionsWithDescriptor_error(d))
                }
                Pending::Mesh(d) => {
                    ("mesh pipeline added to the archive", archive.addMeshRenderPipelineFunctionsWithDescriptor_error(d))
                }
                Pending::Compute(d) => (
                    "compute pipeline added to the archive",
                    archive.addComputePipelineFunctionsWithDescriptor_error(d),
                ),
            };
            if added.is_ok() {
                self.added.fetch_add(1, Ordering::Relaxed);
            }
            note(started, what);
        }
    }

    /// The pipeline of `d`: from the archive, else compiled and added.
    pub(crate) fn render(
        &self,
        dev: &Dev,
        d: &MTLRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let started = Instant::now();
        let reading = self.read();
        d.setBinaryArchives(Some(&reading.list));
        if let Ok(p) = dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        ) {
            note(started, "render pipeline from the archive");
            return Ok(p);
        }
        drop(reading);
        // No archive to look in this time: the miss is known, and the compile would read the
        // archive without holding `changing`.
        d.setBinaryArchives(None);
        let p = compile_render(dev, d, crash_key)?;
        self.add(Pending::Render(objc2_foundation::NSCopying::copy(d)));
        Ok(p)
    }

    /// As [`Self::render`], for a mesh pipeline. Without this each run compiled every mesh pipeline
    /// again on the frame that first draws with it: seconds each at the first frame of the world.
    pub(crate) fn mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
        let started = Instant::now();
        if let Some(p) = self.archived_mesh(dev, d) {
            note(started, "mesh pipeline from the archive");
            return Ok(p);
        }
        d.setBinaryArchives(None);
        let p = compile_mesh(dev, d, crash_key)?;
        self.add(Pending::Mesh(objc2_foundation::NSCopying::copy(d)));
        Ok(p)
    }

    fn archived_mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor) -> Option<RenderPso> {
        let reading = self.read();
        d.setBinaryArchives(Some(&reading.list));
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .ok()
    }

    /// As [`Self::render`], for a compute function.
    pub(crate) fn compute(
        &self,
        dev: &Dev,
        d: &MTLComputePipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let started = Instant::now();
        let reading = self.read();
        d.setBinaryArchives(Some(&reading.list));
        if let Ok(p) = dev.newComputePipelineStateWithDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        ) {
            note(started, "compute pipeline from the archive");
            return Ok(p);
        }
        drop(reading);
        d.setBinaryArchives(None);
        let p = compile_compute(dev, d, crash_key)?;
        self.add(Pending::Compute(objc2_foundation::NSCopying::copy(d)));
        Ok(p)
    }

    /// Writes the newest segment back (to a temporary name, then renamed) if pipelines were added,
    /// after adding the queued ones; seals it when it is big. How long the write took (zero
    /// without one).
    pub(crate) fn save(&self) -> Duration {
        // One writer at a time: the temporary name is the process's.
        static WRITING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
        self.add_pending(true);
        if self.added.swap(0, Ordering::Relaxed) == 0 {
            return Duration::ZERO;
        }
        let started = Instant::now();
        let len = {
            let reading = self.read();
            let path = &reading.delta_path;
            let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
            let r = reading.delta.serializeToURL_error(&url(&tmp));
            if let Err(e) = &r {
                eprintln!("metal: pipeline archive not written: {}", e.localizedDescription());
            }
            if r.is_err() || std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
            std::fs::metadata(path).map_or(0, |m| m.len())
        };
        if len > SEGMENT_MAX {
            self.seal();
        }
        note(started, "pipeline archive written");
        started.elapsed()
    }

    /// The newest segment is final: the next additions go to a new one.
    fn seal(&self) {
        let Ok(new) = self.dev.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new()) else { return };
        let mut s = self.changing.write().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::replace(&mut s.delta, new);
        s.sealed.push(old);
        s.delta_path = delta_path(&self.dir, &self.stem);
        s.relist();
    }
}

impl Segments {
    fn relist(&mut self) {
        let all: Vec<Bin> = std::iter::once(self.delta.clone()).chain(self.sealed.iter().cloned()).collect();
        self.list = NSArray::from_retained_slice(&all);
    }
}

fn delta_path(dir: &std::path::Path, stem: &str) -> std::path::PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    dir.join(format!("{stem}.d{secs}-{}-{}.metalarchive", std::process::id(), N.fetch_add(1, Ordering::Relaxed)))
}

impl Drop for Archive {
    fn drop(&mut self) {
        let _ = self.save();
    }
}

/// How long a render pipeline may compile before it is refused for this run. Metal's compiler
/// service crashes on some pipelines, and Metal retries before it reports the crash: about 30 s a
/// pipeline on macOS 15 (0.7 s on macOS 27), on the frame. A normal compile takes well under this.
/// shortcut: a pipeline that compiles slower than this is refused for the run, and the compile it
/// finishes is dropped (not archived); keep it in the archive if a real one ever needs longer.
/// It was 10 s while the frame's thread waited for it. Compiles now run side by side on the
/// `pipeline-compile` threads, where a cold world frame's took up to 15 s each, and the frame
/// waits for them only inside its own budget (`metal::within`).
const COMPILE_DEADLINE: Duration = Duration::from_secs(60);

type RenderPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputePso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Metal objects handed to the compile thread: Metal's devices, descriptors and pipeline states
/// may be used from any thread.
pub(crate) struct Sendable<T>(pub(crate) T);
// SAFETY: as above; only the compile thread uses them once moved.
unsafe impl<T> Send for Sendable<T> {}

fn compile_with_deadline<P: 'static>(
    what: &str,
    crash_key: &str,
    compile: impl FnOnce() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    let job = move || Sendable(compile());
    let late_key = crash_key.to_owned();
    let started = Instant::now();
    let made = with_deadline(COMPILE_DEADLINE, job, move |r| remember_crash(&r.0, &late_key));
    note(started, what);
    let Some(Sendable(r)) = made else {
        return Err(format!(
            "Metal's compiler took over {} s (refused for this run; a crash is remembered when it ends)",
            COMPILE_DEADLINE.as_secs()
        ));
    };
    remember_crash(&r, crash_key);
    r
}

/// Compiles the render pipeline `d` on a thread of its own, waiting at most `COMPILE_DEADLINE`.
/// A compile that ends in a compiler crash, in time or after, is remembered under `crash_key`
/// ([`crate::disk::remember_crash`]), so later runs refuse it at once.
pub(crate) fn compile_render(dev: &Dev, d: &MTLRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("render pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithDescriptor_error(d)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a mesh render pipeline descriptor.
pub(crate) fn compile_mesh(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("mesh pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a compute pipeline descriptor.
pub(crate) fn compile_compute(dev: &Dev, d: &MTLComputePipelineDescriptor, crash_key: &str) -> Result<ComputePso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("compute pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || error.contains("Compiler encountered an internal error")
}

/// Logs slow pipeline work, as `msc` does a slow conversion: the frame's thread waits for it.
fn note(started: Instant, what: &str) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!("metal: {what}: {ms} ms");
    }
}

fn remember_crash<T>(r: &Result<T, String>, key: &str) {
    if let Err(e) = r
        && is_compiler_crash(e)
    {
        crate::disk::remember_crash(key.as_bytes());
    }
}

/// `f`'s result if it comes within `deadline`; else `None`, and `late` gets it when it comes.
fn with_deadline<T: Send + 'static>(
    deadline: Duration,
    f: impl FnOnce() -> T + Send + 'static,
    late: impl FnOnce(T) + Send + 'static,
) -> Option<T> {
    use std::sync::{Arc, Mutex, mpsc};
    let gave_up = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = gave_up.clone();
    std::thread::spawn(move || {
        let r = f();
        let gave_up = flag.lock().unwrap_or_else(|e| e.into_inner());
        if *gave_up {
            late(r);
        } else {
            let _ = tx.send(r);
        }
    });
    match rx.recv_timeout(deadline) {
        Ok(r) => Some(r),
        Err(_) => {
            *gave_up.lock().unwrap_or_else(|e| e.into_inner()) = true;
            // The result may have been sent between the timeout and the flag.
            rx.try_recv().ok()
        }
    }
}

fn url(p: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_result_past_its_deadline_goes_to_the_late_handler() {
        let (tx, rx) = mpsc::channel();
        let quick = with_deadline(Duration::from_secs(5), || 1, |_| panic!("not late"));
        assert_eq!(quick, Some(1));
        let slow = with_deadline(
            Duration::from_millis(10),
            || {
                std::thread::sleep(Duration::from_millis(200));
                2
            },
            move |r| tx.send(r).unwrap(),
        );
        assert_eq!(slow, None);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(2));
    }

    #[test]
    fn recognizes_reported_metal_compiler_failures() {
        assert!(is_compiler_crash("Compiler encountered an internal error"));
        assert!(is_compiler_crash("Compilation failed: Compiler encountered an internal error."));
        assert!(is_compiler_crash(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
        ));
        assert!(!is_compiler_crash("Fragment input mismatching vertex shader output type"));
        assert!(!is_compiler_crash("not enough memory to create pipeline"));
    }

    fn mesh_descriptor(dev: &Dev) -> Retained<MTLMeshRenderPipelineDescriptor> {
        let source = r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Corner { float4 position [[position]]; };
            using Triangle = metal::mesh<Corner, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void test_mesh(Triangle out) {
                out.set_primitive_count(1);
                for (uint i = 0; i < 3; i++) {
                    Corner c;
                    c.position = float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    out.set_vertex(i, c);
                    out.set_index(i, i);
                }
            }
            fragment float4 test_fragment() { return float4(0.0, 1.0, 0.0, 1.0); }
        "#;
        let library = dev.newLibraryWithSource_options_error(&NSString::from_str(source), None).expect("test shaders");
        let d = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: the functions are of the stages they are set as; the descriptor has attachment 0.
        unsafe {
            d.setMeshFunction(library.newFunctionWithName(&NSString::from_str("test_mesh")).as_deref());
            d.setFragmentFunction(library.newFunctionWithName(&NSString::from_str("test_fragment")).as_deref());
            d.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        d
    }

    /// `n` compute descriptors of different kernels (and one whose pipeline Metal refuses: its
    /// kernel calls a function nothing defines).
    fn compute_descriptors(dev: &Dev, n: usize) -> (Vec<Retained<MTLComputePipelineDescriptor>>, Retained<MTLComputePipelineDescriptor>) {
        let mut source = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
        for i in 0..n {
            source += &format!(
                "kernel void k{i}(device uint* b [[buffer(0)]], uint t [[thread_position_in_grid]]) {{ b[t] = t * {i}u + 1u; }}\n"
            );
        }
        source += "[[visible]] extern uint missing(uint);\n";
        source += "kernel void broken(device uint* b [[buffer(0)]], uint t [[thread_position_in_grid]]) { b[t] = missing(t); }\n";
        let library = dev.newLibraryWithSource_options_error(&NSString::from_str(&source), None).expect("test kernels");
        let descriptor = |name: &str| {
            let d = MTLComputePipelineDescriptor::new();
            d.setComputeFunction(library.newFunctionWithName(&NSString::from_str(name)).as_deref());
            d
        };
        ((0..n).map(|i| descriptor(&format!("k{i}"))).collect(), descriptor("broken"))
    }

    fn archived_compute(a: &Archive, dev: &Dev, d: &MTLComputePipelineDescriptor) -> bool {
        d.setBinaryArchives(Some(&a.read().list));
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::FailOnBinaryArchiveMiss, None)
            .is_ok()
    }

    /// A write of the file holds the archive for seconds (6 to 20 s at 721 MB); pipelines compiled
    /// meanwhile, and one that fails, still reach their caller at once, and the write after adds them.
    /// The warm-up's check used to wait for every write in turn (42 minutes, unfinished).
    #[test]
    fn compiles_do_not_wait_for_a_write_of_the_file() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        const N: usize = 6;
        let (ds, broken) = compute_descriptors(&dev, N);
        let writing = a.read();
        let (tx, rx) = mpsc::channel();
        let (a2, dev2) = (Sendable(a.clone()), Sendable(dev.clone()));
        let (ds2, broken2) = (Sendable(ds.clone()), Sendable(broken.clone()));
        std::thread::spawn(move || {
            let (a, dev, ds, broken) = (a2, dev2, ds2, broken2);
            for d in &ds.0 {
                tx.send(a.0.compute(&dev.0, d, "test").is_ok()).unwrap();
            }
            tx.send(a.0.compute(&dev.0, &broken.0, "test-broken").is_ok()).unwrap();
        });
        for i in 0..N {
            let made = rx.recv_timeout(Duration::from_secs(60));
            assert_eq!(made, Ok(true), "pipeline {i} while the file is being written");
        }
        assert_eq!(rx.recv_timeout(Duration::from_secs(60)), Ok(false), "the refused pipeline's error");
        drop(writing);
        a.save();
        assert_eq!(a.pending.lock().unwrap().len(), 0);
        drop(a);
        let b = Archive::open_in(&dev, dir.path()).unwrap();
        for (i, d) in ds.iter().enumerate() {
            assert!(archived_compute(&b, &dev, d), "pipeline {i} in the written file");
        }
    }

    /// A sealed segment is never written again: the next run's pipelines go to a new file, and a
    /// third run finds both.
    #[test]
    fn a_later_run_writes_a_new_file_and_leaves_the_old_one() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let (ds, _) = compute_descriptors(&dev, 4);
        let files = || {
            let mut v: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().map(|e| (e.path(), e.metadata().unwrap().len())).collect();
            v.sort();
            v
        };
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        first.compute(&dev, &ds[0], "t0").unwrap();
        first.save();
        drop(first);
        let before = files();
        assert_eq!(before.len(), 1);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&second, &dev, &ds[0]));
        second.compute(&dev, &ds[1], "t1").unwrap();
        second.save();
        drop(second);
        let after = files();
        assert_eq!(after.len(), 2);
        assert!(after.contains(&before[0]), "the first file is untouched");
        let third = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(archived_compute(&third, &dev, &ds[0]) && archived_compute(&third, &dev, &ds[1]));
        assert!(!archived_compute(&third, &dev, &ds[2]));
    }

    /// A segment over `SEGMENT_MAX` is sealed: the pipelines after it go to another file.
    #[test]
    fn a_big_segment_is_sealed() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let (ds, _) = compute_descriptors(&dev, 2);
        let a = Archive::open_in(&dev, dir.path()).unwrap();
        a.compute(&dev, &ds[0], "t0").unwrap();
        a.save();
        let first = a.read().delta_path.clone();
        a.seal();
        assert_ne!(a.read().delta_path, first);
        assert_eq!(a.read().sealed.len(), 1);
        a.compute(&dev, &ds[1], "t1").unwrap();
        a.save();
        assert!(first.exists() && a.read().delta_path.exists());
        assert!(archived_compute(&a, &dev, &ds[0]) && archived_compute(&a, &dev, &ds[1]));
    }

    /// Every device of a process (the check makes one a thread) shares the archive of a file.
    #[test]
    fn one_archive_per_file_in_a_process() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let (one, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let a = Archive::open_in(&dev, one.path()).unwrap();
        let b = Archive::open_in(&dev, one.path()).unwrap();
        let c = Archive::open_in(&dev, other.path()).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c));
    }

    #[test]
    fn writes_take_at_most_a_fifth_of_the_time() {
        assert_eq!(next_save_wait(Duration::ZERO), SAVE_EVERY);
        assert_eq!(next_save_wait(Duration::from_millis(500)), SAVE_EVERY);
        assert_eq!(next_save_wait(Duration::from_secs(7)), Duration::from_secs(28));
    }

    /// A mesh pipeline is compiled once: a later run finds it in the archive's file.
    #[test]
    fn a_mesh_pipeline_is_kept_in_the_archive() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(first.archived_mesh(&dev, &mesh_descriptor(&dev)).is_none());
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        // Written here, not left to the drop: the writing thread may hold the archive just then.
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(second.archived_mesh(&dev, &mesh_descriptor(&dev)).is_some());
    }

    #[test]
    fn compute_archive_hits_after_flush_across_reloaded_libraries() {
        let Some(m) = crate::metal::Metal::new().ok() else { return };
        let Some(msc) = m.msc().ok() else { return };
        let affine = include_bytes!("../tests/affine.dxil");
        let (_, lib) = msc.convert(affine, None).unwrap();
        let dir = tempfile::tempdir().unwrap();

        let l1 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name1 = l1.functionNames().iter().next().unwrap();
        let f1 = l1.newFunctionWithName(&name1).unwrap();
        let d1 = MTLComputePipelineDescriptor::new();
        d1.setComputeFunction(Some(&f1));

        let a1 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a1.compute(&m.dev, &d1, "affine").unwrap();
        // What the `pipeline-archive` thread does every `SAVE_EVERY`, with no drop (`Title` is in a static).
        a1.save();
        assert_eq!(a1.added.load(Ordering::Relaxed), 0);
        assert!(a1.read().delta_path.exists());

        // Reload the converted metallib from a fresh temporary URL (as a second run does)
        // and verify FailOnBinaryArchiveMiss hits on the reopened archive.
        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        d2.setBinaryArchives(Some(&a2.read().list));
        m.dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &d2,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("reopened archive should hit FailOnBinaryArchiveMiss");
    }
}
