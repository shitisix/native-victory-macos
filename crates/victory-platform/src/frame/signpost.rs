//! `os_signpost` intervals, subsystem `victory`, categories `frame`, `encode`, `wait`, `submit`
//! and `gpu` (and each frame as an event in `PointsOfInterest`). Interval ids are made from the
//! thread id and the nesting depth, so no id is generated per span. Off when Instruments is not
//! recording: `os_signpost_enabled` is checked once per frame.

use super::Col;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Category {
    Frame,
    Encode,
    Wait,
    Submit,
    Gpu,
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{Category, Col};
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    unsafe extern "C" {
        fn os_log_create(subsystem: *const c_char, category: *const c_char) -> *mut c_void;
        fn os_signpost_enabled(log: *mut c_void) -> bool;
        fn _os_signpost_emit_with_name_impl(
            dso: *const c_void,
            log: *mut c_void,
            kind: u8,
            id: u64,
            name: *const c_char,
            format: *const c_char,
            buf: *mut u8,
            size: u32,
        );
        static __dso_handle: u8;
    }

    const EVENT: u8 = 0;
    const BEGIN: u8 = 1;
    const END: u8 = 2;

    struct Logs([usize; 6]);

    fn logs() -> &'static Logs {
        static LOGS: OnceLock<Logs> = OnceLock::new();
        LOGS.get_or_init(|| {
            let make = |c: &CStr| {
                // SAFETY: two C strings; the log lives for the process.
                unsafe { os_log_create(c"victory".as_ptr(), c.as_ptr()) as usize }
            };
            Logs([make(c"frame"), make(c"encode"), make(c"wait"), make(c"submit"), make(c"gpu"), make(c"PointsOfInterest")])
        })
    }

    /// Whether Instruments records: read at each frame (a call), used by every span until the next.
    static ON: AtomicBool = AtomicBool::new(false);
    static CHECKED: AtomicU64 = AtomicU64::new(0);

    fn refresh() {
        let l = logs();
        // SAFETY: a log made by `os_log_create`.
        let on = l.0.iter().any(|&log| unsafe { os_signpost_enabled(log as *mut c_void) });
        ON.store(on, Relaxed);
        CHECKED.fetch_add(1, Relaxed);
    }

    #[inline]
    fn on() -> bool {
        if CHECKED.load(Relaxed) == 0 {
            refresh();
        }
        ON.load(Relaxed)
    }

    fn emit(cat: usize, kind: u8, id: u64, name: &'static CStr) {
        let log = logs().0[cat] as *mut c_void;
        let mut buf = [0u8; 2];
        // SAFETY: the name and the empty format are static strings of this image (what the
        // `os_signpost_*` macros pass); an argument-less buffer is two zero bytes.
        unsafe {
            _os_signpost_emit_with_name_impl(
                &raw const __dso_handle as *const c_void,
                log,
                kind,
                id,
                name.as_ptr(),
                c"".as_ptr(),
                buf.as_mut_ptr(),
                2,
            )
        };
    }

    fn name(col: Col) -> &'static CStr {
        match col {
            Col::Encode => c"encode",
            Col::Prep => c"prep",
            Col::Textures => c"textures",
            Col::TexDetile => c"tex_detile",
            Col::TexProbe => c"tex_probe",
            Col::DeviceMirror => c"device_mirror",
            Col::SubmitHost => c"submit_host",
            Col::Indirect => c"indirect",
            Col::Timer => c"timer",
            Col::Pipeline => c"pipeline_compile",
            Col::SubmitCall => c"ExecuteCommandLists",
            Col::PresentCall => c"Present",
            Col::LockWait => c"lock_wait",
            Col::GpuWait => c"title_gpu_wait",
            Col::TitleWait => c"title_event_wait",
            Col::TitleLock => c"title_lock_wait",
            Col::TitleSleep => c"title_sleep",
            Col::HostWait => c"title_host_wait",
            Col::HostIdle => c"host_idle",
            Col::PoolWait => c"pool_wait",
            Col::HeldWait => c"held_wait",
            Col::Drawable => c"drawable_wait",
        }
    }

    fn id(tid: u64, depth: usize) -> u64 {
        (tid << 6 | depth as u64) + 1
    }

    #[inline]
    pub fn begin(col: Col, tid: u64, depth: usize) {
        if on() {
            emit(col.category() as usize, BEGIN, id(tid, depth), name(col));
        }
    }

    #[inline]
    pub fn end(col: Col, tid: u64, depth: usize) {
        if on() {
            emit(col.category() as usize, END, id(tid, depth), name(col));
        }
    }

    /// One frame: the interval since the last mark (category `frame`), and an event in Points
    /// of Interest.
    pub fn frame(_now: u64) {
        static OPEN: AtomicBool = AtomicBool::new(false);
        const FRAME_ID: u64 = 0x5652_4652_414d_4501;
        if OPEN.swap(false, Relaxed) && on() {
            emit(Category::Frame as usize, END, FRAME_ID, c"frame");
        }
        refresh();
        if on() {
            emit(5, EVENT, FRAME_ID + 1, c"present");
            emit(Category::Frame as usize, BEGIN, FRAME_ID, c"frame");
            OPEN.store(true, Relaxed);
        }
    }

    pub fn gpu_begin(serial: u64) {
        if on() {
            emit(Category::Gpu as usize, BEGIN, serial | 1 << 56, c"command_buffer");
        }
    }

    pub fn gpu_end(serial: u64) {
        if on() {
            emit(Category::Gpu as usize, END, serial | 1 << 56, c"command_buffer");
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::Col;
    pub fn begin(_: Col, _: u64, _: usize) {}
    pub fn end(_: Col, _: u64, _: usize) {}
    pub fn frame(_: u64) {}
    pub fn gpu_begin(_: u64) {}
    pub fn gpu_end(_: u64) {}
}

pub(crate) use imp::{begin, end, frame, gpu_begin, gpu_end};
