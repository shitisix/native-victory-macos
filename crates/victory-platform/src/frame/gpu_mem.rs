//! GPU memory as the driver reports it (the `IOAccelerator`'s `PerformanceStatistics`: "Alloc
//! system memory", "In use system memory", "Device Utilization %") and the system's wired memory
//! (`host_statistics64`). halfwave50's slow runs had GBs allocated but no longer in use (wired).

use std::ffi::{c_char, c_void};

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMem {
    pub alloc: u64,
    pub in_use: u64,
    pub utilization: u64,
    pub sys_wired: u64,
}

type CFTypeRef = *const c_void;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(entry: u32, key: CFTypeRef, alloc: CFTypeRef, options: u32) -> CFTypeRef;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(alloc: CFTypeRef, s: *const c_char, encoding: u32) -> CFTypeRef;
    fn CFDictionaryGetValue(d: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetValue(n: CFTypeRef, kind: i64, out: *mut c_void) -> bool;
    fn CFGetTypeID(o: CFTypeRef) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFRelease(o: CFTypeRef);
}

unsafe extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
    fn host_page_size(host: u32, size: *mut usize) -> i32;
}

const UTF8: u32 = 0x0800_0100;
const SINT64: i64 = 4;

struct Keys {
    perf: CFTypeRef,
    alloc: CFTypeRef,
    in_use: CFTypeRef,
    util: CFTypeRef,
    service: u32,
}

// SAFETY: immutable CF strings and an IOKit object, used from one thread at a time.
unsafe impl Send for Keys {}

fn keys() -> &'static std::sync::Mutex<Option<Keys>> {
    static K: std::sync::OnceLock<std::sync::Mutex<Option<Keys>>> = std::sync::OnceLock::new();
    K.get_or_init(|| {
        let s = |t: &std::ffi::CStr| unsafe { CFStringCreateWithCString(std::ptr::null(), t.as_ptr(), UTF8) };
        // SAFETY: plain IOKit lookups; 0 is `kIOMainPortDefault`.
        let service = unsafe { IOServiceGetMatchingService(0, IOServiceMatching(c"IOAccelerator".as_ptr())) };
        std::sync::Mutex::new(Some(Keys {
            perf: s(c"PerformanceStatistics"),
            alloc: s(c"Alloc system memory"),
            in_use: s(c"In use system memory"),
            util: s(c"Device Utilization %"),
            service,
        }))
    })
}

fn number(dict: CFTypeRef, key: CFTypeRef) -> u64 {
    // SAFETY: a dictionary from IOKit and a CF string key.
    unsafe {
        let v = CFDictionaryGetValue(dict, key);
        let mut out = 0i64;
        if !v.is_null() && CFGetTypeID(v) == CFNumberGetTypeID() && CFNumberGetValue(v, SINT64, (&raw mut out).cast()) {
            out.max(0) as u64
        } else {
            0
        }
    }
}

pub fn read() -> GpuMem {
    let mut m = GpuMem::default();
    if let Some(k) = &*keys().lock().unwrap_or_else(|e| e.into_inner())
        && k.service != 0
    {
        // SAFETY: the registry entry found above; the property is released below.
        unsafe {
            let d = IORegistryEntryCreateCFProperty(k.service, k.perf, std::ptr::null(), 0);
            if !d.is_null() {
                if CFGetTypeID(d) == CFDictionaryGetTypeID() {
                    m.alloc = number(d, k.alloc);
                    m.in_use = number(d, k.in_use);
                    m.utilization = number(d, k.util);
                }
                CFRelease(d);
            }
        }
    }
    // `vm_statistics64`: `wire_count` is the fourth natural_t (after free, active, inactive).
    let mut info = [0i32; 64];
    let mut count = 38u32;
    let mut page = 0usize;
    // SAFETY: out-buffers large enough for HOST_VM_INFO64 (flavor 4).
    unsafe {
        let host = mach_host_self();
        if host_statistics64(host, 4, info.as_mut_ptr(), &mut count) == 0 && host_page_size(host, &mut page) == 0 {
            m.sys_wired = info[3] as u32 as u64 * page as u64;
        }
    }
    m
}
