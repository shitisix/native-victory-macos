//! What the process uses (macOS): its memory, its CPU time, and its threads with their names and
//! CPU times, read through Mach and `getrusage`. For the host's statistics; each call costs a few
//! system calls (the thread list one or two a thread).

use std::time::Duration;

type KernReturn = i32;
type MachPort = u32;

const KERN_SUCCESS: KernReturn = 0;
const TASK_VM_INFO: i32 = 22;
const THREAD_BASIC_INFO: i32 = 3;
const THREAD_IDENTIFIER_INFO: i32 = 4;
const THREAD_EXTENDED_INFO: i32 = 5;
/// `TH_FLAGS_IDLE`: the thread is an idle thread of the kernel's (never one of ours).
const TH_FLAGS_IDLE: i32 = 2;

/// `time_value_t`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct TimeValue {
    seconds: i32,
    microseconds: i32,
}

/// `thread_basic_info`.
#[repr(C)]
#[derive(Default)]
struct BasicInfo {
    user_time: TimeValue,
    system_time: TimeValue,
    cpu_usage: i32,
    policy: i32,
    run_state: i32,
    flags: i32,
    suspend_count: i32,
    sleep_time: i32,
}

/// `thread_identifier_info`.
#[repr(C)]
#[derive(Default)]
struct IdentifierInfo {
    thread_id: u64,
    thread_handle: u64,
    dispatch_qaddr: u64,
}

/// `thread_extended_info`.
#[repr(C)]
struct ExtendedInfo {
    user_time: u64,
    system_time: u64,
    cpu_usage: i32,
    policy: i32,
    run_state: i32,
    flags: i32,
    sleep_time: i32,
    curpri: i32,
    priority: i32,
    maxpriority: i32,
    name: [u8; 64],
}

unsafe extern "C" {
    static mach_task_self_: MachPort;
    fn task_info(task: MachPort, flavor: i32, info: *mut u64, count: *mut u32) -> KernReturn;
    fn task_threads(task: MachPort, threads: *mut *mut MachPort, count: *mut u32) -> KernReturn;
    fn thread_info(thread: MachPort, flavor: i32, info: *mut i32, count: *mut u32) -> KernReturn;
    fn mach_port_deallocate(task: MachPort, name: MachPort) -> KernReturn;
    fn vm_deallocate(task: MachPort, address: usize, size: usize) -> KernReturn;
    fn getrusage(who: i32, usage: *mut u64) -> i32;
}

fn task() -> MachPort {
    // SAFETY: a process-wide constant set by libSystem at start-up.
    unsafe { mach_task_self_ }
}

/// The process's memory in bytes: (resident size, physical footprint), from `task_vm_info`
/// (`resident_size`, `phys_footprint`: what the system charges the process for, compressed and
/// GPU memory included). Zeros if the call fails.
pub fn memory() -> (u64, u64) {
    // `task_vm_info`: `resident_size` is the u64 at byte 16, `phys_footprint` the one at 144.
    let mut info = [0u64; 64];
    let mut count = 128u32;
    // SAFETY: a buffer of `count` 32-bit words.
    let kr = unsafe { task_info(task(), TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
    if kr == KERN_SUCCESS && count >= 38 { (info[2], info[18]) } else { (0, 0) }
}

/// CPU time the process has used so far, user and system, all its threads (those that ended too).
pub fn cpu_time() -> Duration {
    // `struct rusage` (144 bytes) starts with `ru_utime` and `ru_stime`: two `timeval`s of an
    // i64 of seconds and an i32 of microseconds (padded to 16 bytes).
    let mut usage = [0u64; 18];
    // SAFETY: RUSAGE_SELF (0) into a buffer the size of `struct rusage`.
    if unsafe { getrusage(0, usage.as_mut_ptr()) } != 0 {
        return Duration::ZERO;
    }
    let tv = |i: usize| Duration::from_secs(usage[i]) + Duration::from_micros(u64::from(usage[i + 1] as u32));
    tv(0) + tv(2)
}

/// One thread of the process.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadCpu {
    /// The system-wide thread id (`pthread_threadid_np`; what `thread::current_id` returns).
    pub id: u64,
    /// Its name (`pthread_setname_np`), empty if it has none.
    pub name: String,
    /// CPU time it has used so far, user and system.
    pub cpu: Duration,
}

/// The process's threads now, with their names and CPU times.
pub fn threads() -> Vec<ThreadCpu> {
    let mut list: *mut MachPort = std::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: out-pointers; the kernel allocates the array.
    if unsafe { task_threads(task(), &mut list, &mut count) } != KERN_SUCCESS || list.is_null() {
        return Vec::new();
    }
    // SAFETY: the kernel returned `count` ports at `list`.
    let ports = unsafe { std::slice::from_raw_parts(list, count as usize) };
    let mut out = Vec::with_capacity(ports.len());
    for &port in ports {
        if let Some(t) = thread(port) {
            out.push(t);
        }
        // SAFETY: a send right `task_threads` gave us.
        unsafe { mach_port_deallocate(task(), port) };
    }
    // SAFETY: the array `task_threads` allocated in our address space.
    unsafe { vm_deallocate(task(), list as usize, count as usize * size_of::<MachPort>()) };
    out
}

fn thread(port: MachPort) -> Option<ThreadCpu> {
    let mut basic = BasicInfo::default();
    let mut n = (size_of::<BasicInfo>() / 4) as u32;
    // SAFETY: a structure of `n` 32-bit words for this flavour.
    if unsafe { thread_info(port, THREAD_BASIC_INFO, (&raw mut basic).cast(), &mut n) } != KERN_SUCCESS {
        return None;
    }
    if basic.flags & TH_FLAGS_IDLE != 0 {
        return None;
    }
    let mut ident = IdentifierInfo::default();
    let mut n = (size_of::<IdentifierInfo>() / 4) as u32;
    // SAFETY: as above.
    let id = if unsafe { thread_info(port, THREAD_IDENTIFIER_INFO, (&raw mut ident).cast(), &mut n) } == KERN_SUCCESS {
        ident.thread_id
    } else {
        0
    };
    let mut ext = ExtendedInfo {
        user_time: 0,
        system_time: 0,
        cpu_usage: 0,
        policy: 0,
        run_state: 0,
        flags: 0,
        sleep_time: 0,
        curpri: 0,
        priority: 0,
        maxpriority: 0,
        name: [0; 64],
    };
    let mut n = (size_of::<ExtendedInfo>() / 4) as u32;
    // SAFETY: as above.
    let name = if unsafe { thread_info(port, THREAD_EXTENDED_INFO, (&raw mut ext).cast(), &mut n) } == KERN_SUCCESS {
        let len = ext.name.iter().position(|&b| b == 0).unwrap_or(ext.name.len());
        String::from_utf8_lossy(&ext.name[..len]).into_owned()
    } else {
        String::new()
    };
    let time = |t: TimeValue| Duration::from_secs(t.seconds.max(0) as u64) + Duration::from_micros(t.microseconds.max(0) as u64);
    Some(ThreadCpu { id, name, cpu: time(basic.user_time) + time(basic.system_time) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_is_some_megabytes_and_the_footprint_follows_what_is_touched() {
        let (resident, footprint) = memory();
        assert!(resident > 1 << 19 && resident < 1 << 40, "{resident}");
        assert!(footprint > 1 << 19 && footprint < 1 << 40, "{footprint}");
        let mut block = std::hint::black_box(vec![0u8; 64 << 20]);
        for page in block.chunks_mut(4096) {
            page[0] = 1;
        }
        std::hint::black_box(&mut block);
        let (_, after) = memory();
        assert!(after >= footprint + (48 << 20), "{footprint} then {after}");
        drop(block);
    }

    #[test]
    fn a_busy_thread_is_listed_by_name_with_its_cpu_time() {
        let before = cpu_time();
        let (tx, rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::Builder::new()
            .name("stats-probe busy".into())
            .spawn(move || {
                let start = std::time::Instant::now();
                let mut x = 0u64;
                while start.elapsed() < Duration::from_millis(300) {
                    x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(7));
                }
                tx.send(crate::thread::current_id()).unwrap();
                done_rx.recv().unwrap();
                x
            })
            .unwrap();
        let id = rx.recv().unwrap();
        let all = threads();
        done_tx.send(()).unwrap();
        worker.join().unwrap();
        assert!(all.len() >= 2, "{all:?}");
        let me = all.iter().find(|t| t.name == "stats-probe busy").expect("the busy thread by name");
        assert_eq!(me.id, u64::from(id));
        assert!(me.cpu >= Duration::from_millis(60) && me.cpu < Duration::from_secs(5), "{:?}", me.cpu);
        let used = cpu_time() - before;
        assert!(used >= me.cpu.mul_f64(0.9), "{used:?} after {:?}", me.cpu);
    }
}
