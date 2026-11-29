//! A pool of threads that run the tasks of one call together with the calling thread
//! ([`run`]): the native host prepares and encodes an execution's lists with it
//! (`VICTORY_PARALLEL_LISTS`). The threads are made once and sleep on a condition variable
//! between calls (no spinning). `run` returns when every task has run, so the tasks may borrow
//! the caller's data.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// The work of one [`run`]: tasks are taken by index until none is left.
struct Job {
    task: *const (dyn Fn(usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
    /// Pool threads still running tasks of this job, with the caller's wait for them.
    running: Mutex<usize>,
    finished: Condvar,
}

impl Job {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.tasks {
                return;
            }
            // SAFETY: `run` keeps the task alive until every thread that joined the job is done.
            unsafe { (*self.task)(i) };
        }
    }
}

/// The job threads may join now, and how many more of them may.
struct Board {
    job: *const Job,
    seats: usize,
    generation: u64,
}

// SAFETY: the pointers are only followed while `run` keeps their targets alive.
unsafe impl Send for Board {}

struct Pool {
    board: Mutex<Board>,
    posted: Condvar,
    threads: Mutex<usize>,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool {
        board: Mutex::new(Board { job: std::ptr::null(), seats: 0, generation: 0 }),
        posted: Condvar::new(),
        threads: Mutex::new(0),
    })
}

fn worker(p: &'static Pool) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut b = p.board.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !b.job.is_null() && b.seats > 0 && b.generation != seen {
                    break;
                }
                b = p.posted.wait(b).unwrap_or_else(|e| e.into_inner());
            }
            seen = b.generation;
            b.seats -= 1;
            // SAFETY: the job lives until `run` has taken it off the board (under this lock) and
            // every thread counted in `running` has finished.
            let job = unsafe { &*b.job };
            *job.running.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            job
        };
        job.work();
        let mut r = job.running.lock().unwrap_or_else(|e| e.into_inner());
        *r -= 1;
        if *r == 0 {
            job.finished.notify_all();
        }
    }
}

/// Makes sure the pool has at least `n` threads.
fn grow(n: usize) {
    let p = pool();
    let mut have = p.threads.lock().unwrap_or_else(|e| e.into_inner());
    while *have < n {
        let name = format!("victory lists {}", *have + 1);
        if std::thread::Builder::new().name(name).spawn(move || worker(p)).is_err() {
            break;
        }
        *have += 1;
    }
}

/// Runs `task(0..tasks)` on up to `threads` threads (the caller and `threads - 1` of the pool's)
/// and returns once all have run. One thread, or one task: on the caller alone, in order.
pub fn run(threads: usize, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
    let helpers = threads.min(tasks).saturating_sub(1);
    if helpers == 0 {
        (0..tasks).for_each(task);
        return;
    }
    grow(helpers);
    // SAFETY: only the lifetime is erased; the task is not used after this call returns.
    let task: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(task) };
    let job = Job { task, tasks, next: AtomicUsize::new(0), running: Mutex::new(0), finished: Condvar::new() };
    let p = pool();
    {
        let mut b = p.board.lock().unwrap_or_else(|e| e.into_inner());
        b.job = &job;
        b.seats = helpers;
        b.generation += 1;
    }
    p.posted.notify_all();
    job.work();
    // No thread may join any more; then wait for those that did.
    {
        let mut b = p.board.lock().unwrap_or_else(|e| e.into_inner());
        // (Another caller's job may have taken the board since: it keeps it.)
        if std::ptr::eq(b.job, &job) {
            b.job = std::ptr::null();
            b.seats = 0;
        }
    }
    let mut r = job.running.lock().unwrap_or_else(|e| e.into_inner());
    if *r > 0 {
        let _w = crate::frame::Span::wait(crate::frame::Col::PoolWait, 0);
        while *r > 0 {
            r = job.finished.wait(r).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The machine's performance cores (`hw.perflevel0.physicalcpu`; else every core).
pub fn performance_cores() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let mut n: i32 = 0;
            let mut len = std::mem::size_of::<i32>();
            let name = c"hw.perflevel0.physicalcpu";
            // SAFETY: a valid name and an `i32` out value of the right size.
            unsafe extern "C" {
                fn sysctlbyname(name: *const std::ffi::c_char, old: *mut std::ffi::c_void, oldlen: *mut usize, new: *mut std::ffi::c_void, newlen: usize) -> i32;
            }
            let r = unsafe { sysctlbyname(name.as_ptr(), (&mut n as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
            if r == 0 && n > 0 {
                return n as usize;
            }
        }
        crate::cpu::parallelism().unwrap_or(1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once_whatever_the_threads() {
        for threads in [1, 2, 4, 16] {
            for tasks in [0, 1, 3, 100] {
                let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                run(threads, tasks, &|i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "{threads} threads, {tasks} tasks");
            }
        }
    }

    #[test]
    fn calls_from_two_threads_at_once_both_finish() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    for _ in 0..200 {
                        run(4, 8, &|_| {
                            total.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Ordering::Relaxed), 2 * 200 * 8);
    }
}
