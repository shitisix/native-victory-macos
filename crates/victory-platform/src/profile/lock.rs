//! The host's big locks, timed per call site: how long each acquisition waited to get the lock
//! (a [`Kind::LockWait`] span inside the host call that took it, so that call's own time leaves
//! the wait out) and how long it was held ([`Kind::LockHeld`], beside the nesting).

use super::{Kind, Name, enabled, enter_on, exit, record, register, ticks};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::panic::Location;
use std::sync::{Mutex, MutexGuard, TryLockError};

/// A guard of a lock taken with [`lock_timed`]: the lock's own guard, and when it was got.
pub struct TimedGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    held: u32,
    since: u64,
    /// `VICTORY_PROFILE`: the lock's index plus one (0: not recorded), and when it was got.
    frame: usize,
    frame_since: u64,
}

impl<T> Deref for TimedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> DerefMut for TimedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T> Drop for TimedGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        if self.frame != 0 {
            crate::frame::released(self.frame - 1, self.frame_since);
        }
        if self.held != 0 {
            record(self.held, ticks().saturating_sub(self.since));
        }
    }
}

/// Takes `mutex` (named `name` in the report; a poisoned lock is taken all the same), timing the
/// wait and the hold under the caller's location while the profiler is on. Off, one branch more
/// than `lock()`.
#[track_caller]
#[inline]
pub fn lock_timed<'a, T>(mutex: &'a Mutex<T>, name: &'static str) -> TimedGuard<'a, T> {
    let mut g = if enabled() {
        lock_profiled(mutex, name, Location::caller())
    } else if crate::frame::enabled() {
        lock_frame(mutex, name, Location::caller())
    } else {
        return TimedGuard { guard: mutex.lock().unwrap_or_else(|e| e.into_inner()), held: 0, since: 0, frame: 0, frame_since: 0 };
    };
    if crate::frame::enabled() {
        let i = frame_index(name);
        g.frame_since = crate::frame::held(i, Location::caller());
        g.frame = i + 1;
    }
    g
}

/// The frame profiler's index of a lock name, cached per thread.
fn frame_index(name: &'static str) -> usize {
    thread_local! {
        static NEAR: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    }
    let key = name.as_ptr() as usize;
    if let Ok(Some(i)) = NEAR.try_with(|n| n.borrow().iter().find(|e| e.0 == key).map(|e| e.1)) {
        return i;
    }
    let i = crate::frame::lock_index(name);
    let _ = NEAR.try_with(|n| n.borrow_mut().push((key, i)));
    i
}

/// `VICTORY_PROFILE` alone: only a wait is timed.
#[inline(never)]
fn lock_frame<'a, T>(mutex: &'a Mutex<T>, name: &'static str, _at: &'static Location<'static>) -> TimedGuard<'a, T> {
    let guard = match mutex.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let _w = crate::frame::Span::lock_wait(frame_index(name));
            mutex.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    TimedGuard { guard, held: 0, since: 0, frame: 0, frame_since: 0 }
}

#[inline(never)]
fn lock_profiled<'a, T>(mutex: &'a Mutex<T>, name: &'static str, at: &'static Location<'static>) -> TimedGuard<'a, T> {
    let (wait, held) = sites(name, at);
    let guard = match mutex.try_lock() {
        Ok(g) => {
            // Free: an acquisition that did not wait.
            record(wait, 0);
            g
        }
        Err(TryLockError::Poisoned(e)) => {
            record(wait, 0);
            e.into_inner()
        }
        Err(TryLockError::WouldBlock) => {
            let token = enter_on(wait);
            let _w = crate::frame::enabled().then(|| crate::frame::Span::lock_wait(frame_index(name)));
            let g = mutex.lock().unwrap_or_else(|e| e.into_inner());
            exit(token);
            g
        }
    };
    TimedGuard { guard, held, since: ticks(), frame: 0, frame_since: 0 }
}

/// The wait and hold sites of a lock's call site: `TITLE@glue.rs:185`.
fn sites(name: &'static str, at: &'static Location<'static>) -> (u32, u32) {
    thread_local! {
        static NEAR: RefCell<Vec<(usize, usize, u32, u32)>> = const { RefCell::new(Vec::new()) };
    }
    /// (call site, lock name) to its (wait, hold) sites.
    type Sites = HashMap<(usize, usize), (u32, u32)>;
    static ALL: Mutex<Option<Sites>> = Mutex::new(None);
    let key = (std::ptr::from_ref(at) as usize, name.as_ptr() as usize);
    let near = NEAR.try_with(|n| n.borrow().iter().find(|e| (e.0, e.1) == key).map(|e| (e.2, e.3)));
    if let Ok(Some(found)) = near {
        return found;
    }
    let found = *ALL.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(key).or_insert_with(|| {
        let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
        let label = format!("{name}@{file}:{}", at.line());
        (register(Name::Text(label.clone()), Kind::LockWait), register(Name::Text(label), Kind::LockHeld))
    });
    let _ = NEAR.try_with(|n| n.borrow_mut().push((key.0, key.1, found.0, found.1)));
    found
}
