//! Thread-safe stand-ins for `RefCell` and `Cell`, with their method names, for host state that
//! several threads reach at once (the native host's state while an execution's lists are prepared
//! and encoded on several threads, `VICTORY_PARALLEL_LISTS`).
//!
//! [`Shared`] is a mutex. `borrow` and `borrow_mut` both take it: there is no shared read. A
//! second borrow of the same value on the thread that holds it would wait for itself forever (a
//! `RefCell` allowed two `borrow`s at once); it panics instead, naming the type, so the place shows
//! in a test.
//!
//! [`Atom`] is a `Cell` behind a mutex (`get`, `set`, `replace`, `take`, and
//! `update`, which changes the value in one step: a `get` then a `set` would lose another
//! thread's change between them).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// An address unique to the calling thread while it runs (never 0).
fn me() -> usize {
    thread_local!(static ME: u8 = const { 0 });
    ME.with(|m| m as *const u8 as usize)
}

/// A contended borrow's wait, under `VICTORY_PROFILE` (named by the value's type).
#[cold]
fn wait_span<T>() -> crate::frame::Span {
    if !crate::frame::enabled() {
        return crate::frame::Span::none();
    }
    crate::frame::Span::lock_wait(crate::frame::lock_index_of_type(std::any::type_name::<T>()))
}

/// A value behind a mutex, borrowed as a `RefCell` is.
#[derive(Default)]
pub struct Shared<T> {
    value: Mutex<T>,
    /// The thread that holds the lock ([`me`]), or 0.
    owner: AtomicUsize,
}

/// A borrow of a [`Shared`] value: the lock, held until it drops.
pub struct Borrowed<'a, T> {
    guard: Option<MutexGuard<'a, T>>,
    owner: &'a AtomicUsize,
    /// `VICTORY_PROFILE`: the lock's index plus one (0: not recorded), and when it was got.
    frame: usize,
    frame_since: u64,
}

impl<T> Drop for Borrowed<'_, T> {
    fn drop(&mut self) {
        self.owner.store(0, Ordering::Relaxed);
        if self.frame != 0 {
            crate::frame::released(self.frame - 1, self.frame_since);
        }
        self.guard.take();
    }
}

impl<T> std::ops::Deref for Borrowed<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.guard.as_ref().expect("held until dropped")
    }
}

impl<T> std::ops::DerefMut for Borrowed<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().expect("held until dropped")
    }
}

impl<T> Shared<T> {
    pub const fn new(value: T) -> Self {
        Self { value: Mutex::new(value), owner: AtomicUsize::new(0) }
    }

    /// The value, locked. Panics when this thread holds it already.
    #[inline]
    #[track_caller]
    pub fn borrow_mut(&self) -> Borrowed<'_, T> {
        let me = me();
        if self.owner.load(Ordering::Relaxed) == me {
            panic!("Shared<{}> borrowed twice on one thread (it is a mutex: the second borrow would wait for the first forever)", std::any::type_name::<T>());
        }
        let guard = match self.value.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _w = wait_span::<T>();
                self.value.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        self.owner.store(me, Ordering::Relaxed);
        let (frame, frame_since) = if crate::frame::enabled() {
            let i = crate::frame::lock_index_of_type(std::any::type_name::<T>());
            (i + 1, crate::frame::held(i, std::panic::Location::caller()))
        } else {
            (0, 0)
        };
        Borrowed { guard: Some(guard), owner: &self.owner, frame, frame_since }
    }

    /// The same as [`Self::borrow_mut`]: one borrow at a time.
    #[inline]
    #[track_caller]
    pub fn borrow(&self) -> Borrowed<'_, T> {
        self.borrow_mut()
    }

    #[track_caller]
    pub fn replace(&self, value: T) -> T {
        std::mem::replace(&mut *self.borrow_mut(), value)
    }

    #[track_caller]
    pub fn take(&self) -> T
    where
        T: Default,
    {
        std::mem::take(&mut *self.borrow_mut())
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    pub fn into_inner(self) -> T {
        self.value.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.value.try_lock() {
            Ok(v) => f.debug_tuple("Shared").field(&*v).finish(),
            Err(_) => f.write_str("Shared(<borrowed>)"),
        }
    }
}

/// A value many threads read and few write, borrowed as a `RefCell` is: `borrow` is a shared
/// read lock (several at once, also on one thread), `borrow_mut` the write lock. A thread that
/// reads must not write it before its reads are dropped (that would wait forever).
#[derive(Default)]
pub struct SharedRw<T>(std::sync::RwLock<T>);

impl<T> SharedRw<T> {
    pub const fn new(value: T) -> Self {
        Self(std::sync::RwLock::new(value))
    }

    #[inline]
    pub fn borrow(&self) -> std::sync::RwLockReadGuard<'_, T> {
        match self.0.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _w = wait_span::<T>();
                self.0.read().unwrap_or_else(|e| e.into_inner())
            }
        }
    }

    #[inline]
    pub fn borrow_mut(&self) -> std::sync::RwLockWriteGuard<'_, T> {
        match self.0.try_write() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _w = wait_span::<T>();
                self.0.write().unwrap_or_else(|e| e.into_inner())
            }
        }
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.0.get_mut().unwrap_or_else(|e| e.into_inner())
    }
}

/// A map from `usize` keys to values in [`SHARDS`] parts, each behind its own mutex (by key
/// modulo `SHARDS`), a read-write lock each: threads that touch different keys rarely wait for
/// each other, and readers of one key do not. A heap's
/// per-entry bookkeeping, which every thread preparing commands reads and writes entry by entry.
pub struct ShardedMap<V> {
    shards: Box<[SharedRw<std::collections::HashMap<usize, V>>]>,
}

pub const SHARDS: usize = 64;

impl<V> Default for ShardedMap<V> {
    fn default() -> Self {
        Self { shards: (0..SHARDS).map(|_| SharedRw::default()).collect() }
    }
}

impl<V> ShardedMap<V> {
    #[inline]
    fn shard(&self, key: usize) -> &SharedRw<std::collections::HashMap<usize, V>> {
        &self.shards[key % SHARDS]
    }

    #[inline]
    pub fn get(&self, key: usize) -> Option<V>
    where
        V: Clone,
    {
        self.shard(key).borrow().get(&key).cloned()
    }

    #[inline]
    pub fn contains_key(&self, key: usize) -> bool {
        self.shard(key).borrow().contains_key(&key)
    }

    #[inline]
    pub fn insert(&self, key: usize, value: V) -> Option<V> {
        self.shard(key).borrow_mut().insert(key, value)
    }

    #[inline]
    pub fn remove(&self, key: usize) -> Option<V> {
        self.shard(key).borrow_mut().remove(&key)
    }

    pub fn clear(&self) {
        self.shards.iter().for_each(|s| s.borrow_mut().clear());
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.borrow().len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every entry, as a list (shard by shard; no order).
    pub fn entries(&self) -> Vec<(usize, V)>
    where
        V: Clone,
    {
        self.shards.iter().flat_map(|s| s.borrow().iter().map(|(k, v)| (*k, v.clone())).collect::<Vec<_>>()).collect()
    }
}

/// A `u64` used as a `Cell<u64>` is, without a lock (relaxed atomics): epochs and counts read
/// at every heap entry.
#[derive(Default, Debug)]
pub struct Counter(std::sync::atomic::AtomicU64);

impl Counter {
    pub const fn new(value: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(value))
    }

    #[inline]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set(&self, value: u64) {
        self.0.store(value, Ordering::Relaxed);
    }

    #[inline]
    pub fn replace(&self, value: u64) -> u64 {
        self.0.swap(value, Ordering::Relaxed)
    }

    /// Changes the value in one step; the new value.
    #[inline]
    pub fn update(&self, f: impl Fn(u64) -> u64) -> u64 {
        let mut v = self.get();
        loop {
            let n = f(v);
            match self.0.compare_exchange_weak(v, n, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return n,
                Err(now) => v = now,
            }
        }
    }
}

/// A `bool` used as a `Cell<bool>` is, without a lock: flags read at every encoder or entry.
#[derive(Default, Debug)]
pub struct Flag(std::sync::atomic::AtomicBool);

impl Flag {
    pub const fn new(value: bool) -> Self {
        Self(std::sync::atomic::AtomicBool::new(value))
    }

    #[inline]
    pub fn get(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set(&self, value: bool) {
        self.0.store(value, Ordering::Release);
    }

    #[inline]
    pub fn replace(&self, value: bool) -> bool {
        self.0.swap(value, Ordering::AcqRel)
    }
}

/// A `Copy` value behind a mutex, used as a `Cell` is.
#[derive(Default)]
pub struct Atom<T>(Mutex<T>);

impl<T> Atom<T> {
    pub const fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }

    #[inline]
    fn lock(&self) -> MutexGuard<'_, T> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub fn get(&self) -> T
    where
        T: Copy,
    {
        *self.lock()
    }

    #[inline]
    pub fn set(&self, value: T) {
        *self.lock() = value;
    }

    pub fn replace(&self, value: T) -> T {
        std::mem::replace(&mut *self.lock(), value)
    }

    pub fn take(&self) -> T
    where
        T: Default,
    {
        std::mem::take(&mut *self.lock())
    }

    /// Changes the value in one step; the new value.
    #[inline]
    pub fn update(&self, f: impl FnOnce(T) -> T) -> T
    where
        T: Copy,
    {
        let mut v = self.lock();
        *v = f(*v);
        *v
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.0.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    pub fn into_inner(self) -> T {
        self.0.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for Atom<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Atom").field(&self.get()).finish()
    }
}

impl<T: Copy> Clone for Atom<T> {
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_borrow_on_one_thread_panics_instead_of_waiting() {
        let s = Shared::new(1);
        let a = s.borrow();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| *s.borrow()));
        assert!(r.is_err());
        drop(a);
        assert_eq!(*s.borrow(), 1);
    }

    #[test]
    fn borrows_on_two_threads_take_turns() {
        let s = std::sync::Arc::new(Shared::new(0u64));
        let a = Atom::new(0u64);
        std::thread::scope(|sc| {
            for _ in 0..4 {
                sc.spawn(|| {
                    for _ in 0..10_000 {
                        *s.borrow_mut() += 1;
                        a.update(|v| v + 1);
                    }
                });
            }
        });
        assert_eq!(*s.borrow(), 40_000);
        assert_eq!(a.get(), 40_000);
    }
}
