use super::*;
use std::sync::MutexGuard;
use std::time::{Duration, Instant};

/// The switch, the sampling rate and the reader's baseline are the process's: one test at a time.
static TURN: Mutex<()> = Mutex::new(());

fn turn(on: bool, every: u32) -> MutexGuard<'static, ()> {
    let g = TURN.lock().unwrap_or_else(|e| e.into_inner());
    set_enabled(on);
    set_every(every);
    let _ = take();
    g
}

/// The fake clock of this thread (`None`: the real one).
fn at(t: Option<u64>) {
    FAKE_CLOCK.with(|c| c.set(t));
}

fn site_named(name: &str, kind: Kind) -> u32 {
    register(Name::Text(name.into()), kind)
}

fn stat(snap: &Snapshot, tid: u64, site: u32) -> StatDelta {
    snap.threads
        .iter()
        .filter(|t| t.tid == tid)
        .flat_map(|t| t.sites.iter())
        .find(|(i, _)| *i == site & INDEX_MASK)
        .map(|(_, d)| *d)
        .unwrap_or_default()
}

#[test]
fn nested_calls_split_own_time_from_total() {
    let _t = turn(true, 1);
    let (a, b) = (site_named("outer", Kind::Work), site_named("inner", Kind::Work));
    at(Some(100));
    let ta = enter(a);
    at(Some(300));
    let tb = enter(b);
    at(Some(600));
    exit(tb);
    at(Some(700));
    exit(ta);
    at(None);
    let snap = take();
    let me = thread_id();
    assert_eq!(stat(&snap, me, a), StatDelta { calls: 1, timed: 1, self_ticks: 300, total_ticks: 600, max_ticks: 600 });
    assert_eq!(stat(&snap, me, b), StatDelta { calls: 1, timed: 1, self_ticks: 300, total_ticks: 300, max_ticks: 300 });
    // The next interval starts from these.
    assert_eq!(stat(&take(), me, a), StatDelta::default());
}

#[test]
fn waits_inside_a_call_are_not_its_work() {
    let _t = turn(true, 1);
    let (a, w) = (site_named("present", Kind::Work), site_named("WaitForSingleObject", Kind::Wait));
    static SLEEP: Site = Site::new("fence wait (sleep)", Kind::Wait);
    at(Some(0));
    let ta = enter(a);
    at(Some(100));
    let tw = enter(w);
    at(Some(400));
    exit(tw);
    at(Some(500));
    {
        let _s = Scope::new(&SLEEP);
        at(Some(700));
    }
    at(Some(1000));
    exit(ta);
    at(None);
    let mut snap = take();
    let me = thread_id();
    assert_eq!(stat(&snap, me, a).self_ticks, 1000 - 300 - 200);
    assert_eq!(stat(&snap, me, a).total_ticks, 1000);
    snap.ticks_per_second = 1000.0;
    snap.threads.retain(|t| t.tid == me);
    let input = [ThreadInput { tid: me, name: "title-thread +0x10".into(), cpu_seconds: 0.6, title: true }];
    let r = build(&snap, &site, &input, 1.0, 1.0, 1, 0.0);
    let t = &r.threads[0];
    assert!((t.host_seconds - 0.5).abs() < 1e-9, "{t:?}");
    assert!((t.wait_seconds - 0.5).abs() < 1e-9, "{t:?}");
    assert!((t.outside_seconds() - 0.1).abs() < 1e-9, "{t:?}");
    assert_eq!(t.rows.iter().map(|r| (r.name.as_str(), r.kind)).collect::<Vec<_>>(), [
        ("present", Kind::Work),
        ("WaitForSingleObject", Kind::Wait),
        ("fence wait (sleep)", Kind::Wait)
    ]);
}

#[test]
fn each_thread_keeps_its_own_table_and_the_reader_merges_them() {
    let _t = turn(true, 1);
    let c = site_named("ExecuteCommandLists", Kind::Work);
    let run = |n: u64| {
        std::thread::spawn(move || {
            for i in 0..n {
                at(Some(i * 10));
                let t = enter(c);
                at(Some(i * 10 + 4));
                exit(t);
            }
            thread_id()
        })
        .join()
        .unwrap()
    };
    let (one, two) = (run(3), run(5));
    let snap = take();
    assert_eq!(stat(&snap, one, c), StatDelta { calls: 3, timed: 3, self_ticks: 12, total_ticks: 12, max_ticks: 4 });
    assert_eq!(stat(&snap, two, c), StatDelta { calls: 5, timed: 5, self_ticks: 20, total_ticks: 20, max_ticks: 4 });
    // Both threads ended: their tables were read a last time and dropped.
    assert!(take().threads.iter().all(|t| t.tid != one && t.tid != two));
    let mut mine = snap.clone();
    mine.threads.retain(|t| t.tid == one || t.tid == two);
    mine.ticks_per_second = 100.0;
    let input = [
        ThreadInput { tid: one, name: "a".into(), cpu_seconds: 0.5, title: true },
        ThreadInput { tid: two, name: "b".into(), cpu_seconds: 0.9, title: true },
    ];
    let r = build(&mine, &site, &input, 1.0, 1.0, 1, 0.0);
    assert_eq!(r.threads.iter().map(|t| (t.name.as_str(), t.calls)).collect::<Vec<_>>(), [("b", 5), ("a", 3)]);
    assert_eq!(r.calls(), 8);
}

#[test]
fn one_call_in_k_is_timed_and_the_report_scales_it() {
    let _t = turn(true, 4);
    let (s, inner) = (site_named("SetGraphicsRootDescriptorTable", Kind::Work), site_named("nested", Kind::Work));
    for i in 0..8 {
        at(Some(i * 100));
        let t = enter(s);
        at(Some(i * 100 + 10));
        exit(t);
    }
    // A call nested in a timed one is timed whatever its own count says.
    at(Some(0));
    let t = enter(inner);
    exit(t);
    at(Some(1000));
    let outer = enter(s); // call 9: timed
    let t = enter(inner); // call 2 of `inner`: timed, being nested
    at(Some(1003));
    exit(t);
    exit(outer);
    at(None);
    let mut snap = take();
    let me = thread_id();
    let d = stat(&snap, me, s);
    assert_eq!((d.calls, d.timed, d.total_ticks, d.self_ticks), (9, 3, 23, 20));
    assert_eq!(stat(&snap, me, inner).timed, 2);
    snap.ticks_per_second = 1000.0;
    snap.threads.retain(|t| t.tid == me);
    let r = build(&snap, &site, &[], 1.0, 1.0, 4, 0.0);
    let row = r.threads[0].rows.iter().find(|r| r.name == "SetGraphicsRootDescriptorTable").unwrap();
    // 20 ticks over 3 timed calls of 9: 60 ticks, 60 ms.
    assert!((row.self_seconds - 0.060).abs() < 1e-9, "{row:?}");
}

#[test]
fn a_frame_left_by_unwinding_is_dropped_at_its_parents_exit() {
    let _t = turn(true, 1);
    let (a, b) = (site_named("outer call", Kind::Work), site_named("abandoned", Kind::Work));
    at(Some(0));
    let ta = enter(a);
    let tb = enter(b);
    at(Some(50));
    exit(ta);
    exit(tb);
    // The thread goes on at depth 0.
    let tc = enter(a);
    at(Some(60));
    exit(tc);
    at(None);
    let snap = take();
    let me = thread_id();
    assert_eq!(stat(&snap, me, a), StatDelta { calls: 2, timed: 2, self_ticks: 60, total_ticks: 60, max_ticks: 50 });
    assert_eq!(stat(&snap, me, b), StatDelta { calls: 1, timed: 0, self_ticks: 0, total_ticks: 0, max_ticks: 0 });
}

#[test]
fn off_nothing_reads_the_clock_or_makes_a_table() {
    let _t = turn(false, 1);
    static SITE: Site = Site::new("never", Kind::Wait);
    let lock = Mutex::new(5);
    let tid = std::thread::spawn(move || {
        CLOCK_READS.with(|n| n.set(0));
        assert_eq!(enter(7), 0);
        exit(0);
        {
            let _s = Scope::new(&SITE);
            let mut g = lock_timed(&lock, "test lock");
            *g += 1;
            let _section = crate::section!("test.off");
        }
        assert_eq!(CLOCK_READS.with(|n| n.get()), 0);
        thread_id()
    })
    .join()
    .unwrap();
    assert!(TABLES.lock().unwrap().iter().all(|t| t.tid != tid));
    assert!(take().threads.iter().all(|t| t.tid != tid));
}

#[test]
fn a_lock_wait_and_hold_are_timed_per_call_site() {
    let _t = turn(true, 1);
    let lock = Arc::new(Mutex::new(0u32));
    let (tx, rx) = std::sync::mpsc::channel();
    let holder = {
        let lock = lock.clone();
        std::thread::spawn(move || {
            let mut g = lock_timed(&lock, "TEST");
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
            *g += 1;
        })
    };
    rx.recv().unwrap();
    let work = site_named("submit", Kind::Work);
    let t = enter(work);
    {
        let g = lock_timed(&lock, "TEST");
        assert_eq!(*g, 1);
    }
    exit(t);
    holder.join().unwrap();
    let snap = take();
    let me = thread_id();
    let r = build(&snap, &site, &[], 1.0, 1.0, 1, 0.0);
    let mine = r.threads.iter().find(|t| t.tid == me).unwrap();
    let wait = mine.rows.iter().find(|r| r.kind == Kind::LockWait).unwrap();
    assert!(wait.name.starts_with("TEST@tests.rs:"), "{wait:?}");
    assert!(wait.self_seconds > 0.010, "{wait:?}");
    // The wait is not the submission's work.
    let submit = mine.rows.iter().find(|r| r.name == "submit").unwrap();
    assert!(submit.self_seconds < wait.self_seconds / 4.0, "{submit:?} {wait:?}");
    // Two call sites (the holder's, ours), each one acquisition; the holder held it ~30 ms.
    let locks: Vec<_> = r.locks.iter().filter(|l| l.name.starts_with("TEST@")).collect();
    assert_eq!(locks.len(), 2, "{locks:?}");
    let held = locks.iter().find(|l| l.held_seconds > 0.020).expect("the holder's site");
    assert!(held.wait_seconds < 0.005, "{locks:?}");
    assert!(locks.iter().any(|l| l.wait_seconds > 0.010 && l.held_seconds < 0.005), "{locks:?}");
    assert!(locks.iter().all(|l| l.acquisitions == 1), "{locks:?}");
}

#[test]
fn sections_report_self_time_summed_over_threads() {
    let _t = turn(true, 1);
    let call = site_named("gpu::queue::execute_x", Kind::Work);
    // submit.other [0, 1000) holds submit.encode [200, 700), which holds submit.wait [300, 400).
    let run = move || {
        at(Some(0));
        let t = enter(call);
        let other = crate::section!("test.submit.other");
        at(Some(200));
        let encode = crate::section!("test.submit.encode");
        at(Some(300));
        let wait = crate::section!("test.submit.wait", Wait);
        at(Some(400));
        drop(wait);
        at(Some(700));
        drop(encode);
        at(Some(1000));
        drop(other);
        exit(t);
        at(None);
    };
    run();
    std::thread::spawn(run).join().unwrap();
    let mut snap = take();
    snap.ticks_per_second = 1e6;
    let r = build(&snap, &site, &[], 0.5, 1.0, 1, 0.0);
    let lines: Vec<String> = r.log_lines(&Options::default()).into_iter().filter(|l| l.starts_with("profile_section name=test.")).collect();
    // Per second of the half-second interval: 2 x 500 us of own time is 2 ms a second.
    assert_eq!(lines, [
        "profile_section name=test.submit.encode ms=1.60 calls=2 max_us=500.0",
        "profile_section name=test.submit.other ms=2.00 calls=2 max_us=1000.0",
        "profile_section name=test.submit.wait ms=0.40 calls=2 max_us=100.0",
    ]);
    // The host call's own time is what no section took.
    let me = thread_id();
    assert_eq!(stat(&snap, me, call).self_ticks, 0);
    // A section that waits counts as the thread's wait, not its work.
    let mine = r.threads.iter().find(|t| t.tid == me).unwrap();
    assert!((mine.wait_seconds - 100e-6).abs() < 1e-9, "{mine:?}");
}

fn snapshot_for_report() -> (Snapshot, Vec<ThreadInput>) {
    let d = |calls, self_us: u64, total_us: u64, max_us| StatDelta { calls, timed: calls, self_ticks: self_us, total_ticks: total_us, max_ticks: max_us };
    let snap = Snapshot {
        ticks_per_second: 1e6,
        threads: vec![
            ThreadDelta { tid: 7, sites: vec![(1, d(200_000, 310_000, 360_000, 900)), (2, d(30_000, 120_000, 120_000, 40)), (3, d(900, 50_000, 50_000, 2_000)), (4, d(40, 20_000, 20_000, 1_500)), (5, d(40, 140_000, 140_000, 9_000))] },
            ThreadDelta { tid: 9, sites: vec![(4, d(1000, 1_000, 1_000, 10)), (5, d(1000, 300_000, 300_000, 900))] },
            ThreadDelta { tid: 11, sites: vec![(1, d(10, 100, 100, 10))] },
        ],
    };
    let threads = vec![
        ThreadInput { tid: 7, name: "title-thread +0x1a2b30".into(), cpu_seconds: 0.94, title: true },
        ThreadInput { tid: 9, name: "victory native host".into(), cpu_seconds: 0.31, title: false },
        ThreadInput { tid: 11, name: "title-thread +0x1a2b30".into(), cpu_seconds: 0.02, title: true },
    ];
    (snap, threads)
}

fn names(i: u32) -> SiteMeta {
    let (name, kind, crossing) = match i {
        1 => ("d3d12 command list+0x118 gpu::list::draw_indexed", Kind::Work, true),
        2 => ("d3d12 command queue+0x50 gpu::queue::execute", Kind::Work, true),
        3 => ("kernel32.dll!WaitForSingleObject", Kind::Wait, true),
        4 => ("TITLE@glue.rs:64", Kind::LockWait, false),
        _ => ("TITLE@glue.rs:64", Kind::LockHeld, false),
    };
    SiteMeta { name: name.into(), kind, crossing }
}

#[test]
fn the_report_from_synthetic_tables() {
    let (snap, threads) = snapshot_for_report();
    // 100 ns a crossing: 230,900 calls through the bridge are 23 ms of the title thread.
    let r = build(&snap, &names, &threads, 1.0, 42.0, 1, 100.0);
    let lines = r.log_lines(&Options::default());
    assert_eq!(lines, [
        "profile t=42.0 seconds=1.00 every=1 crossing_ns=100 threads=3 calls=230910 host_cores=0.43 bridge_cores=0.02 wait_cores=0.07 title_code_cores=0.51 lock_wait_ms=21.0 lock_held_ms=440.0",
        "profile_thread tid=7 name=title-thread_+0x1a2b30 title=1 cpu_pct=94.0 host_pct=43.0 bridge_pct=2.3 outside_pct=48.7 wait_pct=7.0 calls=230900",
        "profile_fn tid=7 rank=1 kind=work fn=d3d12_command_list+0x118_gpu::list::draw_indexed calls=200000 timed=200000 self_pct=31.0 self_ms=310.00 total_ms=360.00 mean_us=1.80 max_us=900.0",
        "profile_fn tid=7 rank=2 kind=work fn=d3d12_command_queue+0x50_gpu::queue::execute calls=30000 timed=30000 self_pct=12.0 self_ms=120.00 total_ms=120.00 mean_us=4.00 max_us=40.0",
        "profile_fn tid=7 rank=3 kind=wait fn=kernel32.dll!WaitForSingleObject calls=900 timed=900 self_pct=5.0 self_ms=50.00 total_ms=50.00 mean_us=55.56 max_us=2000.0",
        "profile_fn tid=7 rank=4 kind=lock_wait fn=TITLE@glue.rs:64 calls=40 timed=40 self_pct=2.0 self_ms=20.00 total_ms=20.00 mean_us=500.00 max_us=1500.0",
        "profile_thread tid=9 name=victory_native_host title=0 cpu_pct=31.0 host_pct=0.0 bridge_pct=0.0 outside_pct=31.0 wait_pct=0.1 calls=0",
        "profile_fn tid=9 rank=1 kind=lock_wait fn=TITLE@glue.rs:64 calls=1000 timed=1000 self_pct=0.1 self_ms=1.00 total_ms=1.00 mean_us=1.00 max_us=10.0",
        "profile_lock rank=1 site=TITLE@glue.rs:64 acquisitions=1040 wait_ms=21.00 held_ms=440.00 max_wait_us=1500.0 max_held_us=9000.0",
        "profile_section name=lock_wait.TITLE@glue.rs:64 ms=21.00 calls=1040 max_us=1500.0",
        "profile_section name=lock_held.TITLE@glue.rs:64 ms=440.00 calls=1040 max_us=9000.0",
    ]);
    // Keys stay the same from line to line of a kind.
    let keys = |l: &str| l.split(' ').skip(1).map(|kv| kv.split_once('=').expect(kv).0.to_string()).collect::<Vec<_>>();
    assert_eq!(keys(&lines[2]), keys(&lines[5]));
    assert_eq!(
        r.busiest_line().unwrap(),
        "BUSIEST THREAD: 43% HOST (TOP: DRAW_INDEXED 31%  EXECUTE 12%)  2% BRIDGE  49% TITLE  7% WAIT"
    );
    // Without a measured crossing, the line the page asked for.
    assert_eq!(
        build(&snap, &names, &threads, 1.0, 42.0, 1, 0.0).busiest_line().unwrap(),
        "BUSIEST THREAD: 43% HOST (TOP: DRAW_INDEXED 31%  EXECUTE 12%)  51% TITLE  7% WAIT"
    );
    // Bounded: top N per thread.
    let few = r.log_lines(&Options { top: 1, ..Options::default() });
    assert_eq!(few.iter().filter(|l| l.starts_with("profile_fn tid=7")).count(), 1);
    // No interval, no report.
    assert!(build(&snap, &names, &threads, 0.0, 0.0, 1, 0.0).log_lines(&Options::default()).is_empty());
    assert_eq!(build(&Snapshot::default(), &names, &threads, 1.0, 0.0, 1, 0.0).busiest_line(), None);
}

#[test]
fn rust_symbols_demangle() {
    use symbols::demangle;
    assert_eq!(demangle(b"_RNvNtCsbisCI7myJyp_11victory_gpu4list10dispatch_x").as_deref(), Some("victory_gpu::list::dispatch_x"));
    assert_eq!(demangle(b"_RINvNtCs1234_11victory_gpu6object7missingKj1_Kja_E").as_deref(), Some("victory_gpu::object::missing::<1, 10>"));
    assert_eq!(demangle(b"_ZN4core3ptr13drop_in_place17h0123456789abcdefE").as_deref(), Some("core::ptr::drop_in_place"));
    assert_eq!(demangle(b"main"), None);
    assert_eq!(symbols::short("victory_gpu::list::draw"), "gpu::list::draw");
}

#[cfg(target_os = "macos")]
#[inline(never)]
extern "C" fn a_marker_function(x: u64) -> u64 {
    std::hint::black_box(x.wrapping_mul(3))
}

#[cfg(target_os = "macos")]
#[inline(never)]
fn generic_marker<T: Copy + Default>(x: T) -> T {
    std::hint::black_box(x)
}

#[cfg(target_os = "macos")]
#[test]
fn our_own_functions_are_named_from_the_symbol_table() {
    let f = a_marker_function as *const () as usize;
    let name = symbols::name_of(f).unwrap();
    assert!(name.ends_with("profile::tests::a_marker_function"), "{name}");
    // A few bytes in is the same function.
    assert_eq!(symbols::name_of(f + 2).unwrap(), name);
    let g = generic_marker::<u32> as *const () as usize;
    let name = symbols::name_of(g).unwrap();
    assert!(name.contains("generic_marker"), "{name}");
    let _ = (a_marker_function(1), generic_marker(2u32));
}

/// Measures (prints) what the profiler costs per call off and on, and what the clocks cost on
/// this host; checks the off path stays near free. Run natively and as x86-64 (Rosetta):
/// `cargo test -p victory-platform --release profile::tests::cost -- --nocapture`.
#[test]
fn cost_of_a_profiled_call_and_of_the_clocks() {
    let _t = turn(false, 1);
    const N: u64 = 2_000_000;
    let s = site_named("bench", Kind::Work);
    let per = |f: &dyn Fn()| {
        let start = Instant::now();
        for _ in 0..N {
            f();
        }
        start.elapsed().as_nanos() as f64 / N as f64
    };
    let pair = || {
        let t = enter(std::hint::black_box(s));
        exit(t);
    };
    let off = per(&pair);
    set_enabled(true);
    let on = per(&pair);
    set_every(16);
    let sampled = per(&pair);
    set_every(1);
    let lock = Mutex::new(0u64);
    let locked = per(&|| *lock_timed(&lock, "bench lock") += 1);
    set_enabled(false);
    let locked_off = per(&|| *lock_timed(&lock, "bench lock") += 1);
    let plain_lock = per(&|| *lock.lock().unwrap() += 1);
    let tick = per(&|| {
        std::hint::black_box(raw_ticks());
    });
    let instant = per(&|| {
        std::hint::black_box(Instant::now());
    });
    #[cfg(target_os = "macos")]
    let (cputime, mach) = {
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock: u32) -> u64;
            fn mach_absolute_time() -> u64;
        }
        const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
        let n = 200_000;
        let start = Instant::now();
        for _ in 0..n {
            // SAFETY: reads a clock.
            std::hint::black_box(unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) });
        }
        let cputime = start.elapsed().as_nanos() as f64 / n as f64;
        let mach = per(&|| {
            // SAFETY: reads a clock.
            std::hint::black_box(unsafe { mach_absolute_time() });
        });
        (cputime, mach)
    };
    #[cfg(not(target_os = "macos"))]
    let (cputime, mach) = (f64::NAN, f64::NAN);
    let _ = take();
    eprintln!(
        "profile cost ({}): off {off:.1} ns/call, on {on:.1}, on 1-in-16 {sampled:.1}; lock_timed on {locked:.1}, off {locked_off:.1}, plain lock {plain_lock:.1}; \
         clocks: counter {tick:.1} ns, Instant {instant:.1}, mach_absolute_time {mach:.1}, thread CPU time {cputime:.1}",
        std::env::consts::ARCH
    );
    // Off is a load and a branch (the stubs are not traced at all off); generous for Rosetta.
    assert!(off < 15.0, "{off}");
    assert!(on < 2_000.0, "{on}");
}
