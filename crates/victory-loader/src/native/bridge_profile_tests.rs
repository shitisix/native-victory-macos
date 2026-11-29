//! The host-call profiler through the real bridge (x86-64; under Rosetta on an arm64 Mac): what a
//! stub costs off and on, that both bridges keep their arguments with the profiler's calls in
//! them, and that a host call nested in title code called back from the host is counted apart.

use super::*;
use std::sync::atomic::AtomicUsize;
use victory_platform::mem::{self, Protect};
use std::time::Instant;

extern "C" fn host_noop(a: u64) -> u64 {
    std::hint::black_box(a).wrapping_add(1)
}

extern "C" fn host_six(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    a + 10 * b + 100 * c + 1000 * d + 10_000 * e + 100_000 * f
}

extern "win64" fn host_six_win64(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    host_six(a, b, c, d, e, f)
}

/// Stands for title code: Windows ABI, run with the TEB's GS (so no thread-locals in it).
extern "win64" fn title_noop(a: u64) -> u64 {
    a.wrapping_add(1)
}

/// The stub `title_calls_inner` calls.
static INNER: AtomicUsize = AtomicUsize::new(0);

/// Title code that calls the host back, through a stub.
extern "win64" fn title_calls_inner(a: u64) -> u64 {
    // SAFETY: a bridge stub of `host_spin`, a Windows x64 entry.
    let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(INNER.load(Ordering::Relaxed)) };
    f(a)
}

/// Host work of about `a` microseconds.
extern "C" fn host_spin(a: u64) -> u64 {
    let start = Instant::now();
    while start.elapsed().as_micros() < u128::from(a) {
        std::hint::spin_loop();
    }
    a
}

/// A host call that spins, calls title code that calls the host (spinning as long), and spins.
extern "C" fn host_outer(a: u64) -> u64 {
    host_spin(a);
    // SAFETY: Windows x64 code of ours taking one integer.
    let r = unsafe { call_win64(title_calls_inner as *const () as usize, &[a]) };
    host_spin(a);
    r
}

fn site_of(ctx: usize) -> u32 {
    // SAFETY: odd context words are leaked `Traced` records plus one.
    unsafe { &*((ctx - 1) as *const Traced) }.site()
}

fn delta(snap: &profile::Snapshot, site: u32) -> profile::StatDelta {
    let me = u64::from(victory_platform::thread::current_id());
    snap.threads
        .iter()
        .filter(|t| t.tid == me)
        .flat_map(|t| &t.sites)
        .find(|(i, _)| *i == site & ((1 << 30) - 1))
        .map(|(_, d)| *d)
        .unwrap_or_default()
}

#[test]
fn a_profiled_stub_keeps_its_arguments_counts_its_calls_and_costs_little() {
    const N: u64 = 200_000;
    profile::set_enabled(false);
    let mut block = StubBlock::new(8).unwrap();
    let plain = block.emit(host_noop as *const () as usize, 0, false).unwrap();
    let ctx = traced_import("bench.dll", "host_noop", host_noop as *const () as usize);
    let traced = block.emit(host_noop as *const () as usize, ctx, false).unwrap();
    let six_ctx = traced_import("bench.dll", "host_six", host_six as *const () as usize);
    let six = block.emit(host_six as *const () as usize, six_ctx, false).unwrap();
    let w64_ctx = traced_import("bench.dll", "host_six_win64", host_six_win64 as *const () as usize);
    let six_w64 = block.emit(host_six_win64 as *const () as usize, w64_ctx, true).unwrap();
    block.seal().unwrap();
    let ns = |f: usize| {
        let start = Instant::now();
        for i in 0..N {
            // SAFETY: a stub, or Windows x64 code of ours, taking one integer.
            std::hint::black_box(unsafe { call_win64(f, &[i]) });
        }
        start.elapsed().as_nanos() as f64 / N as f64
    };
    let args = [1, 2, 3, 4, 5, 6];
    // SAFETY: stubs of functions taking six integers.
    let check = || unsafe { (call_win64(six, &args), call_win64(six_w64, &args)) };
    assert_eq!(check(), (654_321, 654_321));
    let direct = ns(title_noop as *const () as usize);
    let off = ns(plain);
    let traced_off = ns(traced);
    profile::set_enabled(true);
    profile::set_every(1);
    let _ = profile::take();
    assert_eq!(check(), (654_321, 654_321));
    let on = ns(traced);
    profile::set_every(16);
    let sampled = ns(traced);
    profile::set_every(1);
    let snap = profile::take();
    profile::set_enabled(false);
    let d = delta(&snap, site_of(ctx));
    assert_eq!((d.calls, d.timed), (2 * N, N + N / 16), "{d:?}");
    assert_eq!(delta(&snap, site_of(six_ctx)).calls, 1);
    assert_eq!(delta(&snap, site_of(w64_ctx)).calls, 1);
    let meta = profile::site(site_of(ctx) & ((1 << 30) - 1));
    assert_eq!((meta.name.as_str(), meta.crossing), ("bench.dll!host_noop", true));
    eprintln!(
        "bridge cost ({}): call_win64 to title code {direct:.0} ns; through a plain stub {off:.0} (the bridge: {:.0}); \
         traced stub, profiler off {traced_off:.0}; profiler on {on:.0} (+{:.0}); on, 1 in 16 timed {sampled:.0} (+{:.0})",
        std::env::consts::ARCH,
        off - direct,
        on - off,
        sampled - off
    );
    // Generous: the machine may be busy. The real numbers are in the line above.
    assert!(on - off < 2_000.0, "{on} {off}");
    // What the profiler measures at its start, for the report's bridge share.
    let crossing = measure_crossing().unwrap();
    eprintln!("measured crossing: {crossing:.0} ns");
    assert!(crossing > 0.0 && crossing < 20_000.0, "{crossing}");
}

#[test]
fn a_host_call_nested_in_a_callback_is_its_own_site() {
    profile::set_enabled(false);
    let mut block = StubBlock::new(4).unwrap();
    let outer_ctx = traced_import("bench.dll", "host_outer", host_outer as *const () as usize);
    let outer = block.emit(host_outer as *const () as usize, outer_ctx, false).unwrap();
    let inner_ctx = traced_import("bench.dll", "host_spin", host_spin as *const () as usize);
    let inner = block.emit(host_spin as *const () as usize, inner_ctx, false).unwrap();
    block.seal().unwrap();
    INNER.store(inner, Ordering::Relaxed);
    profile::set_enabled(true);
    let _ = profile::take();
    // SAFETY: a stub taking one integer.
    assert_eq!(unsafe { call_win64(outer, &[2_000]) }, 2_000);
    let snap = profile::take();
    profile::set_enabled(false);
    let (o, i) = (delta(&snap, site_of(outer_ctx)), delta(&snap, site_of(inner_ctx)));
    assert_eq!((o.calls, i.calls), (1, 1));
    let secs = |t: u64| t as f64 / snap.ticks_per_second;
    // Outer: ~6 ms in all, ~4 of its own; inner: ~2 ms, all its own.
    assert!(secs(o.total_ticks) > 0.0055 && secs(i.total_ticks) > 0.0018, "{o:?} {i:?}");
    assert_eq!(o.self_ticks, o.total_ticks - i.total_ticks);
    assert!(secs(o.self_ticks) > 0.0038 && secs(o.self_ticks) < 0.0060, "{o:?} {i:?}");
}

/// Machine code in an executable page of its own.
fn code_page(code: &[u8]) -> usize {
    let page = mem::page_size();
    // SAFETY: our own page, written then made executable.
    unsafe {
        let p = mem::alloc(None, page, Protect::READ_WRITE).unwrap();
        std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
        mem::protect(p, page, Protect::READ_EXECUTE).unwrap();
        mem::flush_icache(p, page);
        p as usize
    }
}

/// Title-style code around a call of `stub`: keeps rdi, rsi and xmm6 across it (callee-saved in
/// the Windows ABI) and returns their sum, or passes two doubles in xmm0 and xmm1 and returns the
/// double in xmm0 as bits.
fn title_code(stub: usize, doubles: Option<(f64, f64)>) -> usize {
    let mut code: Vec<u8> = vec![0x57, 0x56, 0x48, 0x83, 0xEC, 0x28]; // push rdi; push rsi; sub rsp, 40
    code.extend([0x48, 0xBF, 0x11, 0, 0, 0, 0, 0, 0, 0]); // mov rdi, 0x11
    code.extend([0x48, 0xBE, 0x22, 0, 0, 0, 0, 0, 0, 0]); // mov rsi, 0x22
    code.extend([0xB8, 0x33, 0, 0, 0, 0x66, 0x48, 0x0F, 0x6E, 0xF0]); // mov eax, 0x33; movq xmm6, rax
    if let Some((a, b)) = doubles {
        code.extend([0x48, 0xB8]); // mov rax, a; movq xmm0, rax
        code.extend(a.to_bits().to_le_bytes());
        code.extend([0x66, 0x48, 0x0F, 0x6E, 0xC0]);
        code.extend([0x48, 0xB8]); // mov rax, b; movq xmm1, rax
        code.extend(b.to_bits().to_le_bytes());
        code.extend([0x66, 0x48, 0x0F, 0x6E, 0xC8]);
    }
    code.extend([0x48, 0xB8]); // mov rax, stub; call rax
    code.extend((stub as u64).to_le_bytes());
    code.extend([0xFF, 0xD0]);
    if doubles.is_some() {
        code.extend([0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
    } else {
        // lea rax, [rdi + rsi]; movq rcx, xmm6; add rax, rcx
        code.extend([0x48, 0x8D, 0x04, 0x37, 0x66, 0x48, 0x0F, 0x7E, 0xF1, 0x48, 0x01, 0xC8]);
    }
    code.extend([0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5F, 0xC3]); // add rsp, 40; pop rsi; pop rdi; ret
    code_page(&code)
}

extern "C" fn clobber() -> u64 {
    // SAFETY: clobbers registers the System V ABI lets us.
    unsafe {
        std::arch::asm!("mov rdi, 0x1111", "mov rsi, 0x2222", "pxor xmm6, xmm6", out("rdi") _, out("rsi") _, out("xmm6") _);
    }
    5
}

extern "win64" fn mix(a: f64, b: f64) -> f64 {
    a * 2.0 + b
}

#[test]
fn traced_stubs_keep_the_windows_registers_and_float_arguments() {
    profile::set_enabled(true);
    let mut block = StubBlock::new(2).unwrap();
    let ctx = traced_import("bench.dll", "clobber", clobber as *const () as usize);
    let sysv = block.emit(clobber as *const () as usize, ctx, false).unwrap();
    let wctx = traced_import("bench.dll", "mix", mix as *const () as usize);
    let win64 = block.emit(mix as *const () as usize, wctx, true).unwrap();
    block.seal().unwrap();
    for _ in 0..2 {
        // SAFETY: the code above follows the Windows ABI.
        assert_eq!(unsafe { call_win64(title_code(sysv, None), &[]) }, 0x11 + 0x22 + 0x33);
        // SAFETY: as above.
        let bits = unsafe { call_win64(title_code(win64, Some((1.5, 2.25))), &[]) };
        assert_eq!(f64::from_bits(bits), 5.25);
        profile::set_enabled(false);
    }
}
