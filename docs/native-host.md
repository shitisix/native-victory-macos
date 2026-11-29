# Native macOS host

This is the design and status of the host that runs VIctory on macOS with no Wine: a macOS process that maps the title's x86-64 PE image itself, binds its imports to `victory-hle`, and runs it. Today the title's code runs as x86-64 under Rosetta in an x86-64 macOS process. The ARM64 static recompiler will plug into the same host interfaces from an arm64 process, and the Metal backend will take over from D3D12 behind `victory-gpu`.

Wine-based work continues on the `test/run-C*` branches. This branch (`native/host-2`) only adds code beside it. On Windows and Wine the loader and runtime behave as before.

## macOS setup and launcher paths

`native-setup.sh` and `run-native.sh` use Cargo's resolved `target_directory`
from `cargo metadata --format-version 1 --no-deps --offline`. This honors
`CARGO_TARGET_DIR` and local/global `build.target-dir` configuration, including
paths with spaces (the setup finding in [#13](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/13)).
Both select `x86_64-apple-darwin/release/victory` within that directory. Use the
same Cargo configuration when building and launching; a one-off build with
`--target-dir` must be matched by configuration or an environment override when
launching. The launcher needs Cargo available and reports configuration errors
rather than falling back to a possibly stale default binary.

Both scripts also find rustup when it is installed but not on PATH yet: in
`$CARGO_HOME/bin` (default `~/.cargo/bin`), where the rustup.rs installer puts
it before a new terminal opens, and in `$HOMEBREW_PREFIX/opt/rustup/bin`, since
Homebrew's rustup formula is keg-only. Setup warns and uses it. The launcher
uses it only when no `cargo` is on PATH, and says so plainly when there is
neither.

Game-free regressions use real Cargo resolution and fixture executables under
stock macOS Bash 3.2: `/bin/bash tools/macos/tests/target-directory.sh`.
Setup prerequisites and its build are stubbed; no game or SDK files are needed.

## Status

| Piece | State |
|-------|-------|
| `victory-platform`: memory (reserve, commit, protect, query, page pools), threads, events, semaphores, wait-on-address | Done, with a Win32 and a macOS backend and the same conformance tests on both |
| Loader and thunks on the Wine path call `victory-platform` for memory | Done (`windows.rs`, `thunks.rs`, `tls.rs`) |
| `victory-loader::native`: map, relocate, protect, bind, TLS, TEB, calling-convention bridge, run | Done, x86-64 Rosetta host |
| `victory-hle::host_posix`: first kernel32 calls on POSIX | 24 functions; `VirtualAlloc` is 64 KiB granular |
| Probe PE end to end under Rosetta | Done |
| Exceptions: signal handler, vectored handlers, SEH over `.pdata`, `RaiseException` | Done (`native::seh`), probe-tested |
| Threads: `DLL_THREAD_ATTACH/DETACH`, `CREATE_SUSPENDED`, `SuspendThread`/`ResumeThread`/`GetThreadContext` (Mach), `WaitForMultipleObjects`, critical sections, SRW locks, condition variables | Done (`host_posix`, `host_posix/sync.rs`) |
| `xmem` physical pages (`XMemAllocatePhysicalPages`, map, scatter, `map_alias`, DirectStorage writes) on `PagePool`, `modules::xmem_physical` | Done on both hosts: one pool per allocation, one Mach memory entry on macOS; Wine keeps one view per run of consecutive pages. |
| The rest of `xmem` (`XMemVirtualAlloc`, `XMemVirtualQuery`, `XMemAlloc` and the hooks, working-set statistics, transfers), `modules::xmem_posix` | Done on macOS, on `mem::reserve_in` / `next_region` / `footprint`; served from the registry. Hooks are found by reading the mapped title's export table |
| DirectStorage (`modules::dstorage`) | Done on macOS: the scheduler and completion rules are unchanged; file reads are `pread` on its worker threads, destinations go through `write_physical` and `page_window`. Paths go through `host_posix::files::translate`, so virtual drives (`G:`, `T:`) work |
| Files: `CreateFile`, `ReadFile`, `WriteFile`, `SetFilePointer(Ex)`, `GetFileSize(Ex)`, `FindFirstFile`, attributes, virtual drives | Done (`host_posix/files.rs`) |
| Game-save recovery (`modules::xgamesave`) | Recovery selects the newest version with a readable manifest and a regular file for every listed blob. Older versions are removed only after that check. |
| Title-shipped DLLs (`native::dll`): msvcp140, vcruntime140, Bink, libHttpClient, ... | Done: mapped beside the exe in dependency order (a DLL is wanted unless our runtime serves its name, so the C++ runtime comes from the title's folder), relocated, own static TLS, bound through the same resolver (hle, then `host_posix`, then the other title DLLs' exports), `.pdata` added to the exception dispatcher, `DllMain` and TLS callbacks run in dependency order on the main title thread before the exe's own, `DLL_THREAD_ATTACH/DETACH` delivered (`DisableThreadLibraryCalls` honoured), `LoadLibrary`/`GetModuleHandle`/`GetProcAddress`/`GetModuleFileName` see them. Static imports and `GetProcAddress` follow the same export forwarders. Title targets keep their mapped addresses, host and HLE functions use title-callable bridges, and cycles or missing targets fail lookup. Late `LoadLibrary` maps, binds and starts a DLL on the calling thread. `--list-imports` binds them too and runs none of their code. A title DLL that stubbed imports come from but that is not in the folder is named on a `missing dll` line, with a warning to point victory at the whole game folder; `MicrosoftGame.config` is found whatever its case, and a warning says when it is absent (the title ID is then 00000000). Both explained tester report #104 |
| kernel32 and friends beyond the first slice (`host_posix/system.rs`) | Time and time zones, strings and locales, system information, mutexes, waitable timers, the thread pool, FLS, SLists, `InitOnce`, registry/ETW/COM/crypt32/bcrypt/user32 message stubs, `Get`/`SetEnvironmentVariable` over the process environment (names ignore case; the C runtime's `getenv` reads the same one, where Windows' CRT keeps a copy). The C runtime (`api-ms-win-crt-*`) is separate |
| `GetModuleHandle`/`LoadLibrary`/`GetProcAddress` on system DLLs (`kernel32.dll`, `api-ms-win-core-*`, `ucrtbase.dll`, ...) | Done (`host_posix/fake_dll.rs`): one stable handle per normalised name, a 64 KiB read-only region holding a minimal PE header (no sections, no exports) so header reads do not crash; `GetProcAddress` (name or ordinal) resolves through the binder's resolver and returns a cached bridge stub (`bridge::stub_for`), NULL with `ERROR_PROC_NOT_FOUND` otherwise; `GetModuleFileName` gives `C:\Windows\System32\<name>`; `FreeLibrary` succeeds |
| Universal C runtime (`api-ms-win-crt-*`, `ucrtbase.dll`) | Done (`host_posix/ucrt.rs`): about 700 exports, see below |
| Winsock (`host_posix/winsock.rs`) | Done: reference-counted startup/cleanup (final cleanup invalidates all handles and releases sockets once in-flight calls finish), sockets (a `SOCKET` is a handle of ours), connect/bind/listen/accept, send/recv/sendto/recvfrom (a truncated UDP receive copies the prefix, fills the requested sender address and reports `WSAEMSGSIZE`), `select`, `WSAPoll`, `ioctlsocket` (`FIONBIO`, `FIONREAD`), socket options with Windows constants mapped (`SO_LINGER`, timeouts, `TCP_KEEPALIVE`, ...), `getaddrinfo`/`getnameinfo`/`gethostbyname` with Windows layouts, `inet_*`, byte order, `WSAGetLastError` is `GetLastError` with `WSAE*` codes from `errno`. Imports by name and by ordinal (`#n`, Wine's `ws2_32.spec`). Same policy as `modules::net`: loopback only, `localhost` and IP literals only, wildcard binds narrowed. No overlapped I/O |
| WinHTTP (`host_posix/winhttp.rs`) | Done, offline: handles, options, timeouts, headers, status callbacks (`HANDLE_CLOSING` is delivered on close), `WinHttpCrackUrl`; `WinHttpSendRequest` fails with `ERROR_WINHTTP_CANNOT_CONNECT` and the calls that need a sent request fail with `ERROR_WINHTTP_INCORRECT_HANDLE_STATE`. Nothing leaves the machine |
| Media Foundation (`host_posix/mf.rs`) | `MFStartup`/`MFShutdown`/`MFGetSystemTime` work; `MFCreateAttributes`, `MFCreateMediaType`, `MFCreateSourceResolver` and the source readers fail with `MF_E_UNSUPPORTED_BYTESTREAM_TYPE` and a null object, so a title skips its video paths. No COM objects; AVFoundation is the way to a real reader |
| Audio decoder (`xapu.dll`, `modules::apu`) | Done on macOS: the same module as on Windows, its result event is a `host_posix` event handle |
| Spatial audio (`host_posix/wasapi/spatial.rs`, over `wasapi.rs`) | `ISpatialAudioClient` on the default render device: the title's objects are mixed to stereo in 10 ms passes into the queue the CoreAudio `AudioQueue` plays. The title's event is set by a clock of the stream's own (`Shared::tick`): a period apart, half a period apart while fewer than three periods are queued, and not at all while five are. The device does not set it: CoreAudio takes frames in cycles of its own (512 frames at 48 kHz on the Mac measured), so it asks for 10 ms buffers 10.7 ms apart with two back to back every 160 ms, and one event for those two left a period of silence. Panning is by azimuth only. |
| XAudio2 (`host_posix/xaudio2.rs`, `mixer.rs`, `coreaudio.rs`) | `XAudio2Create` (ordinal 1) returns a bridged `extern "win64"` `IXAudio2`. The bridge follows the Windows SDK’s one-byte packing. On x64, a 44-byte source buffer carries its callback context at byte 36, and a 20-byte voice state returns the sample count at byte 12. PCM and float source voices support buffer queues, loops, volume, channel volumes, output matrices and frequency ratios. The float mixer runs roughly 10 ms passes on the CoreAudio `AudioQueue` thread or the silent clock. Each pass calls registered engine start callbacks in order, source voice start callbacks with the byte shortfall, then voice and engine end callbacks after mixing. `StopEngine` pauses passes and `StartEngine` resumes them. Buffer, loop and stream notices still use the callback worker. A runtime queue enqueue failure raises `OnCriticalError`. `OnVoiceError` awaits a decoder that can fail during mixing. Effects, filters, full submix mixing and ADPCM/XMA/xWMA sources remain future work. |
| Graphics objects and window on macOS | Done (`victory-gpu` native host on Metal, see `docs/metal-backend.md`): every object `D3D12XboxCreateDevice` and its methods hand out passes `object::answer`, which gives it a bridged method table (`object::set_bridge`, set by `apps/victory/src/native_run.rs` from `victory_loader::native`; the table's length sits just before its first slot, `ClearDepthStencilView` is `extern "win64"` for its float). Slots nobody wrote log once and answer `E_NOTIMPL`. The runtime's physical-memory observer forwards to `native::pool_observer()`, fence events to `posix::set_event`. `victory run --execute` opens an `NSWindow` (1920x1080, "VIctory") over the host's `CAMetalLayer` on the main thread (`apps/victory/src/window.rs`, AppKit through `objc2::msg_send!`, a hand-driven event loop) while the title runs on its own threads; closing it exits the process. `--headless` presents into an offscreen layer instead |
| Remaining Win32 call sites in `victory-hle` and `victory-gpu` moved to the seam | Not started |

Run the tests with:

```sh
rustup target add x86_64-apple-darwin                 # once
cargo test -p victory-platform                        # arm64 host: memory, threads, sync
cargo test -p victory-platform -p victory-loader -p victory-hle --target x86_64-apple-darwin   # Rosetta host: adds the probe PE
WINE=... tools/macos/test-wine.sh -p victory-platform # the same conformance tests on the Win32 backend
```

`crates/victory-hle/tests/native_probe.rs` builds `tests/fixtures/native-probe/probe.c` with `tools/macos/build-native-probe.sh` (the gnullvm clang and lld, no CRT), maps it, binds it, runs it, and checks 16 things the probe reports in its exit code. The probe also imports a second fixture, `probe_dll.c` (built beside it as `victory-probe-dll.dll`): the test maps it with `native::dll`, and `probe_dll` checks its `DllMain` and TLS callback order, per-thread static TLS, thread notices, an exception raised in the DLL unwinding through its `__finally` to a handler in the exe (and from the exe to a handler in the DLL), and `GetModuleHandle`/`GetProcAddress` by name. The C++ runtime is not ours to build, so the throw is a Windows exception through `__C_specific_handler`, not `_CxxThrowException` through `__CxxFrameHandler`.

The native probe's waits check must run as `x86_64-apple-darwin` (under Rosetta
on Apple Silicon); the arm64 binary only runs its two image-mapping tests.
Its critical-section try check holds the lock on the calling thread until the
competing thread finishes, rather than assuming it runs within an 80 ms sleep,
then requires a successful try after release.
Under contention, an SRW acquisition CAS can fail and then observe the previous
owner's release. The POSIX host retries acquisition if that observed state is
available to the caller; sleeping on an unlocked word can strand a waiter with
no owner left to wake it. `srw_does_not_sleep_on_an_available_lock_after_a_failed_try`
exercises those states directly, with a bounded failure guard and worker cleanup.
This preserves Windows' [shared-reader/exclusive-writer ownership semantics](https://learn.microsoft.com/en-us/windows/win32/sync/slim-reader-writer--srw--locks);
it does not add a fairness guarantee.

Thread-pool timer workers wake when a deadline is replaced, disarmed, or closed.
`WaitForThreadpoolTimerCallbacks` waits for queued and running callbacks. Its
cancel flag drops queued callbacks and leaves future deadlines armed.

## Function pointers we hand to title code, and title pointers we call

Title code runs with GS = its TEB, ours with GS = the host's TSD, and the two ABIs differ, so every pointer crossing needs a bridge.

* **Objects and method tables.** When an HLE object (first word = method table) is first handed to the title, `victory-hle::title::expose` calls `native::expose_object`, which replaces the table word, in place, with a bridged copy: each slot is a bridge stub for the host function in it (`extern "win64"` ones keep their ABI), null slots stay null, and 64 extra slots answer `E_NOTIMPL` and log the area and slot. A title that calls a slot past the end of one of our tables would otherwise read whatever follows the static (often zero: a jump to address 0). Copies are cached per table address. `this` is unchanged: the title gets the object's own address, so methods find their state as before. The price is that Rust must not call an exposed object through its table word (nothing does outside tests, and `expose` does nothing until an image is mapped, so unit tests are unaffected). Applied to `xgameruntime::Object` (`QueryApiImpl`, DirectStorage objects), GameInput hub, devices and readings, XG texture computers and the ACP. `victory-gpu`'s D3D12 objects exist only on the Windows host path today; the Metal backend must expose its objects the same way.
* **Title callbacks.** `victory-hle::title::call(f, args)` calls a callback pointer: through `call_win64` (GS = TEB) when `f` is in a mapped title image, directly when it is one of ours (tests and internal completions pass Rust functions). Used for XTaskQueue and XAsync callbacks, providers and completion routines, monitors, GameInput device callbacks, game-save enumeration callbacks, `XMemAlloc` hooks and the unhandled-exception filter. Thread-pool, `InitOnce`, atexit, qsort, thread procs, TLS callbacks, SEH handlers already used `call_win64`.

## Which Win32 APIs the loader and HLE depend on

Counts are call sites (a call site can be a test). The macOS column is what the native host uses or will use.

### Memory

| Win32 | Where | macOS |
|-------|-------|-------|
| `VirtualAlloc`, `VirtualFree`, `VirtualProtect`, `VirtualQuery(Ex)` | `victory-loader` (`crash.rs` 18, `masked.rs` 12, `tls.rs`), `victory-hle` `xmem.rs` (31), `dstorage.rs`; `victory-gpu` (`watch.rs` 59, `texture.rs` 14, `host.rs` 13, `shadow.rs` 7, `memory.rs`, `list.rs`, `copystat.rs`, `draw.rs`) | `mach_vm_allocate` (reserve), `mach_vm_protect` (commit and protect), `mach_vm_deallocate`, `mach_vm_region` (query) |
| `VirtualAlloc2` with `MEM_RESERVE_PLACEHOLDER`, `MapViewOfFile3`, `UnmapViewOfFile2`, `CreateFileMappingW` (`SEC_RESERVE`) | `xmem.rs`: `XMemAllocatePhysicalPages`, `XMemMapPhysicalPages` and scatter, `XMemVirtualAlloc` | One Mach memory entry per physical-page pool (`mach_make_memory_entry_64`), mapped with `mach_vm_map` at fixed addresses (`VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) |
| `MEM_WRITE_WATCH`, `GetWriteWatch`, guard-page tracking with a vectored handler | `victory-gpu/src/watch.rs` | Not needed once the GPU reads title memory directly (zero-copy). Dirty tracking, if wanted, is `mach_vm_protect` plus a Mach exception handler |
| `FlushInstructionCache` | loader patches | no-op on x86-64; `sys_icache_invalidate` on arm64 |
| `LoadLibraryExW(path)` of the prepared image | `windows.rs` | not used: `native::image` maps the PE itself |

Why the Wine path is slow here: one 64 KiB view per page (`MapViewOfFile3`) makes every `VirtualProtect` cost a wineserver round trip. The platform page pool avoids it, since one pool is one VM object and a protect over a range of mappings is one call (tested in `one_protect_call_covers_many_mappings_of_a_pool`).

### Threads and synchronisation

| Win32 | Where | macOS |
|-------|-------|-------|
| `CreateThread`, `GetCurrentThreadId`, `SuspendThread`, `ResumeThread`, `GetThreadContext`, `SetThreadPriority`, `NtQueryInformationThread`, `Sleep`, `SwitchToThread` | loader (`threads.rs`, `stacks.rs`, `crash.rs`), HLE (`kernel.rs`, `apu.rs`, `audio`, `lifecycle.rs`), GPU (`queue.rs`) | pthreads (through `std::thread` for stack size and name), `pthread_threadid_np`, `thread_suspend` and `thread_get_state` on the Mach thread port for suspend and context, `pthread_setschedparam` |
| `CreateEventW`, `SetEvent`, `ResetEvent`, `CreateSemaphoreW`, `WaitForSingleObject`, `WaitForMultipleObjects`, `CloseHandle`, `DuplicateHandle` | HLE (`lifecycle.rs`, `dstorage.rs`), GPU (`fence.rs`, `host.rs`) | `victory_platform::sync::{Event, Semaphore}` behind a handle table (`host_posix.rs`). `WaitForMultipleObjects` across mixed kinds needs one waiter structure: events and semaphores register on it, files and sockets use `kqueue`, timers use `EVFILT_TIMER` |
| `WaitOnAddress`, `WakeByAddress*` | std and title code | `os_sync_wait_on_address` (macOS 14.4 and later) |
| Critical sections and SRW locks | inline in the title's CRT, over `ntdll` | `RtlEnterCriticalSection` and `RtlAcquireSRWLock*` on `os_unfair_lock` or the wait-on-address primitive; not yet reached |
| DLL thread notices (`DLL_THREAD_ATTACH` through a TLS callback registered in `.CRT$XLY`) | `victory-loader/src/threads.rs` | The Windows loader calls each thread's callbacks for us today. Natively `spawn_title_thread` is the one place threads start in title code, so it must send the notices. Not yet done |

### Files

| Win32 | Where | macOS |
|-------|-------|-------|
| 27 path-taking calls (`CreateFileW/A`, `CreateFile2`, `DeleteFile*`, `FindFirstFile*`, `GetFileAttributes*`, `MoveFileExW`, `CreateDirectoryW`, `GetDiskFreeSpace*` and the C runtime's `fopen`, `_wopen`, `_stat64i32`, ...) | `victory-hle/src/modules/files.rs` rewrites drive paths, then calls the host | `open`, `stat`, `opendir`/`readdir` (or `getattrlistbulk`), `rename`, `statfs`. Paths go through the same drive rewrite; wide to UTF-8 conversion is the new part |
| `ReadFile`, `WriteFile`, `SetFilePointerEx`, `GetFileSizeEx`, `FlushFileBuffers`, overlapped I/O with events or completion ports | `files.rs`, `dstorage.rs`, `storage.rs` | `pread`, `pwrite`, `fcntl(F_NOCACHE)`; overlapped I/O on a worker pool, or `kqueue`/`dispatch_io` for DirectStorage's queues |
| `CreateFileMappingW` on files, `NtQueryVolumeInformationFile` | `dstorage.rs`, `files.rs` | `mmap`, `fstatfs` |
| `CreateHardLink` | blob cache (`victory-gpu`) | `link` (APFS has no 1024-link limit; see `docs/macos.md`) |

The CRT's `rename` and `_wrename` use Darwin's `renamex_np` with `RENAME_EXCL`. If the filesystem returns `ENOTSUP`, the shim checks the destination without following symlinks, then renames. This fallback can overwrite a destination created between the check and the rename. Both paths report `EEXIST` when they detect an existing destination, including a dangling symlink. [MSVC documents `EACCES`.](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/rename-wrename?view=msvc-170)

### Exceptions: SEH and vectored handlers

| Win32 | Where | macOS |
|-------|-------|-------|
| `AddVectoredExceptionHandler` | `crash.rs` (reporter), `watch.rs` (write-guard faults: `EXCEPTION_ACCESS_VIOLATION`, `EXCEPTION_CONTINUE_EXECUTION`), `masked.rs` (resumes patched stores) | `sigaction(SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP)` with `SA_SIGINFO | SA_ONSTACK`, translating `ucontext` into a Windows `CONTEXT` and `EXCEPTION_RECORD`. Where signals are too coarse (a fault inside `os_sync`, debugger interplay), a Mach exception port with `EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES` and `thread_get_state` |
| `SetUnhandledExceptionFilter`, `RaiseException` | `kernel.rs`, `crash.rs`, title CRT | Last in the handler chain; `RaiseException` becomes a `longjmp`-free walk of the same chain on the calling thread |
| `RtlLookupFunctionEntry`, `RtlVirtualUnwind`, `RtlCaptureContext`, `RtlAddFunctionTable`, `RtlCaptureStackBackTrace` | `crash.rs` (stack walks), title SEH and C++ exceptions | Pure computation over the image's `.pdata` and `UNWIND_INFO`; the walker in `crash.rs` already does it from bytes and moves over. Windows' dispatch (`RtlDispatchException`, `RtlUnwindEx`, `__C_specific_handler`) must be ours, since the OS no longer does it |

Known Rosetta constraint, from `docs/macos.md`: a fault inside a masked or `vcvtps2ph` store cannot be resumed, so `masked.rs` patches those stores. The same patching applies natively.

### TLS

| Win32 | Where | macOS |
|-------|-------|-------|
| Static TLS (`gs:[0x58]` array, `_tls_index`, TLS directory, TLS callbacks) | `victory-loader/src/tls.rs` redirects exe loads; `victory-pe` reads the directory | `native::teb` builds the array and per-thread blocks from each image's TLS directory and assigns each image its own index, so the redirect is not needed |
| `TlsAlloc`, `TlsGetValue`, `TlsSetValue`, `TlsFree`, `FlsAlloc`... | title and C runtime | `host_posix.rs`: 64 slots at `TEB+0x1480`; `TlsFree` zeroes the slot in every live TEB (`teb::clear_tls_slot`), so a slot handed out again reads 0. `Fls*` (`host_posix/system.rs`) is per host thread, with a generation per slot so a reused slot reads 0 too; its destructor callbacks and the expansion slots are not done |
| `GetLastError`, `SetLastError` | everywhere | `TEB+0x68` |

### Time

| Win32 | Where | macOS |
|-------|-------|-------|
| `QueryPerformanceCounter` and `Frequency`, `GetTickCount(64)` | HLE `runtime.rs`, `xgameruntime.rs`, `kernel.rs`, GPU `queue.rs` | `mach_absolute_time` with `mach_timebase_info` (or `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`); `host_posix.rs` uses `Instant` with a 1 GHz counter |
| `GetSystemTimePreciseAsFileTime`, `GetLocalTime` | HLE | `clock_gettime(CLOCK_REALTIME)` and the 1601 epoch offset |
| `Sleep`, waitable timers | HLE | `nanosleep`; `EVFILT_TIMER` for waitable timers |

### Not in these groups, still needed

Window and input (`CreateWindowExW`, message loop, XInput; `lifecycle.rs`, `gameinput.rs`) go to AppKit and `GameController`. Media Foundation video (`media.rs`) would go to AVFoundation. (Sockets, audio and the audio decoder are done: see the table above.) Crypto (`bcrypt`, `crypt32`) goes to CommonCrypto and Security. These are each separate pieces of work, after the core is up.

## The platform seam

`crates/victory-platform` has one API and two backends, chosen by `cfg`. It is plain functions and types, not a trait: nothing needs to be generic over the OS at run time, and the title-facing code calls the same names either way.

```rust
// mem: all unsafe, all return io::Result
page_size() / granularity()               // macOS: the page size; Windows: 64 KiB
reserve(at: Option<usize>, len)           // no access; `at` exactly or fail
alloc(at, len, Protect)                   // reserve and commit in one step
commit(addr, len, Protect)                // inside a reservation
protect(addr, len, Protect) -> Protect    // returns the previous protection
decommit(addr, len)   release(addr, len)  // Windows: the whole reservation
query(addr) -> Option<Region>             // VirtualQuery / mach_vm_region
PagePool::new(len)                        // one OS memory object
pool.map(offset, len, at, Protect)        // map any part of it, anywhere or at `at`
unmap(addr, len)   flush_icache(addr, len)
// thread
spawn(name, stack_size, FnOnce() -> u32) -> Thread    Thread::{id, join}    current_id()    sleep()
// sync
Event::{new(manual, initial), set, reset, wait(timeout)}    Semaphore::{new, release, wait}
wait_on_address(&AtomicU32, expected, timeout)    wake_one    wake_all
```

`Protect` wraps the raw OS value (`PAGE_*` or `VM_PROT_*`) so that a value `VirtualProtect` returned can be passed back as it came; use the constants (`READ`, `READ_WRITE`, `READ_EXECUTE`, ...).

Two documented differences between backends. On Windows `PagePool::map` at an address needs that range free (it makes a placeholder to map over), where on macOS it replaces what is there, as `MAP_FIXED` does. And Windows addresses are 64 KiB granular where macOS ones are page granular (4 KiB under Rosetta, 16 KiB natively); `host_posix::VirtualAlloc` makes up for it by reserving a granule more and giving the ends back.

What moved so far: `windows.rs` (IAT slot writes), `thunks.rs` (import stub block) and `tls.rs` (thunk page, code patching) use `mem`, and so does the physical-page half of `xmem`. The Wine tests of `victory-loader` and `victory-hle` pass unchanged. The rest follows the order of the tables above: `crash.rs` and `masked.rs` (protect and query), then threads and events in HLE and GPU, then `watch.rs`, which the native host drops.

`PagePool` also has: `base()` (the pool's permanent whole mapping; lazy on Windows, where it can fail for a huge pool), `window(offset, len)` (bytes through `base`, or a view of their own when `base` failed), `map_over(offset, len, at, prot)` (map over part of the caller's reservation, a placeholder on Windows), `mem::unmap_over` (back to no access, or a placeholder), `new_lazy` (Windows: reserve only, commit with `mem::commit`) and, on macOS, `memory_entry()`.

Under Wine `xmem` still maps one view per run of consecutive pages the title passes in one call, so a title that maps page by page (scatter, `CopyPageMappings`) still pays one view per 64 KiB. Merging those needs a mapping model that is not page granular, which the write-guard code (`watch.rs`) assumes; left as it was.

## The native loader

### Mapping (`native::image`, any macOS host)

`NativeImage::map` parses the PE (`victory-pe`), reserves `SizeOfImage` at the preferred base (`0x1_4000_0000` for the probe, as for a console title) or anywhere if that is taken, copies the headers and sections, and applies base relocations (`DIR64`, `HIGHLOW`). `finalize` sets page protections from section flags once imports are bound, taking the union where a host page holds two sections. The preferred base only works if it is free; the host binary sits at `0x1_0000_0000` and must stay below about 1 GiB. Nothing here runs title code or depends on the CPU, so the recompiler's arm64 host maps images the same way.

For ordinary and delay-loaded imports, the PE parser follows the RVA of each DLL name, lookup table and hint/name entry independently. A linker can place them in different sections from the import descriptor.

### TEB and GS under Rosetta (`native::teb`)

Title code reads the TEB through `gs:`: `gs:[0x30]` (self), `gs:[0x58]` (static TLS array), `gs:[0x60]` (PEB), `gs:[0x10]` (stack limit), `gs:[0x68]` (last error), `gs:[0x1480+]` (TLS slots). What was found out, by experiment (`M5 Pro`, macOS 27, x86-64 process under Rosetta):

1. Rosetta gives an x86-64 process the macOS ABI: `gs:` is the pthread's thread-specific data (TSD) array, with `pthread_self()` in slot 0. Slots 6, 11 and 12 (the offsets `0x30`, `0x58`, `0x60`) read as zero in a bare process, but 10 and up are libSystem's own pthread keys, 8 bytes each. A dynamic key starts at 258. Writing title data into those slots would collide with libc as soon as it uses them. Slot 1 (`0x08`, stack base) is `errno` and slot 2 (`0x10`, stack limit) is the Mach reply port, which are in use.
2. Rosetta implements the machdep call `thread_fast_set_cthread_self` (syscall `0x3000003`, `rdi` = the new GS base) for x86-64 guests, from which Wine's macOS port gets its own TEB. It works from inline assembly, with no entitlement. A pair of calls costs about 370 ns (190 ns each), measured in a loop.
3. The base to restore is not `pthread_self()`: it is the address of the TSD array inside the pthread structure, `pthread_self() + 0xE0` here on the main and secondary threads alike. Restoring `pthread_self()` itself as the base breaks `pthread_setspecific` and the process dies later in unrelated code. The offset is not an API: the structure also holds a stray word equal to `pthread_self()` at `+0xB0`, which a first version of the search took, and which crashed the process at thread exit. `host_tsd_base` therefore takes the address whose first 12 words equal what `gs:[0..96]` reads.
4. `rdgsbase` was not tried; the base is found by the search above.

Decision: each thread has two GS bases, the host's (pthread TSD) while host code runs and its own TEB while title code runs, swapped at each crossing by the bridge. The alternatives and why they lose:

| Option | Cost | Why not |
|--------|------|---------|
| Write TEB fields into free TSD slots, no swap | none | `0x08`, `0x10` and `0x58`/`0x60` collide with `errno`, the reply port and libSystem keys; `0x1480` (TLS slots) lands among dynamic pthread keys |
| Patch every `gs:` access in the title (as `tls.rs` and `masked.rs` patch) | patch time; the game has about 53,000 `gs:[0x58]` loads alone | Fragile, and the recompiler will make it moot: it lowers `gs:` to a register-relative access |
| Swap per crossing (chosen) | 370 ns per host call and per callback | Simple and exact; every `gs:` offset works. The cost is the first thing the recompiler removes |

At 370 ns a crossing, 100,000 host calls per frame cost about 37 ms. The Wine path pays far more per call (see the profile in the task), and a title calls the host mostly for `Sleep`, events, memory and the console API, not per draw. Cheaper paths for hot calls (a TEB-only function such as `GetLastError` or `TlsGetValue` can be inlined into the stub with no swap) are a next step.

`ThreadTeb` (in `teb.rs`) is a `0x2000`-byte block with the fields above, `StackBase` and `StackLimit` from `pthread_get_stackaddr_np`, `ClientId`, a pointer to the thread's TLS array, a shared fake PEB (`ImageBaseAddress` at `0x10`), and, at `0x1F00` (unused by Windows), the thread's host GS base for the bridge to swap back to. Every host thread that calls into title code gets one on first use (`teb::current`).

### Static TLS

`register_tls` gives each image with a TLS directory the next index, writes it to the image's `_tls_index` (the TLS directory's `AddressOfIndex`), and records the template. Each thread's TEB gets an array `[block_for_image_0, block_for_image_1, ...]`, each block a copy of the template plus zero fill, so `mov rax, gs:[0x58]; mov rax, [rax + _tls_index*8]; add rax, SECREL(var)` works for an exe as for a DLL (the Wine path needs `tls.rs` to redirect exe loads because Windows gives an exe index 0 by rule; here there is no such rule). Images must be registered before threads that use them start; a thread made earlier has no block for a later image. The probe checks that a thread gets a fresh copy (`100`, not the main thread's `101`), through `CreateThread`.

### The calling-convention bridge (`native::bridge`)

Title to host (`victory_bridge_to_host`, reached through a 32-byte stub per import: `mov r10, target; mov r11, context; mov rax, bridge; jmp rax`):

- the stub keeps the Windows return address and shadow space; the bridge saves `rbx`, `rdi`, `rsi`, `r12`-`r14` and `xmm6`-`xmm15` (the Windows ABI makes these the callee's to keep, the System V ABI does not), spills `rcx`, `rdx`, `r8`, `r9`;
- it switches GS to the host base held at `TEB+0x1F00`, loads `rdi, rsi, rdx, rcx, r8, r9` from the four spilled registers and the first two stack arguments, copies stack arguments 7 to 12, and calls the target with `al = 0`;
- it switches GS back to the TEB, restores the saved registers and returns. `rax` and `xmm0` pass through unchanged, since both ABIs return there.

The bridge covers up to 12 integer or pointer arguments. A function with `float` or `double` arguments cannot be remapped without its signature, because the two ABIs number the float registers differently once an integer comes first. Those are written `extern "win64"` and registered with `declare_win64(address)`; they go through `victory_bridge_win64`, which swaps GS and nothing else (up to 8 arguments; floats stay in `xmm0..3`). The probe does this with `ProbeScale(double, int)`. A float return needs nothing.

An unresolved import gets a stub whose context word is its `ImportSite`; the bridge hands the site to the handler in place of the first argument, which logs (`ReturnZero`) or aborts (`Trap`), the same policies as the Wine path. The probe checks the names reach the report and that `ReturnZero` returns 0. Once per bound image (late-loaded DLLs included), `native imports bound` names them at warn level as `dll!symbol` (`dll!#n` for an ordinal) in its `unresolved` field, so a log shows what a DLL lacks before any of it is called; with nothing missing the line stays at info.

Host to title (`call_win64(fn, &[u64])`): four register arguments, the rest on the stack above 32 bytes of shadow space, 16-byte alignment, GS to the thread's TEB, call, GS back. Used for TLS callbacks, entry points, thread start routines and every callback title code hands the host. It nests: title, host, title again, with an explicit base each time rather than a toggle. A test (`the_bridge_preserves_windows_callee_saved_registers`) runs hand-assembled Windows-ABI code that sets `rdi`, `rsi` and `xmm6`, calls a host function that clobbers all three, and checks they survive.

### Imports and the HLE

`native::bind_imports` takes an `ImportResolver` (the same trait the Wine path uses, so `victory_hle::HleResolver` works unchanged), writes a stub address into each IAT slot (title exports are bound directly), and reports counts. `HostPolicy` on macOS resolves allowed DLLs (`kernel32`, `kernelbase`, `api-ms-win-core-*`) to `victory-hle::host_posix`, which is the first slice of "the host's own Win32, reimplemented on POSIX": `GetLastError`, `SetLastError`, ids, time (`QueryPerformanceCounter`, `GetTickCount(64)`, `Sleep`), `VirtualAlloc/Free/Protect`, `TlsAlloc/Free/GetValue/SetValue`, events, semaphores, `WaitForSingleObject`, `CloseHandle` and `CreateThread` (title threads), over a handle table. Everything else lands in the unimplemented-import stub, named. This module is x86-64 only for now because it reads the TEB; once the recompiler defines its thread context it moves behind a `current_teb()` that both hosts provide.

The HLE functions are `extern "system"`, which is System V on macOS (x86-64 and arm64 alike), so no change to the 100+ existing HLE modules is needed to bridge them. The ones that compile on macOS today (the portable modules: `kernel`, `xgameruntime`, `gameinput`, `d3d12x`, `audio`, `dsp`, `xg`, `rpcrt4`) are in the registry; `files`, `xmem`, `lifecycle`, `net`, `media`, `dstorage`, `apu`, `xsystem` and `fidelityfx` are `cfg(windows)` and are the porting backlog.

## Interfaces for the Metal backend

Goal: `victory-gpu`'s Metal backend wraps title memory pages as `MTLBuffer` objects with no copy and no shadow.

1. **One VM object per physical-page pool.** `XMemAllocatePhysicalPages` should create one `PagePool` per pool (instead of one section with a 64 KiB view per page). A `PagePool` is one Mach memory entry from `mach_make_memory_entry_64(MAP_MEM_NAMED_CREATE)`: anonymous, zero filled, committed on first touch. `XMemMapPhysicalPages` and `XMemVirtualAlloc` map ranges of it into the title's address space with `PagePool::map(offset, len, Some(address), prot)`. Any number of mappings, at any addresses, of any part of it are the same physical pages.
2. **Stable addresses.** A mapping stays at its address until the title unmaps or remaps it. The title's virtual addresses are the CPU's virtual addresses (identity), so a GPU address the title holds is already a pointer. Remapping a range (`XMemMapPhysicalPages` over mapped pages) replaces the pages at that address, which is the moment a backend must drop and rebuild any `MTLBuffer` over it (`title_memory_remapped` in `victory-gpu`).
3. **Alignment.** Map at and in multiples of 16 KiB (`vm_kernel_page_size`, also under Rosetta, where `getpagesize()` says 4 KiB). Note that Rosetta reports a 4 KiB page size, so two reported 4 KiB pages cannot hold the two 16 KiB buffers used by the descriptor-table test; that test sizes its arena as `(2 * 16 KiB).div_ceil(page_size())` pages, so it always holds 32 KiB. Checked on an M5 Pro with macOS 27 (a short Objective-C program, not in the repository, built for arm64 and for x86-64 under Rosetta): `newBufferWithBytesNoCopy` over a pool mapping returns a buffer whose `contents` is the same pointer, for the whole mapping, for a 4 KiB-aligned and a 16 KiB-aligned sub-range, and for a mapping of a sub-range of the pool at another address. A write through a buffer over mapping B is seen through mapping A at once (one VM object). Only the 16 KiB multiple is guaranteed to stay valid on other OS versions.
4. **What the backend may assume.** Memory is `MTLStorageModeShared`. CPU and GPU see one copy, so the shadow copies and the copy-back disappear, and so does `victory-gpu/src/watch.rs` (write-guard tracking and its page-tracking lock). Ordering is by command buffers and fences only: a CPU write the title makes before it submits is visible to that submission, and the title's own fences order the rest. Create buffers with `hazardTrackingModeUntracked`; the title already tracks hazards.
5. **Sizes.** `device.maxBufferLength` bounds one `MTLBuffer`; wrap each pool mapping (or each large allocation's mapping) separately and keep an address-to-buffer interval map keyed by the mapping's start. Pool mappings that are contiguous in address are still separate VM entries, so a buffer cannot span two mappings; the backend should ask for allocations large enough that they are one mapping (`XMemVirtualAlloc` of a range is). The native host does not wrap title mappings: it wraps each pool's own mapping once (`native/memory.rs`), so a title range may run over several title mappings when each follows the one before it both in title memory and in the same pool, which is how the 64 KiB pages of one allocation are reported. `PoolTable::resolve` follows such mappings and gives one pointer into the pool; a range over a gap, an empty mapping, two pools, or mappings that are not next to each other in the pool is refused.
6. **Protection.** The CPU side can set a mapping `READ` while a buffer over it is live; `PagePool::map(.., Protect::READ)` makes a read-only alias (for CPU-side guards or for the GPU's read-only use) of pages another mapping writes.

Provided (`victory_hle::modules::xmem_physical`, branch `native/host-mem`):

- Every `XMemAllocatePhysicalPages` makes one pool (`PagePool`). `pools()` lists them as `PoolInfo { id, base, len, memory_entry }`: `base` is the pool's own read-write mapping of all of it, 16 KiB aligned (also under Rosetta), made with the pool and never moved, protected or unmapped while it lives; `memory_entry` is the Mach entry (a send right the pool owns).
- `set_observer(Some(Arc<dyn Observer>))` delivers `pool_created`, `mapped(at, len, &PoolInfo, pool_offset)`, `unmapped(at, len)` and `pool_released`, synchronously and under the page-table lock (no calls back into `xmem`). A backend that starts late wraps `pools()` and then hears the rest. On Windows the same events fire, next to `victory_gpu::title_memory_remapped`.
- Title mappings are `mach_vm_map` of a run of the pool over the title's reservation (`FIXED | OVERWRITE`), one call per run. Unmapping a page leaves no access, and cuts a larger mapping in two without touching the rest (no event for what stays). A title address is an alias only: the buffer over `base` serves every address showing that pool, from the table the events build.
- Two points differ from item 4 above. A pool is not process-lifetime: when the title has freed every page and unmapped every view, `pool_released` fires and `base` is unmapped right after it returns, so the backend must drop its buffer there (a pool kept for good would keep the memory of a freed 6 GiB allocation). And `base` is not itself a title address: the GPU address of a page is its title address, translated through the table.
- Only 64 KiB aligned title addresses are accepted by `XMemMapPhysicalPages`, as on Windows.
- `XMemFreePhysicalPages` gives page numbers back, and `XMemAllocatePhysicalPages` takes the lowest freed numbers first, then new ones (`Physical::number`). A number whose page a view still shows waits until the last such view is unmapped (`pinned`), so a title mapping a number never reaches two pages. Numbers used to only grow, and the title keeps them in 25 bits (`number >> 4` in 21): past about 128 GiB allocated since start-up, live numbers were rebuilt as other pages' (issue #15). Now they stay under 25 bits while under 128 GiB of pages live at once, or are kept mapped.

List upload memory (list method 0x4a0, where the game's BVH builder writes its instance descriptions) is title memory too. It used to be a heap block on macOS: above 2^40 and in no pool, so the GPU could not reach it, and the BVH builder's shaders read zeros (issue #15: a `Box32Rehydration` dispatch whose `t0` was a malloc address). Blocks now come from an arena (`native::arena`): pools of 64 MiB (or a block's size, rounded up to 16 KiB, if larger) reserved in [4 GiB, 2^40) (`victory_platform::mem::reserve_in`, as `XMemVirtualAlloc` does) and reported to the pool table once each, mapped at their own addresses (`pool_created`, `mapped`). Blocks are carved first fit from a pool's free ranges, 16-byte aligned (`allocate_upload` aligns further within the block) and zeroed at each allocation, as a fresh Windows block is; a freed block merges with free neighbours. So the table, its generation and the page table made from it stay still once the arena has warmed up, and every block of a pool shares one Metal buffer. A pool per block, the first version, changed the table at every allocation and free, and cost a mapping, a buffer and a residency entry each. Arena pool ids have bit 63 set; `xmem_physical` numbers pools from 1 up and never reaches that bit, so the two never share an id. Arena pools are never given back (a `shortcut:` in the code). When the list is reset or released, its blocks are kept until the GPU is past everything the queues were given before (`Title::retire`: a fence of our own per queue, signalled behind held work), as Windows keeps them until the host lists that may read them have run. Only then do they go back to the arena, whose next blocks may reuse the bytes. Only work recorded in the list before the reset or release reads a block, and the native host runs a list's work only after `ExecuteCommandLists` gave it to a queue (it runs no bundles, and drops `ExecuteIndirect`), so a queue made after the retire cannot read it. A queue the title releases leaves a mark on its own fence (`Title::forget_queue`), which later retires also wait for, since what it already sent may still run.

The windowed n26 run of `d5a3ca0` logged 3,000 buffer views rejected as outside a mapped pool. All of the reported ranges crossed a 64 KiB page boundary, and 1,336 were at most one page long. The physical-page observer can report each page of a scatter mapping separately. `PoolTable::resolve` now follows adjacent mappings when they cover consecutive bytes of the same pool, so a view can use the corresponding span of the pool's Metal buffer. The regression test also covers holes, repeated physical pages and transitions between pools.

At draw counter 6,144, n27 on `4c255d6` had logged 33 buffer-view rejections, compared with 3,000 by that counter in n26. n27 reached prologue prestreaming, then exited with an access violation. Its 16 GPU address descriptions were all unavailable. The crash hook now reads pool and mirrored buffer-view metadata through separate nonblocking lookups outside the title lock. Each table is reported as unavailable when it cannot be read, so a busy table can still leave a partial address report.

During prologue prestreaming, n28 on `d67e4c3` hit the same watchdog write to null as n27. All 16 pool lookups reported unavailable while the buffer-view lookup returned zero covering views for each address. Resolving the host addresses in the thread dump against the matching emulator binary identified `reset_x` on the render subsystem thread, with other threads in `execute_x` and `compute_table`. Submission was taking full pool-map snapshots before checking the cached table's generation, and for each root view. It now snapshots the map when the page table needs rebuilding and resolves each root view through a single pool lookup. Synthetic Metal tests check both snapshot counts and the shader's writes after a remap. The effect on the game's watchdog remains to be measured.

## Interfaces for the recompiler

The recompiler produces arm64 code for the title's functions and runs it in an arm64 host process with the same loader, runtime and HLE. What it can rely on:

1. **Guest addresses are host addresses.** `NativeImage::map` is arch-neutral and maps the image at its preferred base (the arm64 host binary must also stay clear of `0x1_4000_0000` and up; use a linker `-image_base` or a custom segment layout if it does not). Title pointers can be passed to HLE functions as they are, and `PagePool` mappings give the same identity for GPU and physical-page memory. Recompiled code is keyed by guest RVA, so the `.pdata` function table, vtables, jump tables, and the IAT stay valid.
2. **Calling an HLE entry point.** Today the registry holds addresses (`registry()` returns `HleExport { name, address }`) of `extern "system"` Rust functions: System V on x86-64, AAPCS64 on arm64, both the host's C ABI. The recompiled caller reads the Windows x64 argument registers from its virtual register file (`rcx, rdx, r8, r9`, then the stack above the 32-byte shadow space), calls the function with them as native integer arguments (`x0..x7`, then the stack), and writes `rax` from `x0` (and `xmm0` from `d0` for a float return). No GS swap, no register saving beyond what recompiled code does for its own state. To do this for floats the recompiler needs each export's signature class; add `sig: &'static str` to `HleExport` (for example `"pp,i->i"`), filled by `hle_export!` from the Rust signature, with the `extern "win64"` exports marked. Until then only integer and pointer signatures can be called.
3. **Imports.** `bind_imports` and `ImportResolver` are reused as they are; the recompiler gives the resolver its own stub generator instead of `StubBlock` (a native call stub for an arm64 host, or a direct branch).
4. **TLS and the TEB.** Recompiled code lowers `gs:[off]` to `[teb_base + off]`, with `teb_base` in a reserved register or in the thread context struct passed to every recompiled function. The layout is the one in `native::teb` (`OFF_*`): `0x30` self, `0x58` TLS array, `0x60` PEB, `0x68` last error, `0x1480` TLS slots, `0x08` and `0x10` stack bounds. `teb::register_tls` and the per-thread block construction (`ThreadTeb::new`) move to be arch-neutral; they have nothing x86-specific except the `host_tsd_base` search, which an arm64 host does not need (there is no second GS base, so the bridge's swap disappears, and a host call is a plain call).
5. **Threads.** Title threads start through `spawn_title_thread`, which the recompiler replaces with a version that allocates the thread's context, sets the stack, and enters recompiled code at the start routine's address.
6. **Exceptions.** A fault in recompiled code arrives as `SIGSEGV` or `SIGBUS` with a host PC. The recompiler gives the host a side table from host PC ranges to guest RIP and a way to rebuild the guest register file (as `Mach` thread state or from the saved context), so the host can run the vectored-handler chain with a Windows `CONTEXT` and `EXCEPTION_RECORD`, and either resume (`EXCEPTION_CONTINUE_EXECUTION`: re-enter at the recompiled block for the faulting guest instruction) or unwind. C++ and SEH unwinding use `.pdata` and `UNWIND_INFO` over the guest context (the walker in `crash.rs` is portable and moves into `native`), and handler and `__finally` addresses are guest addresses of recompiled functions. `RaiseException` and the HLE's own failures enter the same dispatcher.
7. **Self-modifying and patched code.** `masked.rs` patches (stores Rosetta cannot resume) are unneeded under the recompiler, which lowers them itself.

## Exceptions, threads and files on macOS (`native::seh`, `host_posix`)

**Signals, not a Mach exception port.** A SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP handler (on the thread's alternate stack) tells title code (GS = TEB) from host code (GS = TSD) by `gs:[0x30]`, copies the thread state into a Windows `CONTEXT` and `EXCEPTION_RECORD` on the thread's own stack, and redirects the thread to `victory_exception_entry`. Nothing runs in signal context, there is no second thread or `thread_get_state`, and the faulting registers are exact. The entry switches GS to the host base, then `dispatch` runs the vectored handlers, then walks the frames (`unwind::lookup`/`virtual_unwind`, the x64 unwinder incl. epilogues and chained info) calling each language handler (`__C_specific_handler` is ours: scope tables, `__except` filters, `__finally` via `RtlUnwindEx`), then the unhandled filter. Title handlers run through `call_win64` (GS = TEB, host base restored after); continuing or unwinding ends in `victory_restore_context`, which sets the TEB last. `RtlCaptureContext` and `RaiseException` are Windows-ABI assembly bound with no bridge (`declare_direct`). Access violations carry the read/write flag and address (`info[0]`, `info[1]`); macOS's `si_code` numbers for SIGFPE differ from Linux's. A fault in host code is not dispatched (chained to Rust's handler, then default); that and debugger interplay are what a Mach exception port would add.

The probe must be built with `-fasynchronous-unwind-tables -fexceptions -Xclang -fasync-exceptions` (gnullvm clang supports `__try/__except/__finally`; without async EH clang drops the `__except` around plain loads and stores).

Limits: `RtlUnwindEx` unwinds from the exception being dispatched on the thread (a call from title code outside a dispatch returns); C++ handlers (`__CxxFrameHandler`) are not provided; unwinding stops at host frames (a host function that calls back into title code is not crossed); no stack-overflow handling; `SetThreadContext` is not done.

**`DebugBreak`** is `RaiseException(EXCEPTION_BREAKPOINT, 0, 0, NULL)` for its caller (`_victory_DebugBreak`, a tail call into `_victory_RaiseException`), so a vectored handler or `__except` takes it and, with none, it is unhandled as on Windows; it is not a no-op. Guess: Windows runs an `int3` inside `DbgBreakPoint`, so its record names that address and has one parameter (0); here the address is the caller's return address, the record has none, and a handler that continues resumes after the call.

**`FormatMessageW`** (`host_posix/system.rs`) does the part Microsoft Learn documents that a library uses: `FROM_SYSTEM` (an `HRESULT` of a Win32 error too), `FROM_STRING` with `%1`..`%99` inserts (`!s!`, `!ls!`, `!ws!`, `!d!`, `!i!`, `!u!`, `!x!`, `!X!`) and the escapes `%0`, `%n`, `%t`, `%%`, `%.`, `%!`, `% `, `IGNORE_INSERTS`, `ARGUMENT_ARRAY` or a `va_list`, `ALLOCATE_BUFFER` (leaked, as `FormatMessageA`'s: `LocalFree` keeps nothing to free) and `MAX_WIDTH_MASK`, which drops the system text's closing line break. Other sources (`FROM_HMODULE`), flags, `printf` forms or a null string argument fail with `ERROR_INVALID_PARAMETER`. System texts are Windows' English ones for a few common errors. Guesses: an id with no text gives `Error 0x%08X` where Windows fails with `ERROR_MR_MID_NOT_FOUND`, since a title logging it is better served by the number; a width other than 0 or `0xFF` does not wrap lines. `_ldsign` is `_dsign` (`long double` is `double` on this ABI): nonzero (`0x8000`) when the sign bit is set, as Microsoft Learn's floating-point primitives promise.

**Threads.** `spawn_title_thread_with` sends `DLL_THREAD_ATTACH` before and `DLL_THREAD_DETACH` after the start routine to every image registered with `register_thread_callbacks` (`run_entry` registers the main image). `CREATE_SUSPENDED` holds the thread at a gate (the thread reads its suspension count and marks itself running under one lock, so a `SuspendThread` while it starts either parks it at the gate or finds it running); once running, `SuspendThread` is `thread_suspend` on the Mach port, retried briefly until the thread is in title code (so it holds no host lock), and `GetThreadContext` is `thread_get_state` (x86 state under Rosetta works). Waits on several objects use one epoch counter that every signal bumps (it wakes sleepers only while a thread is in such a wait, so a signal with none makes no system call); wait-all takes under a lock and gives back what it took if it cannot take all. Critical sections, SRW locks and condition variables live in the title's own structures over `wait_on_address`. Not done: mutexes (`CreateMutexW`), waitable timers, APCs, `SetThreadContext`, thread priorities.

**Files.** `host_posix/files.rs` mirrors the calls `modules/files.rs` hands to the host's kernel32 on Windows, on `std::fs`: drives are mounted folders (`mount`, `mount_at`), a drive path is resolved under its folder (`..` stops at the root), other paths just get `/` for `\`. The Windows path is untouched. Persistent storage (`storage.rs`) mounts its folder through it on macOS. Synchronous reads, writes, seeks and `SetEndOfFile` serialize access to the shared file position on each handle. Overlapped reads and writes complete before returning and leave that position unchanged. `OPEN_ALWAYS` with `GENERIC_READ` can create a file or open an existing read-only file. Read-only handles from `OPEN_ALWAYS`, `CREATE_NEW` and `CREATE_ALWAYS` reject `WriteFile` and `SetEndOfFile` with `ERROR_ACCESS_DENIED`. `TRUNCATE_EXISTING` requires `GENERIC_WRITE` or `GENERIC_ALL`. A request with neither bit returns `ERROR_INVALID_PARAMETER` and preserves the file contents. A handle opened with `FILE_APPEND_DATA` and no other write access writes at the end of the file whatever the offset, as Windows does. The C runtime's `fopen`/`_wopen`/`_stat64` are in `host_posix/ucrt` (below). Not done: `MoveFileEx`, `GetDiskFreeSpace`, `CreateFile2`, file mappings, share modes. A nonzero-length overlapped read starting at or past EOF completes with zero bytes, records `STATUS_END_OF_FILE`, and signals its event if present. Both `ReadFile` and `GetOverlappedResult` report `ERROR_HANDLE_EOF`. Partial reads succeed with the bytes available, and synchronous EOF reads and zero-length requests succeed with zero bytes. `TRUNCATE_EXISTING` requires `GENERIC_WRITE` or `GENERIC_ALL`. A request with neither bit returns `ERROR_INVALID_PARAMETER` and preserves the file contents. A handle opened with `FILE_APPEND_DATA` and no other write access writes at the end of the file whatever the offset, as Windows does. The C runtime's `fopen`/`_wopen`/`_stat64` are in `host_posix/ucrt` (below). Not done: `MoveFileEx`, `GetDiskFreeSpace`, `CreateFile2`, file mappings, share modes.

**dstorage on files.** `open_for_reading` calls `host_posix::files::translate`. dstorage signals no Win32 events today (completion is the status array; the fence methods are not implemented), so nothing there needs `sync::signalled`; when fences are added, a host event set by them must be followed by `sync::signalled` so waits on several objects see it. Still open: `FileExt::read_at` on the worker pool, no `kernel_will_write` once the GPU shares memory, `mmap` paths through `victory-platform`.

**dstorage read errors.** A file read goes on through short reads and tries `EINTR` again, as `read_exact` does (`fill_at`; this process takes many signals), so a signal no longer fails a request. A failed request's log line (`dstorage: request failed`) gives the host's error with its `errno` and kind. Host errors reach the title as the Win32 codes Windows gives for them, the inverse of the UCRT's `_dosmaperr` table: `EBADF` is `ERROR_INVALID_HANDLE`, `EMFILE` and `ENFILE` `ERROR_TOO_MANY_OPEN_FILES`, `ENOMEM` `ERROR_NOT_ENOUGH_MEMORY`, `EINVAL` `ERROR_INVALID_PARAMETER`, `ENOSPC` `ERROR_DISK_FULL`, `ENOENT` and `EACCES` or `EPERM` as before, and `EIO` and the rest `ERROR_READ_FAULT`. Before, everything but the last two was `ERROR_READ_FAULT` and the log dropped the `errno`, so the 179 `hr=0x8007001e` failures before a crash on #110 could not be told apart.

## Running a title natively (`victory run` on macOS)

`victory run [--unimplemented trap|zero] [--strict] <exe>` maps the PE with `native::NativeImage`, registers its TLS, sets `runtime::set_main_image`/`set_image_path`, binds imports (unresolved ones get logging stubs that act on `UnimplementedPolicy` when *called*; loading never stops, and a per-DLL summary is printed), and stops. `--list-imports` also prints every import as `native (hle|host|title)` or `STUB`; `--execute` mounts `G:` (the title's folder) and `T:` (temp under the data dir), sets the title and console, and starts the main thread with `native::run_entry`. `--list-imports` and no-flag runs never execute title code. The host executable is linked with `-pagezero_size 0x1000` (`apps/victory/build.rs`): the default 4 GiB `__PAGEZERO` is the whole range 32-bit `XMemAlloc` results must come from. Not done: the title's own DLLs (`load_title_dlls` equivalent), the window, GPU and audio.

### Title patches at load (`VICTORY_NO_HANG_WATCHDOG`, `VICTORY_OUTPUT`, `VICTORY_RENDER_SCALE`, `VICTORY_UPSCALER`)

Right after the image is mapped and before any title code runs, `apps/victory/src/native_run.rs` can replace a few bytes of the title's code (`native::patch::patch_code`, or `patch_all` for patches that go together, which compares every site before writing any). Each switch is off unless set; each is applied only for a known build (`victory_game::KNOWN_BUILDS`) and only where the bytes found are the expected ones, and prints one line (to the run log) saying what it did or why it did not. A value that is refused is said so and changes nothing; the title still starts. The sites and bytes of build 1.0.2.1 are in `crates/victory-game/src/lib.rs` and `src/resolution.rs`, ported from the Wine route's forks (avatarmanz/VIctory-7900XTX and Belobug-AMD, through pragyaangaur/VIctory-macOS).

- `VICTORY_NO_HANG_WATCHDOG=1`: the title's hang watchdog off (`hang watchdog  off at +0x...`).
- `VICTORY_OUTPUT=<W>x<H>`: the title's output size, one of its own modes: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160 (`0` or `none`: its own size, as without the switch). Without it the size is the one its `settings.xml` carries (3840x2160 as a Series X wrote it). The block of +0x22434a0 that hands the settings' size to the screen size setter is replaced by code that writes the size asked for into the settings and then runs the title's own path (set the screen size; if the height changed, the call that follows a change). For any size but 3840x2160 the back buffer pool check at +0x247af25 (an `int3` unless less than 2 MB of the 64 MB pool is left over) becomes a jump over it; the two are written together or not at all. Line: `output size    1280x720 at +0x224352b, +0x247af25`.
- `VICTORY_RENDER_SCALE=<0.5..1.0>`: the scale the title's own upscaler (kind 6, Series X) renders at, 2/3 by default (so 2560x1440 for a 3840x2160 output). FidelityFX's scale (Series S) is not changed: the forks saw it divide by zero at 0.5. Below 2/3 the title's largest render size stays at 2/3 of the output. Line: `render scale   0.5 at +0x28f1e78 (the title's own upscaler only)`.
- `VICTORY_UPSCALER=<6|7>`: the upscaler the title picks: 6 its own, 7 AMD FidelityFX (by default 6, and 7 on Series S). Line: `upscaler       6 at +0x7e93f0`. Under Wine on Series S with a 1280x720 output FidelityFX refused the size ("maxUpscaleSize must be 1920x1080") and the title divided by zero about a minute later; with `VICTORY_UPSCALER=6` it ran.

What a smaller output means for the host: the window's layer stays 1920x1080 (`window::WIDTH`/`HEIGHT`) and the present pass (`victory-metal/src/present.rs`) samples the whole presented texture over it with a linear filter, so a 1280x720 frame is stretched, nothing else changes there. The plane shown is the one whose first resource has the most pixels (`queue.rs`, `shown_plane`): Series X presents one plane; on Series S the forks report plane 0 as the scene at the output size and plane 1 as a 3840x2160 UI plane, so with a smaller output the UI plane stays the larger one and `VICTORY_PRESENT_PLANE=0` may be needed to see the world (not checked on this host). `VICTORY_TRACE_TARGETS=1` logs the size of the texture presented (`PRESENTED`). The DXGI output reports one 3840x2160 mode (`victory-gpu/src/dxgi.rs`), which the title does not use for its size. Measured under Wine on a 16 GB M4 (Series X): 1280x720 brought a world frame's GPU time from about 8.4 s to 0.86 s; not measured on the native host yet.

### The host's loading indicator (`VICTORY_NO_LOADING`)

From 3 to about 24 s of a boot (a minute or more on a busy machine or with a cold shader cache) the title presents frames that hold nothing while it loads its base archives, so the window stays black and looks hung. Until the title draws content, a window run draws "LOADING", a thin bar and one status line (`FILES <reads finished>   SHADERS <translated> / <registered>`) over the presented image. `VICTORY_NO_LOADING=1` turns it off (an empty value or `0` leaves it on). Headless runs and tests never draw it: only the app's window branch turns it on (`victory_gpu::loading::enable`, `apps/victory/src/native_run.rs`).

- **Drawing.** `victory-metal/src/present.rs` draws it in the present pass, after the title's image, into the drawable only, as instanced rectangles (`overlay_vertex`/`overlay_fragment`, built from `victory-metal/src/overlay.rs`: a 5 by 7 bitmap font in the source, sizes from the drawable's height). No title texture is touched, so `VICTORY_DUMP_TARGETS` and the `VICTORY_COUNT_GREEN` probes (which read the title's image) do not see it. `victory-gpu` hands each present its frame through `PresentBackend::set_loading` (`native/title.rs`, the held present).
- **Picture** (`VICTORY_LOADING_IMAGE`). The indicator draws a picture of the user's own as its background: the file at `$VICTORY_LOADING_IMAGE`, default `$HOME/native-victory/assets/loading.png` (any format ImageIO decodes; the intended one is a 1024 by 768 PNG). It is never in the repo or the binary. The first frame that shows the indicator reads and decodes it (`victory-metal/src/loading_image.rs`, ImageIO through plain FFI, no new dependency) and makes one RGBA8 texture per surface; later frames reuse it. It is drawn over black, scaled to fit the drawable with its aspect ratio kept and centred (letterboxed), sampled with linear filtering; the bar and the text move to 90% of the way down and draw over it. A missing or undecodable file is one `loading image: none (...)` log line and the indicator is drawn as without a picture. Nothing is read when the indicator is off (`VICTORY_NO_LOADING=1`, headless runs, tests).
- **When** (a host heuristic, `victory_gpu::loading`): from the first presented frame until the host first encodes an indexed draw, a mesh dispatch or an indirect execution, or more than 12 draws in one title frame (`BOOT_DRAWS`, counted between two `PresentX`). The boot's own passes are three non-indexed draws a frame; the first content (the loading stars, right after the base archives load) is about 21 indexed draws a frame (see "What the boot waits on" and "The content draws"). Once hidden it never shows again in the run, so fades to black, the movie and cutscenes do not bring it back. The first compute dispatch (the colour-grading LUT, a few seconds before the stars) does not count. Draws dropped for want of a pipeline do not count either, so with a cold cache it stays up until content really encodes.
- **Progress** (monotonic, at most 99% while shown): the mean of the sources that have started, held at its best so far: DirectStorage requests finished (`modules/dstorage.rs`) against `EXPECTED_READS` = 4,000 (a quiet boot, 2026-11), and shaders the prewarm pool translated against the larger of those registered and `EXPECTED_SHADERS` = 21,600. With neither started the bar moves a segment instead. All counters are atomics; nothing takes the `TITLE` lock or a lock a title thread waits on.
- Tests: `victory_gpu::loading::tests` (estimate bounded, monotonic, indeterminate without sources; shown until content, never again; a frame of more draws than the boot's), `victory_metal::overlay::tests`, and `victory_metal::loading_image::tests` (the fit for wider and taller windows; a missing or undecodable file falls back), `present::tests::the_loading_picture_is_fitted_over_black_with_the_bar_over_it` (a generated PNG under `target/`, its colours read back), and `present::tests::the_loading_indicator_draws_over_the_title_image_and_nowhere_else` (an offscreen layer read back: bar pixels lit, every pixel away from the indicator the title's).

### The host's statistics overlay (`VICTORY_STATS`, `VICTORY_STATS_LOG`, the backquote key)

Off by default. In a window run, `VICTORY_STATS=1` shows the basic page from the start and `VICTORY_STATS=2` the detailed one; the backquote key (`` ` ``, `kVK_ANSI_Grave`) or the key left of 1 on ISO keyboards (`§`/`º`, `kVK_ISO_Section`) cycles off, basic, detailed. Neither key is mapped to the title's keyboard or pad (`apps/victory/src/window.rs`, `is_stats_key`); key repeats are ignored. `VICTORY_STATS_LOG=1` writes the same figures once a second as one log line (`stats t=... fps=...`, `key=value` pairs separated by spaces, the same keys every line, no spaces in values), headless runs too; `tools/macos/run-summary.sh` prints the median fps and the peak footprint from those lines. Headless runs never draw the overlay.

The basic page (the figures of the last second unless "so far"):

```
FPS 29.8  33.6 MS  SLOWEST 48.1 MS  FRAME 12,345
PER FRAME: 812 DRAWS  40 DISPATCHES  790 ENCODED  22 DROPPED
  MOST DROPPED: NO HOST PIPELINE (480/S)
SHADERS REFUSED 12  PREWARMED 21,000 OF 21,600
PIPELINES 3,410 (2,950 FROM CACHE)  9 PUT OFF
TRANSLATIONS 20,100 FROM CACHE  120 MADE
TEXTURES/S 120 MIB READ  80 MIB UPLOADED  14 MS
MEMORY 9.1 GIB FOOTPRINT  8.7 GIB RESIDENT
METAL 5.2 OF 21.3 GIB  CONSOLE MEMORY 13.5 GIB
CPU 4.1 CORES (TITLE 2.9 HOST 1.2)  87 THREADS
BUSIEST THREAD 96%  GPU BUSY 18%
SERIES-X  1920X1080 IN 1920X1080  STREAM OFF  FA80BB6E
```

- `FPS`, `MS`, `SLOWEST`: frames that reached the window (`try_present` succeeded, `native/title.rs`) in the last second, the mean time between them, and the longest gap between two. `FRAME`: `PresentX` calls so far (`queue.rs`), the number the 64-frame log lines carry.
- `PER FRAME`: in the last second divided by its `PresentX` calls: draws (all kinds) and compute dispatches the title recorded (`list.rs`, `totals`), draws and mesh dispatches the host encoded and draws and dispatches it dropped (`native/glue.rs`, `draw_counts`, the counters of `native draws so far`). `MOST DROPPED`: the most frequent reason given to `glue::trace_reason` in that second, counted only while statistics are on.
- `SHADERS REFUSED`, `PIPELINES`: `ShaderStats` so far (refusals, pipelines made, of them from the library cache, put off). They live under the `TITLE` lock, so the host's timer thread ("victory native host", which holds it every millisecond anyway) copies them when the sampler asks; the page shows the copy of the second before, `-` until there is one. `PREWARMED`: the prewarm pool's translated and handed shaders so far (`loading.rs`). `TRANSLATIONS`: `shader_cache::counts` (from the cache, translated in this run).
- `TEXTURES/S`: the texture-sync accounting (`native/textures.rs`, `SyncCost`): bytes read whole from title memory, linear bytes uploaded, and the time on the submitting threads (probes and uploads under the host's lock, plus the reading). Collected while statistics are on (or under `VICTORY_TRACE_TEXTURE_SYNC=1`, which also logs its own line); with both off it costs nothing more than before.
- `MEMORY`: `task_info(TASK_VM_INFO)` `phys_footprint` and `resident_size` (`victory_platform::process::memory`). `METAL`: `currentAllocatedSize` of the device against `recommendedMaxWorkingSetSize` (copied with the shader counts). `CONSOLE MEMORY`: the title memory the console profile gives (`console::title_memory`); the host does not count how much of it the title committed.
- `CPU`: `getrusage` user and system time of the process over the last second, in cores; `TITLE` and `HOST` sum the per-thread deltas (`task_threads`, `THREAD_BASIC_INFO`) of threads the loader started (labelled, below) or named `title-*`, and of the rest. `THREADS`: threads now. `BUSIEST THREAD`: the largest per-thread share, in % of one core. `GPU BUSY`: `GPUEndTime - GPUStartTime` of every command buffer the backend commits, summed over the second without counting overlap twice (`victory-metal/src/stats.rs`, from the completion handler each buffer already has).
- The last line: console profile, the presented image's size and the drawable's, `VICTORY_STREAM_PIPELINES`, and the commit the binary was built from (`apps/victory/build.rs` reads `git rev-parse` at build time into `VICTORY_COMMIT`; nothing runs git at run time).

The detailed page adds:

```
THREADS BY CPU (% OF A CORE)
   96%  TITLE-THREAD +0X1A2B30
   68%  VICTORY NATIVE HOST
   12%  DSTORAGE 3
REFUSALS SO FAR
  3  STREAM/GRAPHICS: TRANSLATION: ...
PIPELINES BY PATH (TITLE/HOST/REFUSED)
  STREAM/GRAPHICS=10/9/1 COMPUTE/COMPUTE=5/5/0
DSTORAGE 120 REQUESTS/S  85.0 MIB/S
LIBRARIES 2,950 FROM CACHE  12 CONVERTED
GPU FAILED BUFFERS 0  HELD WARNINGS 1  WAITS 120/S
TITLE WORK REFUSED 0
STATS GATHER 0.30 MS/S
```

- Threads: the five busiest over the last second. Title threads all have one OS name, `title-thread`; the loader labels each with its start routine as it starts it (`victory_platform::thread::set_label`, from `native::spawn_title_thread_with`): `title-thread +<rva>` in the title image (`watch::image`), else `title-thread <address>`. The RVA stays the same between runs of one build and points at the code. Host threads show their own names (`victory native host`, `shader-prewarm`, `dstorage N`, ...), a thread with none `thread <id>`. The title naming its threads itself (`SetThreadDescription`) is not served, so it is not used.
- `REFUSALS SO FAR`, `PIPELINES BY PATH`: `native/paths.rs` (refusals by origin, kind and reason; title pipelines, host pipelines and refusals by origin and kind). Host pipelines and refusals are counted while statistics are on (as under `VICTORY_STREAM_PIPELINES=1` or `VICTORY_TRACE_PIPELINE_PATHS=1`), so a page turned on late counts from then; title pipelines made are counted always.
- `DSTORAGE`: requests finished and their destination bytes in the last second (`modules/dstorage.rs`).
- `LIBRARIES`: `victory_metal::disk::counts` (Metal libraries from the disk cache, converted). `GPU FAILED BUFFERS`: command buffers Metal reported failed. `HELD WARNINGS`: "work held for a wait that does not hold" lines so far. `WAITS`: title segments that waited for a memory value before they ran, per second (`title::Stats::waited`). `TITLE WORK REFUSED`: pieces of work the host refused so far.
- `STATS GATHER`: what gathering the previous second took.
- Not shown: the mesh records' zero share needs `VICTORY_TRACE_RECORD_WRITERS` (it reads title memory at each present), so it stays with that switch.

How it runs: a thread "victory stats" at utility QoS gathers once a second (`victory_gpu::stats::gather`): atomics the host keeps, Mach calls for memory and threads, the copy of the title's figures. It never takes the `TITLE` lock. It formats the page into a `HudText` (`victory_backend::resources`); the held present (`native/title.rs`) checks a version number (two atomic loads a frame) and, when it changed, hands the new text to the backend with `PresentBackend::set_hud` (taking the text with `try_lock`: a present never waits). `victory-metal/src/present.rs` lays the text out once per text and drawable size (`overlay::hud`: top left, 2 drawable pixels a font pixel up to 1080 rows, one more each 540 rows, a black backing at 62% opacity) into a buffer, and draws that buffer each frame with the loading indicator's rectangle pipeline, now with source-over blending, after the title's image on the drawable only: dumps, `VICTORY_COUNT_GREEN` and tests never see it.

Cost, measured on an M5 Pro (arm64 tests): laying out a page of about 920 rectangles takes about 20 µs, once a second; a present with the overlay and one without both took about 8 ms to present and wait in the test (the difference is below its noise); gathering with 100 threads takes about 0.3 ms a second. While statistics are off the present path pays one relaxed load in `presented` and two in `hud_update`.

What can mislead: `FPS` counts frames shown, not frames the title finished (a present that found no drawable is retried, so a frame can be shown late; `FRAME` counts `PresentX`). `PER FRAME` divides by `PresentX` calls in the same second, which run ahead or behind the shown frames. `GPU BUSY` is the union of command-buffer intervals as they complete: a buffer that completes after a later one on another queue loses its time. `ENCODED` covers draws and mesh dispatches but not compute dispatches, which `DISPATCHES` counts as recorded. The thread split relies on names: a host thread named `title-*` or a title thread created another way would be counted on the wrong side. Tests: `victory_gpu::stats::tests` (each line from synthetic figures, unknown figures as dashes, the log line's keys, a busy thread measured by gathering), `victory_platform::process::tests` (footprint and per-thread CPU on this machine), `victory_platform::thread::label_tests`, `victory_metal::overlay::tests::the_statistics_text_has_glyphs_and_fits_the_drawable`, `victory_metal::present::tests::the_statistics_overlay_lights_its_text_darkens_its_backing_and_leaves_the_rest` (an offscreen layer over a synthetic image: off by default, text pixels lit, the backing darkened, every other pixel unchanged, off again).

### Where the title threads' time goes (`VICTORY_PROFILE_CALLS`)

`sample` cannot say whether a busy title thread runs the title's code or the host's: under Rosetta its stacks' leaves have no symbols and title frames bury the host's. With `VICTORY_PROFILE_CALLS=1` the host measures itself. Off by default; it turns the statistics sampler on (as `VICTORY_STATS_LOG` does, without the `stats` line) and writes its lines once a second at info level.

What is instrumented (`victory_platform::profile`, new files under `crates/victory-platform/src/profile/`):

- **Every title-to-host call through a stub**: the bridge (`victory-loader/src/native/bridge.rs`) marks a traced stub by bit 0 of its context word; with the profiler on, every stub the loader makes is traced (imports, `bind.rs`; every slot of every bridged method table, `bridged_table`, so the D3D12.X device, queues, lists, resources, fences and the HLE's own objects; `GetProcAddress` stubs, area `proc`; host callbacks, area `callback`). `victory_bridge_to_host` calls `profile::enter` after it switches GS to the host and `exit` before it switches back; `victory_bridge_win64` (host functions with float arguments) does the same. Off, the stubs are made untraced, so the bridge runs exactly the instructions it ran before (its existing `test r14, 1` branches).
- **Nesting**: a per-thread stack. A call's own ("self") time is its total less the totals of the timed calls nested in it, so title code called back from a host function, and the host calls that code makes, are not counted twice, and a wait inside a host call is not that call's work.
- **Waits**: imports whose names block (`WaitFor*`, `Sleep*`, `SleepConditionVariable*`, `SignalObjectAndWait`, `WaitOnAddress`, `GetQueuedCompletionStatus*`, `EnterCriticalSection`, `AcquireSRWLock*`, `_Cnd_wait`, `_Cnd_timedwait`, `_Thrd_sleep`, `_Thrd_join`: `profile::import_kind`) count as waiting, and so do marked places in host code: `fence wait (sleep)` (`glue::fence_wait`, a `SetEventOnCompletion` without an event), `pipeline wait (draw budget)` (`pipeline/make.rs`, a draw waiting for its pipeline within the frame's budget), `pipeline library name wait`. Add one with `static S: Site = Site::new(name, Kind::Wait); let _w = Scope::new(&S);`.
- **The host's locks**: `TITLE` (`glue::lock`, with `#[track_caller]` on `lock`, `with_title` and `with_list`, so each acquisition is named by the line that called `with_title`) and the submission order lock (`glue::submit`, `submit order`), through `profile::lock_timed`: the wait to get the lock (a `lock_wait` span inside the calling host function, taken off its own time) and how long it was held, per call site, every thread (the timer thread's `refresh` included).
- **The bridge itself**: the two GS switches of a crossing are system calls outside the timed span. At start the loader measures one crossing (`bridge::measure_crossing`: a call through an untraced stub less a direct call of title code, least of three rounds of 20,000) and the report charges each call through a stub that much (`bridge_pct`).

Time is `rdtsc` (Rosetta answers it from the system counter) calibrated against the wall clock by the reader: wall time, not CPU time. Each thread's CPU time comes from the sampler (`THREAD_BASIC_INFO`, once a second). What is left of a thread's CPU after host work and crossings is time outside host calls: for a title thread, the title's own code under Rosetta (and Rosetta translating it, and the host's signal handlers, which run outside any call). `CLOCK_THREAD_CPUTIME_ID` per call would cost about 0.2 µs under Rosetta (two a call), so it is not used.

The lines (figures made up for the example; `tools/macos/run-summary.sh` leaves them alone, grep ` profile`):

```
profile t=212.0 seconds=1.00 every=1 crossing_ns=340 threads=14 calls=402113 host_cores=0.71 bridge_cores=0.14 wait_cores=2.90 title_code_cores=1.02 lock_wait_ms=180.2 lock_held_ms=950.4
profile_thread tid=1234567 name=title-thread_+0x1a2b30 title=1 cpu_pct=94.0 host_pct=43.0 bridge_pct=8.1 outside_pct=42.9 wait_pct=5.0 calls=238000
profile_fn tid=1234567 rank=1 kind=work fn=d3d12_command_list+0x118_gpu::list::draw_indexed calls=200000 timed=200000 self_pct=31.0 self_ms=310.00 total_ms=360.00 mean_us=1.80 max_us=900.0
profile_fn tid=1234567 rank=2 kind=lock_wait fn=TITLE@list.rs:2210 calls=40 timed=40 self_pct=2.0 self_ms=20.00 total_ms=20.00 mean_us=500.00 max_us=1500.0
profile_lock rank=1 site=TITLE@glue.rs:189 acquisitions=60 wait_ms=21.00 held_ms=440.00 max_wait_us=1500.0 max_held_us=9000.0
```

- `profile`: the process. `calls` through the bridge (and waits marked in host code) in the interval; `host_cores`, `bridge_cores`, `wait_cores`: own time of host work, the crossings, and blocked time, summed over threads, in cores; `title_code_cores`: the title threads' CPU outside host calls; `lock_wait_ms`, `lock_held_ms`: every lock call site's waits and holds in the interval. `crossing_ns`: the measured cost of one crossing. `every`: the sampling rate below.
- `profile_thread`: each thread with host calls whose CPU (or host time) reached 20% of a core, busiest first: `tid` (the system-wide thread id, `pthread_threadid_np`, what tells apart title threads of one start RVA), the stats' label, `title=1` for the title's threads; `cpu_pct` its CPU, `host_pct` own time of host work, `bridge_pct` the crossings, `outside_pct` CPU less those two (the title's code), `wait_pct` blocked (wall time: a thread can be at 5% CPU and 90% waiting). All in % of the interval.
- `profile_fn`: the thread's top 12 sites by own time: `kind` (`work`, `wait`, `lock_wait`), `fn` (an import as `dll!symbol`; a method as `d3d12 <object kind>+<slot offset> <host function>`, the function named from the executable's symbol table, `victory_platform::profile::symbols`; a lock as `NAME@file:line`), calls, calls timed, own time (`self_pct`, `self_ms`), time with nested calls (`total_ms`), the mean of the total per call and the longest call.
- `profile_lock`: the top 12 lock call sites by time held plus waited, over every thread: acquisitions, total wait to get it, total held, the longest of each.
- `profile_section name=<section> ms=<own ms per second> calls=<n> max_us=<longest call>`: named sections inside the submission path and `ExecuteIndirect`, summed over every thread, by name, then `lock_wait.<site>` and `lock_held.<site>` for every lock call site. A section's `ms` is its own time (sections nested in it left out; `max_us` includes them). `submit.other` and `indirect.other` are what no other section of `ExecuteCommandLists` (`native::glue::submit`) or `ExecuteIndirect` took. The sections: `submit.texture.{jobs,probe_hot,probe_blank,prepare,read,hash,detile,upload}` (`read`, `hash` and `detile` also run on the `victory texture read` threads, so they can add up to more than `prepare`'s wall time), `submit.segments`, `submit.prep` with `submit.prep.{descriptors,root_args}`, `submit.passes`, `submit.residency` and `submit.residency.heaps`, `submit.encode.{compute,blit,clear,render}` with `submit.encode.render.{sanitize,draw,mesh,indirect}`, `submit.commit`, `submit.write_back`, `pipeline.lookup` and `pipeline.make`, `fence.wait` (a wait), `indirect.read_title` and `indirect.record.{draw,rects,mesh,dispatch}`; outside a submission, the timer thread's `timer.{pump,retired,completed}` (`completed` includes the write-backs of textures the GPU wrote), and `mirror.queued` and `reset.queued` (the views and resets queued for the next holder of `TITLE`, inside whatever site took it). Off, a section is one branch and reads no clock.

The detailed statistics page gets one line after the threads, for the busiest title thread: `BUSIEST THREAD: 43% HOST (TOP: DRAW_INDEXED 31%  EXECUTE 12%)  8% BRIDGE  33% TITLE  5% WAIT` (the two work sites with the most own time; `BRIDGE` only when the crossing was measured).

How to read it: a title thread at 94% CPU with `host_pct` near 60 spends its time in the host: the `profile_fn` lines say in which methods, and a `lock_wait` row or a large `profile_lock` `wait_ms` says it was the `TITLE` lock (then the holder is the `profile_lock` row with the largest `held_ms`). With `outside_pct` near 90 the time is the title's own code under Rosetta, and moving host work elsewhere will not help that thread. A large `bridge_pct` means many cheap calls: the crossing, not the work, is the cost.

Cost, measured on the M5 Pro (`victory-platform` `profile::tests::cost_of_a_profiled_call_and_of_the_clocks`, `victory-loader` `bridge::profile_tests`, `--nocapture`): off, `enter`/`exit` are 0.3 ns a pair (one load and a branch) natively and under Rosetta, and stubs are not traced at all; `lock_timed` off is a plain lock plus a branch (5.0 against 5.1 ns natively, 7.7 against 7.2 under Rosetta). On, a pair costs 8 to 17 ns natively and 26 ns under Rosetta; through the real bridge under Rosetta a traced call costs 27 ns more than an untraced one (733 against 705 ns for the whole `call_win64` round trip), against 318 to 346 ns for the crossing itself. At 10^6 calls a second that is about 3% of a core spread over the calling threads. `VICTORY_PROFILE_CALLS_EVERY=<k>` times one call in `k` per site (and every call nested in a timed one) and counts all; the report scales times by calls over timed calls (16: 14 ns a call more than untraced under Rosetta). The clocks under Rosetta: `rdtsc` 7 ns, `mach_absolute_time` 12 ns, `Instant::now` 21 ns, the thread's CPU time 190 to 210 ns.

What it cannot see: functions bound with no stub (`declare_direct`: `RtlCaptureContext`, `RaiseException`), host code that runs on a title thread outside any call (SEH dispatch in the signal handler, page-fault handlers), the title's own DLLs' exports (title code), and host threads' work outside the instrumented locks (their CPU is in the `stats` line's `top_threads`). Host work time is wall time: a thread descheduled inside a host call counts it as work. A wait that blocks inside host code not marked (an `OnceLock` another thread is filling, the converter's compile behind `make`'s `get_or_init`) counts as work. Imports whose names say they block count wholly as waits, their own CPU included. Calls nested past 64 deep are counted, not timed.

Tests: `victory_platform::profile::tests` (own and total time of nested calls, waits taken off the caller's work, per-thread tables merged and dropped when a thread ends, 1-in-k sampling scaled, a frame left by unwinding, the off path reads no clock and makes no table, a lock's wait and hold per call site under contention, the report's lines from synthetic tables, Rust symbol demangling, our own functions named from the symbol table, the cost), `victory_loader::native::bridge::profile_tests` (x86-64 only: arguments, Windows callee-saved registers and float arguments through both traced bridges, calls counted, a host call nested in a callback, the cost), `victory_gpu::stats::tests::the_detailed_page_adds_threads_refusals_paths_and_health`.

## Next steps, in order

1. Merging Wine's views for scatter maps. (`xmem` and `dstorage` are ported to macOS; a 32-bit `XMemAlloc` or `XMemVirtualAlloc` finds no address on macOS until the host executable is linked with a small `-pagezero_size`, since the default 4 GiB `__PAGEZERO` is the whole low range; and a committed page without access reports as reserved to `XMemVirtualQuery`.)
2. (done) Exceptions on macOS. Left: C++ exceptions (`__CxxFrameHandler`), a Mach exception port for host-code faults and debuggers, stack overflow.
3. (done) Thread notices, suspension, waits, locks. Left: mutexes, timers, `SetThreadContext`.
4. Files: `MoveFileEx`, disk space.
5. Move the remaining `cfg(windows)` HLE modules to compile on macOS with their Win32 calls behind `victory-platform`: `lifecycle` (window, `NSWindow`), `net`, `apu`/`audio` (CoreAudio), `media`.
6. Cheaper crossings: inline the TEB-only host calls (`GetLastError`, `TlsGetValue`, `GetCurrentThreadId`) in the stubs; batch crossings for hot calls.
7. Add `sig` to `HleExport`, generate bridge stubs from it (float arguments through the System V bridge, a recompiler-facing description).
8. Boot the real title loader path on macOS: `prepare`/`load_title_dlls` equivalents for the title's own DLLs, `runtime::set_main_image`, the `apps/victory` front end on macOS (`victory run --native`).
9. Metal backend against `PagePool`, and the recompiler against `NativeImage` and the bridge's register-file calling rule above.

### The C runtime (`host_posix/ucrt`)

`api-ms-win-crt-*.dll` and `ucrtbase.dll` resolve to Rust functions over libSystem, tried before kernel32's table. `vcruntime140*` and `msvcp140*` are not served by name: the title's own copies (C++ runtime, `__CxxFrameHandler`) are loaded from its folder; only `vcruntime140`'s kernel-table functions (`__C_specific_handler`) fall back to the host when the title ships none. The HLE `exit` runs the `atexit`/`onexit` handlers and flushes streams before ending the process on this path (`abort`/`terminate` do not). A title linked against the dynamic UCRT needs nothing else of it. The rules that matter:

- `wchar_t` is two bytes: wide strings are UTF-16 and the host's `wcs*` is never called. Narrow strings are UTF-8; `mbstowcs` and `wcstombs` convert, and fail with `EILSEQ` on a bad sequence or a lone surrogate.
- The counted copies (`strncpy`, `strncat`, their `wcs` and `_s` forms) read no further than their count: a counted source need not hold a NUL within it, such as a fixed-size field. The `_s` forms also stop at the room left in the destination (that many units without a NUL is already `ERANGE`), and an error empties the whole destination, as the CRT does, so a failed `strcat_s` leaves no old string.
- `printf` and `scanf` are our own engine (`ucrt/format.rs`), not macOS's. `__stdio_common_v{s,sn,f}{w,}printf[_s]` and `...v{s,f}{w,}scanf` read the Windows `va_list` (a pointer to 8-byte slots, floats as doubles), honour the MSVC option bits (standard `snprintf` behaviour, legacy NUL termination, ISO wide specifiers) and the `_s` buffer rules, and format `%ls %hs %S %C %I64d %I32d %zu %p %a`, `inf`, `-nan(ind)` as the CRT does. A buffer too small is handled per mode, as the CRT's headers pick it: legacy NUL termination (`_vsnprintf`, `_vsnwprintf`) returns a text that fills the buffer whole without a NUL and cuts a longer one without a NUL (-1); no option (ISO `vswprintf`, `_vswprintf_c_l`) always ends a cut text in a NUL (-1). No buffer with a count of 0 returns the length in every mode, the sizing idiom.
- `long double` is a 64-bit `double` in the Windows x64 ABI, so the `l` math forms and `nexttoward`'s target are doubles (`nexttowardf` steps toward its double target, not one rounded to a float).
- `strtod` and its relatives scale a hexadecimal float with one `scalbn`, so what `%a` writes reads back exactly down to the subnormals (`0x1p-1074`), and a zero mantissa stays 0 whatever its exponent (`0x0p2000` was read as an infinity).
- A function with a `float` or `double` argument is `extern "win64"` and declared to the bridge (`declare_win64`) when looked up; everything else is `extern "system"`. `lldiv` returns through the hidden pointer Windows passes in `rcx`.
- Callbacks (`qsort`, `bsearch`, `_initterm`, `_execute_onexit_table`, `signal`/`raise`, the invalid-parameter handler) are title functions called with `call_win64`. `qsort` is a merge sort over a copy, so an inconsistent comparator cannot panic the host.
- `strtod`, `strtof`, their wide forms and `scanf`'s floats set `ERANGE` for an underflow to zero (nonzero digits read as 0, such as `1e-400`) as for an overflow, as Microsoft documents; zero digits and subnormals do not.
- `FILE*` is a leaked 16-byte block the title never reads; behind it is a stream shared with the descriptor `_fileno` returns, over `files::translate` paths (so `G:\` works). Reads are buffered, writes are not. Text mode drops `\r` before `\n` on reads and writes `\n` unchanged. `_filelength`, `_tell`, `_eof` and their 64-bit forms return -1 with `EBADF` for a descriptor that is not open, as Microsoft documents. `_read` of a descriptor not open for reading returns -1 with `EBADF`, as Microsoft documents, not the 0 of an end of file. A failed seek leaves the position alone and sets `errno` as Microsoft documents for `_lseek`: `EBADF` for a bad descriptor, `EINVAL` for a bad origin or a position before the start of the file (`fseek` too).
- `_findfirst*`, `_findnext*` and `_findclose` set the `errno` Microsoft documents: `EINVAL` for a null file specification or out structure and for a `_findnext` that fails for a reason other than no more files (such as a bad handle), `ENOENT` when nothing (more) matches and for any `_findclose` failure.
- `errno` is per thread (`_errno()`), with the Windows numbers (`EDOM` 33, `ERANGE` 34, `STRUNCATE` 80). The math functions set `EDOM` for a NaN from numbers and `ERANGE` for an infinity from finite ones. `remquo` stores the sign of `x / y` and the low three bits of the quotient's magnitude (taken from `|x| mod 8|y|`, so they hold for huge quotients too). The checked `float` wrappers (the `unary!`/`binary!` forms such as `expf`, `powf` and `fdimf`), `ldexpf`, `scalbnf`, `scalblnf` and `nextafterf` check the result after rounding it to a float, so a float overflow sets `ERANGE`; `fdim`, `ldexp`, `scalbn`, `scalbln`, `_scalb`, `nextafter` and `nexttoward` set it on overflow too. Underflow (a result rounded to zero or a subnormal) leaves `errno` alone, for all of them.
- `rand` is the CRT's linear generator, per thread, seed 1: `srand(1)` gives 41, 18467, 6334 as on Windows.
- `argv`, `argc`, the command line and the environment come from the host process, or from `victory_hle::posix::set_command_line` (call it before the title's start-up code runs).

Locale is "C" only (`setlocale` rejects anything else; `localeconv` is the C locale's). A failed invalid-parameter check calls the title's handler if it set one and returns the error; it does not terminate. `_endthread(ex)` is not served (it needs an exit primitive in the loader's thread spawn); `_get_osfhandle`/`_open_osfhandle`, `_ecvt`/`_fcvt`/`_gcvt`, positional `%1$d` formats and the `_mbs*` multibyte-string family are not either. `ucrt::tests::every_ucrt_import_of_a_dry_run_is_served` checks a `--list-imports` output when `VICTORY_UCRT_IMPORTS` names it. The probe (`probe_ucrt` in `tests/fixtures/native-probe/probe.c`) links `ucrtbase.dll` and `api-ms-win-crt-math-l1-1-0.dll` and runs 17 checks under Rosetta.

## Descriptors changed after loading

A buffer or image descriptor whose dwords are not one load's consecutive dwords, though one of
them is loaded, was refused as "a descriptor changed after loading" (34 compute programs in the
story-load log of issue #123). The forms the translator reads stay as they were (a descriptor made
raw for byte accesses, `made_raw`). Any other is now refused naming the first dword that is not the
load's next one and what made it (`Tracer::changed`), after that text and a colon: "dword N is a
constant", "comes from another load or place in it", "masked or merged (s_and, s_or, s_bfi...)",
"added to (s_add, s_sub...)", "shifted, multiplied or extracted (s_lshl, s_mul, s_bfe...)",
"chosen by a select or a join", "is a program input" or "computed otherwise". Nothing new is
lowered: the next tester log tells which forms to lower (a V# base address moved by an offset in
dwords 0 and 1, the record count in dword 2, per the RDNA2 ISA's buffer resource layout).
One form is lowered: a buffer descriptor loaded whole except dword 1, which is the loaded dword 1
ANDed with a constant that clears the whole stride and nothing else (bits 16-29 cleared; the base
address bits 0-15 and the swizzle bits 30-31 kept; a partial clear may leave a stride, so it stays
refused), as in a real run's `s_and_b32` with 0xc000ffff, for a buffer access that
is not typed (`Tracer::stride_cleared`). With stride 0 the address is the base plus the offsets,
index × stride adding nothing (RDNA2 ISA 8.1.5): the access reads the loaded view raw and drops its
index (`Resources::unstrided`). Guess: the bounds stay the host view's size, which is the console's
when the title's V# checks raw bounds in bytes (OOB_SELECT 3 without swizzle: offset + payload >
num_records, in bytes with stride 0, ISA tables 33 and 35); OOB_SELECT 0 would put every access out
of range, and OOB_SELECT 1 would check the index against num_records on the console, a check the
dropped index no longer makes here. Typed accesses and other masks stay refused.
`addr_tests::a_descriptor_with_its_stride_cleared_reads_the_view_raw_on_the_gpu` (`victory-gpu`)
reads a structured view (16-byte elements) by index and offset on Metal: each lane gets dword
`lane`, not `lane × 4 + lane`.
`pipeline::changed_descriptor_tests` (`victory-gpu`) checks the refusal on the native host's own
path: the container made from the title's pieces, the host's options.
A mask or merge by a scalar ALU instruction names it and its constant operands (for a 64-bit one,
the half the dword is), for example "dword 1 masked or merged (s_and_b32 with 0x3fffffff)", or
"with computed values" when none is constant: a real run's 78 refusals at dword 1 (base address
bits 47:32, stride, swizzle in a buffer V#, RDNA2 ISA 8.1.5) need the exact form. These texts are
made at run time; refusals are `&'static str`, so each distinct one is kept for the program's life
(`resource::interned`).

Three forms, grouped from the game's dumped containers (an HDR-lighting run and a prologue
run):

* **"dword 0 computed otherwise" was no descriptor edit** (461 dumped containers, all the guessed
  pixel shaders of the HDR lighting chain). They are wave32 programs (`s_and_saveexec_b32`,
  `exec_lo`, `vcc_hi` as a spare SGPR) that also move the VCC pair as a 64-bit SGPR pair
  (`s_mov_b64 vcc, s[82:83]`). The wave-size inference took that move as a sure wave64 sign, so
  the program was built as wave64, a `v_cmp_* s[15:16]` wrote a 64-bit lane mask over s16, and the
  descriptor in `s[16:19]` read the mask. A 64-bit SOP naming VCC is now a weak wave64 sign
  (`graphics::infer_wave64`; one naming EXEC stays a strong one); with a wave32-only instruction
  the program is wave32. Guess: a wave64 program never uses the wave32-only instructions.
* **A descriptor made raw before a typed load that names its own format**
  (`tbuffer_load_format_*`, 961 dumped compute containers, "dword 1 masked or merged (s_and_b32 with
  0xc000ffff)"): the same made-raw words as above, read by bytes. That load is lowered as a format
  read of the raw view by bytes anyway, so the loaded view serves it. `buffer_load_format_*`, which
  reads the view's elements in the descriptor's format, stays refused: the cleared stride would
  change which element an offset names.
* The third form, a dword swapped into another register by three `s_xor` (about 150 of each
  dump), is lowered on main by `Tracer::xor_undone` (below).

## Known limits of this slice

- Only x86-64 hosts run title code; `native::image` also builds and tests on arm64.
- `host_posix` (kernel32 side) is a few dozen functions, enough for the probe, not a title; the C runtime is complete enough for a title that links it dynamically.
- `VirtualQuery` reports as `AllocationBase` the image or the region of ours (`VirtualAlloc`, `XMemVirtualAlloc`) holding the address, as `XMemVirtualQuery` does; only other memory gets the Mach region's base, which is where a run of one protection starts.
- `VirtualAlloc` reserves 64 KiB granules at 64 KiB boundaries (also for `MEM_COMMIT` alone with no address, as Windows does); `VirtualFree(MEM_RELEASE)` takes a base from `VirtualAlloc` only.
- `VirtualFree(MEM_DECOMMIT)` decommits the pages holding any byte of the range, and with size 0 the rest of the region (all of it from the base), as Windows does. A range that is not inside one region `VirtualAlloc` or `XMemVirtualAlloc` made fails with `ERROR_INVALID_ADDRESS`: it used to decommit whatever the host had there, and size 0 decommitted nothing.
- `VirtualFree(MEM_RELEASE)` of `XMemVirtualAlloc` memory, or of a range `XMemMapPhysicalPages` mapped into, gives its physical-page views back too (`xmem_posix::forget_physical`, as `XMemFreeDefault` does). It used to give back only the address space, so the freed pool stayed in the GPU's pool table and the aliases at an address the next allocation was given: two memories at one title address (issue #15).
- `VirtualFree(MEM_DECOMMIT)` over physical-page views (`XMemVirtualAlloc`'s pool backing, `XMemMapPhysicalPages`) keeps the views and makes them no access, instead of decommitting them (`xmem_physical::decommit`); the rest of the range is decommitted as before. Decommitting put anonymous pages in place of the pool's while the views and the GPU's pool table still showed the pool, so after a recommit the title wrote one memory and the GPU and aliases read another (issue #15). Windows only promises that a recommitted page reads zeros, so a page is zeroed when it is `XMemVirtualAlloc`'s pool backing and no other address shows it: no one else can read it. Other pages keep their bytes, since a page shown at other addresses (aliases, `map_alias`) is still read there, and pages `XMemAllocatePhysicalPages` made outlive their mappings (the title may map them again). Guess: the console keeps those pages' contents too; what it does is unknown, and `VICTORY_TRACE_OWNERS` names such a decommit. Zeroing touches every page it zeroes, also those never written.
- File calls (`CreateFileW` and the rest, `host_posix::files::win32_error`) report host errors as Windows does, from one table shared with other callers (`win32_errors::code`, the UCRT's `_dosmaperr` read backwards): `EMFILE` and `ENFILE` are `ERROR_TOO_MANY_OPEN_FILES`, `EBADF` `ERROR_INVALID_HANDLE`, `ENOMEM` `ERROR_NOT_ENOUGH_MEMORY`, `EXDEV` `ERROR_NOT_SAME_DEVICE`, `EINVAL` `ERROR_INVALID_PARAMETER`, `ENOSPC` `ERROR_DISK_FULL`, and as before `ENOENT` (`ERROR_PATH_NOT_FOUND` when the parent folder is missing too), `EACCES`, `EEXIST` and `ENOTEMPTY`. Any other host error is still `ERROR_ACCESS_DENIED`; those above used to be too.
- `FindFirstFile*` and `_findfirst*` match a pattern as Windows matches long names: it is first rewritten as kernel32 does (trailing dots and spaces dropped; a `.` before `*` or `?` may match the end of the name; every `?` matches one character, or none at a `.` or the end; a `*` before dropped dots stops at the name's last `.`), so `*.*` lists every file, `name.*` finds `name` too, and `*.` lists names without an extension. `<`, `>` and `"` in a pattern are those DOS wildcards. Checked against the long-name results of Wine's `test_FindFirstFile_wildcards` table, which runs on Windows too: the only differences are names Windows also matches by their 8.3 short names, which the host has none of.
- TLS images must be registered before the threads that use them; thread notices go to every registered image on every title thread.
- A `PagePool::map` over an existing mapping replaces it silently on macOS.
- `XMemMapPhysicalPages`, its scatter form and the GPU's `map_alias` map only over a region `VirtualAlloc` or `XMemVirtualAlloc` made, over views of ours, or over free address space (`xmem_physical::may_map`). Anything else there (the host's heap, a library, a stack) was replaced silently by the `VM_FLAGS_OVERWRITE` mapping; now the call fails, with one warning per run.
- The relocated-image test picks a free address and maps there a moment later; another thread could take it in between (it has not).
- The probe's `.tls` handling is hand-written (`_tls_used`, `_tls_start`, `_tls_end`), since it links no CRT. A real MinGW or MSVC title brings its own.

## Constant operands of packed 16-bit instructions

`v_pk_fmac_f16` (VOP2, no `op_sel`) with a constant source was refused ("a constant operand of v_pk_fmac_f16"). It now reads the constant as the 32-bit value its two halves come from, as the VOP3P path (`packed_src`) already did: an inline float constant is its f16 in the low half and 0 in the high one, an integer inline constant its sign-extended 32 bits, a literal its own two halves. Source: LLVM's assembler, not AMD's ISA text, which does not say: `llvm-mc -mcpu=gfx1030` (LLVM 23) encodes `0x3c00` as the inline constant `1.0` but needs a literal for `0x3c003c00`, and `0xffffffff` as `-1` but `0xffff` as a literal. The Windows GPU test `packed_fmac_reads_constant_halves` checks the translation on the host, not the console's result.

## Root signatures without a host `d3d12.dll`

`D3D12SerializeRootSignature`, its versioned form and `D3D12CreateRootSignatureDeserializer` call the host's `d3d12.dll` when there is one (Windows). On macOS `victory-gpu/src/rootser.rs` does both in Rust: it writes `RTS0` blobs (versions 1.0 and 1.1) and reads them back, bare or as the `RTS0` part of a DXBC container, into an `ID3D12RootSignatureDeserializer` whose description lives as long as the object. A malformed blob (truncated, an offset or count outside the blob, more than 4096 parameters or 2048 static samplers, a version other than 1 or 2, a parameter type above 4) gives `E_INVALIDARG` and no object. The AMD FidelityFX upscaler deserializes its root signatures at the first world frame (29 calls in testers' logs, which used to fail with `E_NOTIMPL`).

Guess: a 1.1 blob is returned as the 1.0 description, its range and root descriptor flags dropped, which is believed to be what Microsoft's 1.0 deserializer does. The Windows test `we_read_the_hosts_blobs_as_it_does` has Microsoft's serializer write 1.0 and 1.1 blobs, compares Microsoft's reader and ours on them, and settles it. Microsoft's blobs are DXBC containers with an `RTS0` part, which ours reads by the same path; our serializer writes a bare `RTS0`, which only our reader is given. The container parse rules (header fields, declared total, part bounds, duplicate fourccs) are pinned by `dxbc::tests` in `victory-shader`.

Further forms are taken at a join of several edges (27 November; met in the title's compute passes around its HDR scene colour, 1280x720, and its shadow pass). The console compiler reuses mask registers for descriptors and constants on paths the lanes leave by, so a join often holds data on an edge whose lanes never read it. `Lower::unneeded_edges` finds those (join, edge) pairs as a greatest fixpoint, once per program: every instruction reading the join is an AND or NAND with EXEC (or an `s_orn2` by EXEC) in the join's block with no lane of the edge in that EXEC as the edge brings it (their bits of the result are 0, or 1, whatever the join holds), and every later join taking it is on an edge those lanes do not take from the block, or is in the set itself (a nested if's else part writes the register again before any read; a loop passes it round), propagated backward by a dependency worklist with memoized `(block, pred, succ)` reachability so deep SGPR phi chains in large pixel programs do not re-evaluate `bools.meet` quadratically (`io::PrimMaskUses` likewise indexes SSA uses once across entry SGPR checks). Such an edge brings any bit. A first version searched this recursively to a fixed depth, which went exponential (9 s to minutes a program, time that feeds the watchdog); the fixpoint takes well under a second. A join argument no mask tracks but the structure knows as a lane function without opaque or quad atoms (a constant moved before the edge, `s_cselect` of -1 and 0 by SCC, a loop join that resolved) is each lane's bit of that function, unless another edge of the join brings a mask that may differ from it in a lane of this edge (`Lower::mask_differs_on_edge`): the console wave runs every path some lane takes, so where that edge's block ran the register holds its mask for the skipping lanes too (a constant 5 or 0 on the skip edge of an if whose body copies the saved EXEC: those lanes read 1 on the console; a back edge, from a block the join dominates, is left out, as its block runs after those lanes have gone on). Where the skip edge brings a join made in its own block (an if's then part writes the register and this edge skips the else part), that join is an atom the structure knows nothing of, so where the atom alone does not show the two agree, each edge into that block is weighed for its own lanes: the then lanes against what the then part wrote, the others against what they brought, and lanes brought a value not known differ wherever there are any. Without this the check refused 104 pixel programs whose then part writes -1 and whose else part sets the bits of the lanes outside it (`s_orn2` by EXEC), which read 1 either way (`lower::tests::a_then_parts_constant_on_the_else_skip_edge_is_weighed_for_its_own_lanes`, with the refusal of 5 against the saved EXEC beside it). Known gap: the older rule for a constant of every lane or none on the host's lanes (`s_mov_b64 s, -1`) has no such check, so a constant 0 there is still taken as the skipping lanes' bit (the ignored test `lower::tests::a_skip_edge_constant_of_no_lane_is_not_the_bit_either`). The check was tried on it and taken off: it refused pixel programs translated rightly for long (a loop with a per-lane break whose mask is only ORed with EXEC at the counter's exit, as `pixel_0313649a` at 0x5b8, where the lanes that broke early are in no such EXEC), which the structure cannot prove without knowing a loop's passes. The first version lacked this check and translated that case wrongly, which the Windows-only `synthetic_tests::a_compare_mask_joined_with_data_on_the_skip_edge_is_0_there` caught in CI; `lower::tests::a_skip_edge_constant_is_not_the_bit_where_the_arm_keeps_the_skipping_lanes` is the same case on every host, inside a uniform loop's body besides. With these the HDR pass (`5f8b2e3b`), the small pass beside it, the two indirect passes and the shadow pass's wave32 program translate offline; the shadow pass's wave64 program stops at LDS in a split wave instead. A run on 27 November with the first rules had the HDR target go from 8 draws a frame and black to about 60 draws, lit over 0.2 to 0.4% of the image (max up to 5,800): still dim, as the G-buffer before it is mostly black and 240-odd forward draws into it are refused. The rules were found with an adviser's study of those programs. Tests (`victory-gpu`, Metal), in `split_wave_tests`: the positives `data_joined_into_a_mask_seen_only_anded_off_at_a_later_join_is_not_needed`, `data_joined_into_a_mask_whose_lanes_write_it_again_in_an_else_is_not_needed`, `a_mask_join_read_by_two_ands_with_execs_its_skipping_lanes_are_not_in_is_theirs_at_zero`, `a_mask_a_uniform_loop_carries_round_anded_off_is_not_needed`, `data_joined_with_a_mask_nanded_with_exec_is_set_for_lanes_outside_it`, `a_mask_selected_by_scc_is_scc_for_every_lane`, `a_mask_selected_by_scc_joined_with_data_nanded_with_exec_is_each_lanes_bit`, `a_mask_of_the_lanes_leaving_a_loop_by_a_uniform_exit_holds_them`, `a_mask_moved_to_every_lane_before_a_branch_to_a_join_holds_their_lanes`, `a_mask_anded_with_an_exec_its_skipping_lanes_are_not_in_is_theirs_at_zero`; and negatives that must stay refused (reads by `s_or` or `s_xor` with EXEC, a select of an address by SCC).

The G-buffer's six 32-lane compute programs (`4359f972`, `d8ff071a`, `e456bd43`, `3a137e94`, `5e820fc2`, `c56c4093`; 27 November) stopped at the head of one waterfall loop over descriptors, at about 0x1e4, with the same refusal. Two things the structure did not know caused it. (1) A 32-lane program makes two masks at once with `s_mov_b64 s[10:11], 0` or `s_bfm_b64 s[10:11], 32, 32` (none, and every lane). These are now constants for each half (`const32`), and a 32-lane value that a lane-width operation does not make falls through to that check. (2) VCC holds a mask from before the loop, and the loop copies it to another SGPR and back inside an if. At the loop head, every edge brings either VCC, a copy of it, or a join of those. `Lanes::unchanged` (`structure.rs`) follows that web of joins and `s_mov` copies (at most 64 values), and when it ends in one value, the join is that value. This is plain SSA equality: `s_mov` ignores EXEC, so lanes need no reasoning. With both, all six translate offline. Over the 1,756 refused compute programs, 51 more translate (347 to 398) and none regress. Tests (`victory-gpu`, Metal), in `split_wave_tests`: `a_mask_a_32_lane_wave_starts_as_a_pairs_constant_holds_the_lanes_ored_in` (both constants), `a_mask_a_divergent_loop_copies_away_and_back_is_the_mask_it_entered_with`, and the negative `a_mask_a_divergent_loop_replaces_is_not_taken_as_the_one_it_entered_with`. In that negative, the copy back is of another mask: it stays refused, or runs right.

## Lane masks holding lanes elsewhere, read as data

A lane mask read as a number is the ballot of its lanes' bits where it is written; a mask that also holds lanes not running there (a complement, a copy made where EXEC is not known) is instead the scalar operation that writes it, applied to its operands' numbers (`Lower::mask_number`). Where that is not possible the refusal now says why: "a lane mask holding lanes elsewhere read as data: " then "in a mesh, hull or geometry program" (any stage but compute, pixel and vertex), "a program input", "not written by a scalar ALU instruction", "written by a scalar instruction of the other width" (a `_b32` operation in a wave64 program, such as `s_and_saveexec_b32`), "the EXEC a saveexec keeps, or a mask written with EXEC", "shifted on the host's lanes", "an operand no SGPR or constant gives" or "a scalar operation not modelled". The story-load log of issue #110 (Series S) has three compute programs refused with the old, single message; the next log says which of these they are. Of the forms tried by hand in a wave64 compute program (`s_and_saveexec_b64`, `s_orn1_saveexec_b64`, `s_brev_b64`, `s_wqm_b64`, `s_cselect_b32`, `s_mov_b32` and `s_not_b32` of `vcc_lo`), only `s_and_saveexec_b32` reaches this refusal; the others lower.

`Lower::mask_number` also lowers `s_*_saveexec` (saved incoming `EXEC` in `sdst`, combined mask in `EXEC`), `s_*_wrexec` (including `andn1` and `orn1`, clearing high bits above 31 on 32-lane host waves when complementing), `s_bitset0`/`s_bitset1`, `s_bfm`, `s_brev`, `s_quadmask`, and `s_wqm` (`Lower::wqm_word`, also supported in `Lower::salu` on plain scalar data, with `Lower::mask_dword` routing `Atom::Quad`-bearing masks through `mask_number` rather than the `true` derivative shortcut). On `MaskData::Host` (pixel and vertex), `Atom::Opaque` enables `mask_ok` once `is_host_wave_mask` holds so `s_lshl` of `1` by a host lane index (`1 << s_ff1`), no-op zero shifts, and `s_bitset0`/`s_bitset1` by a host lane index lower when written directly to `EXEC`, and `SCC` of `s_wqm` evaluates `src != 0` (`s_wqm(x) != 0` iff `x != 0`), while reading console-lane-ordered bit patterns directly stays refused (`emit::mask_tests::wqm_bitset_bfm_brev_quadmask_and_saveexec_masks_lower_as_data`, `emit::mask_tests::host_lane_masks_allow_wqm_scc_and_ff1_exec_shifts_while_rejecting_lane_order_bits`).

"A program input" was also what a loop's join gave, as the join has no defining instruction: a structurized loop keeps the lanes still looping in an SGPR beside EXEC (a copy of EXEC before the loop, `s_andn2_b64 s, s, exec` and its SCC for "does any lane loop on?" at the head, `s_andn2_wrexec_b64 s, s` at the back edge, which writes the same result to both). Where the structuriser could not prove that every lane arriving at the head has its bit set (an outer loop with lanes that broke out makes the arrivals unprovable), the head's SCC was a number of that join and was refused. That join is EXEC at the head: on every edge it takes EXEC's own incoming value (a copy, or the same `_wrexec` result), so it now counts as the head's EXEC mask and a ballot there gives it (`structure::Lanes::exec_copies_at_joins`). Found on the world's lighting compute `9e5a12054881a74d` (#258), the only writer of a 1280x720 R11G11B10 target the host otherwise never wrote; that program then stops at the next refusal, the lanes that broke out of a loop read back through copies ("a lane-mask join of an untracked mask: data whose high dword is not known"). Of 4,129 refused containers dumped at boot (27 November, Series S), the 15 refused as "a program input" are all such joins; only that compute one changes. Test: `mask_tests::a_loop_register_that_is_exec_on_every_edge_is_exec_at_the_head` (two nested loops of this shape; the inner loop's register was not the head's EXEC mask before).

That program's next refusal was a join, not the lanes that broke out: after a loop that an EXEC skip (`s_cbranch_execz`, `s_cmp_eq_u64 exec, 0` and `s_cbranch_scc1` once lockstep rewrites it) can jump over, an SGPR that holds the loop's mask on one edge and leftover data on the skip's (descriptor dwords, the high one with no value) is read only ANDed with EXEC. On the skip's edge that EXEC is the one the skip found empty, so the AND keeps no lane whatever the SGPR holds: the edge is not needed (`Lower::unneeded_edges` now knows that edge, where the lane algebra could not prove it), and a join that lockstep takes as a number no longer asks for that edge's dwords first. Measured offline (27 November) on the 4,129 refused containers of a boot run: with both changes 28 compute programs translate (`9e5a12054881a74d`, `2fcb1ef0e54c7df4`, an HDR writer, and `113a4779d954d6d2`, `a81f1b5bb0d7ba01`, `dd1d8e07445421e6` among them), 2 more stop at a later refusal, nothing else changes; Metal made the compute pipelines of 21 of the 28 (not run) and the host refused the other 7 as "needs view addresses or write marks". Test: `gfx_refusal_tests::a_join_read_only_with_exec_needs_nothing_from_an_exec_skip` (refused before as "data whose high dword is not known").

### LDS atomics that return a value in lockstep groups (`VICTORY_LDS_ORDER_RELAX`)

Default off. A compute program of several console waves that runs in lockstep (`emit/lockstep.rs`) and holds an LDS atomic that hands back the old value (`ds_*_rtn_*`, `ds_cmpst_*`, as the defrag relocation passes do) is refused (`LDS_ORDER`): the console orders a wave's lanes there, the two host waves of a console wave run theirs apart. `VICTORY_LDS_ORDER_RELAX=1` (`Options::lds_order_relax`) translates them instead, on the argument that the language orders no threads there (`docs/defrag-crosslane.md`). Risk: untested in game, and one synthetic judge run hung with it, so it stays off until a game run says otherwise. The option is part of the translation cache key (the key is the `Debug` of `Options`), so translations made with and without it never mix.

## Shader and pipeline cache on disk (native path)

On by default; `VICTORY_NO_SHADER_CACHE=1` turns it off (an empty value or `0` leaves it on). Everything lives under the cache folder (`cache_subdir("native-shaders")`, for example `~/.cache/victory/native-shaders/<translator>/`), never in the repo, and is never sent anywhere. Three layers, each written to a temporary name and renamed:

- **Translations** (`translated/`, `victory_gpu::shader_cache::native_shader`): the `HostShader` of a console container, including `table_entries` and `splits`, keyed by the container's bytes, the translation `Options` (rectangle lists, extra and copied parameters), and the build key (`victory_shader::SOURCE_HASH`, the text of `shader_cache.rs` which defines the encoding, the loop limit, and the translator's environment switches that are set, `victory_shader::emit::TRANSLATION_SWITCHES`: `VICTORY_DEBUG_*`, `VICTORY_NO_LOCKSTEP` and `VICTORY_NO_REJOIN`). Before the switches were in the key, a debug switch did nothing on a warm cache, and a translation made with one was served to later runs without it. The folder is named by the start of the build key, so a changed translator reads nothing old and old folders can be deleted whole. It is the same store and encoding as the Wine path's (`use_shader_cache`), in its own folder; the encoding now carries `table_entries` and `splits` too. A refusal is stored with its reason.
- **Libraries** (`metal/`, `victory_metal::disk`): the converter's metallib and shader stage, keyed by the DXIL, the root layout, the entry name, the format, the dual-source and integer-target switches when they are on ("Integer colour targets") and the converter itself (its path, size and modification time). Each file has a magic and a checksum; a damaged file is a miss and is converted again.
- **Pipeline states** (`metal/pipelines-<gpu>.metalarchive`, `victory_metal::archive`): an `MTLBinaryArchive` of the compiled compute, render and mesh pipelines. A pipeline is looked up with `FailOnBinaryArchiveMiss`; on a miss it is compiled as before and added. A `pipeline-archive` thread serialises the archive every 5 s while pipelines are added (a write takes about half a second, and a cold world frame's thread waited for 21 of them, 10 s), and the backend does when it drops. Metal refuses an archive from another GPU or OS version; it is then replaced by an empty one. Limit: a run killed within 5 s of its last new pipeline loses those pipelines. Guess, marked in the code: Apple does not say an archive may be added to while another thread reads it, so adds hold a lock that lookups and the write share (`Archive::changing`), and a compile after a miss does not name the archive.
- **Pipelines off the frame** (`Metal::create_compute_pipeline_within`, `create_render_pipeline_within`, `metal::within`, `Title::compile_wait`): a cold first world frame made about 210 compute pipelines one after another on the render thread, 97 s of Metal compiles and 10 s of library conversions in a 122 s pause; with only those moved off it, the same frame still ran into the title's 30 s watchdog on the library conversions and compiles of some 800 render and mesh pipelines. Every compute, render and mesh pipeline is now converted and compiled on a `pipeline-compile` thread (as many as cores, taking the pipeline asked for last first: that is the one a frame may be waiting for), and the device has `shouldMaximizeConcurrentCompilation` on. The frame that first asks for a pipeline waits for it only while it has budget left (`prewarm::FrameBudget`, the 10 s of the translations above); past it, it waits 20 ms a pipeline, which is enough for one the disk cache and the archive hold, so a warm frame that outlasts its budget still puts none off, until one is not made in that time; then not at all (`glue::compile_wait`; 20 ms each for 800 would be 16 s, and a fixed 2 s of them made each later cold frame 12 s instead of 10). A guessed pipeline is logged (`guessed pipeline`) once it is made, not at each draw that asks for it meanwhile. Past that the draw or dispatch is dropped that time, nothing is cached (`ShaderStats::put_off`), and a later one picks the pipeline up once it is made, without waiting (a first version waited again inside each later frame's budget, and the frames after the first stalled 10 s each in turn); the ones put off compile side by side meanwhile. The log says `pipelines put off for their compiles so far put_off=<n>` at each power of two. As with translations this is a host policy, not console behaviour: a pass the title runs once in such a frame stays undone. The 10 s compile deadline and crash memory of render pipelines cover compute and mesh pipelines too (#243); the deadline is 60 s now that compiles run side by side off the frame (a cold world frame's took up to 15 s each), and the slow-compile and at-submission archive writes of #243 are the `pipeline-archive` thread's. Tests: `metal::tests::a_pipeline_still_compiling_is_picked_up_later`, `shader_tests::a_compute_pipeline_put_off_is_made_by_a_later_use`, `shader_tests::render_pipelines_come_from_the_translated_shaders_and_the_streams_state`.
- **Old builds** are deleted: each run stamps its build folder (`last-used`), and a background thread at start-up deletes all but the three used last, its own always kept, and never one stamped within the hour (both `game-run.sh` slots share one cache folder, so another run may still be using it) (`shader_cache::prune`; each is about 400 MB). Only folders named by 16 hex digits are touched. The Wine path's folders are not pruned, since asking Wine for file times has hung its workers (#50). Test: `shader_cache::tests::old_build_folders_are_pruned`.
- **Reading the log.** The `native shader translation ms=.. hit=..` and `metal: library conversion .. ms (.. from the disk cache: ..)` lines are written only for work of 20 ms or more, which a hit never takes, so every such line says `hit=false`, even when nearly everything hits. That is what made a tester's warm runs look as if they missed everything. `VICTORY_TRACE_SHADER_CACHE=1` adds a `native shader cache so far` line to each frame log (every 64 frames), with `shaders_cached` and `shaders_translated` (translations from the cache and made, `shader_cache::counts`) and `libraries_cached` and `libraries_converted` (Metal library lookups that found or missed their entry, `victory_metal::disk::counts`). We checked the keys on our own logs (27 November, about 20 groups of runs that share a slot and a build folder). Each group's first run had 3,600 to 4,600 slow translations, and the later runs of the same build had 0 or 1. The exceptions (52 to 790) were shaders the first run never reached: the cold run was killed by the watchdog before prewarming finished, or the warm run went further. Most of those containers had never missed before. No key part changes between runs: the container's bytes, the `Options` text, the build key (the translator's sources, `Cargo.lock`, the compiler, this encoding, the loop limit), and, for libraries, the DXIL, the root layout text, the entry and the converter's path, size and mtime. A run is cold again after any change to `victory-shader` (except its `*_tests.rs` modules, which `build.rs` leaves out of the hash; `tests::test_modules_are_test_only` checks each is declared under a `cfg(test)`), `Cargo.lock` or `shader_cache.rs` (a new build folder, Metal libraries included), and in each `game-run.sh` slot, which has its own cache folder. Warm runs that still hit the title's watchdog (+0x23cf683, then +0x55e56f8) had no slow translations or conversions. Their world frames' first binds ended 23 to 27 s before the fault, and nothing was presented after that, so the stall there is not shader work. Test: `shader_cache::tests::a_second_run_reads_the_first_runs_translations`.
- **Compiler crashes** (`metal/crash-<key>`, `victory_metal::disk::remember_crash`): Metal's compiler service crashes on some pipelines (`XPC_ERROR_CONNECTION_INTERRUPTED`, or `Compiler encountered an internal error` on macOS 15; see [#181](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/181)), and Metal retries before it reports the crash: about 0.7 s a pipeline on macOS 27, about 30 s on macOS 15, on the frame. The same seven G-buffer pipelines crashed it in every run of the world (`vertex a1785729710c22b3 pixel 80b896aafd2ec5f4` and six others), so the crash is the pipeline's, not the load's. Render, mesh and compute pipelines each compile on a thread of their own (`archive::compile_render`, `compile_mesh`, `compile_compute`); one that takes over 60 s is refused for the run (10 s while the frame's thread waited for it; see "Pipelines off the frame"). A crash, reported in time or after the deadline, is remembered by the stage DXIL and the OS build (`kern.osversion`), so later runs refuse the pipeline at once ("Metal's compiler crashed on it on an earlier run"). An OS update, or deleting the files, tries them again. Shortcut: a pipeline that compiles correctly but takes over 60 s is refused for that run and isn't archived.

- **Put-off dispatches are held, not dropped** (`VICTORY_PUT_OFF_DROPS=1` drops them as before). A cold world entry after a translator change put off some 9,000 pipelines (empty Metal library cache and archive); one such run on 27 November presented its last frame at title frame 1644 and then submitted nothing for over a minute (0 draws, 0 dispatches, GPU idle, nothing held: `held_waits=0 held_warnings=0`) while one title thread ran at 99 %: and two other cold runs of the same code entered the world. A cold run with the change below stopped the same way (title frame 1863): `sample` puts the busy title thread at image+0x31962, inside a call to image+0x50eb750, an inlined hash-table lookup that probes group after group for its 32-bit key with no exit for an empty slot, so it never returns when the key is missing. That stop is the title's own CPU loop over a table some earlier step should have filled, not a wait for the GPU: not explained yet, and not fixed by what follows. What a dropped draw or dispatch takes with it is its own writes only: the list's value writes (`Cmd::Fill`), copies and the queue's fence signals stay in the list and run (`title_tests::a_refused_pipeline_drops_its_work_and_nothing_else`), and #317 pays a refused piece's fills on the CPU. But the dispatch's own writes are lost: in two traced frames of that run 1,850 dispatches of 628 compute programs that were not refused were dropped for their put-off pipelines, and a title that polls a counter a compute pass advances, or a pass another queue reads, never sees it. So a dispatch whose pipeline the budget puts off (for its translation or its compile; `glue::compute_pipe`) is now recorded with a `list::LaterCompute` in place of the pipeline, and the list segment it is in is held on the CPU (`hold::World::runnable`), with everything behind it on its queue, signals included, until every such pipeline is settled. `Title::pump` (at each submission, signal and wait, and from the host's timer) settles them through `glue::settle_later`, which waits for nothing: made by now, or refused (that dispatch alone is then dropped, `host::LATER_REFUSED`), or asked again next time. The title is not held while it records; it waits only where it waits for that queue's fence. One still not made after 20 s is logged once (`title::LATER_LIMIT`) and still held, not dropped: the hair's compute `b22a16a178976e1b` accumulates its output over the dispatches of one frame and runs once at world entry, and two runs of the same build showed the full ponytail when none of its dispatches was dropped and a bald head when 10 were (put off, first bound at frame 2079): a dropped dispatch costs the rest of the run, a long frame does not. Every put-off pipeline is settled in the end (made or refused). Draws put off are still dropped: what they write is an image, which the next frame draws again. Thread-count dispatches (`DispatchX` with thread counts) are still dropped: their group count depends on the pipeline. Counter: `Stats::later`. Tests: `tests::a_put_off_dispatch_is_held_until_its_pipeline_is_made_and_loses_nothing`, `hold::tests::a_segment_that_may_not_run_yet_holds_its_queue_and_signal`.
- **The warm-up makes the Metal libraries and the pipelines too.** Measured on the M5 Pro (15 threads, 27 November): translating and converting the 19,105 containers of a dumped corpus took 98 s from an empty cache (16,266 libraries converted); with translations and libraries cached, the 1,547 pipelines a cold run listed took 52 s (205 more libraries, the integer-target and dual-source forms). A run does part of this itself: the prewarm pool converts each shader it translates to its library too (`pipeline::prewarm_libraries`; `VICTORY_PREWARM_LIBRARIES=0` turns it off), during the title's load, so a run with an empty cache no longer converts some 2,000 libraries while its first world frame binds their pipelines. A change under `crates/victory-shader` changes every translation's DXIL, so the next run starts with no Metal library and no compiled pipeline it can use: one such world entry converted 1,950 libraries (970 from the cache) and made 1,725 pipelines (84 from the in-memory cache), and put off 9,156 of them. `victory translate --cache <corpus>` now converts each translated container to its library as well, through the library cache a run reads (`<cache>/native-shaders/<build>/metal`, keyed by the DXIL, the argument layout the host binds it by, `Binding::layout`, and the converter's identity), on the same threads (`shaders::LibraryWarmup`; `VICTORY_WARM_LIBRARIES=0` translates only). A pixel shader's forms for integer targets or a second blend source depend on the draw, and are made with the pipelines. Pipelines depend on the draw's state, so they come from a list: each pipeline a run makes of a stream description is appended to `pipelines.txt` beside the build folders (`native::pipeline_list`: `compute <hash>` or `render <stage>:<hash>,... <state>`, the containers' short hashes and `Graphics::record`), which names containers and states and so outlives a translator change, as `first-binds.txt` does, while Metal's archive does not. A run reads the list at start-up and makes each listed pipeline on half the cores at the utility QoS class (`pipeline-list` thread, `PipelineBuilder` of the backend: converted through the library cache, then from the archive or compiled and added to it), once the title has registered its shaders (`pipeline::registered`), so the world finds them made; the log says `pipeline list: making the pipelines earlier runs made` and `pipeline list: done made=... skipped=... failed=... never_registered=...`. The warm-up makes them too from the corpus, last; the archive is the GPU's own (`pipelines-<gpu>.metalarchive`), so that part helps only on the Mac that runs the title. Console states (made from the draw's targets) and guessed ones are not listed. `VICTORY_PIPELINE_LIST=0` neither writes nor reads the list. Tests: `pipeline_list::tests::records_round_trip_through_the_list`, `listed_pipelines_are_made_and_missing_shaders_are_skipped`, `state::tests::a_state_round_trips_through_its_record`.
- **Prewarming** (`VICTORY_NO_SHADER_PREWARM=1` turns it off): each distinct shader the title registers is handed to the `shader-prewarm` threads (all cores but two, at the utility QoS class so the title's threads go first; a title thread that waits on a translation one of them holds lends it its priority) that call `Shader::native()` and drop the result, so translation happens during the title's load, off its threads. Without it the first world frame binds about 1,300 pipelines for the first time and translates each inline on the render thread; large compute shaders take 190-600 ms each (mostly structurisation), 60-70 of them add up to 25-29 s, and the title's own 30 s watchdog kills the game. `native()` is a `OnceLock`, so a bind that beats the pool waits for or does the translation itself, as before. The log says `shaders prewarmed n=<n> pending=<queued> dxil_mb=<held>` at each power of two; `dxil_mb` is the DXIL the prewarmed translations keep. Measured cold on an M5 Pro (series-s, 2026-11-27): the title registers about 21,600 shaders, the pool spends about 640 CPU-seconds on them (two thirds in the ~700 compute shaders of 64 KB or more; there are no larger pixel or vertex shaders), and the translations keep about 40 MB of DXIL while their containers are let go, so the prewarm adds no measurable peak memory (peak RSS 9.1 and 13.9 GB with it, 16.0 and 16.4 GB without; the spread between runs is larger than any effect). The world frame came 3-87 s later with it in those runs, within the spread of runs without it (158-202 s). The pool takes first the shaders an earlier run bound (`victory_gpu::prewarm`). Each first bind adds the shader's short hash to `first-binds.txt` in the cache folder, beside the build folders. It names containers, not translations, so it outlives a translator change. The list is rewritten every 64 new entries through a temporary name, so a run the watchdog ends loses at most 63, and it holds at most 16,384. The next run reads it and queues those shaders ahead of the others, in the title's order within each queue. The log says `shader prewarm pool started threads=<n> first_binds=<listed>`. Tests: `prewarm::tests::shaders_bound_before_come_first`, `the_pool_leaves_two_cores`, `the_list_keeps_earlier_runs_and_adds_this_ones`. For a run with no list (a tester's very first run), each frame has a budget of 10 s of wall time from its first new host pipeline (`glue::pipe`, `prewarm::FrameBudget`). Wall time, because the frame's thread also translates inline elsewhere (rectangle lists, extra parameters, thread counts): a first version that counted only the time spent making pipelines began putting them off 23 s into the frame. Once the budget is spent, a pipeline whose shaders are not translated yet is put off: its draw or dispatch is dropped that time, the result is not cached (a later draw makes it), and its shaders go to the front of the pool. The log says `pipelines put off for their translations so far put_off=<n>` at each power of two. This is a host policy, not console behaviour. It drops work only in a frame that would otherwise be held past the title's 30 s watchdog. A pass the title runs only once in such a frame stays undone. Guessed graphics pipelines' rectangle-list and extra-parameter translations (`glue::guess`) and thread-count compute translations (`glue::thread_pipe`) are budgeted the same way. Once the budget is spent, one that is not made yet (`Shader::rect_ready`, `Shader::threads_ready`, or not on disk, `shader_cache::native_present`) runs on a `shader-put-off` thread, one per variant at a time, and the draw or dispatch is dropped until it is done. In a warm run on 27 November, one such extra-parameter translation took 114 s inline in the world frame. Test: `prewarm::tests::each_frame_has_its_own_budget`.

- **Pre-flight check** (`victory translate --cache <corpus> --check [--pairs <file>] [--save <file>] [--baseline <file>]`, `apps/victory/src/warm_check.rs`): run it before a game run, with the environment the run will have (`VICTORY_WAVE_FALLBACK_HASHES`, `VICTORY_MESH_FIT` and the other translation switches go into the options as in the run). Every distinct container is translated through this cache, every compute program is converted by the Metal Shader Converter and built as a dispatch builds it (its root layout, `shaders::build_compute`), and every mesh and pixel pair of `--pairs` is built with the layouts a draw binds them by. The target state is a stand-in (one RGBA8 target, no depth), so a pair that fails only for a draw's real state is not caught (`shaders::build_mesh`). It prints one table: containers and pairs, translated, pipelines built, refusals by the translator, the converter (`IRError code ...`) and Metal, each by reason, the ten slowest containers (translation plus build; only a cold cache times translations), and the wall time. `--save` writes each outcome; `--baseline` with such a file exits non-zero when anything that translated or built there does not now, so a translator change is judged by one run. `tools/macos/mesh-pairs.sh <run logs>` extracts the pairs a run logged (`shader="mesh <hash> pixel <hash>"`). Without `--check`, `--cache` only translates. Tests: `warm_check::tests`.

A program with register-relative moves (`v_movrel*`, `v_swaprel`) is structured once fewer (`range::build`): its form with unbounded moves was structured first even when the bounded form was used. On synthetic programs of about 18,000 words with one such move, `range::build` went from 195-204 to 160-165 ms (nested branches) and 78-85 to 65-68 ms (shallow ones), release build, M5 Pro. Programs without such moves were structured once already. A program whose unbounded form does not structure is now tried bounded too.

Slow work shows in the log: a translation or a conversion of 20 ms or more logs `native shader translation` / `library conversion` with whether the disk had it.

Translations of 20 to 40 s (27 November; 44 to 48 KB pixel shaders) were lowering done over: `lower_graphics` lowered the whole program again for each join with an incoming value that has no DXIL form (574 times for one shader), and `fill_phis` now reports all the joins a pass finds, so two passes do. The shaders were refused in 30 ms until descriptor tracing followed dwords swapped by XORs, and then reached this. `descriptor_data` also searched every descriptor's sources for each load read as data: one table (`load_use`), worth about a tenth of the heaviest translations. The walk in `live_edges` is bounded separately (see "Liveness of phi edges"). A program with several such joins may now be refused for another of them than before, so tallies of refusals by reason shift without any shader changing between translated and refused. Test: `joins_without_a_value_are_found_in_one_pass` (`gfx_refusal_tests`) bounds the passes, not the time.

## LDS instructions addressed by M0

`ds_append`, `ds_consume`, `ds_read_addtid_b32` and `ds_write_addtid_b32` have no address
operand and were refused as "an LDS address" (three compute programs in the story-load log of
issue #123). They are now lowered as the RDNA2 ISA gives them (12.13, 10.4):
- `ds_append` (`ds_consume`): one atomic add (subtract) of the count of the lanes running at the
  LDS byte address M0 + offset, done by the first of them, and its old value returned to all of
  them. The ISA calls the address "M0.base"; for LDS, M0 is the byte address itself, as LLVM sets
  it (`AMDGPUDAGToDAGISel::SelectDSAppendConsume` copies the pointer to M0 unchanged).
- `ds_read_addtid_b32` (`ds_write_addtid_b32`): the dword at offset + M0[15:0] + 4 × the lane's id
  in the console's wave.
They make the program use the console's lanes (`console_lanes`). Where the host splits a console
wave (wave64 on 32-lane host waves, a group of more than 32 lanes) an append or consume is still
refused, "ds_append or ds_consume in a console wave the host splits": the console makes one atomic
for the whole wave. As for other LDS accesses, addresses are taken as aligned and in bounds (the
ISA clamps append and consume by M0's size). The `ds_gws` group (GDS) stays refused, by name.
`addr_tests::lds_append_consume_and_addtid_follow_m0_on_the_gpu` (`victory-gpu`) runs them on
Metal, wave32 and wave64.

Guess: M0 that a compute program reads before writing it is LDS address 0. Three of the title's
compute programs append to a counter with `ds_append` at offset 0 or 4 and never set M0; one zeroes
LDS bytes 0 to 7 at address 0 and reads the counter back at 0 + 4, so the base must be 0. These
were refused as "a hardware SGPR input".

## Scalar absolute difference

`s_absdiff_i32` was decoded but refused ("s_absdiff_i32 is not supported", one compute program in
the story-load log of issue #123). It is lowered as the RDNA2 ISA gives it (SOP2): the 32-bit
difference `S0 - S1`, wrapping, negated when negative as a signed number, and SCC set when the
result is not 0. `addr_tests::absdiff_is_the_magnitude_of_the_signed_difference_on_the_gpu`
(`victory-gpu`) runs it on Metal, wrapping cases included.

## 16-bit reads of inputs not marked 16-bit

A pixel shader that interpolates an attribute with `v_interp_p1ll_f16`/`v_interp_p2_f16`, or
reads its high half, when the stage data does not mark that input 16-bit (input flag bit 3) was
refused as "a 16-bit read of a 32-bit input" (three guessed pipelines in the story-load log of
issue #123). The refusal now says which, after a colon: "an f16 interpolation of an input not
marked 16-bit" or "the high half of an input not marked 16-bit". Nothing is lowered: what such a
read returns from a 32-bit attribute is not documented, and in a guessed pipeline the missing mark
may be the stage data's (guessed) rather than the program's.

### 16-bit parameters of guessed pipelines

The G-buffer passes' pixel programs interpolate attributes with `v_interp_p1ll_f16`/`v_interp_p2_f16`, low and `high` halves, while their mesh programs pack those parameters themselves (`v_fma_mixlo_f16`/`v_fma_mixhi_f16`, but also a packed dword moved by `v_cndmask_b32`). The two stages of a guessed pipeline are translated apart, and neither says which parameter dwords hold two halves, so they share a convention instead (`emit::graphics::HALF`; a guess of ours, not the console's layout): a guessed vertex or mesh program exports each parameter channel three times, as itself (`TEXCOORD<n>`) and as its low and high halves each widened to an f32 (`HALF<2n>` and `HALF<2n+1>`, rows after `SV_Position`), all interpolated. A guessed pixel program's f16 interpolation of attribute n reads the half it names from the matching `HALF` element and rounds it to f16; its 32-bit reads stay on `TEXCOORD<n>`. Interpolating each half as its own f32 is what interpolating that half computes, so this is right whatever the vertex side packed; it costs two more interpolated rows per parameter. Halves go only to parameters that may hold them (`packed_params`, a guess), judged by the sources of their channels' values, followed back through moves, `v_cndmask_b32` and joins: 32-bit operations (`*_f32` but 16-bit conversions, `*_u32`, `*_i32`) and literals with a low half of 0 are plain; packing and 16-bit instructions (`v_fma_mix*`, `v_cvt_pk*`, `v_cvt_f16_*`, `v_pack_b32_f16`, `v_pk_*`, `*_f16`) and literals that are no normal f32 (0x3c00, 0xffffbc00: halves) hold halves; loads, SGPRs, other literals and instructions are unknown; inline constants and program inputs count as no source (a mesh program's exports read, through joins, what lanes that export nothing on a path hold). A write to one word of a parameter's dword that keeps the other (`sdwa.dst_sel` with `dst_unused:UNUSED_PRESERVE`) is followed through the value it keeps: the console's vertex programs finish a packed half by zeroing the word a lane does not export (`v_cvt_f16_f32 v3, v9`, then `v_mov_b32 v3, 0 dst_sel:WORD_1`), and read by that last write alone the parameter looked plain, so its `HALF` rows were left out and the pixel program's `user(half10)` linked to nothing (one pipeline, the world's particle pass, 27 November). A parameter of plain sources gets no halves. The others get them in order: those of only 16-bit sources first, then those with some, then the unknown ones; the dwords (`TEXCOORD`) of the first kind come last, if there is room (a pixel program may read them as 32 bits, flat). The order matters because the title's G-buffer mesh programs export six to eight parameters, only one or two of which are packed (`v_fma_mixhi_f16` for .xyz and a `v_cndmask_b32` of 0x3c00 or 0xffffbc00 for .w), and the rest come from loads and float arithmetic. And only as many as fit: 31 elements for a vertex program (Metal's 124 scalar fragment inputs), and for a mesh program 32 KiB of outputs at 16 bytes an element per vertex (the converter's mesh size limit: 16 elements for the title's 128-vertex groups, measured by refusals of 3k + 1 elements at 2,048 bytes each). A pixel program reading a half the vertex side left out does not link. The first run with halves for every parameter had 36 mesh pipelines refused for their size; with halves only within the limit, 24 G-buffer pipelines still lacked the halves of parameter 5, 6 or 7 their pixel program reads (all six to eight parameters judged unknown, with halves for the first four). With the order above, a check of every guessed pipeline pair of a run (167, the containers dumped to a scratch folder with `VICTORY_DUMP_ALL_SHADERS=1 VICTORY_DUMP_REFUSED=<dir>` and their signatures inferred offline) found every pixel input among its vertex side's outputs, the 24 G-buffer pairs and 4 earlier `user(texcoord<n>)` refusals included. Both stages declare every `TEXCOORD` and `HALF` element four channels wide, whatever channels the code exports or reads: Metal links a fragment input only to an output of the same type, and the converter refused pairs whose pixel side read fewer channels than the vertex side exported (24 G-buffer pipelines, `user(half<n>)` "mismatching ... type(s)", in the second run; the pre-existing `user(texcoord<n>)` refusals are the same). Channels an export leaves out are written a copy of one it has, unread: the converter crashes (in its linker) on a mesh output whose channels are partly unwritten, or written a constant (found with hand-assembled pairs). shortcut: a parameter exported twice with different channels keeps only the last export's. A raw dword interpolated as bits would be wrong, and a flat one would lose the interpolation. Not covered: a 32-bit flat read of a packed dword keeps reading `TEXCOORD<n>` (exact bits only if the interpolation keeps them). Tests: `emit::graphics::tests::halves_go_to_parameters_that_may_hold_them`, `emit::graphics::tests::a_half_kept_below_a_zeroed_word_still_counts`, `victory-gpu` `mesh_tests::halves_of_many_parameters_stay_within_the_mesh_size`, `mesh_tests::halves_of_some_channels_link`, `mesh_tests::a_parameter_of_halves_only_reaches_the_pixel_program` and `mesh_tests::packed_half_parameters_reach_the_pixel_program` (a hand-assembled mesh program exports two packed dwords, the pixel program reads all four halves; the colours are checked on Metal).

`HALF` and `TEXCOORD` elements have different names but overlapping indices: `HALF<2n>` is param n's low half, not `TEXCOORD<2n>`. An extra `TEXCOORD` is added beside a `HALF` of its index (`emit::mod`, by name). Its values are copied from the original parameter (`Options::copy_params`), and that copy took `HALF` elements of the original index as sources too: it then wrote the original's `HALF` over the `HALF` of the new index, so the pixel shader read another parameter's half whenever that export came last. The copy now takes `TEXCOORD`s only (`Lower`'s copies; `heap_tests::an_extra_parameter_beside_a_half_of_its_index_links_with_its_own_values` checks the values on Metal).

## Bring-up diagnostics (native path)

Off by default, environment variables of the host process. The native host's switches that draws and submissions check are read once, at their first check (`env_set!`, and `VICTORY_TRACE_CONTENT`'s options), so setting one after the process started has no effect:

- `VICTORY_COUNT_GREEN=1`: each presented frame has nine pixels copied out after it is drawn (`victory_metal::present`); a frame whose pixels are mostly pure green (zero YCbCr planes, a movie frame sampled blank) is counted. Once a second stderr gets `present pacing t=<s> presents=<n> longest_ms=<gap> green=<n> partly_green=<n> green_total=<n>`: presents in that second, the longest gap between two, and green frames. Costs one small blit a frame.
- `VICTORY_TRACE_FAILS=1`: every title-to-host call of a bridged method table (the COM-style objects) whose result in `eax` is negative is logged with the object area, the slot offset, `this` and the title's calling address as an offset into the image (`from`). A method returning a pointer or a count shows up as noise. `=2` logs every such call.
- `VICTORY_PROFILE_CALLS=1` (`VICTORY_PROFILE_CALLS_EVERY=<k>`): per thread, the time in host calls (own time, nesting and waits apart), in the bridge and outside (the title's code), the top host functions and the `TITLE` lock's waits and holds per call site, once a second. See "Where the title threads' time goes".
- `VICTORY_PROFILE=1`: the frame profiler. `profile-frames.tsv` (one row per presented frame: CPU by thread class, host encode/prep/textures/submit, lock waits by lock, the title's waits on the GPU, on its own threads and on the host, GPU busy time from command buffer times, drawable wait, pipeline compiles, GPU and wired memory, Metal calls by kind) and `profile-summary.txt` (median and p95 of each column, and which lane bounds the frame) in `VICTORY_PROFILE_DIR` (default: the current folder); `os_signpost` intervals (subsystem `victory`) for Instruments; and a watchdog that logs waits over `VICTORY_PROFILE_WAIT_MS` (default 200) with the holder and the title's caller.
- `VICTORY_PROFILE_STUBS=<secs>` (formerly `VICTORY_PROFILE`): times every title-to-host call (imports and the methods of bridged objects: count, total and longest, by `rdtsc` in the bridge) and logs the 40 with the longest total every that many seconds. Time inside a call includes waiting for the host's locks and any title code it calls back, so methods that are long everywhere (all of `0x118`, `0x428`, `0xc0` at about 150 ms) point at a lock someone else holds (here the native host's `TITLE` lock, held by `sync_textures`).
- `VICTORY_PASSES_PER_BUFFER=<n>`: on macOS, the most passes of a submission in one command buffer (default 0: no limit, the whole submission in one; 1 is the safest value to try). See "Command buffers of at most N passes".
- `VICTORY_TRACE_GPU_FAILS=1`: on macOS, command buffers are made with encoder execution status, labelled (`q<queue> #<serial> t=<secs> waits signals passes`) and so are their encoders (compute: pipeline name and group counts per dispatch; render: draw count; blit: op count), and a command buffer the GPU fails is logged with `tracing::warn!` (timestamped, up to 200) with each encoder's label and state (Completed, Pending, Faulted, Affected). Without it the first 20 failures are an untimestamped `eprintln!`. It also logs each command buffer that took over 1 s to complete (`metal: slow command buffer`, with GPU and kernel times) and, at each submission, each one still in flight after 3 s (`metal: command buffer in flight`, once each; both capped at 100 lines). While work stays held (the `work held for a wait that does not hold` warning, when nothing is submitted any more) the same in-flight report is made, with a line giving how many command buffers are in flight, each queue whose order event is behind the command buffers encoded with it (`queue <title queue> at <reached> of <encoded>`), and the commands dropped so far at unmapped memory.
- `VICTORY_TRACE_WRITES=1`: on macOS, a warning for every bottom-of-pipe value write a list records (value, address, whether a pool holds it, the list), every memory-value wait (address, comparison, reference, the list) and every `ExecuteCommandLists` (queue and lists): which list of which queue owes the word another queue waits for. About 100 lines a world frame. Without it, a value write the host has to drop (its address in no mapped pool, or not preparable) is still a warning, once per page (`native host drops a value write`): a queue may wait for that word for good.
- `VICTORY_TRACE_TEXTURE_SYNC=1`: on macOS, once a second, what keeping the host's textures in step with title memory cost (`texture sync in the last ..`): the submissions that read textures (batches), the textures and MiB they read (those never uploaded before, those read and found unchanged with their MiB, the blank ones, those with memory that could not be read at once), the time under the host's lock (probing the hot textures, with how many of them went to be read whole; probing the blank ones; uploading, with the linear MiB uploaded), the time the submitting thread spent reading without the lock and the reading threads' bytes and time by step (MiB read and the time reading, the time hashing those same bytes, MiB detiled and the time detiling), the textures read by swizzle mode, largest first, and by class (block-compressed or not), each as textures/MiB read/MiB detiled (`SW_64KB_S_X 900/600/120`: 900 textures of that mode were read whole, 600 MiB, of which 120 MiB had changed and were detiled), where title memory was read from (MiB copied straight from the pools, MiB read through the kernel, reads whose mappings moved under them and were copied again; these three count the probes and the scanner too), and the placements that replaced another at their address (with how many of those had been at that address before). See "Texture sync without the host's lock" and "Texture reads straight from the pools".
- `VICTORY_STATS=1` (or `2`), `VICTORY_STATS_LOG=1`: on macOS, the host's statistics overlay in the window (basic or detailed page; the backquote key cycles it) and its once-a-second `stats ...` log line. See "The host's statistics overlay". Either also turns on the texture-sync accounting the overlay reads, without the trace line.
- `VICTORY_TEXTURE_KERNEL_READS=1`: on macOS, texture memory is read as it was before "Texture reads straight from the pools": every whole read, probe and scanner round through the kernel (`mach_vm_read_overwrite`, page by page through `mach_vm_region` where it fails). For telling whether a texture fault comes from the direct reads. The digest stays the new one.
- `VICTORY_TRACE_RECORD_WRITERS=1`: for indirect mesh draws that leave no pixels. At each present with indirect mesh executions it logs `mesh records` (the frame's records, and how many had a group count of 0 in title memory as the execution was recorded; a culling pass that ran fills them on the GPU later, one that was dropped never does), `mesh record buffer holder` for each compute program, `ran` or `dropped`, whose descriptor tables hold a record buffer for unordered access (with the records in those buffers and the textures it reads), and `texture read by a mesh record buffer holder` with the compute programs that hold that texture for unordered access. Tables are read 64 entries deep whatever their length, so a holder is a candidate writer, not a proven one; the texture keys are those of the `VICTORY_TRACE_TARGETS` frame line.
- `VICTORY_TRACE_DISPATCH_FLAGS=1`: logs the first `DispatchX` with each flags value (`DispatchX: the first dispatch with these flags`, with its counts and the bits the host does not know: it knows 0x20 and 0x8000, see "`DispatchX` with thread counts"), and the first `ExecuteIndirect` of a type-105 dispatch, whose counts run as group counts.
- `VICTORY_TRACE_IMPORTS=1`: the same for every import bound to a host function (name and DLL), whatever the result. Slow (millions of lines in a title's startup).
- `VICTORY_KEYS=<seconds>:<key>,...`: on macOS, scripted input next to the live keyboard (below; the two are OR-ed): each key is held for 0.2 s that long after `GameInputCreate`, and drives the stand-in pad (`Enter` is A, `Esc` is B, `Tab` is Menu; letters, digits, `Tab`, `Back` and the arrows as in the README). **Live keys (windowed run):** `window.rs` takes key-down and key-up events (macOS key codes, not characters; Cmd shortcuts are left to AppKit) and calls `gameinput::set_live_key` with the Windows virtual key; the macOS `Source::keys` returns them with the scripted ones, so the stand-in pad (`FALLBACK_BUTTONS`, shared with Windows) sees both. Held while down, released on key-up or when the window loses key status. Enter or Space is A, Esc or Backspace B, X, Y, arrows the D-pad, W/A/S/D the left stick (I/J/K/L the right, F/H the stick clicks), Tab Menu, V View, Q/E the shoulders, Z/C the triggers. **Controllers (windowed run):** while the window has key status, each loop turn `window.rs` reads one `GCController`: `GCController.current` (the one used last) when it has an `extendedGamepad`, otherwise the first connected one that has. The Xbox layout comes from the extended gamepad's elements, so a DualShock 4 (`GCDualShockGamepad`) and a DualSense (`GCDualSenseGamepad`) are read like an Xbox pad: Cross/Circle/Square/Triangle are A/B/X/Y, Options (`buttonMenu`) is Menu, Share (`buttonOptions`) is View. Those two profiles also have `touchpadButton` (found with `respondsToSelector:`), and its click is View too: our choice, as PlayStation titles use the touchpad for back and map. The PS button (`buttonHome`) is not mapped: GameInput has no Guide bit for titles, and macOS keeps it for its own overlay. `gameinput::set_live_pad` OR-s the result with the keyboard's stand-in pad. Each change of controller is logged once at info level (`controller: drives the pad`, with `vendor`, `category` such as `DualShock 4`, and `touchpad`). The window tests read a software gamepad (`+[GCController controllerWithExtendedGamepad]`, whose elements take `setValue:`), so the read path is checked without hardware. A headless run needs it to get past the title's engagement screen (below); `VICTORY_KEYS=$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)` presses Enter every 2 s.
- `VICTORY_HOLD_BYTE=<hex address>:<hex byte>`: keeps one byte of title memory at that value, rewritten every 250 ms. Off unless set. For the build we test, `1471b6330:1` holds the pause flag of the title's init watchdog: when init takes over 30 s (game files on a network share or a slow disk), the watchdog otherwise ends the run before the start screen. The address is for that build only.
- `VICTORY_KEYS=<seconds>:<key>,...`: on macOS, scripted input next to the live keyboard (below; the two are OR-ed): each key is held for 0.2 s that long after `GameInputCreate`, and drives the stand-in pad (`Enter` is A, `Esc` is B, `Tab` is Menu; letters, digits, `Tab`, `Back` and the arrows as in the README). **Live keys (windowed run):** `window.rs` takes key-down and key-up events (macOS key codes, not characters; Cmd shortcuts are left to AppKit) and calls `gameinput::set_live_key` with the Windows virtual key; the macOS `Source::keys` returns them with the scripted ones, so the stand-in pad (`FALLBACK_BUTTONS`, shared with Windows) sees both. Held while down, released on key-up or when the window loses key status. Enter or Space is A, Esc or Backspace B, X, Y, arrows the D-pad, W/A/S/D the left stick (I/J/K/L the right, F/H the stick clicks), Tab Menu, V View, Q/E the shoulders, Z/C the triggers. Game Controller framework pads are not read. A headless run needs it to get past the title's engagement screen (below); `VICTORY_KEYS=$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)` presses Enter every 2 s.
- `VICTORY_READ_CACHE=<dir>:<prefix>`: on macOS, keeps every 64 KiB block that DirectStorage reads from a file under `<prefix>` (checked after resolving links) in `<dir>`, as `<name>-<length>.data` (sparse) plus a `.map` with one byte per block, so a later run reads those blocks from local disk. For game files on a slow network share, where the first boot can spend minutes on reads. A missing block is fetched together with the missing blocks after it that the same read covers (up to 64). A run adds at most 12 GB; past that, reads go straight to the source. Nothing is evicted: delete `<dir>` to reclaim the space.
- `VICTORY_DUMP_THREADS=0`: the thread dump (and `VICTORY_DUMP_MEM`, `VICTORY_FIND_QWORD`) is taken once, instead of after a time: when the title first hits an `int3` (its asserts, at the first chance), or at its first access violation that no handler takes (its fatal-error path writes to address 0), just before the unhandled-exception filter. An access violation that a title handler takes does not use the dump up. A thread of its own writes the dump while the faulting thread waits for it, for at most 60 s (a long `VICTORY_FIND_QWORD` scan may be cut short by a fatal fault). The faulting thread shows in it as in host code; its registers are in the first-chance log line. Each thread is stopped only while its registers and up to 1 MiB of its stack are copied, and is unwound from the copy once it runs again, so a thread stopped inside a lock (the unwind tables', the allocator's) cannot hang the dump; this holds for the timed dump too.
- `VICTORY_FIND_QWORD=<hex>,<hex>,...` (with `VICTORY_DUMP_THREADS`): logs every aligned qword of resident readable memory equal to one of the values, with the 0x100 bytes from it; `@<hex>` stands for the qword at that address. Finds heap objects by their method table (data only).
- `VICTORY_PEEK=rva,rva,...`: at the first-chance exception log, prints those qwords of the faulting image (an operand above `0x10000000` is an absolute address), the qwords `rcx` points at, and a call chain by the unwind tables. Use it with `llvm-objdump` on the title (analysis only).
- `VICTORY_TRACE_OWNERS=1`: who made the memory that comes to share pages (#15), logged as a warning (`VICTORY_TRACE_OWNERS`) with both owners when it happens: a new physical page view over another view (`xmem_physical::record`; the mapping paths unmap first, so it should not happen), page numbers past the 25 bits the game keeps (`number >> 4` in 21 bits) with the page whose number it would rebuild, `VirtualFree(MEM_DECOMMIT)` of a range that still shows views (`MEM_RELEASE` gives them back first, `forget_physical`), and a title mapping (`XMemMapPhysicalPages`, its scatter form, the GPU's `map_alias`) outside every region `VirtualAlloc` or `XMemVirtualAlloc` made (macOS only). Each owner is the public call that made it (the outermost one on that thread), its range, pool id and page index, a sequence number and the title's return address from the host call (`image+offset`; on other threads 0 or a stale one). Off, nothing is recorded: the cost is one read of the switch per view, allocation and free.
- `VICTORY_TRACE_ROOT_SPAN[=<bytes>]`: root SRVs and UAVs whose title range stops being linear in its pool within `<bytes>` (default 1 MiB) of the root address (#15). A shader that does not read title memory reaches a root view through a view pair (`addr::root_view`): the pool from the mapping holding the address on, linearly, so past that mapping's end it reads and writes whatever the pool has next, not the title's next mapping. At each draw and dispatch a translated shader's root views are measured (`addr::linear_run`: following mappings that start where the last ended, in the same pool, at the next pool offset), and each one whose run is shorter is logged once per pipeline, root parameter and mapping (`a root view's range leaves its pool's linear run`, at most 2000): the pipeline's shader hashes, SRV or UAV, the dispatch's groups, the run, the first mapping, the mapping the title has where the run ends (`title_next`) and the title address of the pool bytes a pair view reaches there (`pool_next_is`). Root views of programs that read title memory (`through = "table"`) look each access up in the page table; they are logged too. Heap buffer views need no check: a range that is not linear in one pool wraps the title's own mapping instead (see "Heap buffer views not linear in one pool"). Off, the cost is one read of the switch per draw and dispatch. Run of 2026-11-26 (M5 Pro, Series S, crash at frame 2682): the 117 lines are all vertex shaders' root SRVs (root parameter 3, vertex fetch), and 30 of them do have a next title page elsewhere in pool 10 (pages mapped in descending pool order); no dispatch and no root UAV has a run under 1 MiB, so root views do not write the empty BVH nodes over other resources. Those vertex shaders read the wrong vertices past the first page, though: vertex and pixel programs now read root SRVs and UAVs through the page table (`root_memory` in `emit::lower`, with `zero_copy_memory`), one lookup per access, so they log as `through = "table"`; compute programs keep the views (no short run seen there). Tested by `a_vertex_root_view_follows_the_title_across_pages_apart_in_the_pool` (`addr_tests.rs`): a triangle whose first vertex ends one 64 KiB page and whose others start the next one, mapped elsewhere in the pool, was not drawn. Limit: the table has 64 KiB pages, so a page not wholly inside one mapping (mappings of 16 KiB) reads as zeros through it, where a view read it.
- `VICTORY_TRACE_DESCRIPTORS=1`: how many descriptor records the title rewrites with plain stores, which no device call reports (#43). `NativeHost::remirror_tables` compares each bound table's records with those it last mirrored at every draw and dispatch; with the switch on, the frame log (`native draws so far`, every 64 frames) is followed by a `descriptor remirror` line with the records changed and checked since the previous one, per frame, per heap (by its first descriptor address, most changed first), and the most changed in one submission (`NativeHost::execute`). It counts only what that check sees: the first 16 entries of each bound table (more when the shader's metadata says so), at the draws that bind them; it does not say which code wrote the records. Off, the cost is one read of the switch per table and per submission. `VICTORY_TRACE_DESCRIPTORS=sites` also finds which title instructions store the records, for the choice between patching those store sites and remirroring: at each `ExecuteCommandLists` the pages of every descriptor heap's records (the title's own view, not the GPU's) are made read-only (`victory_platform::watch`). The loader's signal handler hands every write fault to the watch first, whoever wrote: a fault in a watched page makes that page writable again and the store runs again. It counts as a site (the instruction as an image offset) only when the instruction lies in the title image and the address in a heap's records, so the device's own view calls and title stores that only share the page go on unseen. The handler takes no lock and allocates nothing: a fixed table of 4096 sites (overflow counted), and the watched ranges (64 at most) in two tables behind sequence counts, so that a store faulting while a submission replaces the ranges is still the watch's: the handler reads the table in use and the one before it, and pages are opened only once neither holds them. Opened pages become read-write, which descriptor records' pages always are (the device's view calls write them). The frame log then adds a `descriptor store sites` line: the distinct sites so far and the 64 with the most stores, most first. Limit: a page stays writable until the next submission, so what is counted is the first store into each page per submission, not every store; a site that only stores after another one opened the page is seen less often, or not at all. A kernel write into a watched page (a `read` into it) would fail with `EFAULT` instead of faulting. Off, the handler's cost is one relaxed load per fault.
- `VICTORY_WASAPI_WAV=<file>`: the audio device (`host_posix/wasapi.rs`) writes everything that reaches it as a float WAV — hearing exactly what the title's mixer produced, dry sound and (until #17 lands) silent reverb alike.
- `VICTORY_SHADER_LOOP_LIMIT=<n>`: a translated loop stops after this many iterations per entry, and a lane that reaches the limit leaves the program as killed (a pixel discards; a genuine loop of more iterations is cut short too). The default is 2^14 (a lane doing 2^20 passes took 60 to 195 ms on an Apple M5 GPU, where 2^14 take 1 to 3 ms). A lower limit shows whether such a loop is what makes a frame slow, a higher one whether the limit cut a genuine loop short. The value is part of the translation, so the shader cache keys on it.
- Diagnostics build only (`--features diagnostics`): `VICTORY_DUMP_REGISTRY=<dir>` writes the title's subsystem-registry state (the singleton, its tables and their raw memory) to files in that directory at the first title `int3`, so an assert that checks the registry can be read after the fact (#24), and `VICTORY_XMA_DUMP=<dir>` saves the context words (`<n>-<index>.ctx`) and input buffer 0 (`.xma`) of the first 32 XMA voices enabled, to test the decoder on a title's streams outside the title.

The first-chance log (`seh::dispatch`) shows a breakpoint's `rip` as the `int3` itself, as Windows x64 does.

Instructions Rosetta does not run are skipped or emulated by the SIGILL path in `seh::signal`: `clwb`/`clflushopt` (skipped; a whole `clwb [p]; add p, 0x40; cmp p, limit; jbe/jb` flush loop is skipped in one signal, since the title flushes buffers of many megabytes a line at a time), `clzero` (zeroes the line, or the whole clearing loop), `monitorx`/`mwaitx` (skipped, the latter yields), and the SSE4a `insertq`/`extrq` (run on the saved XMM registers; the title uses `insertq` once its world loads).

## Sweeping a shader corpus

A translator change can be checked against every shader a title registers without running the title again: dump the containers once, translate them all with the tree before the change and with the tree after it, and compare what came out. Counts alone hide a wrong accept (a shader that still translates, to something else), so a sweep keeps a fingerprint of each translation's output beside its outcome.

**The corpus is game data.** The dumped containers are the title's shaders: the folder lives outside the repo and is never committed, attached to an issue or pull request, or sent to any service. Sweep files and `--show` output describe those shaders and stay outside the repo too. What goes in an issue or pull request is counts, shader hashes and refusal messages.

1. **Dump your own corpus** (needs the game; once per title build). Run with `VICTORY_DUMP_ALL_SHADERS=1 VICTORY_DUMP_REFUSED=<folder>`, the folder made beforehand: each shader the host translates is written there as `<stage>_<hash>.bin` (`Shader::native`, `victory-gpu`'s `pipeline.rs`). The prewarm threads translate every shader as the title creates it, so a run leaves all the shaders registered up to where it got, bound or not.
2. **Sweep each build**, in that build's tree (a `git worktree` for the base and one for the change):

   ```bash
   cargo run --release -p victory-shader --example sweep -- <folder> -j 4 > <outside the repo>/base.tsv
   ```

   The example (`crates/victory-shader/examples/sweep.rs`) is built with the translator of the tree it sits in and translates each container with the native host's options (`native::shaders::options`: `wave32_host`, `zero_copy_memory`). It prints one line a shader, sorted by name: `<file> \t ok|refused|panic|timeout|missing \t <fingerprint or reason> \t <ms>`, and the counts on stderr. `--list FILE` sweeps only the files named in `FILE`, one a line (the shaders of one refusal take seconds; `compare.sh --names` makes such a list). `--timeout SECONDS` (default 120) is how long one shader may take: past it its line says `timeout` and the sweep goes on without it. `--show` prints the host-side description (the `HostShader` but its DXIL) in place of the fingerprint.
3. **Compare.** `tools/corpus/compare.sh base.tsv` tallies one sweep: outcomes per stage, and the refusal reasons by count (code offsets and the numbers of a range taken out, so one reason is one line). `tools/corpus/compare.sh base.tsv new.tsv` says what changed, in four groups: **newly translated**; **REGRESSIONS** (translated before; refused, panicking or timing out now); **output changed** (translated before and after, with another fingerprint); **other reason now**. `--world FILE` takes the names of the shaders a reference run bound (`<stage>_<hash>.bin`, one a line) and adds how many of each count are among them: a change that helps those shows in the game at once. `--names TEXT` lists the files whose reason contains `TEXT`, `--show N` sets how many names a group lists, and `--self-test` runs the script on made-up sweeps (CI runs it).

Reading a comparison: no regression is the bar, and every "output changed" shader needs an explanation. It is either the point of the change or a side effect to understand before the change is kept.

The fingerprint is a hash (std's `DefaultHasher`) of the DXIL and of the `Debug` text of the rest of the `HostShader`. Two sweeps of one build are identical but for the times. Fingerprints compare only between builds of one toolchain with the same `HostShader` fields: a change that adds a field changes every fingerprint, and the comparison then reports every translated shader as "output changed". Give each tree its own target directory (cargo's default does that; one `CARGO_TARGET_DIR` for both does not): cargo decides what to rebuild from file times, and with one directory for two trees the second sweep can run the first tree's translator without saying so.

Not swept: the host's other translations of a container (`thread_counts` dispatches, rectangle lists, vertex shaders widened with `extra_params`), and everything after translation (the Metal Shader Converter and pipeline creation; `victory-metal --corpus` in docs/metal-backend.md covers those for a shader cache).

## Lane masks joined with data

A lane mask joined at a block entry with a register that holds data on one edge (the BVH walks
pop masks from memory) is, in a lane, that lane's bit of the number the edge brings: bit `i` of a
mask is lane `i` (RDNA2 ISA, EXEC and VCC). It is taken only where the wave takes one edge (a
uniform join) and with the console's lanes. Wave64 programs now take it too, the low dword for
lanes below 32 and the high dword above, from the high register's join on the same edge; they
were refused as "a lane-mask join of an untracked mask". What stays refused says why, after that
text and a colon: "data, on the host's lanes", "data, at a join of several edges", "data whose
high dword is not known", "a value the translation could not make (<why>)" (the placeholder's own reason, in parentheses), "an SCC or lane bit" or "no
value on that edge". `addr_tests::a_wave64_mask_joined_with_data_takes_each_lanes_bit_on_the_gpu`
(`victory-gpu`) runs such a loop on Metal with the host's options (a console wave as two host
waves): lanes 32 to 35 take their bit from the high dword. The story-load log of issue #110
(Series S) has three compute programs refused with the old message; whether they are this wave64
form is not known.
One kind of data is a lane bit on the host's lanes too: a constant of every lane or none
(`s_mov_b64 s, -1` or `0`, both dwords in wave64), whose bit is the same in every lane
(`Lower::all_or_none`). The G-buffer's pixel programs carry such a mask round a loop. It is
SCC's all-or-nothing (`s_cselect_b64 s, -1, 0`) on entry and -1 on the way round, which the
structure cannot join because it is no function of fixed lane bits. Of the 9,995 dumped pixel
programs, 338 more translate (7,172 to 7,510), and none regress. Test:
`emit::gfx_refusal_tests::a_pixel_program_joins_a_loop_mask_of_all_lanes_or_none_on_the_hosts_lanes`.
Data an edge brings is not needed at all where no lane of that edge reads its bit
(`Lower::unneeded_edges`). That now covers the else part of an if that reuses a data register as
a mask: the then part writes the mask, the lanes that skipped it bring the data to the join, and
the else part, a block further down, first clears its own lanes' bits (`s_andn2` by EXEC, where
every lane of the edge is in EXEC). A read in another block counts only where neither block is on
a cycle. Of the 9,995 dumped pixel programs, 273 more translate (7,606 to 7,879), none regress and
24 lane-mask joins stay refused (285 before); the vertex corpus is unchanged. Test:
`emit::gfx_refusal_tests::a_pixel_program_joins_data_an_else_part_clears_with_its_exec`.

In a mesh shader, a uniform branch can skip a block that replaces a scalar mask with a
vector compare result. At the join each mesh thread uses its group index modulo the console
wave size to read its bit. Wave64 takes lanes 32–63 from the high dword on the same edge.
A branch or operand that depends on a first-lane read can differ between the host waves and
stays refused.

## Liveness of phi edges: a bound on the paths walked

`Lower::live_edges` decides which incoming edges of a join can bring a value to a read: it walks back from the read phis, carrying the last four branch conditions a lane took (`MAX_KNOWN`), and an edge is dead if they contradict. It kept every distinct set of conditions it had walked a phi with and compared each new one with all of them. Six of the title's pixel shaders (`0c138380aac06bee`, `1dc240e3ad667c4a`, `3b005093d9f023ac`, `6569ab9190d883bc`, `b84cdfce7b2dcc1e`, `cf5c1203d7f09fa0`) are branchy enough that a phi gathered thousands of sets (150 phis, 3,520 sets on one after 32,768 steps) and the translation never finished. Once the root-view and descriptor changes of late November let these shaders get that far, the world frame's pipeline of vertex `fd0cfdb9141c858c` and pixel `b84cdfce7b2dcc1e` stopped every run: the thread making it waited on the translation under the title lock, nothing else logged but the audio thread, and the title's watchdog fired 30 s later (+120-133 s, warm or cold). Now a phi walked with 64 sets (`MAX_PATHS`) is walked once more knowing nothing, which covers every later set; knowing less only keeps more edges live (a refusal at worst, never wrong code), as the existing rule of four conditions already does. Over the 12,279 containers one run translated (dumped to a scratch folder, translated offline by the `guess` example, arm64 release), the six now finish in 2 s each (two translate, four are refused for a lane mask read as data) and the other 12,273 give byte-identical results; the slowest translation is a compute shader of 10-11 s, before and after. Test: `emit::lower::tests::liveness_through_joins_of_many_conditions_ends` (six joins of twelve branches each: 0.02 s, 80 s without the bound).

## Lockstep: refused one-wave compute on a 32-lane host

The fast translation runs a program as one lane does (`structure`, decision 0003): a branch on EXEC is a branch on the lane's own bit. On a 32-lane host a console wave of 64 lanes is two host waves, and a cross-lane operation reaching across them (`lower/halves.rs`) needs both at a group barrier, which lanes that went separate ways never reach together; each such shape needed its own proof, and the rest were refused ("a cross-lane operation between host waves in divergent code", "LDS shared in a wave the host splits, in divergent code" and others).

In compute, `ds_bpermute_b32` reads within each 32-lane half. Address bits 6 through 2 select the source after the instruction offset is added (RDNA2 ISA §10.4.4). An EXEC-disabled source supplies zero. A split wave needs no group-shared exchange or barrier for this instruction.

A wave64 compute program refused that way whose group is one console wave (64 threads or fewer) is translated again in lockstep (`emit/lockstep.rs`): every host thread follows the console wave's one program counter. Each `s_cbranch_execz`/`execnz`/`vccz`/`vccnz` becomes `s_cmp_{eq,lg}_u64 mask, 0` and an SCC branch (`lockstep::branches`), and the structuriser (`structure::lockstep`) takes SCC of a mask operation as a test of the whole mask. A mask read as a number is the console's ballot (`wide_ballot`), the same in every thread, and so is every lane-to-scalar value: `v_readlane_b32` (`wide_read_lane`), and `v_readfirstlane_b32`, which in lockstep reads the lowest lane of the wide EXEC (`lockstep_first_lane`), not each host wave's own first lane. Every branch is then uniform across the group, every thread reaches every block and barrier the same number of times (loops too), and the exchanges are allowed everywhere. EXEC is only a predicate: what reaching a block no longer proves stays each vector instruction's guard (a register write keeps its old value where EXEC is off; a store is skipped). LDS takes a group barrier before and after each write (`lockstep::lds_barriers`), outside its guard: the other half's next read sees the write, and no half overwrites what the other has yet to read. Whole-wave code runs literally, not through the section simulation (`wave.rs`): every thread is there, DPP, `v_permlane16`/`x16` and `ds_swizzle` stay within the host's 32 lanes, and `v_readlane_b32` crosses the halves through the exchange. A program is refused by lockstep (its message is then the refusal) when a branch it cannot make uniform remains ("a branch not uniform across a console wave run in lockstep"). Groups of several console waves are not run this way: one wave's branches are not another's. Before lowering, a static check (`lockstep::split_branch`) follows what each branch's SCC is made from: scalar inputs, lane masks (their number is the ballot), `v_readlane_b32` of a uniform lane, `v_readfirstlane_b32` and scalar work on those are the same in every thread; a VGPR input, a waterfall loop's first-lane read (each lane keeps its own descriptor dword) or any other scalar a vector instruction writes is not, and a branch on one is refused ("a branch in lockstep on a waterfall loop's first-lane read, each lane's own", "... on a scalar a vector instruction writes per lane", "... on a vector input") rather than left to hang at a barrier. Lockstep reuses the fast path's resource tracking: its program has the same values and sites, and a waterfall loop is proved on the program's own `s_cbranch_execnz`, which lockstep rewrites. None of the dumps measured below trips the check.

`VICTORY_NO_LOCKSTEP=1` turns the fallback off (refusals as before), to compare. Tests (`victory-gpu`, Metal): `split_wave_tests::a_lane_read_behind_an_exec_branch_runs_in_lockstep`, `a_first_lane_read_in_lockstep_is_the_console_waves_first_lane`, `a_per_lane_loop_shares_lds_across_the_halves_in_lockstep`, `a_whole_wave_prefix_sum_behind_an_exec_branch_runs_in_lockstep`, `whole_wave_code_that_is_no_reduction_runs_literally_in_lockstep`; no GPU: `gfx_refusal_tests::a_lane_read_behind_an_exec_branch_translates_in_lockstep`, `lockstep::tests::a_branch_on_a_waterfall_read_would_split_the_halves_and_is_refused`.

Measured offline (27 November) on the 1,765 compute containers the HDR and prologue runs dumped as refused (Series S, `wave32_host` and `zero_copy_memory` as the game translates): main translates 189 of them today; with lockstep 285 (96 more, all wave64 groups of 64 threads or fewer; none of the 189 changes, since lockstep runs only after a refusal). Of the 96, 35 were refused for a cross-lane operation or LDS after the split, 34 for lane-mask joins "on the host's lanes" or "at a join of several edges" (every join is uniform in lockstep) and 27 for whole-wave code the section simulation did not follow (run literally in lockstep). What lockstep still refuses in that class (188): lane masks as data it cannot express, "a lane-mask join of an untracked mask: a value the translation could not make" (53) and "a lane mask holding lanes elsewhere read as data: a scalar operation not modelled" (51), both from masks still being per-lane booleans in the structuriser; then "a hardware SGPR input" (15), others under 8 each. Not run this way: 74 refused programs whose group is several console waves (64 not for a descriptor), and 93 wave32 programs (one host wave each, no split; their refusals are lane-mask joins and descriptors).

## Console pipeline descriptions (device slots 0x1c8 and 0x218)

Observed at run time (`VICTORY_DUMP_DESC=1` dumps the first descriptions and the bytes behind every pointer and size pair). the game creates most of its pipelines through these two device methods, `(this, desc, iid, out)` with the pipeline state's IID.

* **0x218, compute.** `desc` is a root signature object pointer and one 0x60-byte record: pairs (pointer, size) of the pipeline registers (0x1c bytes), the hash (0x14), the GFX10 code and the metadata, then two pointers and a 64-bit hash. These are the entries of kinds 0, 1, 6 and 7 of the `FSPX` layout `victory_shader::native::fspx_program` reads, so the host builds that part and a container (`pipeline::create_compute_pieces`) and the compute path translates it. When `desc`'s root signature is one of ours, its blob goes in as one more entry, which sizes root constants (below, "Compute root constants").
* **0x1c8, graphics.** `desc` is a root signature pointer, then stage slots of 0x160 bytes from +0x08. A slot holds 16-byte (pointer, size) pairs: pair 0 a register image (0x17c to 0x1d8 bytes, starting `08d80540` or `00d80540`), pair 1 a blob that holds an input signature (element count, then rows with the semantic names, "POSITION", "COLOR", "TEXCOORD", as an `ISG1` part does), then up to three (code, metadata) pairs at pairs 2/3, 4/5 and 6/7, which of them filled varies. At slot+0x108 there is a block of host pointers, `0x0401000000000160` (the slot size), a 40-byte hash and `0x8000000000000000`. The metadata is the compute metadata with a 0x10-byte header, `u32 2, u32 size - 0xc, u32 (0x76 seen), u8 0x40, u8 first user-data dword, u8 count of 0x41 records, u8 0`, then the same 32-byte tagged records (0x41 resource, 0x42 view declaration, 0x43 hash). The slot layout is therefore known; what is not: which of the code pairs is the vertex shader, the pixel shader or a variant, how the register image maps to the stage records (`SPI_SHADER_*`, `SPI_PS_INPUT_*`, `DB_SHADER_CONTROL`), where a pixel shader's export patches are, and the graphics state (blend, rasterizer, formats), which is not in the description. Until the translator takes these pieces, `pipeline::create_unread_1c8` hands out a pipeline with no shaders and its draws are dropped.

**The graphics state is device method 0x1b8.** Found by `VICTORY_TRACE_MISSING=<bytes>` (every unwritten slot logs its first calls, `VICTORY_TRACE_MISSING_CALLS=n` more, with its arguments and the bytes behind pointers): the title calls device slot 0x1b8 about 42,000 times at start-up, `(this, base, count, records, iid, out)`, `base` a pipeline 0x1c8 made, `iid` the pipeline state's, and uses the result as the pipeline it binds (`VICTORY_TRACE_BIND=1` counts binds by kind). Each of the `count` (1 to 3) records is 83 dwords, a tag then the D3D12 structure of its kind: 0 `D3D12_DEPTH_STENCIL_DESC`, 1 `D3D12_RASTERIZER_DESC`, 2 `D3D12_BLEND_DESC` (tag 5 is rare and not understood). A record left out means D3D12's default. The register image (pair 0) holds no blend or depth state (it has `CB_COLOR_CONTROL` and the shader registers). Target formats are in no record: a draw takes them from the targets `OMSetRenderTargets` bound, and the topology from `IASetPrimitiveTopology`. `native::console_state` decodes the records into `native::state::Graphics` (`apply`, `graphics_state_for`), `variant.rs` is the device method, and `glue::pipe` makes a console pipeline again for each set of targets. Command lists have no Xbox-specific state methods (every slot the title calls is written), and the title writes no packets into list memory while our lists keep it on the call path. `VICTORY_TRACE_STREAM=1` shows that the stream pipelines (device 0x2b0, PC style) carry all their state, and `VICTORY_DUMP_STATE=1` dumps what the host pointers at the end of each 0x1c8 slot point at (not understood).

Labelling the code pairs (by scanning the code for `exp` and `v_interp` encodings, 12 graphics descriptions, `VICTORY_DUMP_DESC_DIR=<dir>` writes every piece to a file): pair 2/3 (`c0`) is the pixel shader (it has `v_interp`, and `exp` to mrt0 and others), pair 4/5 (`c1`) the vertex shader (`exp pos0` and `exp param`), and pair 6/7 (`c2`) a second vertex shader (more exports, larger: probably the variant that runs with a geometry stage or as a primitive shader). A slot with no `c0` is a pipeline without a pixel shader (depth only). So a description is a root signature and one slot per pipeline, the slots after the first being the next pipelines of an array the title keeps (as for compute, whose descriptions are 0x68 apart). What is still open is the vertex input mapping (the signature blob says which semantics, not which VGPRs), the pixel shader's export patch source, and the register image fields.

## Stream pipelines (`VICTORY_STREAM_PIPELINES=1`)

Opt-in; without the variable nothing changes. Device methods 0x1b8, 0x1c8 and 0x218 (the console's pipeline pieces above) answer `E_NOTIMPL` and write nothing to `out`, as the Wine route's device does (its `query_feature_x`, which answers all three). The title then makes its pipelines as on PC: through streams (0x2b0, `pipeline::create_stream`) and compute descriptions (0x58 and 0x1f0, `create_compute`), passing its own shader containers. Those carry the stage, the root layout and the resource tables, and streams carry the whole graphics state, so the host guesses none of them. Reported by a contributor's fork of this host (issues #258, #181), and it is what the Wine route runs with. Not verified on this host in a game run yet. History: before 5ce3a600 (26 November) this tree also answered `E_NOTIMPL` for the three (unwritten slots), 5ce3a600 made 0x1c8 and 0x218 hand out pipelines without shaders, fb88c5d3 read 0x218's pieces, and 98fcd639 added 0x1b8. No commit or note says that `E_NOTIMPL` had failed. 0x1b8 takes a pipeline 0x1c8 made, so once 0x1c8 declines, the title is not expected to call it. Code: `device::console_pipeline`.

With the switch, a pipeline the title described gets its host pipeline from `glue::described_pipe` and `native::paths::plan`. The Wine route does the same (`pipeline/host.rs` there):

| stages | host pipeline |
|---|---|
| compute alone (0x58, 0x1f0, or a stream) | compute pipeline, as before (a stream's state is ignored) |
| vertex, pixel or none | render pipeline (`render_pipe`), state from the stream |
| mesh, pixel or none | render pipeline whose first stage is the mesh shader: the converter reflects a mesh stage and `victory_metal::gfx` makes a Metal mesh pipeline, as for guessed NGG programs |
| amplification and mesh | refused: "an amplification stage (no Metal object function is made yet)" |
| hull, domain, geometry | refused: "a tessellation or geometry stage" (the Wine route refuses them too) |
| 0x50 description (stages, no state) | refused: "a plain graphics description (no state kept)" |

Also with the switch:

* **Page table.** Described graphics shaders that read title memory through the page table are not refused any more. That refusal was there only because no described pipeline needed the table when guessed ones got it (7f774108). `Binding::layout` puts the table last in either stage's layout whatever the state is, and `NativeHost::execute` gives every draw whose binding reads memory its table and view pairs (`memory_args`), guessed or not.
* **Direct mesh dispatches.** `DispatchMesh` (0x3f8) and a direct `DispatchMeshX` (0x310) run the bound mesh pipeline (`glue::dispatch_mesh`). Without the switch they are counted and dropped, as before. An indirect `DispatchMeshX` is still dropped. `ExecuteIndirect` mesh dispatches ran before and still do.

`VICTORY_STREAM_PIPELINES=1` (or `VICTORY_TRACE_PIPELINE_PATHS=1` alone) logs a line with every 64-frame line, `pipelines by path so far`, with `counts` as `origin/kind=title pipelines/host pipelines/refused`. The origin is `stream`, `compute`, `described` or `console`, and the kind is `compute`, `graphics`, `mesh`, `amplification`, `tessellation_or_geometry` or `empty`. Up to eight `pipeline refusals by path` lines follow, the most frequent reasons first. Title pipelines are counted when they are created. Host pipelines and refusals are counted when one is first made for a draw or dispatch, so a pipeline put off for its translation or compile is counted once it is made. Code: `native::paths`. Tests: `device::tests::console_pipeline_methods_make_pipelines_by_default`, `console_pipeline_methods_decline_for_stream_pipelines`, `native::paths::tests`, `mesh_tests::a_mesh_stage_under_a_described_state_makes_a_mesh_pipeline`.

Rectangle lists (topology 17) of stream pipelines draw the whole rectangle: see "Rectangle lists of described pipelines".

### Mesh outputs in the order of the fewest holes (`VICTORY_NO_MESH_REPACK`)

Metal refuses a mesh pipeline whose outputs pass 32 KiB (`Total mesh size (35840) exceeds the maximum mesh size allowed (32768)`, from Metal's pipeline compile, not from the converter: the converter alone takes these programs). The size is the declared maxima times the record of a vertex and of a primitive. The title's refused world programs declare 128 vertices and 128 primitives (their lane count, so lowering the maxima to the lanes, as the Windows original does, changes nothing) and no per-primitive outputs, so it is 128 times the vertex record. Apple's converter lays that record out in element order (the element IDs, `PSV0`'s order, not `OSG1`'s, which is by register): clip distances first, 4 bytes each, `SV_Position` at the next multiple of 16, then every other element aligned to its own size, `4 * cols` (12 for three columns). This rule gives the refused sizes exactly (one program: 272 bytes, 34816; pragy's VIctory found the same rule for D3DMetal). The holes it leaves between 3- and 1-column elements took 23 mesh-and-pixel pairs of a warm world run over the limit (34816 to 38400 bytes), while packed they need 224 to 264 bytes a vertex. So a mesh program declares its vertex elements in the order that leaves the fewest holes (`Options::mesh_repack`, `emit::mesh_record_order`: from the position, the widest element that needs no padding, else the one that needs the least), and keeps its order when that is no smaller. The order is free: the converted library names each output `user(<semantic>)` (for example `user(texcoord4)`), and Metal links a fragment input to the output of its name, which the reordered libraries keep (checked in the converted libraries' strings, and every reordered pair makes its pipeline with its pixel shader). Rows, columns and exports are unchanged. `VICTORY_NO_MESH_REPACK=1` declares them in the signature's order, as before (`native::shaders::options`, part of the translation cache key).

Measured offline: the 23 distinct pairs refused for their size in `scratch/warm-now.log` (`shader="mesh <hash> pixel <hash>"`), translated from the stream-pipeline corpus and made into Metal mesh pipelines with their pixel shaders on an M5 Pro by a harness outside the repo: 23 over the limit before, 3 after. They are still over: `1c451759513efb4c` with either of its pixel shaders (264 bytes packed, with no hole: a 4-column `SV_ClipDistance0` counts twice, before the position and among the others) and `8a621a22094767f3` (264). Their pixel shaders declare every output those mesh programs write, so leaving out undeclared outputs would remove nothing. Only outputs declared but never read could still go: `8a621a22094767f3`'s pixel shader never reads `TEXCOORD8` or `TEXCOORD21` (24 bytes, enough), and one of `1c451759513efb4c`'s never reads `TEXCOORD16` (4 bytes, not enough). That needs the pixel shader translated again without those inputs (Metal refuses a fragment input that no mesh output writes), which is not done. Tests: `emit::tests::mesh_vertex_records_lose_their_holes_when_reordered`, `emit::tests::mesh_outputs_are_declared_in_the_order_of_fewest_holes`.

Experiment, off by default: `VICTORY_MESH_FIT=1` (`Options::mesh_fit`) makes a mesh program that is still past the limit after the reordering leave out its clip distances (`SV_ClipDistance`, which the converter counts twice: 32 bytes of a vertex for four of them), and drops their exports. It is not exact: D3D12 clips on clip distances, so whatever they would clip away is drawn. The stream path keeps no console state that says the title's clip distances are off. It is only for programs Metal refuses anyway. A pixel shader that reads the clip distances would then not link (the title's two pixel shaders of `1c451759513efb4c` declare them and never read them, and Metal takes both pipelines). Offline (the harness above): `1c451759513efb4c` makes its pipelines with both of its pixel shaders (31,744 bytes). `8a621a22094767f3` has no clip distances and stays over the limit. Other routes, not taken: lowering the declared 128 vertices needs a bound below the lane count that the code does not give (each lane exports its own vertex, 128 lanes), and packing outputs together gains nothing in a record with no holes. Test: `emit::tests::a_mesh_program_past_the_limit_leaves_out_its_clip_distances_when_asked`.

Still missing for stream pipelines on this host: amplification stages (Metal object functions), leaving out mesh outputs a pixel shader declares but never reads (above), Metal's output element order (open PR #263 fixes the converter's dominance fault for mesh and pixel pairs, which the contributor's fork hit on this path), and per-vertex-centre values in mesh pipelines. The Wine route has all of these except amplification.

## Guessed graphics pipelines (`VICTORY_GUESS_GRAPHICS=1`)

Without ground truth for the 0x1c8 register image, `VICTORY_GUESS_GRAPHICS=1` builds pipelines from what the code and metadata say; without it nothing changes (pipelines have no shaders, draws are dropped). Every item is a guess:

* **Which pieces.** Pixel shader: pair 2/3. Vertex shader: pair 4/5, or pair 6/7 when 4/5 is empty (most descriptions: a large pixel shader, empty 4/5, the vertex shader in 6/7). Only the first slot of a description is read. Container: `victory_shader::emit::graphics::container` (an `FSPG` part, code and metadata, plus `ISG1`/`OSG1` made from the inference below), read by `native_programs`.
* **Metadata.** v2 records start at +0x10 and share `native::metadata_resources` with compute (kind 7). Root constants (root type 0, observed as b500, the sampler index) are one SGPR, widened up to the next slot's first SGPR (`native::expand_constants`, a guess); a `SamplerHeap` parameter is added one SGPR after the last declared user data (pixel shaders only; s9 constant, s11 heap, s12 primitive mask). Records of other root types are refused, each with its own message naming the root type number (not the record, so refusals tally by cause): `root type 5` or `6: a descriptor heap (SM 6.6 dynamic resources)` (a declared `ResourceHeap` or `SamplerHeap` record; graphics only infers heap SGPRs from the code), and `root type <n>: an unknown root type` (2, or 7 and above). No shader with root type 2 or 7+ has been seen: before the messages were split (commit `c3e1ba8`), all of these refusals read "an FSPX resource of an unknown root type", 266 unique compute shaders in a story-load run (Series S, windowed, 26 November). With root constants accepted (27 November, same setup, `VICTORY_DUMP_REFUSED`), 222 of them translate, and each of the other 44 has a root type 0 record and is refused for something in its code; none of the 146 refused shaders dumped (139 compute, 7 pixel) has a record of type 2, 5, 6 or 7+, and a translated one cannot. So that whole group was compute root constants; what 2 and 7+ mean is still unknown (the FSPX numbering is not D3D12's: 0 constants, 1 a root descriptor, 3 a table, 4 an immediate sampler, 5 and 6 the heaps).
* **Compute root constants.** A metadata record gives a parameter's first user-data dword, not its size, so a constant of N dwords takes user SGPRs `user_data .. user_data + N`. The count does not move the other parameters (each record names its own dword, the group ids follow `COMPUTE_PGM_RSRC2`'s user SGPR count, and the host fills each dword the shader reads by slot and dword); it only decides which SGPRs are the constant's. Too small, the shader's read of a later dword is refused (`a hardware SGPR input`); too large, the constant would take another parameter's SGPRs or the group ids (parameters are matched first), which reads wrong values. So compute takes the exact count: device method 0x218 puts the blob of its root signature object (kept by `root::create`, read back by `root::blob_of`) into the `FSPX` part as an entry of our own, `native::FSPX_ROOT_SIGNATURE` (kind `RTS0`), and `fspx_program` takes `Num32BitValues` of the record's slot from it (`RTS0` versions 1.0 to 1.2, bare or in a DXBC container). Guess (not observed): the console driver puts all N dwords of a constant in consecutive user SGPRs from the record's dword; the checks below refuse a count that disagrees with the other records or the SGPR count. Without a readable root signature (no entry: containers not made by 0x218, a root signature that is not ours, or a blob that does not read as `RTS0`), compute falls back to the graphics guess, `native::expand_constants` (d02869f): one SGPR, widened up to the first SGPR of the next slot's record. That guess is wrong when a constant is followed by a gap (it takes the gap's SGPRs) or when slot + 1 has no record, as for the last one (it stays one dword). With a readable root signature, these are refused with `root type 0`: `root constants the root signature does not size` (slot absent, not root constants, 0 or more than 64 dwords), `root constants overlapping another root parameter`, and `root constants past the user SGPRs`. Graphics keeps the guess (`emit::graphics`).
* **Vertex shaders** fetch for themselves: v0 is the vertex id, `s[0:1]` the table of 16-byte vertex buffer descriptors (`s_load` before `buffer_load`/`tbuffer_load` with `idxen`), base vertex and instance (s2, s3) read 0. The translator turns such a load into a stage-in element `VB<F|U|N><n>` (float, uint, unorm8x4; n channels) of index `slot << 16 | byte offset`; the host maps those to attributes of vertex buffer `slot`, with the stride the title's `IASetVertexBuffers` gave (the `system_gaps` placeholders keep the converter's numbering by signature position). Only bound streams with nonzero addresses and sizes are submitted to Metal, each at its original input slot. One index per vertex: no per-instance streams. Other formats are refused. Outputs: `exp param<n>` is `TEXCOORD<n>` of register n (channels as enabled), `SV_Position` last.
* **Pixel shaders.** Attribute n is `TEXCOORD<n>` (identity with the vertex parameters), channels as read; flat when only `v_interp_mov` reads it. `SPI_PS_INPUT_ADDR` is inferred from the VGPRs read on entry: perspective centre (bit 1) when it interpolates, then position x.. front face (bits 8-12). The register image was not decoded, so no field was checked against these. Colour exports `exp mrt<n>` go to `SV_Target<n>`; a compressed export is taken as FP16_ABGR (two halves per dword, as `v_cvt_pkrtz_f16_f32` makes them); no export patches. Wave size (`graphics::infer_wave64`) is 64 when the code names `exec_hi` or runs a 64-bit SOP on EXEC or a wave64-only instruction (`*_saveexec_b64`, `s_wqm_b64`...); else 32 when it runs a wave32-only one (`*_saveexec_b32`...); else 64 when it names `vcc_hi` or runs a 64-bit SOP on VCC (weak signs: a wave32 program may use the VCC pair as spare SGPRs), 32 when a 32-bit SOP reads or writes `exec_lo`, and 64 by default.
* **Root layout.** Each stage is converted with the host's layout of its arguments (`Binding::layout`: user data inline, then root views, then the page table), as compute is; with its immediate samplers as static samplers.
* **Typed image stores.** `image_store` with a dmask of fewer than four channels (and its `d16` form) writes the whole texel, with 0 in the channels dmask leaves out; the data VGPRs hold the enabled channels in turn. For a prefix dmask (0x1, 0x3, 0x7) this is not a guess: on GFX11 and older the hardware stores 0 in the missing trailing channels (LLVM 88421ea "[AMDGPU] Trim zero components from buffer and image stores"; Mesa 4a6ee2c4833 "aco: shrink buffer stores with undef/zero components"), as for typed buffer stores. For a gapped dmask (such as 0x5, or one without red) it is a guess: that evidence only covers trailing channels, and the 0 in the gaps is assumed the same way. A dmask of 0, whose effect is not documented, stays refused ("an image store of no channel").
* **State.** Blend, culling, depth, stencil, write masks and polygon offset from the register image (`Graphics::guess_from`, below; which polygon offset float is which is a guess), formats from the targets bound at the draw, strides from the vertex buffers bound; the host pipeline is made at the draw (`Pipe::Guess`, cached per formats and strides). Topology 17 (rectangle list) is drawn as a triangle list, so half of each rectangle: the fourth corner needs a geometry stage.
* **Copy propagation that does not settle.** The tracer's copy propagation (`Tracer::propagate_copies`) is an optimistic fixpoint whose phi rule is not monotone, so phis that feed each other across nested loops can cycle instead of settling (a register saved and restored inside an inner loop). After `MAX_ROUNDS` sweeps a phi that still changes is kept as a join, standing for itself. That never names a wrong origin, but it can retain less copy information than an exact answer would: a descriptor or address traced through such a phi may then be refused later where an exact propagation would have resolved it. Programs that settle within `MAX_ROUNDS` are not affected.
* **Vertex user data.** If a v2 vertex stage has a nonzero first user-data dword and a 0x41 register index below it, try those record indices relative to the header's start. Accept that layout only when it resolves an otherwise unbound address to a declared table or root view and agrees with existing root-address uses. The title's root slot and descriptor table offsets come from the record. Absolute indices remain the default until the register image is decoded.
* **SCC of `s_add_i32`, `s_sub_i32` and `s_addk_i32`.** The signed overflow, from the sign bits (RDNA2 ISA, SOP2 2 and 3, SOPK 15): for the adds, both sources of one sign and the result of the other (`s_addk_i32` takes its constant sign-extended); for the subtraction, sources of different signs and a result whose sign differs from the first source's. A shader that read it was refused before ("the carry of a scalar operation").
* **Undeclared SGPR addresses.** A load or store whose address base is a live-in SGPR pair no root parameter fills is taken as a title-memory address (as an address loaded from memory is), and lowers through the memory-space page table. The guessed layout declares such a pair as root constants so lowering can read it from the user-data block. Guesses: such a pair always holds a title address (the console's user data carries raw addresses), and its root-signature slot is the first free one — the register image does not yet say which root parameter holds the pair, so a draw whose title never set that slot fails loudly ("root parameter was never set"). A descriptor built around such an address is still refused, and a shader translated with a real (non-guessed) layout still refuses the undeclared read itself ("a hardware SGPR input").

* **Pixel primitive mask.** Scalar masks, shifts and unsigned bit-field extraction (`s_bfe_u32`) may feed M0 for interpolation. When the resulting value and SCC have no other use, the inferred primitive-mask SGPR anchors the existing POPS collision-id mapping in the next SGPR. A hand-assembled regression covers extraction and rejects exports of either the original or extracted mask, as well as observable SCC. This extends the guessed-path heuristic; it has not been verified against the seven remaining title shaders in issue #4.
* **Sample and gather variants.** Each `image_sample*` and `image_gather4*` suffix adds address VGPRs in the order of the RDNA2 ISA (section 8.2.5, "VGPR Usage"; LLVM's `AMDGPUSampleVariant` agrees): offset, bias, z-compare, derivatives, then the coordinates and the level or clamp. The offset word holds three 6-bit signed offsets (x in bits 0-5, y 8-13, z 16-21). So `_o` is accepted on every sample the translator takes (`sampleLevel`, `sampleBias`, `sampleCmp`, `sampleCmpLevelZero`, `sampleGrad`): the offsets must be constant and within DXIL's -8..7, and a cube sample with offsets is refused. `image_gather4_c_lz` and `_c_lz_o` become `textureGatherCmp` (DXIL op 74). Guess: a comparison gather compares the channel its dmask picks, as a plain gather gathers it; DXIL compares red only, so any other channel is refused. Still refused: comparisons at an explicit level or with bias or gradients (`image_sample_c_l`, `_c_b`, `_c_d`: DXIL 1.7 and 1.8 operations), and comparison gathers at a computed level (`image_gather4_c`, `_c_l`, `_c_b`).
* **Computed pixel and vertex buffers.** In a guessed pixel or vertex shader, scalar and vector dword loads through linear descriptors with a known control word use the pool page table at the computed address. The descriptor supplies the stride, record count and bounds mode. The Metal host binds that table for both render stages, as for compute: each stage's root arguments get the table's address (`memory_args` in `native/host.rs`), and the heap and the pool buffers are made resident for the vertex and fragment stages (`bind_root_render` in `victory-metal`'s `gfx.rs`). Vertex shaders were refused ("a buffer descriptor built around a computed address") until the tester log in #123 showed four guessed ones; `addr_tests::guessed_vertex_buffer_reads_the_pool` draws with positions read this way. The translator requires proof that the descriptor's swizzle flags are clear. Vector byte/halfword loads (`buffer_load_ubyte`, `sbyte`, `ushort`, `sshort`) also use this path, with zero/sign extension and bounds checked at the element width. Each byte is resolved separately, so halfwords can cross dword/page boundaries and carry into the address high word. Bounds mode 0 checks each component's starting offset against the stride; mode 3 checks its end. Bounds mode 2 skips range checks but still treats a zero record count as out of bounds. Alignment is a guess: these subword reads assume `SH_MEM_CONFIG.alignment_mode = UNALIGNED`; the register is not yet decoded, so DWORD/strict modes are not emulated. See the [AMD RDNA2 ISA](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture), sections 8.1.5 and 8.1.7 and the MUBUF opcode table. Hand-assembled translation tests and Windows GPU/WARP value tests cover this extension; it is not evidence that any of issue #4's seven title shaders now works. Any four SGPR dwords the translator cannot trace (last dword constant) are classed this way, so an image instruction can meet one too: as its sampler it is refused with "a sampler built from computed words" (all 17 such shaders of a story-load run, 27 November, built a constant sampler with `s_bfm_b64` and a 64-bit literal move; the descriptor tracer now folds `s_bfm_b64` of inline constants as it did `s_bfm_b32`, so those samplers are immediate ones), as a 128-bit image descriptor with "a computed buffer descriptor used as a view". Buffer accesses never give the second message. A refusal of an instruction without side effects is reported at the first instruction that needs its result, not at the image instruction.
* **Thread-group info SGPR.** The compute system SGPR `COMPUTE_PGM_RSRC2` bit 10 enables (`TG_SIZE`) is synthesised: bits 0-5 the group's console wave count, bits 6-11 the console wave's index in the group (from the console-lane flat id when lanes are relabelled), the rest 0. Guess: the bit layout is RADV's reading of the register (`ac_unpack_param(tg_size, 6, 6)` for the wave index); the title's shaders only mask bits 6-11 and add `v_mbcnt` to get the thread's index. Before, these were refused as "the thread-group info SGPR" (5 unique shaders in a story-load run, 27 November). Tested on the GPU: `split_wave_tests::the_thread_group_info_sgpr_numbers_the_console_waves`.
* **Computed compute buffers.** A compute shader's buffer descriptor built around an address it computes (loaded from memory or passed in root constants) is treated like the pixel case above (same limits: loads only, linear, no swizzle) when the host uses title memory (`zero_copy_memory`). Before, such a load was refused ("a buffer descriptor built around a computed address"). Guess: compute shaders get the same subword alignment assumption (UNALIGNED). Only translation is tested (a hand-assembled shader in `gfx_refusal_tests.rs`); no value test runs it on a GPU. Stores, atomics and typed access through such a descriptor stay refused. Root constants in FSPX compute metadata (root type 0) are accepted as in graphics; a trailing block fills the user SGPRs up to the count `COMPUTE_PGM_RSRC2` declares (guess, see `native::constants_to_the_end`: the words after the first were read as "a hardware SGPR input", 19 unique shaders in a story-load run of 27 November, all past it now).
* **Indexed table buffers without a stride.** FSPX metadata gives a used resource no stride (0). A structured access by `idxen` through a buffer loaded from a descriptor table, with stride 0, used to be refused ("a structured buffer of unknown stride"). It now takes the element size from the view-stride table, as a buffer loaded from the resource heap does (the table entry's heap index is its table offset plus the load's, in the same heap). Guess: the host's view-stride table has an entry for every view slot, table entries included, and the views are raw (`descriptor/host.rs`). Only translation is tested (`gfx_refusal_tests.rs`); no GPU value test. A stride the metadata gives is kept.
* **Typed buffer stores.** `buffer_store_format_x`, `_xy` and `_xyz` (and their `_d16_` forms) write the whole element, with 0 in the channels the instruction does not name. This is not a guess: on GFX11 and older the hardware stores 0 for them (LLVM 88421ea "[AMDGPU] Trim zero components from buffer and image stores"; Mesa 4a6ee2c4833 "aco: shrink buffer stores with undef/zero components"). A typed view cannot address bytes inside an element, so only a store at offset 0 lowers: no immediate offset, no `offen`, and a scalar offset register that is absent or proved to hold 0 by moves of the constant (`s_mov_b32 s2, 0`). Any other offset, also one that may be 0 at run time but is not proved so, is refused ("a typed buffer store at an offset") rather than dropped. The `idxen` index is the element and is not part of this.
* **SCC of `s_lshl1_add_u32`..`s_lshl4_add_u32`.** SCC is whether `(S0 << N) + S1`, taken in 64 bits, reaches 2^32: the add's carry or a bit the shift moves out (RDNA2 ISA, SOP2 46-49; the RDNA3 manual spells the 64-bit sum out). Mesa ACO ignores the bits shifted out (it fuses `s_lshl` and `s_add_u32` even when SCC is read); the manual is followed here. SCC was `result != 0` before.
* **Mesh-style vertex programs.** A vertex piece that exports primitives (`exp prim`) is an NGG program (7,718 of the 8,841 vertex pieces of a prologue run, 27 November), translated as a mesh shader (`emit::graphics::mesh_io`). Guesses, the register image being undecoded: the group size is `1 << k` lanes for the program's `v_lshrrev_b32 vN, k, v5` of the group input (k = 7 in every one sampled), the maximum vertex and primitive counts are the group size (the programs count both in 7 bits plus one), triangles, every output per vertex, LDS up to the highest `ds_*` offset plus 16 bytes (they share three dwords at offsets 0, 4 and 8). User data starts at s8, as for the console's merged stages (`HwStage::user_sgpr`); SGPRs the tracer infers as heaps or memory addresses are renumbered so. A constant EXEC (the programs' `s_mov_b64 exec, 1`) is lane 0 of each console wave: mesh lanes are the console's. Test: `emit::graphics::tests::a_vertex_program_exporting_primitives_is_a_mesh_program`.
* **Masked carry in a descriptor heap address.** After adding a byte offset to a table pointer, a shader can form the high word with `s_addc_u32 hi, 0, 0` and mask it to eight bits. The carry is either 0 or 1, so this mask preserves it. The address tracer removes a scalar AND when the mask retains every possibly set input bit, then checks the underlying high word. Regression: `resource::tests::a_mask_that_preserves_a_heap_address_carry_keeps_the_table_offset`.

* **Graphics shaders that index the heap themselves.** A guessed vertex, mesh or pixel shader that loads descriptors from an SGPR the tracer infers as a `ResourceHeap` base (a 32-bit address, high half 0; heap index = byte offset / 32 from 0) used to be refused ("indexes the descriptor heap itself"), although it translated: the translator reads those descriptors with `createHandleFromHeap`, and the host already binds the title's resource and sampler heaps at the converter's heap slots 0 and 1 for the vertex (or mesh) and fragment stages (`bind_root_render` in `victory-metal`), with the converter told the heaps are directly indexed (`msc.rs`). Only the refusal went (`native::shaders::unsupported`). Tests: `heap_tests` (a vertex, a mesh and a pixel shader each load the image descriptor at heap entry 1 and draw with its texel). shortcut: the host still keeps current only the heap entries device calls write and the first entries of bound tables (`remirror_tables`); a record the title copies with plain stores into an entry no bound table covers is not mirrored for a shader that indexes it, and reads what the entry held before. Compute shaders that index the heap themselves stayed refused until a compute value test covered them (below).
* **Compute programs that index the heap themselves.** A pair of the title's compute programs (wave32 and wave64, 160x90 groups, about 100 image reads and two four-channel image stores each; first guessed to be the deferred lighting, but the views their tables hold are 2048x1824 and 7680x90, so more likely a shadow pass, still a guess) loads a shadow map descriptor with `s_mov_b32 sN, s6; s_mov_b32 sN+1, 0; s_load_dwordx8 ..., s[N:N+1], <index * 32>`: s6 is a user SGPR no FSPX metadata record names (the records are two tables, at s4 and s5). It was refused as "a descriptor outside the heaps" (the address traced to title memory). FSPX compute programs now take the guessed graphics programs' heap inference (`native::infer_heaps`, guess: an undeclared user SGPR below the program's user SGPR count, used as a 32-bit descriptor base, is the resource or sampler heap), and the host no longer refuses compute shaders that index the heap (`Title::compute_pipe`): the heaps were already bound for compute at the converter's heap slots. Over the 1,756 compute containers a run's refusals dumped (`VICTORY_DUMP_REFUSED`), 74 now translate, all heap-indexing (translated offline by the `guess` example); those two programs move on to their next refusals ("a lane-mask join of an untracked mask: data, at a join of several edges" for the wave32 one, LDS in a split wave for the wave64 one). Test: `heap_tests::a_compute_shader_loads_a_texture_by_heap_index` (the title's shape: a UAV table at s4, the heap at s6; reads heap entry 1 on Metal).
* **Mesh programs: uniform lane masks and root constants.** Two guesses let most of the title's mesh programs translate (27 November; of the 4,153 vertex programs a prologue run to the first world frame refused, 2,965 mesh programs now translate). (1) The G-buffer programs test a wave-uniform value as a lane mask: `v_cmp` of SGPRs, `s_and_b64 sN, vcc, exec`, then `s_mov_b32 sY, src_scc` and a branch on sY much later, inside an EXEC region of `lane < count` (`v_cmpx`). A mesh program has no ballot over the console's wave, but none is needed: when the mask is a VALU compare of SGPRs and constants made under the same EXEC, SCC is the compare's bit, in every lane, those outside EXEC included, as the console's wave holds it (`Lower::uniform_and_exec`; whatever EXEC is, a join of lane conditions included). Guess: EXEC is not empty there (the programs branch around their EXEC regions with `s_cbranch_execz`); with an empty EXEC the console's SCC is 0. Test: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_a_uniform_lane_mask`. (2) "A hardware SGPR input" in the mesh programs was not s0-s7 (of those only s3, the merged wave info, is read) but s22, user data 14: the b500 root constants are read as two dwords (13 and 14) with the descriptor heap's SGPR inferred at 15, while the metadata gives one. Root constants with no parameter after them but an inferred heap now reach up to the heap (guess: the heap SGPRs follow the last parameter's). Test: `root_constants_reach_up_to_an_inferred_heap`. `s_sext_i32_i8`/`_i16` are lowered too. Neither sets SCC (RDNA2 ISA, SOP1), so a compare before them still decides a select after them; the Windows GPU test `emit::valu_tests::scalar_sign_extensions_keep_scc` checks that SCC is kept. Value tests on Metal (`victory-gpu`): `mesh_tests::a_mesh_program_branches_on_the_scc_of_a_uniform_lane_mask` (the SCC rule decides whether a mesh triangle is drawn), `addr_tests::scalar_sign_extensions_on_the_gpu` and `addr_tests::a_compare_with_dpp_reads_the_quad_neighbour_on_the_gpu` (`quad_perm:[2,3,0,1]` of a compare, per lane).
  Later the same day: the NGG vertex programs ahead of the G-buffer (`08173be1`, `d7447e18`, `f537f5a1`) test EXEC without such a mask instead. The compare is ANDed with an `s_cselect` of -1 and 0 by SCC, then `s_andn2_b64 sN, exec, mask`, and its SCC is kept and branched on. The atoms of the mask are not all uniform: a compare holds 0 outside its own EXEC, which shows up as that EXEC's atoms. On the current EXEC, though, those atoms are decided (`Bools::decides`), and what is left is uniform. So SCC is the mask's bit with those atoms fixed, or its complement for `s_andn2` (`Lower::uniform_with_exec`; same guess as above: EXEC is not empty). The three programs now get from 0xf30 to about 0x7c2c. There they stop at "a cross-lane operation in a mesh shader": a `v_readlane` of an SGPR spill whose lane was written on two paths into a join. The spill analysis (`restored`) maps a read back to one value only. Of 8,843 dumped vertex programs, 37 more translate (8,121 to 8,158), and none regress. Tests: `emit::graphics::tests::a_mesh_program_keeps_the_scc_of_exec_without_a_uniform_lane_mask`, and on Metal `mesh_tests::a_mesh_program_branches_on_the_scc_of_exec_without_a_uniform_lane_mask` (both atoms decide whether the triangle is drawn).
  Then three more rules take all three programs through. (1) A `v_readlane_b32` of a constant lane reads a VGPR that only `v_writelane_b32` fills on every path (an SGPR spill). It is the value written there, and where paths wrote different SGPRs into a VGPR join, a phi of them (`Lower::spill_slot`; the phis are filled with the other joins). The structure's `restored` map holds one value per read-back, so it could not take this. (2) The compiler swaps two SGPRs by three XORs, a mask's and data's say. The last XOR is a copy of what it XORs back out (`structure::xored_back`). In lowering, that gives the data its number back (`Lower::xor_copies`), where it used to be "a lane mask read as data". (3) `Lanes::unchanged` follows those XOR copies too, and the two halves of a wave64 copy each on their own (one half moved by `s_mov_b32`, the other swapped). All three programs now translate offline. Of the dumped corpora, 26 more vertex programs translate (8,163 to 8,189 on main's merged code) and 5 more compute programs (398 to 403), with none regressing. Tests:
  * `emit::graphics::tests::a_mesh_program_reads_back_an_sgpr_spilled_on_two_paths`
  * `emit::graphics::tests::a_mesh_program_swaps_a_mask_and_data_by_three_xors`
  * on Metal, `mesh_tests::a_mesh_program_reads_back_a_spill_joined_and_swapped_with_a_mask`, where the spilled scale decides whether the triangle is drawn
  * `split_wave_tests::a_mask_a_divergent_loop_swaps_away_and_back_by_xors_is_the_mask_it_entered_with`

  Each test fails without its rule. The per-half copy has no test of its own; the vertex programs above need it.
* **Missing vertex stage.** When both vertex piece pairs are empty, skip the slot. A vertex-only slot can still draw depth. Mesh pipelines still need their stage registers decoded. Pixel shaders with opaque lane masks, system inputs the signature lacks, and vertex fetches with other formats are refused (see the frame log).
* **`v_cvt_pknorm_u16_f32`, `v_cvt_pknorm_i16_f32` and NaN.** Assumption: a NaN source packs as 0. No public source states what the hardware gives; this follows Direct3D's float-to-normalized conversion rule, and the code comment marks it as a guess. The rest is not a guess: src0 in the low half and src1 in the high half (RDNA2 ISA, Mesa ACO), clamped, scaled and rounded to nearest even (Mesa NIR `pack_unorm_1x16` / `pack_snorm_1x16`).
* **`s_pack_{ll,lh,hh}_b32_b16`, `s_bfm_b64`, `s_bitreplicate_b64_b32`, `v_mad_u32_u16`.** Lowered from the RDNA2 ISA opcode tables (SOP2 50-52 and 37, SOP1 59, VOP3 883); none writes SCC. `s_bfm_b64` reads six bits of each count, as its opcode entry says (the summary table's `[4:0]` is the 32-bit form's). `v_mad_u32_u16` takes op_sel bits 0 and 1 (table 21) to pick the high halves of src0 and src1; op_sel bits 2 and 3 (the 32-bit addend and result) and source modifiers have no documented meaning and are refused rather than guessed.
* **Refused shaders.** `VICTORY_DUMP_REFUSED=<dir>` writes the container of each shader the native host cannot translate as `<stage>_<hash>.bin` (the hash the refusal log line names); with `VICTORY_DUMP_ALL_SHADERS=1` every shader translated. A compute container carries the FSPX part (code, kind 6; metadata, kind 7); a guessed graphics one the `FSPG` part. Game data: keep the folder outside the repo.
* **Debugging.** `cargo run -p victory-shader --example disasm` (`VICTORY_PIECE=<piece>`) disassembles a dumped code piece; `--example guess` (`VICTORY_STAGE=vs|ps VICTORY_CODE VICTORY_META`) runs the guessed translation on a pair; `--example sweep` translates a whole folder of dumped containers ("Sweeping a shader corpus").

### Why guessed draws leave the target black (findings)

Tools (all off by default): `VICTORY_TRACE_TARGETS=1` logs per present which title textures were drawn to or cleared (address, format, size) and which was presented, plus texture copies and resolves the host drops, and a warning the first time a draw, dispatch or clear is dropped at submission ("Dropped work is logged loudly" below); `VICTORY_DUMP_TARGETS=<dir>,<seconds>` writes the 8-bit colour targets drawn since the last present as PPMs; `VICTORY_DEBUG_PS_RED=1` makes every translated pixel shader write red, `VICTORY_DEBUG_VS_TRI=1` makes every translated vertex shader position a triangle covering the target (translator debugging, `emit/lower.rs`). `VICTORY_TRACE_PRESENT=<every>` logs draws into a texture the title has presented (the first, then every `<every>`th, at most 12): shaders, static samplers, root parameters and table entries (textures with how much of their memory is non-zero, constant and placed buffers with their first bytes); `VICTORY_TRACE_TARGETS` does not reach the present pass.

* The first frames are 3840x2160, one MRT draw per frame into the swapchain buffer, a second RGBA8 target and a depth target; no texture copy or resolve was ever dropped, no UAV or compute work touches them before frame ~700. The presented buffer is the one drawn to.
* Host textures are separate host allocations (`Textures::realize`), not views of pool memory; only sampled textures are uploaded from title memory, render targets never are.
* With the real shaders every target dumps all black. With `VICTORY_DEBUG_PS_RED` and `VICTORY_DEBUG_VS_TRI` together, a target dumps solid red: pipeline, targets, formats, viewport (3840x2160) and the draw path work. With only `VICTORY_DEBUG_PS_RED` it stays black (the real vertex shader's triangle covers no pixel); with only `VICTORY_DEBUG_VS_TRI` it stays black (the real pixel shader writes black or transparent there). So two things remain: the vertex shader's position (its matrix comes from a constant buffer read through a descriptor table, likely zeros) and the pixel shader's sample (its texture and sampler).
* The title draws rectangle lists (topology 17) from vertex buffers of 24-byte vertices (float3 position, unorm8x4 colour, float2 uv): fullscreen rectangles in clip space (-1, 1). Only the half-rectangle triangle is drawn; a proper expansion is not done.
* `descriptor_table_buffers_decode_into_metal_heap` also fails on c542e9d (title address not in a mapped pool): not caused by this work.

#### The fullscreen quad draws (trace of what they bind)

`VICTORY_TRACE_TARGETS=1` also logs, for the first draws with vertex buffers, the root parameters and the views of their descriptor tables (`native/host.rs`, `trace_draw`). Observed at start-up (frames 2 to ~700), per frame three fullscreen draws (a 3-vertex triangle with no vertex buffer, and rectangle lists of 24-byte vertices) into 3840x2160 RGBA8 targets:

* The descriptor tables hold the title's own view records (`vVIE` tag, view index, generation; 32 bytes per entry), not GFX10 descriptors. For the quad's pipeline the table is three entries: a placed depth view (R32, format 39), a 2D SRV of a 3840x2160 RGBA8 render target (the previous pass's output), and a 480-byte constant buffer whose first rows are the identity matrix. The pipeline's metadata offsets (SRV at 0 and 8, CBV at 16, in dwords) are these entries at the host's 32-byte step, so the vertex shader's matrix is the identity and the binding is right; the SGPR-above-s1-reads-0 guess does not zero anything here.
* The sampled render target and the dumped targets are all zero: every pass of these frames samples a target that only these passes (or clears to black) write. No mesh dispatch and no compute work were seen in these frames (dispatch and draw counters agree), so nothing ever puts content into that chain. The black is therefore consistent with a real black input, not with a binding error found so far; the scene is drawn by pipelines this path does not run (mesh dispatches are dropped on the native host) or later than the frames examined.

#### Rectangle lists, dropped-command counters, variants (guessed path)

* Rectangle lists (topology 17) of a guessed pipeline are drawn as instances of four vertices (a triangle strip): the vertex shader is translated again with `Options::rect_list`, which reads each fetched attribute for the rectangle's three corners (stage-in elements of corner 0 to 2, index `corner << 28 | slot << 16 | offset`, instance-stepped with three times the bound stride) and picks a corner by vertex id, the fourth being the two other corners less the right-angle one (so only affine vertex shaders are right; a uint attribute takes a stored corner; see "Rectangle-list corners" below). A direct draw of `v` vertices from `first` draws `v / 3` instances of four vertices from instance `first / 3` (`NativeList::draw_rects`); title instancing is not drawn (one instance a rectangle, nothing for an instance count of 0). Direct indexed rectangle lists are dropped; indirect ones are drawn (see "Indirect rectangle lists" under `ExecuteIndirect`). Described pipelines: "Rectangle lists of described pipelines".
* The 64-frame log line counts dropped command kinds: `mesh`, `mesh_indirect`, `indirect`, `texture_copies`. Frames 2 to ~1000 show 0 of each: no mesh dispatches, indirect executions, texture copies or resolves, in the boot frames. The Bink DLL (`bink2scarlett.dll`) is loaded at start-up, but no compute dispatch or texture copy happens before frame ~695 (so no GPU or upload-based video decode before then); calls into its exports are title code and are not counted.
* State variants (device slot 0x1b8, `native/gfx-state`) of a guessed base inherit its shaders; their decoded blend/raster/depth state replaces the guessed defaults, and `Graphics::for_draw` adds the inferred vertex layout and bound targets. With them every draw of the boot frames has a host pipeline (`no_pipeline=0`), still all black through frame ~1000.
* Keep large-frame code out of `PresentX`'s call chain (`queue.rs`, `glue::present`): enlarging its stack frame crashed the title under Rosetta ("unexpectedly need to EmulateForward"); the draw-counter log and the present trace are `#[inline(never)]` helpers for that reason.

#### The sampled target's title memory, and the compute at frame ~600

* `VICTORY_DUMP_TITLE=<dir>,<s>,<s>` reads the title memory behind each 8-bit colour target drawn to, whole, and detiles it into a scratch texture. At 20 s and 120 s every one is entirely zero (33,423,360 bytes, 0 non-zero), including the 3840x2160 RGBA8 target the quad passes sample. So the black chain is not a CPU, DMA or DirectStorage write the host misses.
* Render-target textures are nevertheless watched now (`textures.rs`, the scanner of `native/perf`): a change of their title memory after its first sighting is uploaded.
* The first compute dispatch (frame ~580) is groups [5,5,33] of 8x8x1 writing a 33x33x(33) R16G16B16A16_FLOAT unordered view (`VICTORY_TRACE_TARGETS=1` logs dispatches): a colour-grading LUT, not video or a splash.

#### The int3 at image+0x4dcbc9d (analysis, `native/perf`)

* It is an overflow assert in an append routine (`0x4dcbc40`: used + length past a 0x18000-byte capture buffer), reached when a profiling scope ends (`0x4e529a0`, started in `0x5ab12e0` with a 32 KiB stack buffer and the scope hash `0xf0a244ef`). The scope is one iteration of the main thread's boot wait loop (`0x21b7070`): update the main loop (`0x21b7970`), `Sleep(33)`, wait 100 ms on a semaphore (`0x5ab12e0`), test again. Each iteration appends 0x6c0 bytes, so the buffer holds 56 and the 57th asserts (about 8 s). It is not a clock limit: running QPC and the tick counts at half speed (`VICTORY_CLOCK_SLOW=2`) moves nothing.
* The loop ends when `0x41e8c0(&0x1478ac9c8, [0x1478acba0])` is true: record `[0x1478acba0]` (4) of a ring of 0x50-byte records at `0x1478ac9c8` has a non-zero dword at +0x18 (`0x1478acb20`). Other threads stamp their own record's first dword each time they poll (the two counters that grow 1000 a second are such stamps). `VICTORY_TRAP_WRITES=<page>,<addr>,...` (the page is kept read-only; title writes fault, are logged with the title call chain and resumed) shows nothing ever writes `0x1478acb20` or the other records' +0x18, and the cell `0x1478acba0` only once, at static initialisation (`0x222db2a`). A host write would have crashed on the read-only page. So the code that sets the flag never runs here, or sets it before the trap starts and something clears it.
* Ruled out as the flag's writer: frame statistics (device 0x288 now answers; they feed a different ring at `0x1475de4b0`), GPU list writes (all 2.6k land in pools, none in the image), fences, DirectStorage, and the shared semaphores (the two semaphores of the loop are never released; they are only sleeps).
* Diagnostics added: `VICTORY_WATCH_MEM`, `VICTORY_DUMP_MEM`, `VICTORY_DUMP_STACK`, `VICTORY_DUMP_REGS`, `VICTORY_TRAP_WRITES`, `VICTORY_TRACE_HANDLES`, `VICTORY_WATCH_HANDLE`, `VICTORY_TRACE_WRITES`, `VICTORY_CLOCK_SLOW`.
* The "mark ready" function is `0x145862370(this = ring, &cell)`: if the ring parent gate (`0x1458623e0` on `[ring+0x1a0]`, null for this ring) allows, it stores the tick (`0x144e4ba80`) into `[ring + cell*0x50 + 0x18]` when `[ring+0x190] == cell`. Its callers are `0x140dcbc08`, `0x141cfc349`, `0x1421b741e`, `0x1421b751d`, `0x142207863`, `0x142355d6d`, `0x1427ed3bb`, `0x14289e5b2`, `0x1429df27f`, `0x1458622b4`; those passing another object (`0x147bd2140`, cell `0x147bd2318`) are other rings of the same class. For ring `0x1478ac9c8` the only caller is `0x142355d6d`, in slot 12 (`0x142355d40`) of the class whose vtable is `0x1461b2790` (constructor `0x145a8fbe0`); slot 13 (`0x142355dd0`) resets the ring. Slot 12 is never called in a run (the write trap sees no store); who calls it, and on what event, is not found yet. The title app state is not it: its state byte (`0x1471b9048`, context `0x1471b8c78`) is already 2 (running) at 10 s, and delivering the app-state and constrained-change routines the title registers (`0x142217c70`, `0x142217c90`, later `0x1455f8720`) with "running" did not set the flag (the state routine blocks waiting for a handshake bit, by design).
* Frame count or time: presents delayed by 100 ms (`VICTORY_PRESENT_DELAY_MS=100`) still hit the int3 at the same wall time (about 18 s) at frame 64-128 instead of 384, so the boot wait runs on time (its iterations), not on frames. Bink: `movies.rpf` is opened (title RPF device, `CreateFileW`) but never read, by `ReadFile` or DirectStorage (`VICTORY_TRACE_FILES=1`, `VICTORY_TRACE_DSTORAGE_FILES=1`), and no XAudio2 engine, voice or buffer is created before the int3, so the wait is before the boot movie starts, not a stalled movie. `VICTORY_TRACE_CALLBACKS=1` lists every title code address passed to a host import or method and not called by the host when `VICTORY_DUMP_THREADS=<s>` fires (7,655 registered, 38 called in the first 10 s; most are timestamps in structures, so read it with a filter for names such as Register, Create and Set).

* **Found (native/perf):** the wait is the title's engagement screen, a front-end state waiting for a button press. The state object (method table `0x1461b2790`, inside a wrapper with table `0x1461bc490`, state name hash `0xbaab6434`, found on the heap at the int3 with `VICTORY_FIND_QWORD=1461b2790` and `VICTORY_DUMP_THREADS=0`) has run slot 13 (enter): its listener at +0x80 points at itself and is registered for UI event 0xe of the event hub `[0x147f00518]` with handler `0x142355ef0`, which takes menu actions (up, down, toggle, accept). Slot 12 (exit, which marks ring `0x1478ac9c8` ready) is then left to the player accepting (inferred: not traced to the call). The macOS input source had no keys and no pads, and `VICTORY_KEYS` was Windows-only, so nothing ever accepted; under Wine the runs pressed Enter (`VICTORY_KEYS`). With Enter pressed (`VICTORY_KEYS`, now served on macOS) the wait ends, the main thread leaves the wait for the frame loop at `0x1421b7530` (it runs while state `0xbaab6434` is current), the world loads (`core_restofworld.rpf`), and the run reaches frame ~1400 at about 53 s. After it, in the same run: `insertq` at `0x1402e7ff1` (now emulated), a texture view with more levels than its texture (Metal asserts; views are now cut to the texture), the render thread in `clwb` flush loops at one signal per line (now one signal per loop), and then a Metal command buffer GPU time-out at about 53 s (`kIOGPUCommandBufferCallbackErrorTimeout`, a fence stuck 4 behind) that stops presents: the next problem, on the GPU side.
* **Found (Metal): an event wait that lasts about 5 s ends its command buffer.** Measured on an Apple M4 (macOS 15.7) with our own kernels: a command buffer whose `encodeWaitForEvent` is not satisfied within about 5 s fails with `kIOGPUCommandBufferCallbackErrorTimeout` (5.006 s for waits of 5, 10 and 20 s; a 2 s wait completes). Its work does not run and the signals encoded in it are not delivered, so a fence it would have moved stays behind, and buffers behind it on the queue fail the same way. Buffers queued behind a long-running one fail too (a single 30 s dispatch completed; the two buffers queued after it failed). D3D12 lets a queue's `Wait` last until its signal comes, so `native/title.rs` keeps every unsatisfied fence wait on the CPU until observed backend completion, even when its producer has committed: that producer can still be delayed or fail asynchronously. This trades GPU-side wait scheduling for CPU polling: an already-committed producer completing between polls can add roughly one nominal 1 ms timer interval before dependent work is submitted (potentially longer under host scheduling or lock contention; title calls also pump). A before/after headless frame-rate comparison is not yet available because the development machine has no game installation; the functional tests do not establish the frame-rate impact. Each queued wait retains its specific backend fence through title release and address reuse, releasing it after consumption. Presents join the same held FIFO as signals, retaining their texture and surface until submission, so they cannot overtake a CPU-held fence wait or rendering; a later signal stays behind the present. Drawable acquisition runs on a per-surface worker, outside the shared title lock. A pending drawable leaves its present at the FIFO head while other queues continue; per-frame autorelease pools release drawable references when draining multiple presents. Deferred presentation failures are logged by the pump. The standalone blocking `Metal::present` helper polls at 1 ms intervals and returns an error after a 2 s drawable wait; the title uses only nonblocking `try_present`. Unmapped GPU reads and writes do not fail a command buffer on this hardware (they are dropped), so they cannot be used to provoke a failure in tests. Whether this was the 53 s time-out above is not confirmed; the regression test is `a_queue_wait_longer_than_metals_event_wait_limit_still_runs_the_work`.

#### What the boot waits on (20 to 50 s runs, `VICTORY_PROFILE`, `VICTORY_TRACE_FAILS`)

* The boot is not waiting on sign-in, store, packages or a missing file: the title's GDK calls are `InitializeApiImplEx` and GameInput only, no failed file open is logged, nothing polls an XAsync block. Calls by time: `WaitForSingleObject` (70k calls in 18 s over many threads), `Sleep`, `d3d12` slot 0x1c8 (pipeline creation, 23k), 0x1b8 (state variants, 41k), `qsort`, string compares.
* The one long poll is DirectStorage: the title loads about 9,500 requests (`G:\data\ttdb\...ttpf`, the `.rpf` archives) through one queue and polls entry 0 of its status array in a `Sleep(1)` loop (20,000 polls in 20 s, `dstorage status array` slot 0x18 returning `E_PENDING`). The queue is not stuck (`VICTORY_*` log of its lanes: reads 3,361 falling to 27, no failures, `held 0`), it drains at about 20 MB/s with workers 90% idle (the title submits in small batches); it finishes at about 30 s into a run (frame ~770 on the fast build). Right after it, the draw count jumps from 3 to about 21 per frame and new pipelines appear: that is the first content-producing work, and with the shader fixes merged it encodes (frame 1024: recorded 5749, encoded 5747).
* The title then hits its int3 (the perf agent's) at frame ~850 to ~1030, before a frame dump of the new work could be taken.

#### Extra vertex outputs, periodic dumps, first content draws

* Guess: a pixel shader's `TEXCOORD` n that the vertex shader does not write is declared as an (undefined) vertex output (`Options::extra_params`, made at the draw by `Shader::translate_extra`), as the converter refuses a pipeline whose fragment inputs the vertex stage lacks. After it every draw of the boot has a host pipeline (`no_pipeline=0` to frame ~900).
* `VICTORY_DUMP_TARGETS=<dir>,<seconds>,<every>` dumps repeatedly (files `t<n>_<second>.ppm`).
* First content draws (frame ~830 on, ~20 per frame into a 3840x2160 RGBA8 target with depth, after the DirectStorage load): with the real shaders the target stays black; with `VICTORY_DEBUG_PS_RED=1` a red band covers the bottom ~9% of the target, its right edge slanting (a ground-like surface seen from a camera: real geometry reaching the screen through the real vertex shaders). So the vertex path draws; the real pixel shaders write black there (probably sampling textures not streamed in yet, not examined).

#### The content draws (`VICTORY_TRACE_CONTENT=<dir>[,<seconds>[,<format>]]`)

* The ~20 draws per frame after the DirectStorage load (frame ~830) sample no texture at all: each has a descriptor table of constant buffers only (64 or 1536 bytes, 62 to 460 non-zero bytes: colours such as (1,1,1,1) and (0.976,...), scale and offset values like 3.05e-5, 0.748 and -0.92) and two root constants [0, 0]. They look like a batch of screen-space quads (UI, a fade or a mask pass), not world geometry.
* The boot passes (3 per frame) sample the 3840x2160 RGBA8 target these draws write (`0x73c7520000`), which is all zero including its alpha: so everything downstream stays black as long as these draws write (0,0,0,0).
* With the real pixel shaders the target and its alpha are 0 everywhere; with every pixel shader forced to (1,0,0,1) a band shows, so coverage, blend, depth and formats let pixels through. The cause is the real pixel shaders' output (their math, an input the vertex shader supplies, or the undefined extra vertex outputs), not yet identified.
* `D32_FLOAT_S8X24_UINT` (DXGI 19) now maps to the host's depth-stencil format; before, the scene's depth target had no host texture, so its draws ran without depth.

#### Rectangle corner order, a content pixel shader, and the depth suspect

* Rectangle lists come as top-left, bottom-left, bottom-right (observed in the title's vertex data), so the missing corner is `v0 + v2 - v1`, and the strip is v0, v1, missing, v2 so both triangles wind alike (the first try, `v1 + v2 - v0` last, covered half the target: the second triangle was back-face culled by the console's rasterizer state). With every pixel shader forced red the rectangle passes now cover 100% of the target.
* A content pixel shader (`825a5674`): `rgb = clamp(attr0.xyz * attr2.yzw + attr1.yzw)`, `a = clamp(attr0.w * attr3.x + attr2.x) * attr1.x`, one compressed FP16 `exp mrt0`, no kill. Its vertex shader (`2927a7de`) exports param0 = vertex colour (unorm8x4), param1 = (an R8 byte at offset 7, then constants), params 2 and 3 constants, position = a matrix from the constant buffer times the vertex's float2 at offset 8 (values near +-32768, scale 3.05e-5). The vertices are 16-byte, indexed (u16, 30 to 4500 indices per draw) with white or dark colours, the constants near (1,1,1,1): so the expected output is vertex colour, i.e. white UI geometry, and nothing in the shaders explains zero.
* Forcing the vertex parameters 0 to 3 to 1.0 (`VICTORY_DEBUG_VS_PARAM=0,1,2,3`) with the real pixel shader still gives black targets, and with the pixel shader forced red the content draws showed a band only in the run before the depth-stencil format mapping (DXGI 19) was added, not after. So the prime suspect is the depth test now active on these draws (their depth state comes from 0x1b8 variants or the guessed default less-equal; a reversed-Z title cleared to 0 with a less-equal test passes nothing). A `VICTORY_DEBUG_NO_DEPTH=1` run was inconclusive (all dumps black, boot passes included: the run probably died early).

#### Split pixel inputs, depth, video (guessed path)

* The merged `lower.rs` splits a pixel input read two ways (perspective and flat) onto a fresh semantic index. That index was the "texcoord4" the vertex shader never wrote; declaring it as an undefined output made every such input read zero, which is why the content pixel shader (`rgb = colour * constant + constant` with the constant inputs flat) wrote (0,0,0,0). `HostShader::splits` now reports (original, new) indices and `Options::copy_params` makes the vertex shader write the new index with the original's values (`Guessed` passes them at the draw).
* No Bink video before frame ~1000: the draws of frames 695 to 830 sample no texture that changes (the boot passes sample the 4K target, the content draws sample none), and the only compute is the LUT.
* Debug switches added: `VICTORY_DEBUG_PS=white|alpha`, `VICTORY_DEBUG_PS_INPUTS` (not wired after the merge), `VICTORY_DEBUG_NO_DEPTH`, `VICTORY_DEBUG_NO_DEPTH_ATTACH`, `VICTORY_DEBUG_VS_PARAM`. `MTL_DEBUG_LAYER=1` overflows the title threads' stacks (a Metal call on a title thread), so it cannot be used; command buffers that fail now log `metal: command buffer failed`.

#### The logo, and why the content draws are invisible (constant buffer reads zero in their vertex shader)

* Debug switches `VICTORY_DEBUG_PS=in<N>` (raw pixel input N as the colour), `VICTORY_DEBUG_ONLY_INDEXED=1` (skip the non-indexed boot passes, so the content target holds the content draws alone) and `VICTORY_DEBUG_VS_POS=1` (vertex positions from the raw vertex xy times 1/32768 instead of the constant-buffer matrix).
* Content draws alone, real constant buffers: nothing is drawn even with every pixel shader forced red, so their vertex positions are degenerate. With `VICTORY_DEBUG_VS_POS=1` they draw: a dark background quad and then a large white vector logo (a "Y" crossing an ellipse and an "X", the first content the title shows), filling the target at that scale (the real matrix scales it down and places it).
* The vertex shader's constant-buffer dwords read zero on the GPU although the title memory holds them at submission (`VICTORY_TRACE_CONTENT`): `in2` (param 2 = s11..s14, expected (0,1,1,1)) is black; `in1.x` (the vertex's R8 byte) is correct. The boot passes' constant buffers (an identity matrix, 480 bytes) read fine with the same machinery, so the open difference is these content draws' tables (1536-byte buffers in a table at heap index ~680k to 980k, two root constants [0,0]), or the memory being reused before the GPU reads it. (Resolved below.)

#### First real frame: two causes of the zero constant buffers (resolved)

* **Root layout.** Guessed render pipelines gave the converter the host's root layout (`Binding::layout`) only for stages that read title memory. Without it the converter makes the user-data block a root CBV, a pointer in the argument buffer, while `translated_args` writes the dwords inline; so every guessed vertex and pixel shader read its user data (descriptor table offsets, root constants) through the address formed by user-data dwords 0 and 1, here 0. Seen by converting the translated vertex shader both ways and reading the AIR (`llvm-dis` on the bitcode in the metallib): without a root signature it loads a pointer from the argument buffer, with one it reads dword 8 inline. Compute pipelines always had the layout. Now render stages get it too. A stage with immediate samplers needs them in the layout (the converter refuses it otherwise, "Resource SMP ... not referenced by the root signature"): `RootLayout::static_samplers` carries the decoded `StaticSampler`s (`s<n>`, space 0) and `msc.rs` passes them as the root signature's static samplers. With it the boot passes' pixel shader (`9406103f`, which samples the content target) runs, and the presented image shows the menus.
* **Copied descriptor records.** The title copies view records into its shader-visible heap with plain stores, which no device call reports: at submission the host heap entry of a content table was all zero (read back from the Metal heap) while the title's record named the constant buffer. `NativeHost::remirror_tables` now checks, at each draw and dispatch, the first 16 entries of every bound table against the record each was last mirrored from (`NativeHeap::mirrored`) and skips unchanged records after a successful mirror. A buffer view whose address is still unmapped gets a zero-length null view, and any entry whose mirror attempt could not complete yet (`NativeHeap::pending_mirror`) is retried only once the record, the pool table's generation, or the registered-resource epoch changes (rather than re-encoding the null view at every draw). Root SRV/UAV lookups (`NativeHost::root_view`) likewise query `PoolTable::mapping_at` directly in `O(log n)` without rebuilding the full mapping snapshot when streaming updates the pool table between draws. The scan extends past 16 entries when shader metadata requires it. Views of resources the host has not realized yet are not made there.
* **Views of memory in no pool.** A buffer view whose address the pool table cannot resolve now writes the null view (size 0) into its host heap entry, and `mirror` still returns the error; it used to leave the entry as it was, so a descriptor the title reused for such a buffer kept showing the buffer it named before, and shaders read and wrote that memory, possibly given to something else since (a cause of writes landing elsewhere, issue #15). The entry is not marked mirrored by `mirror`. Image and sampler views the host cannot make still leave the entry as it was: a buffer is not something to put in a texture or sampler entry. A buffer view of address 0, which is what D3D12 writes for a null view, is the null view for good and is marked mirrored: as memory in no pool it was tried again after every change to the pool table, and in the world, where streaming maps pages between almost every submission, about 10,000 entries a submission were made again (twice the world frame rate without it on the run that found it).
* Ruled out on the way: the pool view of the constant buffer equals the title's bytes (no aliasing problem for the low, sub-4 GiB linear allocator), no mirror errors for it, the table's heap is the heap bound, residency (`VICTORY_METAL_RESIDENCY_SETS=1` changes nothing there).

Residency itself: what a descriptor heap names is resident through the heap's own `MTLResidencySet` (the heap buffer plus each allocation its entries name, added when first named and removed when the last entry naming it is overwritten), given to every command buffer that uses the heap, so residency follows the frame. Before, every allocation was named to every encoder with `useResource`: the world's heap names about 37,000 allocations, the kernel took about 155 ms per drawing render pass for that list whatever the pass's shaders, and a world frame with 35 such passes in one submission took over 5 s with the GPU idle (0.07 fps on an M5 Pro; 0.47 with the sets). The sets are the default only on a Mac with 32 GiB or more (a guess: the world's heap set holds 17 to 18 GB and no smaller Mac has run it); a smaller Mac keeps the per-encoder naming unless `VICTORY_METAL_RESIDENCY_SETS=heap` asks for the sets, and the choice is logged once at start-up. `VICTORY_METAL_RESIDENCY_SETS=0` gives the per-encoder naming back on any Mac. `VICTORY_METAL_RESIDENCY_SETS=1` also keeps the title's pool buffers in a set on every queue, which holds all of title memory (about 6.7 GB on a Series S profile) resident for the whole process and on an 18 GB Mac ended in `kIOGPUCommandBufferCallbackErrorTimeout` after the world load; by default the encoders name the pool buffers they use. A texture the title releases for good (its object's last reference, or the pool it was placed in) has its heap entries cleared (`NativeHost::release_resource`, counted as `heap_cleared` on the frame line): left alone they kept the host texture alive and resident until the title happened to write another view there. A cleared entry reads as one never written. It is written again when the title writes another record there, or makes a texture at the released object's address again (`register_texture`: the record is then checked against the new texture, as the title's record for it may equal the old one's). The old record alone is not mirrored again: in a run it named the next object at that address, an RGBA8 texture under a stale R8 view, and Metal asserts on such a view (the backend now refuses a view format Metal cannot cast the texture to, `gfx::castable`). A texture only replaced by another description at its address keeps its entries (the title may still read them; that release is a guess). The frame line logs the heap set's size (`heap_set_mb`). Not checked on a 16 or 18 GB Mac. Details in `docs/metal-backend.md`, "Residency (what a heap needs)".
* With both, a normal run (no debug switch) draws the content target: a dark (32, 32, 44) background and the white button prompts "ACCOUNT PICKER (Y)  SCREEN NARRATION (OFF) (X)  PLAYER (A)" at the bottom right, placed and scaled by the real matrix (the "logo" under `VICTORY_DEBUG_VS_POS=1` was these glyphs at 1/32768 scale). With static samplers in the layout the presented buffer shows the same frames (scratchpad `presented-finish-setup.png`).
* Texture formats added for the menus: DXGI 2 (`R32G32B32A32_FLOAT`), 56 (`R16_UNORM`), 61 (`R8_UNORM`) and 65 (`A8_UNORM`, a 2048x2048 UI atlas). Views of them had no host texture before. With them, runs reach the legal-notices menu (about 90 s with `VICTORY_KEYS`). Still open: the body font's x-height-only letters (a c e m n o r s u v w x z) draw as filled boxes, while letters with ascenders or descenders are right. The title never calls `ClearDepthStencilView`, and stencil-only clears would be dropped anyway (`glue::clear_dsv` acts on flag 1 only), so stencil-then-cover text was the first suspect; ruled out since: no pipeline enables stencil (`VICTORY_TRACE_PIPES=1` logs each guessed pipeline's depth, stencil and blend state), and the atlas reaches the host (below). The cause was the blend state (below).
* Debug runs: the content draws start about 5 s before the boot-wait breakpoint, so dump every second (`VICTORY_DUMP_TARGETS=<dir>,30,1` with `VICTORY_TRACE_TARGETS=1`, which the dumps need) and check that the target was drawn before the last dump. `VICTORY_DEBUG_PS=in<N>` reads the original input row, which a split input may have moved: a black result does not mean the vertex shader wrote 0.

#### Green movie frames: textures written after their first upload (resolved)

* The boot movie (Bink, about 40 to 55 s with `VICTORY_KEYS`) is one draw a frame into a 3840x2160 sRGB target (DXGI 29), sampling three `R8_UNORM` planes (Y 3840x2160, U and V 1920x1080), three sets of them in turn. Each plane was realized and uploaded blank (all zero) about 3 s before the title decoded into it; the scanner then saw the change one round later, and by then a round over every watched texture took about 2 s (900 textures, 2.4 GB). So the first frames of each set showed zero planes, which convert to solid (0, 193, 0), and later frames an old set: the green screens and flicker.
* Fix: a texture whose memory changed after its first upload, or that was blank at it, is hot for the next 600 submissions: each submission probes 8 pages spread over its memory (`textures::probe`) and syncs it when they changed. A movie's planes, rewritten whole, are caught at the submission that samples them. A hot texture of at most 4 MiB that changed more than once (a glyph cache) is probed whole instead, so a few new glyphs are seen at the next submission too; one written once after a blank upload (streaming) is sampled, as probing all of those whole cost frames. Shortcut: a small write into a sampled texture still waits for the scanner's round. The probes of one submission are bounded by time (`PROBE_BUDGET`, 2 ms, at least 32 textures, the cursor resuming where the last submission stopped), not by a count: a limit of 32 probes a submission came back as green flicker, because the boot movie runs with 500 to 700 hot textures (blank uploads of textures the title streams in), so a plane written after its blank upload waited 16 to 20 submissions to be seen; thousands of hot textures later in the load are what the bound is for. With it, no dump from 36 to 55 s has a green pixel and the movie plays (scratchpad `movie_t3_41_c655e0000.png`).
* Came back (Series S, 2026-11): the planes are realized and uploaded blank 25 to 40 s before the movie decodes into them (the movie starts anywhere from 34 to 65 s, and in some runs not within 2 minutes), so by then they had spent their 600 hot submissions and gone cold, and the first frames waited for the scanner again: 35 green frames counted at the movie's start (`VICTORY_COUNT_GREEN=1`), with the planes' first content in memory 1.5 and 2.5 s before it was uploaded (a plane trace comparing memory changes with uploads). Fix: a texture uploaded blank is kept in a list of its own (`Title::blank_keys`) until it is written, however long that takes, and probed at every submission after the hot ones with a budget of its own (2 ms, at least 32), by one 256-byte read in its middle (`probe_nonzero`), so a few hundred blank textures are all reached in one submission. Shortcut: a first write that misses the middle of a blank texture waits for the scanner.
* Cooling by submission serial (`Title::sync_serial`, `Tracked::hot_until`): when world streaming puts thousands of textures into `Title::hot_keys` (18,900 observed), decrementing a per-texture counter only when `probe_round` reached it kept each texture hot for `600 * (hot_keys / probed)` submissions (minutes to over an hour). Each non-blank re-upload now records `sync_serial + HOT`, and `probe_round` evicts entries whose `hot_until < sync_serial` without reading memory or spending a probe while keeping wrapped removals inside the unvisited prefix (`native::texture_tests::hot_textures_cool_by_submissions_even_when_probe_round_is_capped`).
* The movie also ran at 12 to 20 presents a second (30 before and after it): probing the six 2 MiB chroma planes whole at every submission took about 15 ms a submission, on top of the uploads (about 0.4 s a second for 250 MiB of planes). A hot texture whose writes show in its samples (a movie's planes, rewritten whole) is now read whole only every `WHOLE_EVERY` (8) probes; a change found then that the samples missed (a glyph) turns whole reads at every probe back on, as does a change only the scanner saw. (Since then the choice is made at each upload and covers streamed textures: "Texture sync without the host's lock" below.) Its whole hash is compared with the hash of its last upload. Headless Series S, both slots taken, during the movie's 16 s: gaps over 50 ms between presents went from 72 to 5 (longest 134 to 112 ms), green frames from 1 to 0 (that run's movie started at 30 s, before its planes cooled).
* The UI atlas (A8 2048x2048) is not affected: it is blank until the title draws its first text, and is uploaded within 0.1 s of that.
* `VICTORY_TRACE_CONTENT=<dir>,<seconds>,<format>` traces only the draws into render targets of that title format, boot passes included (the movie's draws are skipped otherwise), and writes 8-bit textures (A8, R8) as grey PPMs: the title's memory once (`<key>_title_<draw>.ppm`) and the host texture at each draw (`<key>_host.ppm`).
* Dumps of the presented image are read without waiting for the GPU: some show the top of the frame black in 1024-pixel steps while the movie target is complete. That is the read racing the draw, not a rendering fault.

#### Texture sync without the host's lock (27 November, Series S, headless)

* In the world a submission (`ExecuteCommandLists`, some 30 a frame) spent nearly all its time bringing textures in step with title memory, under the host's `TITLE` lock that every other title thread's call waits for. `VICTORY_TRACE_TEXTURE_SYNC=1` showed about 1,000 textures and 500 MiB a second read whole, hashed and detiled there for minutes, 25 to 70% of them unchanged.
* A submission now lists the textures it must read under the lock (`Title::sync_jobs`: those never uploaded, and those the scanner or a probe found changed), reads, hashes and detiles them without it on up to 6 threads (`textures::prepare`), and takes the lock again only to upload them (`Title::sync_apply`) and to run its lists. `glue::submit` keeps submissions in order with a lock of its own, taken before `TITLE` and never inside it. A texture released while it was read is told by a serial number (its key, an object's address or a placement, names another texture later) and its reading is dropped. The unit tests share one title and count their own uploads, so there the lock is kept throughout (`cfg!(test)`).
* What a submission read is what the scanner compares with (`Watch::seen`). The scanner used to report every new texture and every write a probe had caught already, and each report was the whole texture read once more. A texture made anew under a released key starts over there, so a render target's first sight is its baseline again.
* A hot texture's whole check (the read that catches a write its 8 sampled pages miss) is one of those reads without the lock, not a hash under it. Whether a texture's samples showed its last write is decided at each upload, whoever found the write. If they did (a movie's planes, a streamed texture written whole after its blank upload), it is read whole once in `WHOLE_EVERY` (8) probes, and only within `WHOLE_SPARE` (1 MiB a submission; one that is due and not read stays due). If they did not (a glyph, or a streamed GFX10 mipmapped texture whose coarse mip tail at the start of the allocation has unused padding at offset 0 and unmapped fine mips across the upper 75%), it is read whole at the very next probe to catch an immediate burst; once a follow-up whole read finds nothing changed, `sampled_sees_writes` returns to periodic `WHOLE_EVERY` checks within `WHOLE_SPARE`, doubling after each further unchanged whole check up to `WHOLE_EVERY << WHOLE_BACKOFF_MAX` (256 probes) while the scanner continues watching every texture. Until now every texture written once after a blank upload was read whole at every probe, and then every texture whose write missed the samples stayed on every-probe whole reads across all 600 hot probes even when unchanged.
* A texture whose whole read met an unmapped or protected range (`Tracked::partial`, `Watch::partial`) skips the initial whole-span `mach_vm_read_overwrite` on later whole reads and scanner rounds, walking readable `mach_vm_region` spans directly and zeroing only the unmapped gaps instead of failing the full-range read, zeroing the whole buffer, and reading the mapped prefix a second time; once every page in its range is readable again, `partial` clears.
* Shortcut: an atlas whose first glyphs reach a sampled page gets its next ones up to 8 probes late, once (per-sample hashes would tell a partial write from a whole one); after repeated unchanged whole checks, a solitary write that misses every sampled page waits for the backed-off periodic check or the scanner round. Guesses, marked in the code: `WHOLE_BUDGET` (8 MiB) and `WHOLE_SPARE` (1 MiB) of whole reads a submission, `WHOLE_BACKOFF_MAX` (5 doubling steps, up to 256 probes), `SYNC_THREADS` (6), `SYNC_BATCH` (256 MiB read and detiled at a time).
* Measured on warm runs with `VICTORY_HOLD_BYTE` on the init watchdog's flag: world frames presented from 30 to 150 s after the world starts (its first indirect rectangle-list draw). 0.38 a second before (46 frames), 1.17 with the reads off the lock (140), 1.73 with the whole-check rule and the scanner's baseline as well (208; that build also has main's G-buffer and upscale fixes). A second of world in the last one's trace: 45 submissions read 1,670 textures and 840 MiB (290 for the first time, 680 unchanged, 780 with memory that could not be read at once) in 0.41 s without the lock (the reading threads: 0.5 s reading, 0.44 s hashing, 0.24 s detiling); under the lock, 28 ms probing the hot textures (18,900 of them at most), 81 ms probing the blank ones, 94 ms uploading. Whole checks: 790 and 410 MiB a second, 1,630 and 330 MiB before the rule (17 and 9 MiB a submission, 44 and 9 MiB before). `WHOLE_BUDGET` bounds both: the rule halved their number, not their bytes, and what is still read at every probe are textures whose last write their samples did not show.
* `victory_formats::texture::Layout::walk` precomputes column block offsets and low-bit contiguous micro-runs (`1` to `32` bytes) for XOR swizzle modes (`_X`, `_T`) and hoists the per-slice and per-row address/XOR terms out of the inner column loop, cutting a `2048x2048` `SW_64KB_S_X` detile to ~1.3 ms at 4 B/element and ~5.6 ms at 16 B/element (`texture::xor_tests::partial_xor_runs_with_pipe_bank_xor_round_trip_every_element_size`).
* The suspect that two descriptions placed at one address release each other in turn ("Placed textures are released" below): the trace counts the placements that replace another at their address, and those of them that had been at that address before. In 260 s of world, 32,291 were replaced and 5,715 of them (18%) were returns, against 62,656 first uploads. It happens, but it is under a tenth of the first uploads and not what makes the world slow.
* Still open: whole checks of textures whose writes the samples miss fill `WHOLE_BUDGET` at every submission and mostly find nothing (the scanner reads the same textures on its own thread); nearly half the textures read have memory that cannot be read at once and are read page by page; the submitting thread waits for its reads; the probes are budgets a submission (2 ms for the hot textures, 2 ms for the blank ones, at least 32 of each), which at 30 submissions a frame is over 100 ms a frame; hot textures cool one probe at a time, so thousands stay hot for minutes; `mach_vm_read_overwrite` on 6 threads reads about twice as fast as on one, not six times. (Now read straight from the pools and digested without blake3: "Texture reads straight from the pools".)

#### Fewer waits for `TITLE` (27 November)

* In the world (1.9 fps, `VICTORY_PROFILE_CALLS=1`) the threads waited about 3.9 s a second in all for `TITLE`, while its holders held it under 1 s a second. The waits are not the lock's hand-off: the lock was busy most of the second, and each of some 45,000 acquisitions a second waited behind the long holds (a submission's last `with_title`, 6 ms; its texture jobs, 3 ms; the timer thread's `refresh`, 0.3 ms every millisecond) and then for its own wake-up. By the profile's own figures, 30 to 70 µs of wait came with each acquisition that held the lock for 0.1 to 7 µs: `glue::mirror` (every view the title writes, and every one `CopyDescriptorsSimple` copies, one acquisition each), the root tables, constants and views, and `SetPipelineState`. Fewer acquisitions, and less work under the lock, are what cut the wait.
* `VICTORY_DEFER_MIRRORS` (default on; `=0` as before): `glue::mirror` queues the handle and returns. The next holder of `TITLE` mirrors what is queued, each handle once, in order, before it does anything else (`with_title`, and the timer thread before `refresh`, whose pump may run held work). Every reader of the host's heaps holds `TITLE`, so it sees every view written before it took the lock, as before. A view is mirrored from what its record says when it is mirrored, so a record the title wrote twice meanwhile is mirrored once, as its last write; the queued work shows as the section `mirror.queued`, inside whatever site took the lock. Test: `title_tests::a_view_written_while_the_lock_is_held_is_mirrored_by_its_next_holder`.
* `VICTORY_UNLOCKED_ROOT_ARGS` (default on; `=0` as before): `SetPipelineState`, the root constants and views, and a root table set into a slot that already names a table of the same heap, take the list's own lock and not `TITLE`. That is sound because they change only that list's plain data and clone or drop no `Rc` (an `Rc` count is shared with what the host and other lists hold, under `TITLE`): constants or a view over a slot that holds a table (dropping its heap's `Rc`) take `TITLE` as before, and a table is pointed at another entry of the heap it holds only while no heap was made or dropped since it was set under the lock (`host::heap_changes`) and no other heap overlaps that one (`NativeHost::heap_alone`), so the heap and index are those `heap_of` would give. The list's lock is the only other way into a list (`with_list`, `submit`), and nothing is locked inside it. Test: `title_tests::root_arguments_of_a_list_are_set_without_the_title_lock` (they finish while another thread holds `TITLE`).
* `VICTORY_DEFER_LIST_RESETS` (default on; `=0` as before): `Reset` swaps the list's recording for an empty one under the list's own lock and queues the old one; the next holder of `TITLE` drops it (`reset.queued`), before anything else, as with the views. Moving a recording moves its `Rc`s without touching their counts, so their drop stays under the lock. Each reset had waited about 1.7 ms for `TITLE` at the start of a recording (`lock_wait.TITLE` at `reset_list`, 540 ms a second). Test: `title_tests::a_reset_while_the_lock_is_held_drops_the_recording_under_its_next_holder`.
* `VICTORY_TABLE_CHECK_ONCE` (default on; `=0` as before): `NativeHost::remirror_tables`, which reads each bound table's entries for records the title copied with plain stores (one `mach_vm_read_overwrite` a table) at every draw and dispatch, reads a span (heap, first entry, entries checked) once per `execute`, and again only when the host's resources change. The title writes its records before it submits, so the later checks of a span read what the first mirrored. The pool table is left out on purpose: title threads change it without the lock about 2,000 times a second in the world (the generation in `following the title's pages` went from 6,741 to 64,887 in 28 s), so keyed on it the span would be read again at nearly every draw. What that gives up: an entry left pending (memory in no pool) was tried again at a later draw of the same submission if a title thread mapped its memory meanwhile; it is now tried at the next submission. A mapping made while a submission is being prepared races with it either way. Test: `tests::a_bound_table_is_checked_once_a_submission`.
* `VICTORY_TABLE_PAIR_MEMO` (default on; `=0` as before): the page table of the pool-offset contract (`addr::build`, rebuilt by `NativeHost::memory_table` for a heap whenever the pool table changed since its last build, which in the world is before nearly every draw that reads memory by address) looked up each 64 KiB page's view pair by searching all the pairs (up to 255). It now looks a pair up once per run of pages that share it, which gives the same pair (the lookup finds the key first, and a full set stays full). `addr::tests::cost_of_a_table_build` (`--ignored --nocapture`; 8 GiB of mappings in 64 MiB pools, 120 pairs taken) on the M5 Pro: 4.8 against 0.22 ms a build natively, 4.7 against 0.30 ms under Rosetta. That matches the longest `submit.prep.descriptors` calls of the world run (4.5 to 6.8 ms). Test: `addr::tests::a_table_built_with_a_pair_a_run_is_the_one_built_with_a_pair_a_page` (the same words and pairs either way).
* Measured in the world with the switches above (coordinator, 27 November): the waits for `TITLE` halved (4.1 to 2.0 s a second) and the frame rate did not move (1.9 against 2.0 fps): no thread is busy (the busiest at about 40%), the title's threads spend 58 to 74% of their time in `WaitForSingleObject`, the GPU is busy 21 to 25%. The frame is bound by a serial latency, about 25 ms a submission. The instruments for it, all under `VICTORY_PROFILE_CALLS=1` as `profile_section` lines: `wait.{fence_event,event,thread,semaphore,mutex,timer,multiple}` (a title wait's time by what it waited on; `fence_event` is an event the host set for a fence before; a `WaitForMultipleObjects` counts under the object that ended it, `multiple` when it timed out), `gpu.commit_to_completed` (a command buffer's commit to its completion handler) and `gpu.run` (its GPU time), `gpu.completed_to_signal` (the last completion handler to the title's fence copy raised), `held.value_wait` and `held.fence_wait` (how long held work waited before a pump let it run), `timer.interval` (between the timer's ticks), and `submit.prep.descriptors.{read,mirror,table_build}` inside `submit.prep.descriptors` (the table checks' reads of the records, the entries mirrored again, the page-table builds; `calls` of `table_build` is the number of builds).
* `VICTORY_TIMER_WAKES` (default on; `=0`: a plain 1 ms sleep): the timer thread sleeps 0.5 ms, then waits for a command buffer's completion since the last tick (`victory_metal::stats::wait_completion`) or 0.5 ms more, whichever is first: a tick at most 0.5 ms after a completion, at most 1 ms apart as before, never closer than 0.5 ms (waking at every completion with no floor made the GPU unit tests twice as slow, the timer taking the lock back to back). `VICTORY_RAISE_BEFORE_PUMP` (default on; `=0`: after only): it raises the fence values the GPU reached before it runs held work as well as after; running held work prepares and encodes whole submissions, and the title's threads waiting for a fence event waited for that too.
* `VICTORY_MEMORY_TABLE_ONCE` (default on; `=0` as before): a heap's page table is built at most once a submission (the pool table changes between nearly any two draws). `VICTORY_PLAIN_RECORD_READS` (default on; `=0` as before): records in descriptor memory the device allocated itself are copied without `mach_vm_read_overwrite` (`descriptor::read_owned`: such memory stays mapped until the heap's last release, which takes the registry's write lock first); heaps placed in title memory still go through `safe_read`. Test: `title_tests::a_heaps_own_records_are_read_plainly_until_it_is_released`.
* `title_tests::a_refused_pipeline_drops_its_work_and_nothing_else` fails when the suite runs slowly (a loaded machine): the pipeline is put off by the frame's 10 s first-bind budget (`prewarm::FIRST_BIND_BUDGET`; tests present no frames), which counts no refusal.
* Measured with those instruments (coordinator, binary 80e1c7b4): `held.value_wait` 28 a second, each held 526 ms on average (some 12 to 14 held pieces a frame, each about a frame long); `gpu.commit_to_completed` 33 ms against `gpu.run` 15 ms; timer changes within noise. The frame was a chain of GPU round trips: a piece waiting for a value an earlier submission's bottom-of-pipe write gives went to the GPU only once that write had landed and a pump saw it.
* `VICTORY_HELD_BY_ORDER` (default on; `=0`: held work waits for the value in memory): a held segment whose waits do not hold in memory but will once the bottom-of-pipe writes the host already committed have landed (`Ahead`: by title address, the byte a committed fill of 8 bytes or fewer into a pool leaves there, its title queue and the value of that queue's order fence its command buffer signals; a wider fill or a copy over a byte, from any queue, forgets it; entries go once their fence is reached) runs at once, ordered on the GPU behind the writer: nothing more on the writer's own queue (one backend queue runs in commit order), an event wait on the writer queue's order fence on another (`execute`'s waits). The GPU sees the same: the segment's commands run after the writer's, as when it waited, so they read what it wrote. The host's own reads while it encodes the segment are of title data the GPU does not write: descriptor records, the pool table, root arguments; indirect arguments and counts are read on the GPU. A wait no committed write explains (a store by the title's CPU, a writer still held, a shader's store) waits in memory as before. If the writer's command buffer fails, its events (the order fence among them) are paid from the CPU as before (`Owed::recover`), so the waiting one runs. Counted in `Stats::ordered` (and `waited`); sections `held.by_order` (how long such a segment had been held: about 0) and `held.order.cross_queue` / `held.order.same_queue` (calls: event waits added, and pieces let go behind their own queue). Test: `title_tests::a_wait_for_a_value_a_committed_list_writes_runs_behind_it` (the writer's queue stalled on the GPU; the waiting list is committed before the value lands and reads the writer's output).
* What the GPU spends its time on (`VICTORY_TRACE_SLOW_GPU=<ms>`: a command buffer that runs at least that long on the GPU is logged with its passes: each compute pass's programs and group counts, `|` before a dispatch the title ordered after the ones before it, each render pass's draws). In the world (27 November, `gpurun`, 1.78 fps) 72% of the GPU's run time was in compute-only buffers; one of about 135 ms a frame held 670 dispatches in two passes (programs `e30970f1727063fd` 206 times at one group, `3b90165a77d95cdf`, `3cf39f4495b908d0`, `c42a31951201f9a0`...: the ray tracing structures' build, by its shape), another of about 50 ms 1,885 dispatches. A compute pass's encoder was serial: each dispatch waited for the one before. `GPUStartTime`..`GPUEndTime` leaves out the time a buffer stood waiting for an encoded event (victory-metal test `event_wait_timing`, ignored: 50 ms waited, 0.00 ms counted), so this is execution.
* `VICTORY_CONCURRENT_DISPATCH=1` (default off while it is measured): a compute pass's encoder is concurrent, and a dispatch waits for the ones before it (a memory barrier over buffers and textures) only where the title ordered it: after a `ResourceBarrier` or a barrier group (the newer lists' 0x490, which the game uses for its compute: with only `ResourceBarrier` hooked, the 687-dispatch pass showed 4 barriers), and at the first dispatch of a list or segment. Test: `tests::dispatches_are_ordered_at_barriers_and_list_starts`.
* `VICTORY_SUBMIT_THREAD=1` (default off while it is measured): `ExecuteCommandLists` copies the lists' segments under `TITLE` and returns; a "victory submit" thread brings the textures in step, prepares, encodes and commits. Signal, Wait, `PresentX` and the retiring of a list's upload memory go through the same line in the title's order; releasing a queue or a fence drains it first. Each submission had held the calling title thread about 18 ms (`lock_held.submit_order`). With it on, two texture tests that read a submission's result without a fence fail: they assume the call is synchronous.
* `VICTORY_VIEW_CACHE` (default on; `=0` as before): a heap entry's texture view and sampler are made once per texture and description (a view checked through a weak reference to its texture) instead of at every entry mirrored: the title copies its records into new entries for every draw, some 90,000 a second. Test: `tests::a_texture_view_is_made_once_per_texture_and_view`.
* `VICTORY_PENDING_BY_RESOURCES` (default on; `=0` as before): a bound table entry the host could not make (`mirror` gave `Ok(false)`) is retried when the resources change, not at every pool-table change. Counters `submit.prep.descriptors.{retry,unmade,failed}` (calls).
* `VICTORY_DROP_PROGRAMS=<hash>,...` (experiment, unset by default): every draw and dispatch of a pipeline with one of these programs is dropped.
* `VICTORY_TRACE_TIMELINE=1`: `timeline` lines for every submission, Signal, Wait and present, and every command buffer's commit, GPU start, GPU end and completion, on one clock (host uptime, the clock of `GPUStartTime`).
* Not changed: the `submit order` lock is held for the whole of `glue::submit` (the texture reads without `TITLE` included), so its `lock_held` is the submissions' own time; only other submitting threads wait for it. Encoding stays under `TITLE` (the backend's objects are `Rc`s).

#### Texture reads straight from the pools (27 November)

* Why the kernel read: a texture's memory is a title address, the title's alias of pages of a physical-page pool, and the title may unmap or protect it at any time (fine mips of a streamed texture are mapped later; an unmapped page has no access). The first texture code read it with `mach_vm_read_overwrite` because a plain load there would fault on a host thread ("only an address, checked by the kernel when read", 982e0488); 09eca265 and 4ac2b477 then read failed ranges page by page through `mach_vm_region` so a hole did not zero the whole texture. In a second of world that was 0.5 s of the reading threads' time, and `mach_vm_read_overwrite` on 6 threads read only twice as fast as on one.
* Now every texture read (a submission's whole read, the hot and blank probes, the scanner, the copy-back's check) copies what the pool table maps straight from each pool's own mapping (`PoolTable::read`), as the GPU reads it (zero copy). That mapping is never moved, protected or unmapped while the pool lives, and `xmem_physical` unmaps it only after `pool_released` returns; `pool_released` takes the table's `live` lock exclusively, and a copy holds it shared, so a pool cannot go while a copy from it runs (`a_pool_is_released_only_after_a_copy_from_it_ends`). Title threads mapping and unmapping pages never take that lock, so they are not held up by the copies; a pool release waits for at most the copies under way (1 MiB each; the lock is writer-preferring). Nothing faults, and there is no fault handler to tell a host read from a title fault.
* What no mapping shows (a page the title has not mapped, memory in no pool) is still read by the kernel at the title's address, zeros where it is not readable, and counts as "partly unreadable" as before; a hole the table knows skips the failing whole read (`known_partial`). The pool page behind an unmapped title page may hold another view's bytes, so a hole is never read from the pool. A range in no pool at all is read exactly as before.
* The title may remap a range between the lookup and the copy: after each 1 MiB copy the mappings of that range are looked up again, and if they changed it is copied again (after 4 copies it goes to the kernel). The title may write the bytes while they are copied: that copy can be torn, as a kernel read of the alias could be, and the next probe or scanner round sees the rest.
* Shortcut: the protection of a mapped title page is not consulted. A page the title decommitted with its view kept (`xmem_physical::decommit`, no access) reads the pool's bytes, not zeros; the GPU reads those same bytes. `VICTORY_TEXTURE_KERNEL_READS=1` reads through the kernel as before.
* Change detection: blake3 (0.44 s of the reading threads' time a second of world) is replaced by a 128-bit digest of folded 64 x 64-bit multiplications over 64-byte blocks (`native::digest`, after the 7900 XTX fork's `texture::digest`). Each digest is only compared with earlier ones of the same texture's memory (`Tracked::last`, `Watch::seen`, the copy-back's check) or of its samples (`Tracked::probe`), never across textures or across runs. Fed 1 MiB at a time (the scanner) it gives the digest of the whole (a submission's read), which `Watch::seen` compares. `placed_key` (a placed texture's key, from its address and description: textures of different descriptions must not share one) and the shader and pipeline caches keep blake3.
* `texture_read_bench` (ignored; `cargo test --release -p victory-gpu texture_read_bench -- --ignored --nocapture`), 64 MiB of one pool in 64 KiB mappings, one thread, M5 Pro: arm64 natively, kernel 5,086 MiB/s, direct 34,007 MiB/s, blake3 1,274 MiB/s, digest 14,385 MiB/s (read and hash 1,019 against 10,109 MiB/s); x86_64 under Rosetta (`--target x86_64-apple-darwin`), kernel 3,095, direct 13,321, blake3 785, digest 5,864 MiB/s (626 against 4,072 MiB/s, 6.5 times). The kernel's best case: the textures of the world, half of them with holes, were read page by page. Not yet measured in the game; `VICTORY_TRACE_TEXTURE_SYNC=1` shows the MiB read from the pools and through the kernel and the read and hash times.

#### Texture churn: what is uploaded again and again (27 November)

* Measured in the world (one instance, 1280x720, `VICTORY_STREAM_PIPELINES=1`, `VICTORY_STATS_LOG=1`, medians over 270 s): 1.9 fps, GPU busy 17%, `victory texture scan` at 98% of a core, 1,274 MiB a second read whole by submissions and 997 MiB uploaded, for minutes, in a cutscene at 2 frames a second. Most whole reads upload (at t=250 s: 2,390 MiB read, 2,160 uploaded): the digest of the memory really differs from the one of the last upload.
* Every path to an upload, and what decides it (`native/textures.rs`):
  * First upload: a sampled texture realized since the last submission (`Title::unloaded`, `Why::First`). Nothing to compare with; uploaded. Render targets are never in it.
  * Scanner: `scan_round_paced` hashes each watched texture whole and marks it dirty when the digest differs from `Watch::seen` (the last whole read by it or by a submission); a render target's first sight is its baseline.
  * Hot probe: 8 sampled pages differ from `Tracked::probe` (`HotSample`), or the periodic whole check is due (`HotWhole`, `WHOLE_EVERY` with backoff).
  * Blank probe: 256 bytes in the middle of a blank texture are no longer zero (`Blank`).
  * `Title::sync_textures`: every sampled texture (tests and tools).
  * Every one of those only asks for a whole read (`Job::read`). The upload happens only when the digest of that read differs from `Tracked::last`, the digest of what the host texture holds (`Job::read`, again in `sync_apply` after a copy-back). So an unchanged digest never uploads, and the scanner's dirty set, the hot and blank lists and `WHOLE_EVERY` cost reads, not uploads. A render target's `last` is `None` until its memory is first uploaded, so its first change after the baseline always uploads.
  * Not from memory: depth textures (never watched), textures a GPU copy wrote (`kept_from_memory`), `write_back` (copy-back into title memory sets `last` to what it wrote, so nothing is uploaded for it).
* Which causes the code allows:
  * A GPU write through a host view (draws into a render target, compute through an unordered-access texture view) cannot change title memory: host textures are separate Metal textures, not views of the pools. That form of "the GPU writes it every frame" is ruled out. What can change it is GPU work writing the pools through buffers: copies, fills, texture-to-buffer copies, unordered-access buffer views, and shaders that address memory themselves (`Binding::memory`, which the host cannot see). If a texture's memory is also such a buffer (aliased placed resources), every such write uploads title memory over its host texture, a render target included (over what was drawn into it).
  * An unstable digest of a partly unreadable texture: what cannot be read is zeros on every path (`read_texture_chunk`, the kernel's reads of a pool table's holes), and the scanner and a whole read agree on the digest (`the_scanner_and_a_whole_read_agree_on_the_digest_and_see_a_bit_flip`). Two ways remain: a read whose mappings keep moving goes to the kernel, where a protected but mapped page reads zeros instead of the pool's bytes; and a page mapped in the table whose title alias the title decommitted reads the pool's bytes, which may be another view's that change (`PoolTable::read`, shortcut). `VICTORY_TEXTURE_KERNEL_READS=1` is the A/B for both.
  * Hot, blank and scanner rereads: they read, they do not upload (above).
  * Placements: one key per address (`Title::placed`), so two descriptions at one address evict each other and each return was a new texture and an upload of unchanged bytes (18% of 32,291 replacements in 260 s of world earlier: tens a second, not a gigabyte). Object textures and a placement of the same memory are tracked and uploaded separately (the diagnostic counts neither directly; see `made N times` and the address in its lines).
  * Content that is really rewritten (streaming into recycled slots, CPU-written dynamic textures): only the digests tell; the diagnostic keeps them.
* `VICTORY_TRACE_TEXTURE_CHURN=1` (`native/texture_churn.rs`) records every upload by texture key. Once a second: one summary line (uploads, MiB, the share of bytes whose digest the texture had among its last 8 uploads, the share into render targets, unordered-access views or GPU-written memory, MiB by path, MiB the scanner read, and since the start the uploads, the textures uploaded more than once, and the share of all uploaded bytes the top 10 and top 100 textures took), then at most 10 texture lines: the second's largest, then the run's largest. Each names the key, address, size, format, size in texels, swizzle mode, kind (`target`, `uav`, `placed`, `view-written`: a dispatch bound it for unordered access, `gpu-range`: GPU work wrote its memory through a buffer since its previous upload, `partial`), uploads and MiB this second and since the start, distinct digests in the last 8 uploads, returns to an earlier digest, how many textures were made under the key, and uploads by path. The trace also collects what GPU work writes (copy, fill and copy-to-buffer destinations, buffers bound for unordered access) in `NativeHost::execute` and `note_written`. Example (synthetic):
  `texture churn in the last 1.0 s: 231 uploads, 690 MiB (12% to a digest the texture had before, 81% into render targets, unordered-access views or GPU-written memory); MiB by path: first 21, scanner 590, hot-sample 79; scanner read 2210 MiB; since the start: 41200 uploads, 118000 MiB into 9100 textures (2300 of them more than once), top 10 textures 64%, top 100 91%`
  `texture churn now: key 0x8000f3a2c1d0e4b7 at 0x2a6c000000 32.00 MiB format 10 3840x2160 SW_64KB_R_X [target,placed,gpu-range]: 2 uploads 64.0 MiB this second, 530 uploads 16960 MiB since the start, 8 distinct digests in the last 8, 0 returns, made 1 times; by path scanner 530`
* With statistics on (`VICTORY_STATS_LOG=1`), the log line has `tex_uploads` (a second), `tex_scan_mib` (what the scanner read), `tex_returned_pct`, `tex_gpu_pct`, `tex_top10_pct`, `tex_top100_pct` (the record's last second; the shares need no trace switch, `tex_gpu_pct` counts GPU-written memory only with the trace on).
* Fixes, each with a switch that puts it back:
  * The scanner no longer reads a texture a submission read whole since its last round began (`VICTORY_TEXTURE_SCAN_SKIP_FRESH`, default on, `=0` as before): that read is the digest it compares with, so it would only find a write made since, which the next round finds. Shortcut: such a write is seen up to one round later by the scanner.
  * The scanner stops watching a texture once it is no longer filled from title memory (`VICTORY_TEXTURE_SCAN_SKIP_KEPT`, default on): a GPU copy's destination, whose reads found changes nobody read.
  * `VICTORY_TEXTURE_SCAN_MIB_S=<MiB>`: at most that much a second read by the scanner (default none, as before). Changes it alone would have found come later; the probes and first uploads do not wait for it. Try 512 or 1024 to see what the core it burns buys.
  * A placed texture another description took the address of is parked instead of released (`VICTORY_TEXTURE_PARK_PLACED`, default on): if its description is placed there again, it takes its host texture back and is read once, uploaded only if the digest differs from its last upload's. Only textures filled from memory alone are parked (not render targets, unordered-access textures, copy destinations or blank ones); at most 4,096 and 256 MiB, the oldest going first; with their pool. Test: five placements of two descriptions in turn, five uploads before and two now.
  * `VICTORY_TEXTURE_SKIP_GPU_WRITTEN=1` (guess, off): a render target, or a texture uploaded before, whose memory GPU work wrote through a buffer since its last upload, is not uploaded for the change found next (the change after that is, unless GPU work wrote it again). Off because a copy into a texture's memory may be how the title fills it (the host uploads what the title or its DMA writes into a render target's memory on purpose), and the host cannot see writes by shaders that address memory themselves. What would be right for those: nothing if the GPU wrote the host texture itself (the case above that cannot change memory), and for a buffer write into a texture's memory a detile on the GPU from the pool after that write, in the same queue (the design study's route A), instead of a CPU upload at the next submission that may run before the write. Turn it on for a run when the churn lines show the top textures as `gpu-range` targets with every digest new, and compare the pictures.
* What the next world run should show: with `VICTORY_TRACE_TEXTURE_CHURN=1 VICTORY_STATS_LOG=1`, the top 10 and 100 shares say whether a few textures make the gigabyte; `tex_returned_pct` high means contents in turn (placement churn, unstable reads: try `VICTORY_TEXTURE_KERNEL_READS=1`), low with every digest new means memory really rewritten; `gpu-range` and `target` on the top lines point at aliased memory GPU work writes; `made N times` large at one key points at placements.

#### Placed views over GPU-written textures are views of them (27 November)

* Upstream #258 (Ketan-Kapse): the title's placed R9G9B9E5 shader resource views sit over R32_UINT unordered-access texture objects that compute writes. Each had its own host texture filled from title memory, which the GPU never writes, so every such view read zeros (no ambient light). Our churn trace showed both at one address, `format 42 ... [uav,view-written]` and `format 67 ... [placed]`, each uploaded from memory some 300 times. That was the only pair of formats at one address in the churn lines of two world runs (the lines show the top textures only).
* Now a texture made over exactly the memory of a texture the GPU writes (a colour render target, an unordered-access texture, a copy's destination) with the same shape, mips, tiling (`Layout::desc`) and texel size, in the same pool, is a Metal view of that texture's host texture in its own format (`textures::alias_target`, `Title::alias_for`), not a texture of its own. It is never filled from title memory. All host textures are made with `MTLTextureUsage::PixelFormatView`, and Metal makes views between non-compressed formats of one texel size; the test makes an RGB9E5 view of an RGBA8 texture. A failed view is logged once for each pair of formats, and the texture is then filled from memory as before. If the reader is made first, it becomes a view when the writer is made or first written (`Title::adopt`). Its heap entries are written again when next bound (`NativeHost::replace_texture`). When the writer is released, its views become textures of their own again.
* Log: `a texture over a GPU-written texture's memory is a view of it (first of these formats)` with both formats, or the warning that it could not be.
* A render target drawn or cleared into, or an unordered-access texture bound to a dispatch (`NativeHost::note_written`, now always collected), is from then on not filled from title memory, as a copy's destination already was (`Title::views_written`, `Tracked::kept_from_memory`). Why this is the default: a GPU write through a host view never changes title memory. A later change found in that memory is the title's CPU or DMA, GPU work through buffers, or another resource in the same memory, and the host cannot tell them apart. Uploading it replaced what the GPU made: the colour noise, and the rectangular blocks in a dumped render target. Shortcut: a title that rewrites a GPU-written target from the CPU on purpose is no longer seen. A texture the GPU does not write is still uploaded when its memory changes. A UAV texture still takes its first upload, before its first dispatch.
* Layout word 0 (guess): when the title leaves the layout to the host, `resource::texture_layout` picks the swizzle from the flags (64 KiB R_X for a render target, 4 KiB S otherwise). The title writes R32_UINT render targets with unordered access (2560x1440 lighting) and reads their memory through placed R9G9B9E5 views without the render-target flag, both with layout 0: the two descriptions got different swizzles and sizes, so the view was not matched to its writer, and was filled from title memory the GPU never wrote (an earlier shot, smeared, in the lit scene). Two layout-0 descriptions of one memory that differ only in that swizzle are now one texture (`alias_target`).
* Switches: `VICTORY_TEXTURE_ALIAS=0` gives each texture its own host texture again. `VICTORY_TEXTURE_KEEP_VIEW_WRITTEN=0` uploads changes into view-written textures again. `VICTORY_TEXTURE_KEEP_TARGETS=1` stays an experiment: it is blunter, and skips render targets even before they are drawn into.
* Test: `native::texture_tests::a_placed_view_over_a_texture_compute_writes_shows_what_compute_wrote`. Compute writes an unordered-access texture, and an R9G9B9E5 placed view at its address (made before and after it) must hold those texels. Title memory then changes under both, and neither may change. With both switches off, the test checks that each of them holds title memory again, which is the old behaviour. A texture the GPU does not write still uploads a CPU write.
* Not covered: a reader that covers only part of the writer's memory, or other mips or tiling (no view can express those; a GPU copy would be needed); depth targets; block-compressed formats; pixel-shader and heap-indexed unordered-access writes, which `note_written` does not see.

#### Render targets and unordered-access textures are never filled from title memory (27 November)

* The D3D12 host's rule (`texture.rs` `title_written`, checked at `draw.rs:1859`, `bindless.rs:159`, `list.rs:733,845,975`): a host texture whose flags have render target, depth or unordered access is never filled from title memory. It starts as made (a committed resource: zeros) and holds only what the GPU writes. Title memory is read only for a texture without those flags, when a view of it is bound or it is a copy's source, and not after a host copy wrote it (`host_written`). A host texture shared by several title textures of one memory has the union of their flags (`resource.rs`, "takes the uses of every title texture of the memory"), so a sampled view of a target's memory is not filled either.
* The native host now does the same (`textures::gpu_owned`, `Tracked::kept_from_memory`): a render target, depth target or unordered-access texture is not watched by the scanner, probed or uploaded, from its making on. It starts as a new shared Metal texture (zeros). Before, the native host filled them until it saw a host view write them, and it saw that only for render targets and for UAVs of bound tables: a UAV a shader reached by heap index, or a target whose memory the title reused, had title memory uploaded over what the GPU wrote. A sampled view of such memory is a view of the writer where `alias_target` accepts it, as before.
* Switch: `VICTORY_TEXTURE_FILL_POLICY=legacy` fills them as before (render targets on change, unordered-access textures once and then on change, both until a host view is seen writing them; `VICTORY_TEXTURE_KEEP_VIEW_WRITTEN` and `VICTORY_TEXTURE_KEEP_TARGETS` apply only then). Copying back (`VICTORY_TEXTURE_BACK=1`) no longer needs a matching upload digest for a texture never filled from memory.
* Test: `native::texture_tests::render_targets_and_unordered_access_textures_are_never_filled_from_memory` (a render target and a UAV texture whose memory the title writes before and after they are made: no upload, zeros; legacy: 1 and 2 uploads; a sampled texture: 2 in both).
* What a run should show: in the `texture churn` lines no upload with `target` or `uav` in its kind, and a smaller uploaded total (72 to 75 % of the bytes went to such textures).

#### Placed textures are kept per address and description (27 November)

* The D3D12 host keeps a placed resource per (address, description) for the run (`resource.rs` `texture_at`), all of one memory sharing one host texture where their uses allow. The native host released the texture another description had placed at the same address (18,207 times in one run): a GPU-written one lost what the GPU wrote, and its alias views were refilled from memory.
* Now (`textures::ONE_PER_ADDRESS`, `Title::texture_placed`) a superseded placement that the GPU writes, or that is a view of a GPU writer, is kept beside the new one until its pool is released; a new description over a GPU writer's memory becomes a view of it (`alias_target`). A superseded placement filled from memory alone is parked or released as before (memory gives it back). New GPU-owned textures are zeroed at making: a new Metal texture can get the pages of a released one. Shortcut: kept for the pool's lifetime, not the heap entry's.
* Switch: `VICTORY_TEXTURE_PLACED_PER_ADDRESS=1`, one per address as before. Trace (`VICTORY_TRACE_TEXTURE_SYNC=1`): `placements replaced (released)` now counts releases that are not parks, `kept beside another` the kept ones.
* Test: `native::texture_tests::a_gpu_written_placement_survives_another_description_at_its_address`.

#### Text drawn as boxes: blend from the 0x1c8 register image (resolved)

* The text pixel shaders (`ac967781...` and the body font's) write the vertex colour unmultiplied and the atlas coverage in alpha, so they need blending: guessed pipelines had none, and every glyph quad wrote a solid box into the UI target's colour while its alpha held the right glyph. The glyphs that looked right were the ones whose quads later draws covered. The title draws text with the base pipeline 0x1c8 made, not one of the variants 0x1b8 makes (43,000 of those at boot, few ever bound), so the state is in the base's register image.
* Pair 0 of a description slot is the register image (0x17c to 0x208 bytes). Decoded from 23,000 images: word 1 is 4 or 6, and the eight `CB_BLEND<n>_CONTROL` registers start at byte 0xd0 or 0x124 (every image has DISABLE_ROP3, bit 31, in all eight, and 0xffffffff after them; then three words and the eight `SX_MRT<n>_BLEND_OPT`, which agree: 0x06000600 is "blend disabled"). The text pipeline's is `e5010504`, straight alpha. Common values: `80000000` (off), `e5010504`, `f1010f01` (dual source), `e5040504`, `e0010161` (max). `Graphics::guess_from` reads them into the guessed state (hardware factors are D3D12's less one; combine functions add, subtract, min, max, reverse subtract), and variants' blend records apply over it.
* With it the legal-notices screen is right: text, the purple gradient background and the faded art behind it (scratchpad `legal-notices-blend.png`); the white block and stepped black areas were opaque quads too. Still guessed: culling, depth, stencil and the write mask (the word before the blend registers is not the target mask: it is 0 for the text pipeline).
* **Dual-source blending** (`f1010f01` above, 27 November). Target 0's blend can name `SRC1_*` / `INV_SRC1_*` factors: the pixel shader then gives the target two outputs, the second (`SV_Target1`) a blend source only, so it writes one more output than the pipeline has targets. Metal writes that as `[[color(0) index(1)]]`, which its converter only emits when `IRCompilerSetDualSourceBlendingConfiguration` enables it; without that, Metal refuses the pipeline with "Fragment shader does not write to render target color(0), index(1) that is required for blending" and every draw with it is dropped (two such pipelines, every run, before the fix; their pixel shaders write targets 0 and 1 into one `Rgba16Float` target). `state::dual_source` decides per pipeline (one more shader output than targets, in order, and target 0's blend reads it), and the converter's cache is keyed by the answer: the same shader converts differently for the two cases.
* Two fixes found on the way: title threads get at least 8 MiB of stack (`host_posix::MIN_STACK`; the title's 1 MiB overflowed while the host built a Metal pipeline at the first guessed draw), and a released pipeline object's host pipelines are forgotten (`glue::pipeline_released`), as a new object at a freed one's address got the old one's pipeline.
* `VICTORY_DUMP_DESC_DIR=<dir>` (with `VICTORY_GUESS_GRAPHICS=1`) writes each guessed pipeline's register image as `regs_<vs>_<ps>_<address>.bin`.

#### Dropped work is logged loudly

Every kind of work the native host drops now logs one `warn!` the first time it
happens ("native host drops work: ..."), and each drop still counts in the
periodic "native draws so far" line. The kinds are: a draw or dispatch with no
host pipeline (refused or not translated), a topology the host does not draw,
an indexed rectangle list, a guessed mesh pipeline, mesh and indirect mesh
dispatches, texture copies and resolves, and indirect executions (one warning
per signature). A texture in a format the host cannot realize warns once per
format value, with its size and flags. No switch is needed; `RUST_LOG` filters
them as usual.

Two more kinds are dropped one command at a time when a piece is submitted
(`NativeHost::execute`), where the whole piece used to be refused: a draw or
dispatch that reads a root parameter the title never set, and a draw or clear
none of whose targets has a host texture (Metal opens no render pass without
an attachment). The rest of the piece still runs, and so do its value writes
and fence signals: a queue waiting for one of those values used to be held for
good. A dropped command still ends the pass it would have ended. Two draws
into the same targets with a dropped dispatch between them stay two render
passes (likewise two dispatches around a dropped draw, and blits), so the
backend still orders their pool-buffer accesses; a dropped command of the same
kind as both its neighbours parts nothing, as before. These two are counted
per host (`NativeHost::unset_roots`, `NativeHost::no_targets`). The unset-root
drops are in the "native draws so far" line as `dropped_unset_root` (with
`dropped_unmapped` and `dropped_failed` for the kinds below) and warn without
a switch, the first time for each root parameter (at most 16); the no-target
drops warn once with `VICTORY_TRACE_TARGETS=1`. Unknown: what the console
gives a shader in a root slot the title set nothing in; the host draws nothing
for it, which is a fallback, not the console's behaviour.

Root parameter 255 was not such a slot (#258). It is the translator's own
view-stride table (`victory_shader::emit::VIEW_STRIDES`, root SRV `t255`): a
shader that takes a buffer view from the resource heap itself looks up the
entry's stride there before it reads the entry, and reads the host's null
buffer view where the table holds 0 (`emit`, "Buffer views at computed heap
indices"). The native host bound no such table, so every draw and dispatch of
such a shader was dropped at submission, counted only in `unset_roots` and
warned about only with `VICTORY_TRACE_TARGETS=1`; the title's culling shaders
are among them. Now each resource heap has a stride table
(`NativeHost::view_strides`: a dword per heap index up to `HEAP_VIEWS`, 8 MiB,
from `descriptors::stride_word`, made the first time such a shader is bound
with the heap, from the title's records, and kept current by
`NativeHost::mirror`), bound where the shader's layout has `t255`. A resource
heap is as long as the translator's index clamp (`HEAP_VIEWS` entries of 24
bytes, 48 MiB of zeroed host memory a heap, as the D3D12 host's heaps are),
with null buffer views at `NULL_BUFFER_VIEW` and below it: a shader's clamped
index and its null view must be entries the heap has. shortcut: an entry the
title copies as bytes outside a bound table keeps its old stride until it is
mirrored, and a record the title zeroes keeps its stride (the table check
skips empty records). Not measured: how much of the longer heap and of the
table becomes resident. Tests:
`heap_tests::a_compute_shader_stores_through_a_buffer_view_it_takes_from_the_heap`
(a compute program stores through a buffer view it loads from the heap by
index, on Metal) and `descriptors::tests::stride_words_of_buffer_views`.

A third kind is dropped the same way: any command (draw, dispatch, copy, fill
or value write) that names title memory outside every mapped pool ("title
address ... is not in a mapped pool"). The GPU cannot reach that memory, so
the command is still not encoded and causes no GPU fault, but the rest of the
piece runs. Refusing the whole piece also dropped its valid dispatches, copies
and value writes, so the title read their buffers stale (issue #15: 229 such
refusals in one story load). These are counted per host
(`NativeHost::unmapped`). The first one warns without any switch, as the
refused piece did, and each one is logged at debug level with its address.

Every other error the host meets preparing one command (root arguments that are not what the
shader reads them as, a resource heap with no room for the view pairs, a buffer or page table
the backend did not make) now drops that command alone as well, counted in
`NativeHost::failed`, with a warning the first time and each at debug level. It used to refuse
the whole piece, with its value writes, and a queue waiting for one of those values was held.

#### Title memory view pairs of released pools are reused

The pool-offset contract (`native/addr.rs`) has 255 view pairs per resource heap, one per
`(pool, 2 GiB chunk)`. They used to be handed out for good: once 255 were taken, pages of every
later pool read as the null view (zeros, writes dropped), and a released pool kept its pair, whose
buffer a heap that wrote its pairs later tried to wrap over the freed mapping. Now a released
pool's pairs are freed (`Pairs::release`, when the host next takes the pool table's released
pools) and the next pool takes the first free one. The pairs carry an epoch that changes whenever
an existing pair changes; a heap whose pairs were written in another epoch writes them all again
(a freed one as the null view). When all are taken the host warns once.

#### Placed textures are released

A texture the title places in its own memory (`CreateShaderResourceViewPlaced`) has no resource
object, so nothing released it: its host texture and its entry in the scanner's watch list stayed
for the whole run. The host now keeps the key it placed at each address
(`Title::texture_placed`). When a view places another description at the same address, the old
texture is released (guess: the title is done with it once it places another there; a view of the
old description still in a heap would name a released texture). Every texture placed in a pool is
released at the first submission after the pool is (`NativeHost::released_pools`).

#### Texture views over 2D arrays

Object and placed `TEXTURE2DARRAY` SRVs select the requested mip levels and array slices.
UAVs select one mip and the requested slices. Level 0 and slice 0 of the Metal view refer to
the first mip and slice in the descriptor. A count of `UINT_MAX` includes the remaining mips
or slices from that starting index. The host refuses an array view with an empty range.

A shader resource view created with a null description binds the registered texture itself,
including its native format, all mips and all slices. This also preserves the format chosen
when a typeless texture is realized as a depth target. Reusing a slot for such a view replaces
the previous texture.

A 2D shader resource view with `MipLevels = UINT_MAX` exposes every mip from
`MostDetailedMip` onward. The native decoder preserves that count for ordinary and placed
views so Metal clamps it to the remaining levels. Previously the decoder returned zero and
the host bound the whole texture, so a shader reading level 0 saw the base mip even when
the view started farther down the chain.

#### Typed and structured buffer views carry a Metal `texture_buffer`

`victory-shader` lowers MUBUF `buffer_load_format_*`, `buffer_store_format_*`, and their
`getDimensions` size queries to DXIL `TypedBuffer` (`bufferLoad.f32` / `bufferStore.f32`), which the
Metal Shader Converter compiles to `air.read_texture_buffer_1d.v4f32`,
`air.write_texture_buffer_1d.v4f32`, and `air.get_width_texture_buffer_1d` reading `textureViewID`
(word 1) of the 24-byte `IRDescriptorTableEntry`. `Metal::write_buffer` previously left word 1 at
`0` (null `MTLResourceID`) for every buffer view, so formatted buffer stores wrote nothing and
formatted buffer loads and size queries returned `0` (`#255`). `descriptors::decode` and
`Metal::write_typed_buffer` now attach a zero-copy `MTLTextureTypeTextureBuffer` (`ShaderRead`, plus
`ShaderWrite` for UAVs) in word 1 alongside `gpuVA` in word 0 and `size` in word 2 for typed buffer
SRVs/UAVs and for 4-, 8-, and 16-byte structured buffer SRVs/UAVs (guess, marked in
`descriptors.rs`: on RDNA2 a structured `V#` of 4-, 8-, or 16-byte elements carries a 1-, 2-, or
4-dword 32-bit data format, so shaders may access the same descriptor with both
`buffer_store_format_*` / `buffer_load_format_*` and `buffer_store_dword*` / `buffer_load_dword*`).
The `MTLTexture` view is retained per heap entry while only the backing pool `MTLBuffer` is counted
in `alloc_counts` and `MTLResidencySet`, so `heap_set_mb` and per-encoder `useResource` counts do
not grow with buffer views. Tested on the GPU in
`native::tests::heap_tests::formatted_buffer_stores_and_loads_through_structured_and_typed_uavs` and
`victory-metal` `gfx::heap_set_tests::a_heaps_set_follows_its_entries`.

#### A command buffer the GPU fails still pays its signals and value writes

Observed: the GPU failed a command buffer (`kIOGPUCommandBufferCallbackErrorHang`), and the buffers
after it with `...InnocentVictim`. A failed buffer runs none of its encoded tail, so the queue's
order event, the title's fence signals and the bottom-of-pipe value writes (blit fills of title
memory) never happened. The queue's next buffer waited for the order event for good, the title's
fences never reached their values, other queues stayed held on the barrier words the fills would
have written, and 30 s later the title's own watchdog killed the process.

Now: `submit_passes` records what the submission owes (`gfx::Owed`: the order event and its value,
each `(fence, value)` signal, each fill's buffer, offset, length and byte). When the completed
handler sees an error it writes the fills on the CPU, in order, then raises those events (never
lowers one; the order event is an `MTLSharedEvent` for this), so a waiter that sees its fence
reached also sees the fills before it, and warns for the first few
times. Draws and dispatches of the failed buffer are lost, and its copies are not replayed (one may
have partly run, and its source may have changed since). Guess: the console has no equivalent of a
discarded command buffer, so finishing the signals and barrier writes on the CPU is our recovery
policy, not console behaviour.

#### A command buffer the GPU never reports on is paid too

Observed, with memory running out (two games in the world at once on a 48 GB Mac: 41 GB wired, 5%
free; one game alone wires about 22.5 GB in either residency mode): after 30 to 60 world frames one
game stops for good with no crash. Metal fails some command buffers of the graphics queue with
`kIOGPUCommandBufferCallbackErrorTimeout` 5 and 10 s after they were committed, and never calls the
completed handler of others committed before them: in one run #11485, #11486, #11489 and #11490
failed while #11483, #11484, #11487 and #11488 were neither completed nor failed for the remaining
minute. The unreported ones' value writes never land (one held the fills of three barrier words),
so every title queue stays held on its barrier word, no fence moves, and the title spins in `Sleep`
with no graphics call at all. The queue's order event is not what is stuck (it had reached every
value encoded). The same error is what an 18 GB Mac got with the pool's set on the queues.

Now: every submission is listed until Metal reports on it (`gfx::Flight`). While work stays held
(`refresh`, at most every 5 s) `gfx::recover_lost` pays what the lost ones owe, as for a failed
command buffer: a command buffer is lost when one committed after it on the same queue failed 5 s
ago or more, or when it has gone unreported for 30 s. It logs an error the first time and a
warning with the count each time. Guess: such a command buffer never runs. If one does, its draws
land late and its signals and writes repeat what was paid. Lost draws are missing from the
picture; the title goes on, and recovers when memory is there again.

Two runs with `VICTORY_METAL_RESIDENCY_SETS=0` under the same pressure (40.5 GB wired, 6% free,
four minutes, 21 world frames each) had no failed command buffer. That is fewer frames than the
set-mode runs reached before stalling (31 and 54), so it does not show that per-encoder naming
survives pressure better.

#### A refused submission still pays its value writes

Observed on 16 GB Macs (tester reports #265 and #280): after Metal failed command buffers with
`kIOGPUCommandBufferCallbackErrorOutOfMemory`, queues stayed held on their per-frame barrier words
(`work held for a wait that does not hold`: `0x18437f9d8 cmp 7 ref 0x883 ... now Some(2178)`), the
frame rate decayed to 0.4 fps and the title's watchdog ended the run (`0xc0000005` at
`image+0x55e56f8`). A pass `submit_passes` cannot encode is dropped while the command buffer still
commits, so the fills of the dropped pass never run and nothing paid them; a piece refused before a
command buffer exists at all loses them the same way.

Now: when the `submit_passes` call in `NativeHost::execute` returns an error, the host makes the
piece's fills on the CPU, in order, with a release fence after them
(`crates/victory-gpu/src/native/host.rs`), and warns the first time
(`native host pays a refused submission's value writes on the CPU`). A fill the GPU still runs
repeats the same bytes. Host policy, not console behaviour, like the recoveries above: the console
has no refused submissions. Tests: `vertex_tests::a_refused_submission_pays_its_value_writes_on_the_cpu`
and `vertex_tests::a_submitted_piece_leaves_its_value_writes_to_the_gpu`.

#### A pass refused mid-encoding ends its encoder

`submit_passes` refuses a pass it cannot encode and still encodes the passes after it. A refusal after the pass's encoder was opened (a counted record whose gate fails, an indexed indirect draw without an index buffer) now ends that encoder first; it used to leave it open, and Metal aborted the process (`A command encoder is already encoding to this command buffer`) when the next pass opened its own.

#### Heap samplers live as long as the backend

A sampler heap entry holds only the sampler's resource ID. The host used to drop its `MTLSamplerState` right after writing the entry, and Metal gives a freed sampler's ID to the next sampler made, so an older entry then sampled with a newer descriptor's filter and address modes. `create_sampler` now keeps every sampler it makes, one per distinct `SamplerDesc` (few exist), and hands the same one back for the same descriptor.

Dynamic `CreateSamplerX` descriptors preserve minification and magnification independently. Changing either filter selects a different cached Metal sampler. These descriptors use Metal's border mode for transparent black, opaque black, and opaque white. Other border colors retain edge clamp, since Metal offers three fixed colors.

#### CPU texture transfers are bounds-checked

Texture uploads, the background scanner and submit-time probes first try one Mach read per chunk (up to 1 MiB). If a read spanning multiple pages fails, the host walks the VM regions that overlap the chunk. It leaves unmapped gaps and regions without read permission zero-filled and copies each readable span in one read. If that read also fails, for example because the title changed the mapping after the query, the host retries just that span at page boundaries. A 1 MiB chunk entirely inside a hole or a single no-access region costs one failed read and one region query. A failed probe contained in one page needs only its original read.

`upload_texture` and `read_texture` compute what the mip needs from the texture's format (blocks wide times bytes per block, rows, slice pitch) and skip the Metal call, with a warning naming the format, region, pitches and buffer length (and a backtrace the first time), when the row pitch, slice pitch or buffer is too small. Metal's `AGX: Texture read/write assertion failed: bytes_per_row >= used_bytes_per_row` was seen 0.6-2 s before a burst of title-heap corruption, so a short pitch is suspected to let the driver run past the buffer; the check keeps that out of host memory (hypothesis, not yet proven).

#### Rectangle-list corners and the Brightness logo (open)

* The right-angle corner is no longer assumed to be v1: the first two-channel-or-wider float fetch (the position) picks it as the corner opposite the longest side, and the strip is p, r, p + q - r, q (r the right angle). With the title's data (top-left, bottom-left, bottom-right) this is the old rule. A value two corners share is copied to the fourth exactly, not through float arithmetic (packed or NaN bits survive).
* A rectangle-list draw whose pipeline is not guessed (a described pipeline) runs its vertex shader for the three corners and completes the fourth from their outputs (see "Rectangle lists of described pipelines").
* `VICTORY_TRACE_RECTS=1` logs the first three rectangle-list draws of each pipeline with the first three vertices as floats.
* The Brightness logo (half a rectangle, the cut along one diagonal) is a guessed pipeline (`vertex 511484f3`: float3 position, unorm8x4 colour at 12, float2 uv at 16, 24-byte vertices) drawing one rectangle at (+-0.2, +-0.325) with corners top-left, bottom-left, bottom-right, which is the order the rule expects. Its matrices flip y, so the visible half is the strip's first triangle (which holds the computed corner), and the second triangle is lost. Both triangles wind alike, so culling does not explain it; the next suspects are the guessed depth state (less-equal with writes, `VICTORY_DEBUG_NO_DEPTH`) and the pixel shader on the second triangle. Not settled: the game runs needed were stopped.

#### Raster, depth, stencil and write mask from the register image

In all 23,022 images the registers just before the eight `CB_BLEND<n>_CONTROL` sit at the same
offsets back from them (the field layouts below match the values seen):

| Bytes before the blend block | Register | Seen |
|---|---|---|
| 0x30 | `PA_SU_SC_MODE_CNTL` | 0x201a40 no cull (11,341), 0x201a42 cull back (11,621), 0x201a41 cull front (58), 0x201a46 cull back with clockwise front (2) |
| 0x2c, 0x28 | constant 0x8, 0x1000 (probably `PA_SU_LINE_CNTL` and `PA_SC_LINE_CNTL`, whose bit 12 is DX10_DIAMOND_TEST_ENA) | |
| 0x24, 0x20, 0x1c | floats, polygon offset: `PA_SU_POLY_OFFSET_CLAMP`, `_FRONT_SCALE`, `_FRONT_OFFSET` (order guessed, below) | 0.003, 29.0, 16.0, 1.0 |
| 0x18 | `DB_DEPTH_CONTROL` | 0x7007f0 depth off (6,895), 0x7007e2 test GREATER_EQUAL without writes (4,999), 0x7007e7 GREATER_EQUAL with writes and stencil (3,325), 0x700796 LESS with writes, 0x7007b6 LESS_EQUAL with writes, 0x2002f1 stencil EQUAL only |
| 0x14 | `DB_STENCIL_CONTROL` | 0 (keep), 0x30030 pass REPLACE, 0x80080 pass increment-wrap |
| 0x10, 0xc | `DB_STENCILREFMASK`, `_BF` | 0x100ff00 (read mask 0xff, write mask 0), 0x1ffff00 (both 0xff) |
| 0x4 | `CB_TARGET_MASK` | 0xffffffff, 0 (depth only), 0xf, 0x3ffff |

`Graphics::guess_from` now reads all of these over the guessed defaults: cull (FACE 0 = counter-clockwise front), depth enable, write and function (hardware + 1 = D3D12), stencil enable, read and write masks, front and back ops and functions (the back face's only with BACKFACE_ENABLE), and each target's write mask. Most depth tests are GREATER_EQUAL (reversed Z), where the guess was LESS_EQUAL with writes. The polygon offset is read too (below). `VICTORY_GUESS_BLEND_ONLY=1` keeps the earlier blend-only reading, for comparison. A run past setup to the loading screen gave the same presented images, byte for byte, as without this change. The setup screens were not checked: runs now skip them, probably because the profile is saved.

**Polygon offset ([#18](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/18)), a guess.** Which of the three floats is which was not checked against the images. They are taken in register order (`PA_SU_POLY_OFFSET_CLAMP` at 0x28b7c, then `_FRONT_SCALE`, `_FRONT_OFFSET`), and read the way AMD's PAL writes them (`CmdSetDepthBiasState`): the clamp as it is, the slope scale times 16 (the hardware takes Z gradients in 1/16ths), D3D12's integer bias as a float with no scaling for the depth format, and the back face the same as the front. So `guess_from` sets `DepthBias` to the offset, `SlopeScaledDepthBias` to the scale / 16 and `DepthBiasClamp` to the clamp, when `POLY_OFFSET_FRONT_ENABLE` (bit 11 of `PA_SU_SC_MODE_CNTL`) is set. Every value seen sets it, with the back face's (bit 12). A variant's rasterizer record replaces them. To check the guess in images dumped with `VICTORY_DUMP_DESC_DIR`: the word at 0x1c back should hold only whole numbers, and 16.0 (a slope scale of 1) should sit at 0x20 back.

Metal binds the pipeline's depth-stencil state on every draw. When both tests are disabled,
passing `nil` clears the previous draw's comparison and depth writes within the same render pass.

#### The first world frame is black (27 November, Series S, headless)

In each of five runs the prologue presented exactly one world frame (about 80 targets drawn or cleared; the game renders at 1280x720 there) before the crash, or none when the first-frame stall tripped the watchdog. With `VICTORY_TRACE_TARGETS=1` and `VICTORY_DUMP_TARGETS` at that frame:

* Every colour target of the 3D passes reads zero: the G-buffer (three 1280x720 RGBA8 targets and an RG16F, cleared, no draw encoded), the HDR scene colour (1280x720 RGBA16F, 3 draws encoded, 209 dropped), the 1920x1080 R10G10B10A2 target after it, and the presented 3840x2160 image. Only small targets written by compute (two 256x256 lookup tables) hold data. So the image is black from its first link, the geometry, not at tonemap or present.
* Dropped in that frame: about 5,200 indirect executions of the title's mesh signature (stride 12, argument type 10), 960 to 1,140 dispatches without a host compute pipeline, about 300 draws without a host render pipeline, 25 indirect rectangle-list draws, and about 270 texture copies.
* The type-10 executions run under graphics pipelines described by the console's register image whose "vertex" stage is an NGG program (`s_sendmsg MSG_GS_ALLOC_REQ`, `exp prim`, the group id read from LDS): the world's opaque geometry is mesh shading in console pipelines, which the native host has no path for (no mesh pipelines in `victory-metal`, and the translator is never asked for a mesh program from a guessed pipeline). Apple's converter does convert the translator's mesh output (the synthetic `triangle_mesh` of `emit` tests: stage 5, loads).
* **Binary64 on a host without it.** Metal has no `double`, so `v_cvt_f32_f64` and `v_add_f64` are lowered on the bits in 64-bit integers (`Lower::f64_to_f32_bits`, `Lower::f64_add_bits`): ties to even (the default MODE), overflow to infinity, subnormals kept for binary64 (the console's default) and, a guess, for the binary32 result too (MODE's FP_DENORM is not read). A NaN operand comes back quiet (the larger one when both are, a guess), infinities of opposite signs give the default NaN. Only register operands and the constant 0 are taken (an inline constant of a binary64 operand is refused), and no output modifier. GPU tests compare both, bit for bit, with Rust's conversion and addition (`split_wave_tests`). Five world compute programs used them; one translates now, the others are refused next for a lane mask read as data.
* The draws without a pipeline, by refusal (one run): 117 "a cross-lane operation outside compute" (pixel shaders into RGBA16F + R32_UINT), 43 "a descriptor changed after loading", 60 "indexes the descriptor heap itself" (34 of them G-buffer draws, 21 a D16 shadow pass), 47 lane-mask joins, 19 `v_ldexp_f32` (now lowered). "A cross-lane operation outside compute" now names the operation and the stage after its prefix (for example `...: ds_bpermute_b32 in a pixel program`, `...: DPP row_shl, row_shr or row_ror in a pixel program`), since which one the title uses decides how to lower it: 127 of the 639 refusals in the M5 Ultra log of [#147](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/147), all in graphics pipelines.
* With mesh pipelines (guessed vertex programs that export primitives run as mesh shaders, type-10 records as `drawMeshThreadgroupsWithIndirectBuffer`; 27 November, one run that reached the world frame and one that tripped the watchdog): no type-10 execution drops as an unrun signature any more, but the world frame is still black (G-buffer and HDR targets read zero, 0 draws encoded into the G-buffer). Every type-10 record now drops at its pipeline instead: of the frame's 5,178 draws without a host pipeline, 4,924 are mesh pipelines, refused because the mesh program indexes the descriptor heap itself (2,962, the D16 and D32 depth passes), reads a lane mask as data (944, the G-buffer passes: a VALU compare of a uniform SGPR ANDed with EXEC and kept in an SGPR) or reads a hardware SGPR input (824). Those three are the next blockers.
* With heap-indexing graphics shaders accepted (`heap_tests`, 27 November, Series S headless, `VICTORY_TRACE_TARGETS=1`, one run each before and after, both reaching the world frame): "indexes the descriptor heap itself" refusals went from 62 shaders to 0, and the world frame's draws without a host render pipeline from 5,143 to 2,238. The 22 D16 shadow targets (DXGI 53, 256x256 to 640x2560) went from 326 draws encoded and 2,725 dropped to 2,633 encoded and 456 dropped; the 1280x720 D32S8 scene depth (DXGI 19) from 8 encoded and 2,229 dropped to 675 and 1,593; two G-buffer targets now get 52 draws each and an RG16F one 54 (were 0 and 2), still with about 1,500 dropped each. The G-buffer colour and the presented image still read zero: what remains dropped there is the lane-mask and hardware-SGPR mesh refusals.

* With the mesh refusal fixes (uniform lane masks, root constants up to the heap, compares with DPP, `s_sext`; 27 November, branch `fix/mesh-refusals`, headless): of the world frame's ~5,150 dropped draws, those refused for a lane mask read as data fell from 951 to 78 and those refused for a hardware SGPR input from 824 to 0. The G-buffer passes' mesh programs now translate, and the passes are refused one step later, by their pixel programs: they interpolate 16-bit attributes (`v_interp_p1ll_f16`/`v_interp_p2_f16`, `high` halves; 766 draws "the high half of an input not marked 16-bit", 181 "an f16 interpolation ..."), which the guessed signatures cannot carry: the mesh program packs those parameters itself (`v_fma_mixlo_f16`/`v_fma_mixhi_f16` into one dword, but also moves a packed dword from a `v_cndmask_b32`), so neither stage alone says which channels hold two halves. The G-buffer still gets no draw; the depth-only passes (2,769 draws) are refused because their programs index the descriptor heap. With the first world frame now compiling about 2,000 more Metal pipelines, one cold-cache run crashed (at the same title address as the usual post-frame crash) 32 s after the last present, before presenting it; the next two, with the Metal library cache warm, presented it.
* With the 16-bit parameter convention ("16-bit parameters of guessed pipelines"; 27 November, branch `feat/f16-interp`, Series S headless, `VICTORY_TRACE_TARGETS=1`, `VICTORY_DUMP_TARGETS`): no pipeline is refused for a 16-bit read any more (947 draws in the world frame before: 181 "an f16 interpolation ...", 766 "the high half ..."), nor for a half its vertex side does not export. Six runs with the translator changing in between tripped the first-frame watchdog with a cold Metal cache; the seventh, warm, ran the full 320 s and presented 17 world frames. In the first, the G-buffer targets (1280x720) got draws for the first time: three RGBA8 targets 1,348 to 1,367 draws each (55 to 151 dropped), the RGBA8 sRGB one 1,367 (151 dropped), the RG16F one 1,361 (144 dropped), the D32S8 scene depth 1,990 (243 dropped); the RGBA16F HDR scene colour 8 (224 dropped). Dumps: one RGBA8 G-buffer target holds content over 15 to 39% of the image in later frames (red and blue channels, means up to about 50 of 255), the others mostly zero, a fourth with traces; the HDR target is lit over about 1% (maximum 2,360); the presented 3840x2160 image is still black. The world frame's remaining drops are about 900 dispatches without a host compute pipeline and about 570 draws without a host render pipeline (top refusals: lane-mask joins of untracked masks, descriptors outside the heaps, lane masks read as data).
* Compares with DPP (`v_cmp_*` / `v_cmpx_*`): 16-bit compares (`f16`, `i16`, `u16`) now lower with DPP through `Lower::half_src` (`self.src0`), and lanes disabled by `row_mask`, `bank_mask`, or `bound_ctrl:0` (including guarded or divergent DPP compares without `fi:1`) write `0` to the destination mask (`r & enable`), matching RDNA2 VOPC+DPP hardware (`emit::graphics::tests::pixel_compares_with_16bit_dpp_and_row_bank_masks`, `native::addr_tests::compares_with_16bit_dpp_and_row_bank_bounds_run_on_the_gpu`).

#### Render targets of different sizes

At the story load the title draws a 1920x1080 colour target with its 3840x2160 depth target bound. The console draws into the area all bound targets cover; the Metal pass used to be refused instead ("render targets of different sizes"), which dropped the whole piece of title work around it, three pieces at the switch into the world. The pass now sets `renderTargetWidth`/`renderTargetHeight` to the smallest attachment and bounds each draw's scissor by it (`gfx.rs`, `encode_render`); only differing sample counts are still refused. Test: `state_tests::a_depth_target_larger_than_the_colour_target_still_draws`.

#### Independent depth and stencil clears

The native `ClearDepthStencilView` path now carries the stencil value and both clear flags
through the recorded command to Metal. Depth-only clears preserve stencil; stencil-only
clears preserve depth; a combined clear sets both to the requested values. Previously the
native bridge dropped stencil-only clears and the stencil value, while Metal reset stencil
to zero whenever depth was cleared. The backend's `DepthTarget` has independent depth and
stencil clear values (`None` means load/preserve), including passes that only draw.

Synthetic Metal tests draw into a `D32FloatS8` target and read back color selected by depth
and stencil comparisons. They cover depth-only preservation after a stencil-writing draw,
stencil-only and combined clears to 0, 173 and 255, command snapshots, and rejection of
mismatched depth/stencil. No title run is needed. This does not establish the cause of the
brightness-screen problem. The native bridge skips rectangle-limited clears and views it
cannot represent: explicit views must be TEXTURE1D or TEXTURE2D at mip 0, and the resource must be a
single-layer, single-sampled 1D or 2D texture (also for default/null descriptions).
1D textures use height-one Metal backing. Sample count is checked on the original
resource description because the native texture description does not retain it. These guards apply to all
clear flags, so unsupported requests cannot wipe the entire base depth/stencil attachment.
Bridge regression coverage calls the title-facing clear ABI with real descriptor records,
checks rectangle and mip-1 clears record no command, and verifies full base-view clears
still record commands for depth-only, stencil-only and combined flags. Array/unknown views
and default views of multisampled resources are also rejected; explicit and default
single-layer 1D views still record full mip-0 clears. Rectangle and subresource clear support remains unimplemented.

#### GPU-written textures copied back into title memory (`VICTORY_TEXTURE_BACK=1`)

Host textures are Metal's own allocations in Apple's layout, so what a compute pass writes never shows in the title's bytes, and a title that reads such a texture on the CPU (the ocean's height and displacement maps, [#46](https://github.com/LakshanSivakumar/Native-Victory-macOS/issues/46)) gets the old contents. Off unless `VICTORY_TEXTURE_BACK=1`:

* **Which textures.** At each dispatch, the textures named by unordered access views in the descriptor tables it binds (`NativeHost::note_written`): more than the shader writes, which costs time but changes nothing (the read-back equals what is there). Of those, textures with the unordered access flag, not render or depth targets, with at most 4 MiB of title memory. The limit is a guess until a world run shows what is written; each texture is logged once, copied or too large, with format, size and layout.
* **When.** Each piece of title work also signals a fence of the host's own, in the same command buffer; the title's signals go in later ones. The copy happens once that fence is reached, before the title is shown any fence value (`Title::completed`, `Title::fence_value`: read the values, then copy back, so the work a value covers is already in memory). No page protection and no read faults: the native host has none, and Rosetta cannot resume some faults (`watch.rs`). Guess: the title waits on a fence, or reads a frame late; a title polling a label the GPU writes into memory, or another queue that waits on such a label and then signals a fence, could get there before the copy.
* **Layout.** The reverse of the upload: `read_texture` per mip and array slice (a 3D mip is read with all its depth), `Layout::tile` into the current title bytes (the same address walk as `detile`, so every layout the upload handles, including the XOR modes; padding between subresources stays), then written through the pool's own mapping. B4G4R4A4 (115) is rotated back by 4 bits. Layouts `detile` refuses never had a host copy to read.
* **The title's own writes win.** If the memory no longer holds what the host texture was filled from (or last copied back as), nothing is written and the next submission uploads the title's bytes. The hash of the bytes written back is recorded as the last upload, so the scanner's sighting of them uploads nothing.
* **Not seen:** UAVs a shader reaches by indexing the descriptor heap itself, pixel shader UAV writes, and GPU copies into textures.
* **Cost.** CPU read, retile and two hashes per written texture per submission, under the title lock. A compute retile on the GPU is the next step if a profile shows it.

Tested with our own shader (`tex_fill.hlsl`) on an M2 Pro: a 64x64 RGBA8 2D texture in `LINEAR`, `SW_4KB_S` and `SW_64KB_D_X`. A second test sends tiled bytes up into a host texture and back down for 1D, 2D with 5 and 9 mips, a 2D array with mips, and 3D with and without mips (element sizes 1, 4 and 8, the same three modes plus `SW_64KB_S`): every mip, array slice and depth slice comes back where it was. It shows nothing is dropped, not that the console's layout equations are right (both directions use them). Not tested: a dispatch writing those shapes.

A world run on an M5 Pro (Series S, windowed, reported on [#151](https://github.com/LakshanSivakumar/Native-Victory-macOS/pull/151)) named 22 textures as copied back (15 2D, 4 3D, 3 1D; the largest 256x256x16, 4 MiB), none too large, with no frame rate change beyond run-to-run noise up to the first world frame. The run then crashed (image+0x55e56f8, also without the switch), so whether boats float is still unknown. That count may be low: a texture skipped on its first completion was not logged then (fixed since).

#### First lane reads of a split console wave read the console's first lane (#254, fixed)

A wave64 compute program runs as two 32-lane host waves. `v_readfirstlane_b32` lowered to DXIL's
`waveReadLaneFirst`, which reads the first lane of each host wave, its own half. The console reads
the first lane on in its 64-lane EXEC, and every lane sees that value. With every lane on, lanes
32-63 read lane 32's value instead of lane 0's. With EXEC set to lanes 8 and 9, every lane read
lane 0's. The six culling compute programs of the world (#258) end in this read: each wave reads
the old count of its atomic add from its own half's first lane.

`Lower::split_first_lane` now takes one of three routes:

* **A value the same in every lane** (`Lower::wave_uniform`) keeps the per-half read, which is
  then exact. Uniform here means:
  * constants, and SGPR inputs (user data);
  * scalar instructions of uniform values. A lane mask a scalar instruction reads as a number
    counts too: with the halves on it is the console's 64 bits in both.
  * first lane reads, except a waterfall loop's;
  * values an earlier whole-wave section left the same in every lane;
  * scalar joins of uniform values;
  * VALU instructions of uniform values with no DPP, no lane mask or carry operand (`v_cndmask`
    by a mask held in an SGPR pair too) and no register-relative access, made under the entry
    EXEC, or under the read's own EXEC where only its lanes run the read. Where that EXEC was
    narrowed with no branch (`s_and_saveexec_b64`, the read, EXEC restored: the usual shape of a
    short body), every host thread runs the read and a half's first running lane may hold the
    old value, so that case is exchanged. An instruction's read of its destination's old value
    does not count (only lanes outside EXEC keep it), unless the destination is also an operand
    (`v_add_nc_u32 v3, 1, v3`, `v_mac_f32`).
  * buffer loads at one address for every lane (`Lower::uniform_buffer_load`): no `offen`, no
    `idxen` (the address is the descriptor's base, `soffset` and the offset, all uniform), no
    `lds`, `tfe` or `d16`, made under the read's EXEC as for VALU instructions. The two halves run
    the load at different times, so it also needs that no memory write (store, atomic, or an
    instruction the decoder does not name; LDS does not count) can run after the load before one
    of the title's `s_barrier`s, nor before it after one: the host's group barrier then orders
    every write of this console wave after both halves' loads, or before both. A write of
    another console wave or group to those bytes is unordered against the load on the console
    too (a race in the title), and is not considered. A barrier the host drops (`no_barrier`, mesh
    programs) does not count. Two world compute programs read a header dword this way and branch
    on its first lane read in code that lanes past a count skip (e4a7e088c7780ce8 is dispatched
    every world frame); refused before, they now translate.
  * A scalar joined from paths the lanes took apart counts as uniform, as the per-lane
    translation takes every scalar. That is not new with this change, and not proved.
* **Otherwise, where both halves arrive together** (`exchange_site`), the lane is the lowest bit
  of EXEC as the instruction reads it, and the value is read across the halves (`wide_read_lane`).
  An EXEC a scalar move narrows leaves every thread running, so the repro of #254 takes this route.
* **Otherwise it is refused** ("a first lane read across the two host waves of a console wave, in
  divergent code"). A group of one console wave is then retried in lockstep, which reads it
  exactly. A program still refused for this, or for "a cross-lane operation between host waves in
  divergent code", is made again (`emit::rejoin`, below).

##### Made again where the halves can meet (`emit::rejoin`)

The fix above refused 32 compute programs of our corpus that translated before (28 for the first
lane read in divergent code), three of them culling programs (`f44473ebe75e0047`,
`4e2edbd69fe414f1`, `898d9c1a5605ad81`), and the luminance reductions `e7a20acb`, `d44aa4cd` and
`d6a9a11f`. A wave64 compute program of more than 32 threads refused with either reason is made
again, in two steps. Only refused programs come here, so what translated keeps its output byte for
byte. `VICTORY_NO_REJOIN=1` turns it off (refusals as before), to compare; it is one of the
translation switches the translation cache keys on.

1. **The halves also meet past the blocks where they meet** (`lower::Parts::meet_past_barriers`):
   * **A join that a meeting block hands every lane on to** (`lower::handed_on_blocks`): a block
     outside any cycle that a meeting block `a` dominates, and that every path from `a` reaches
     before any end. The lanes that run it are those that ran `a`, each once, so a group barrier
     there waits for the same threads as one in `a`. The culling programs read their first lanes
     so: past one of the title's barriers (`barrier_blocks`, the promise the title's own barrier
     already relies on), behind a branch on SCC that the console waves of the group take apart,
     at the join.
   * **A first lane read on the way to such a join** (`Lower::defer_first_lane`): where EXEC is
     the entry EXEC or a constant with bit 0 set, the console reads lane 0, which runs the read,
     so the lower half's own read is the console's. Each half reads its own; what the upper half
     got, and scalar instructions made of it, are marked, and anything else that reads them is
     refused. At a join where the halves meet, a phi such a value reaches takes the lower half's
     value (`Lower::settle_deferred`: a lane read of console lane 0, through `xchg`). This is the
     culling programs' branch body (four first lane reads under `s_mov_b64 exec, -1`, made into
     scalars that only reach the join). Where the console's first lane may be another (an EXEC
     narrowed to the upper half, say), the program stays refused.
   * **EXEC holding at most one lane** (`Lower::at_most_one_lane`): EXEC made of a compare for
     equality between a value distinct in every thread of the group (the thread id of a group of
     one row, or `(y << k) + x` of a group `1 << k` wide and one deep) and a scalar or a constant,
     ANDed with anything. Where only the lanes in EXEC run the read (no guard), it runs in that one
     thread, in its own half, and reads that lane, as the console does; with no lane, nothing runs
     it. The luminance reductions' serial loops, run by one thread, read so.
2. **The same, without the skips no lane sees** (`lower::idle_skips`, ported from 64bitmango's
   VIctory-macOS 734af2b): each `s_cbranch_execz` whose code computes the same when run with no
   lane becomes `s_nop`, and the program is built and made again. Every lane then runs that code
   under EXEC, where the halves meet. A skip stays where running its code with no lane could show:
   an end, a barrier, a message, a loop, `s_setreg`, `v_writelane_b32`, a scalar store or atomic,
   `ds_append`/`ds_consume`/GDS in it; an exit other than to its target; an SGPR or SCC written
   there and read after it; or EXEC in it, or as it hands it on, holding a lane the skip's did not
   (or one the structure does not follow). With EXEC empty, the code's scalar loads still run; their
   results go nowhere a lane reads.

Measured offline on the corpus a run builds (21,572 containers, `wave32_host` and
`zero_copy_memory`, as the native host translates; DXIL compared by hash):

| Tree | Accepted |
| --- | --- |
| integration branch, without the fix | 17,445 |
| the fix alone (f14ed263) | 17,413 |
| the fix and the retry | 17,427 |

Of the 32 programs the fix refuses, the retry makes 14 again: the three culling programs and
`7675b795`, `9829383e` (step 1, the join and the deferred read); `4baec966`, `4db97d2b`,
`80909de0`, `de9dd7bc` (step 2, the skips); `e7a20acb`, `a4a518b9`, `aa167349`, `b104f11b`,
`eee4114a` (step 1, one lane). None is newly accepted that was refused before the fix, and no
program that translated with the fix alone changed output (two, `28918b71` and `caa78b8c`, come
out different from run to run at f14ed263 already). Still refused: 14 for the first lane read in
divergent code, among them the luminance reductions `d44aa4cd` and `d6a9a11f`, which now pass
their read and stop at a lane mask read as a number in the one-lane loop's code (`s_nor_b64` of a
compare with a constant mask, then ANDed with EXEC into an SCC branch: "a cross-lane operation
between host waves in divergent code"); and the 4 lane-mask joins the fix's console lanes caused.
Not run in the game.

Tests (Metal, `split_wave_tests`, groups of 128 and 256 threads, and 64 where lockstep takes
them; each fails without the retry, refused): `a_first_lane_read_in_a_branch_the_console_waves_take_apart_is_the_consoles`
(the culling shape: four console waves, the fourth ending before the title's barrier, the second
alone running the body: 1192 in all its lanes, the upper half read 1288 without the settling),
`a_first_lane_read_at_the_join_after_the_console_waves_parted_is_the_consoles` (at the join, EXEC
narrowed to lanes 8 and 9, 40 and 41, or none: lane 8's, 40's, 0's in every lane of each wave),
`a_first_lane_read_behind_a_skip_reads_the_consoles_first_lane_in_either_half` (lanes below 40,
from 40 up, none), `a_first_lane_read_in_a_loop_one_thread_runs_is_that_threads` (the lane in
either half or none), `a_first_lane_read_in_a_branch_some_lanes_skip_is_exact`, and a negative,
`a_first_lane_read_in_a_branch_the_console_waves_take_apart_under_an_upper_exec_is_refused`.
No GPU: `lower::tests::a_skip_over_code_no_lane_would_show_is_idle`,
`a_skip_over_code_running_with_no_lane_would_show_stays`,
`a_join_every_lane_of_a_meeting_block_reaches_meets_too`.

##### Loops the group counts, and regions behind uniform branches (`emit::in_step_loops`)

The last retry for a wave64 compute program refused because the halves could not meet. It
reaches only programs that every earlier form refuses, so a program that translates today keeps
its output. `VICTORY_NO_STEP_LOOPS=1` turns it off; it is a translation switch. It takes the meeting
form (`uniform_branches`, `meet_halves`) with two changes:

* **`dependent_cycles`**: a block in a loop runs equally often in every thread of the group when
  it is control dependent on the group's uniform branches only. The old rule also needed every
  other branch on the cycle to be uniform. A wave vote's `if` that rejoins inside a loop counted
  by scalars (with the title's barrier in it) no longer makes the loop's blocks divergent: the
  vote is exchanged there. (ShallowWaterSim:CS_AssembleComputeList.)
* **`uniform_regions`**: a branch on the group's uniform values opens no region where the halves
  meet. Before, the divergent regions inside such a branch were nested in its region and
  dropped. (cascadeshadows_classify:CS_ShadowUnifiedClearRT.)

The retry runs on the program, then on the program without its idle skips. Here only cycles of the
skipped code itself keep a skip (`lower::idle_skips_with`, `inner`). It also runs where the first
try was refused for want of a meeting and the lockstep retry of a one-wave group then refused for
another reason. That other reason used to end the chain: the water patch programs' gathers at a
level of detail that lockstep cannot prove whole, which the halves' form proves.
(water_micro_geom_renderer:CS_GenerateWaterPatchWritingJobs and the two with LOD stitching.)

Tests (Metal, `split_wave_tests`; each is refused with `VICTORY_NO_STEP_LOOPS=1`):
`a_wave_vote_in_a_loop_the_group_counts_reaches_both_halves`,
`a_first_lane_read_under_a_vote_behind_a_uniform_branch_is_the_console_waves`.

A first lane read of a VGPR, unless of a waterfall loop or a VGPR just moved from a scalar or a
constant, now turns on the console's lane numbering (`console_lanes`) and the halves. That costs
4 bytes of group-shared memory per thread and two barriers per exchanged read.

* **guess:** the entry EXEC of a compute wave holds every lane any later EXEC turns on.
* **An empty EXEC** reads lane 0, as the RDNA 2 ISA gives. The lane selector, shared with
  lockstep, came out as lane 31: `FirstbitLo(0)` is all ones, plus 32 (found by evan-kolberg in
  review of #254). Test: `a_first_lane_read_with_exec_empty_reads_lane_0`.
* **Not changed:** `split_scc` still counts an SCC made from a first lane read as split, which
  the per-half read of mesh programs needs. So nothing behind a branch on one exchanges. For a
  compute program that is now conservative, not wrong; a follow-up could treat it as uniform.
* **Tested** (`split_wave_tests::a_first_lane_read_*`, Metal; the fast path is checked on groups
  of two console waves, which lockstep does not take; M5 Max, macOS 27.3):

  | Test | Before | After |
  | --- | --- | --- |
  | every lane on | 32 in lanes 32-63 | 0 in all |
  | EXEC = lanes 8 and 9 (the repro) | 0 | 8 in all |
  | a branch lanes 40 and up skip | lanes 32-39 read 32 | lockstep reads 0; two console waves: made again without the skip, 0 |
  | a user SGPR moved to a VGPR, under a narrowed EXEC | right | still read per half, not refused |
  | `s_and_saveexec_b64` on lanes 8 and 9, or 40 and 41, no branch (two console waves) | 0 and 32 | 8, or 40, in all; lane 0 where a wave's EXEC is empty |
  | EXEC empty | 0 and 32 | 0 in all |
  | a constant written to lanes 0-19 only, read after EXEC widens | 77 in lanes 32-63 | 5 in all |
  | a scalar moved to a VGPR under an EXEC narrowed with no branch, read under it | 77 | the scalar |
  | `v_add_nc_u32 v3, 1, v3` of a per-lane `v3` | 1033 in lanes 32-63 | 1001 in all |
  | `v_cndmask_b32` of two constants by a mask in an SGPR pair | 77 in lanes 32-63 | 5 in all |
  | a value a per-lane loop carries out | lane 32's in lanes 32-63 | lane 0's in all |

* **Measured** on our corpus (above, "Made again where the halves can meet"): the fix alone
  refuses 32 programs that translated before and changes 353 outputs; with the retry, 18 stay
  refused. Not run in the game.
* **Not changed:** a wave the host does not split (a 32-lane program, or a group of 32 threads
  or fewer) still reads its first running lane, which is not the first lane of an EXEC narrowed
  with no branch.

#### Size queries of writable images read 0 (fixed)

A program that asks a writable image (a UAV) for its size got 0x0. The translator wrote the level of
the query as DXIL's undefined value for a UAV, as DXC does (an `RWTexture` query has no level), and
Metal through the Shader Converter answers that with 0. Sizes the host rebuilds into an image
descriptor's own dwords, when a program reads its width or height from the descriptor's bits instead
of querying them (`Lower::descriptor_data`), came from the same query and read 0 too (height - 1
read as 16383).

Under Wine the same answer from D3DMetal gave the title's sun-shadow min/max program
(`cascadeshadows_processing:CS_ComputeMinMax`, `07f451a14b13fecb`) a 0x0 image, so its tile
classifier lit or shadowed whole 16x16 tiles ([halfwave50/VIctory-macOS-halfwave50
0f3ed38](https://github.com/halfwave50/VIctory-macOS-halfwave50/commit/0f3ed38), opt-in per program
there).

* **`image_get_resinfo`** now queries the level in the program's first address for every image, as
  for shader resource views. Level 0 is the view's own size.
* **guess:** a level past a writable view's single one reads 0 on the console, as it does here.
  Forcing level 0 in every program under Wine changed the TAA disocclusion mask and put speckles on
  skin, which suggests some programs ask about another level. Those keep reading 0, as before.
* **Descriptor fields** of an image come from level 0, writable or not. A buffer's record count
  keeps the undefined level, which a buffer ignores.
* **Tested** (`heap_tests::a_size_query_of_a_writable_image_reads_its_size`, M1 Pro, macOS 27.2,
  MSC 4.0.3): a 16x8 texture UAV declared in a table. Upstream read `[0, 0, 16383]` for the width,
  height and descriptor height - 1, the query fix alone `[16, 8, 16383]`, and both fixes
  `[16, 8, 7]`. **Not tested:** a game run; the shadow edges themselves.

#### Texture formats the host lacked

The title's texture formats are DXGI numbers (`resource::pc_format` only renames the console's depth views 118 to 120). The first warnings ("a title texture format the host does not represent") named ten of them; once those were mapped, the run reached more textures and named fifteen more. All of them but two now map to a Metal format of the same element size (`descriptors::format`, tested against `resource::element` in `host_formats_have_the_title_formats_element_size`):

| DXGI | Format | First texture seen (flags: 1 render target, 2 depth, 4 unordered access) | Metal |
|---|---|---|---|
| 42 | R32_UINT | 1280x720, unordered access (a compute output) | R32Uint |
| 26 | R11G11B10_FLOAT | 1280x720, unordered access (a compute output) | RG11B10Float |
| 67 | R9G9B9E5_SHAREDEXP | 1280x720, read only | RGB9E5Float |
| 16 | R32G32_FLOAT | 160x90, unordered access | RG32Float |
| 62 | R8_UINT | 640x360, render target and unordered access | R8Uint |
| 34, 35 | R16G16_FLOAT, R16G16_UNORM | 256x256, 127x128, render targets | RG16Float, RG16Unorm |
| 24 | R10G10B10A2_UNORM | 32x32 | RGB10A2Unorm |
| 30 | R8G8B8A8_UINT | 1x1 | RGBA8Uint |
| 99, 72, 78 | BC7, BC1, BC3 UNORM_SRGB | 512x512, 32x32, 512x512 | the `_sRGB` BC formats |
| 53 | R16_TYPELESS | 2048x8192 depth (a shadow map) | Depth16Unorm (R16Unorm when not depth) |
| 55 | D16_UNORM | (its depth views) | Depth16Unorm |
| 3, 17, 36, 57 | R32G32B32A32, R32G32, R16G16, R16 UINT | 128x128 to 2560x1440 | the matching Uint formats |
| 11, 13 | R16G16B16A16_UNORM, _SNORM | 128x4, 256x256 | RGBA16Unorm, RGBA16Snorm |
| 49 | R8G8_UNORM | 16x16 | RG8Unorm |
| 50 | R8G8_UINT | 64x64 | RG8Uint |
| 51 | R8G8_SNORM | 1024x1024 | RG8Snorm |
| 54 | R16_FLOAT | 512x512 | R16Float |
| 91 | B8G8R8A8_UNORM_SRGB | 1024x512, sampled (named once a windowed run reached the world load) | BGRA8Unorm_sRGB |
| 95, 96 | BC6H_UF16, BC6H_SF16 | 96: 512x512 (tester log #123) | BC6H_RGBUfloat, BC6H_RGBFloat. Metal's `RGBFloat` is the signed one: 95 used to map to it, so unsigned BC6H textures decoded with the wrong sign (test: `victory-metal` `sample_bc6h_unsigned_and_signed`) |

Integer render targets never blend (Metal refuses a pipeline that blends one), whatever the state says. B5G5R5A1_UNORM (86, a 1024x4096 render target) and B4G4R4A4_UNORM (115, a 2560x1440 render target) map to Metal's packed formats. A GPU test (`victory-metal` `packed_16_bit_channel_order`) pins their bit order. `BGR5A1Unorm` matches DXGI: blue in bits 0-4, green in 5-9, red in 10-14, alpha in bit 15. `ABGR4Unorm` holds alpha in bits 0-3, blue in 4-7, green in 8-11 and red in 12-15, where DXGI has blue, green, red, alpha from the low nibble up. So title bytes of format 115 are rotated left by 4 bits as they are uploaded (`textures::to_host`). The host's own render writes and samples agree with each other, and uploads need the conversion, as does the copy-back of GPU-written textures (above). Before the story loads, no draw or dispatch binds any of these textures (the targets traced are formats 28, 29 and 19), so which shaders write and read them is still to be seen. With the mapping, the presented images up to the loading screen look the same.

A render target view whose host texture cannot be made keeps its attachment slot: `glue::targets` binds nothing for that pass and refuses the draws that follow, instead of moving the later targets into earlier slots.

A render target view's format says how its writes are stored, so a view that names the other format of its texture's sRGB pair (R8G8B8A8 or B8G8R8A8, UNORM against UNORM_SRGB) is drawn and cleared through a host view of the texture in that format (`Title::target_of`). The title draws its boot movie through a plain view (28) of an sRGB texture (29): drawn into the texture itself, the picture was encoded a second time and shown too bright. A described single-sampled 1D or 2D view selects one mip and one array slice. Both the draw binding and the clear use a cached Metal view narrowed to that subresource, so the render pass uses the selected mip's size and distinct attachments do not merge into one pass. Invalid ranges, nonzero planes, and unsupported explicit layered 1D/2D or multisampled views are refused. A null description or a 3D view based at mip 0 and W slice 0 keeps the existing base attachment. Rectangles in a clear remain unsupported.

## Integer colour targets

The world's lighting pass draws into `[Rgba16Float, R32Uint]` with `D32FloatS8`. Its 179 guessed pipelines (3 vertex x 60 pixel shaders, run of 27 November) were all refused by Metal: "output of type float4 is not compatible with a MTLPixelFormatR32Uint color attachment". A guessed pixel shader declares every colour output float (`emit::graphics`: the register image that would say the target formats is not decoded), D3D12 takes a float output for an integer target, and Metal does not. So 180 draws a frame were dropped, and the target that the lighting classification feeds stayed empty.

**What the console does with the exported bits.** A GFX10 register has no type: `exp mrt<n>` sends four 32-bit values (or, compressed, two dwords of two 16-bit values each), and `SPI_SHADER_COL_FORMAT` says how they are packed. The console's compiler picks that format from the target's format, and the colour buffer then reads the export as the target's number type (`CB_COLOR_INFO`). For a 32-bit integer target (`R32_UINT`, `R32G32_UINT`) the export is `SPI_SHADER_32_R` / `32_GR` / `32_ABGR`, the register's bits as they are, written unchanged. For a UNORM or float target the shader does the numeric conversion before the export (`v_cvt_pkrtz_f16_f32`, `v_cvt_pknorm_*`), and the colour buffer converts again to the target format. Narrower integer targets take `UINT16_ABGR` / `SINT16_ABGR`: 16-bit integers, two a dword. This comes from memory of Mesa (radeonsi's `si_get_spi_shader_col_format` and ACO's colour export, both of which export an integer output's raw dwords). It was not checked against a source here. The evidence in our own code and in its relatives agrees:

* The translator already treats registers as untyped bits for integer formats. A typed buffer or image store to a `UINT`/`SINT` view passes the dwords as they are, and the `d16` form zero- or sign-extends the 16-bit integer (`lower.rs`, typed buffer stores and `integer_view`). A store is never a float-to-integer conversion.
* The D3D12 forks under `gta6-refs` (VIctory-7900XTX, VIctory-Belobug-AMD, victory-fork, MetalVI) also declare these outputs float on D3D12. Their `capture.rs` diagnostics read the `R32_UINT` targets as packed `R9G9B9E5` light, which the title reads back as such. Only a target that holds the exported bits holds packed values; a numeric conversion of the float would not. The sibling translator (pragyaangaur/VIctory-macOS) has no special case for these outputs; it only turns blending off for integer targets.

So the bits must be kept: a bitcast, not a conversion.

**What the host does.** Apple's converter has a per-compile switch for this, `IRCompilerSetIntRTMask` ("Inform the compiler if the underlying render target is int compatible or not. The compiler will inject appropriate bitcast", `metal_irconverter.h`, 4.0.3). When `victory-metal` makes a render pipeline, it sets bit n for every colour attachment n of an integer format (`Compiler::render`) and converts the pixel shader with that mask (`Msc::convert_with`). An older converter without the symbol keeps refusing such a pipeline. The DXIL the translator emits does not change, so translations and their cache are not affected. The library cache key includes the mask when it is not 0, so other conversions keep their keys; the pipeline archive tells pipelines apart by their functions. An output declared an integer already (a described pipeline's) is kept as it is: in an experiment with such an output and the mask on, the bits came through unchanged.

`target_tests::a_float_export_to_an_r32uint_target_keeps_its_bits` (Metal) draws one guessed pixel program into `Rgba16Float` and `R32Uint`, with `mrt1` exporting 7, 0xDEADBEEF, 0xFFFFFFFF, 0x3F800000 (1.0 as a float) and 0x7FC00001 (a NaN with a payload). Each comes back unchanged, and the float target gets its numeric conversion (0.5 as f16 0x3800). Without the mask, Metal refuses the pipeline and the test fails. Offline, with the corpus of a world run: all 179 lighting pixel shaders translate as before, and the 537 pipelines they make with the pass's three vertex shaders (extra parameters as `guess` adds them) are all made, against 0 before.

**Not handled (open).**

* **Compressed exports to 8- or 16-bit integer targets.** The translator widens each 16-bit half as an f16 (`lower.rs`, compressed colour exports), so with the mask such a target gets the bits of that f32, which Metal saturates: an `Rg16Uint` target got 65535, 65535 for halves 7 and 0xBEEF. The console would write the halves as integers. A fix needs the target formats at translation time: a per-draw pixel variant whose outputs for those targets are integers, the halves zero- or sign-extended. That variant was written and tested, then left out, because nothing seen needs it. Of the 9,997 pixel containers of the run, 8,084 make a compressed colour export, but none of the 179 lighting shaders does so to `mrt1`. The world frame examined drew into no 8- or 16-bit integer target, only `R32_UINT` (the lighting pass) and `R32G32_UINT` (24 dropped draws, not examined).
* **A 32-bit export into an 8- or 16-bit integer target.** Metal saturates. Whether the console clamps or truncates is not known.
* **`SINT` targets.** The host maps no `SINT` render-target format (`descriptors::format`). The mask does not say signedness, which a bitcast does not need.

## Depth tested before the pixel shader (`DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`)

A console pixel shader compiled with `[earlydepthstencil]` carries `DEPTH_BEFORE_SHADER` (bit 12 of `DB_SHADER_CONTROL`, at 0x138 of its stage data). The console tests depth and stencil before such a shader runs, so a pixel behind closer geometry never runs it and makes none of its writes, including writes through views and to title memory. The host, without being told, tests depth after any shader that writes memory: Metal runs the hidden fragment, and its view writes land.

**What it broke.** the game writes motion vectors into a 2560x1440 `Rg16Float` target, which is a render target and also an unordered-access view; pragy found its alpha prepass writing it through the view. In a captured world frame (capture-1854), the target's end-of-frame contents show a window quad's rectangle cut into the player in front of it: the quad's small motion vectors over the player's. That is the picture #526 describes; whether the bit removes it there is still to be seen in the game. The upscaler then reprojects those pixels with the wrong motion and leaves trails while the camera moves. Pragy's VIctory-macOS #526 found the same thing in a render-target dump of the cell scene. Of the frame's 428 pixel shaders, 272 set the bit; the translator never looked at it.

**What the translator does.** `lower.rs` sets DXIL `ForceEarlyDepthStencil` (`flags::EARLY_DEPTH_STENCIL`) on a pixel shader with the bit, whatever it writes and even when it discards. A shader that exports depth or stencil keeps its late test: it cannot be tested first, and the console does not combine the two either. The Metal Shader Converter makes the flag `[[early_fragment_tests]]`. The host needs nothing more: the depth attachment, the depth state of the pipeline and the clears are already those of the title's pass. The writers of the motion-vector target in the frame have depth test and write on (`GREATER_EQUAL`, reverse depth) and a depth target bound. This changes the translator's output, so the translation cache goes cold once.

**Tests.** `lower::tests::console_depth_before_shader_keeps_early_depth_stencil_with_uav_writes`: with the bit, a view store (with and without view marks) and a conditional discard both get the flag; a depth export does not; without the bit nothing changes. `early_depth_tests::a_depth_before_shader_pixel_shader_makes_no_writes_where_it_is_hidden` (Metal): a pixel shader that counts its runs with an atomic add to title memory is drawn behind an occluder and in front of it. With the bit it runs for none of the 16 hidden pixels and for all 16 in front; without it, it runs for all 16 hidden ones. Colour targets cannot show the difference: a late depth test drops their writes too.

**Not ported.** Pragy's earlier rule (6c682873) that also sets the flag on opaque shaders whose only view is the host's own read-mark bitmap is a performance change, and is not here.

## Whole-wave sections the simulation does not follow

The section emitter can reproduce register results. If it encounters a store, atomic, export,
barrier or another instruction it cannot safely treat as a register operation, translation stops
at that instruction's byte offset and names the opcode. This also covers atomics whose result
goes unused. Scalar ALU operations with an effect beyond their destination are refused the same
way: `s_setreg*` (the mode register), `s_movreld*` (a register picked by M0), `s_setpc`,
`s_swappc`, `s_call`, `s_rfe`, `s_subvector_loop*`; and so is an EXEC write other than the
`s_mov`, `s_and` and reduction steps the simulation reads (`s_andn2_b32 exec_lo, ...`, and the
`s_bfm_b32`/`s_bfm_b64`/`s_bitreplicate_b64_b32` EXEC writes of 10 + 16 corpus containers).

Every other scalar ALU operation is a register operation. The scalar ALU does not look at EXEC,
so inside a section it computes what it computes outside one. Until this change the gate
admitted only `s_mov`, `s_and` and the reduction steps (`s_add`, `s_min`, `s_max`, `s_or`,
`s_xor`): 606 containers of the 21,572 a run builds were refused as "s_lshr_b32 is not
supported" (a `v_readlane_b32` of a whole-wave minimum, maximum or sum, shifted right). A scalar
operation the simulation does not fold into a reduction (`wave::Section::scalars`) is now
lowered with `Lower::inst`, the ordinary scalar path, on its lowered operands: a value from
before the section; or a value the section makes (a reduction, a lane read, a constant) by its
shape, which is a wave-level value, the same in both host waves of a split console wave. To the
simulation its result is one opaque wave-level value (`Sym::Uni`), so a VALU step that reads it
leaves a value with no shape unless it is a plain copy, and the section's reason becomes "a
scalar ALU result". It is lowered only when something needs it (`Lower::section_need`: read
after the section, or by another needed scalar operation), so a program whose scalar result is
unused translates as before. An operand the simulation does not follow (a `v_readlane` at a
computed lane) leaves its result missing with that operand's reason, refused only where used. A
scalar operation that reads EXEC is not lowered (inside a section the console's EXEC is every
lane, not the host's): its result is missing, "a scalar ALU result".

Corpus of 21,572 containers (2,376 with sections): the scalar ALU names inside sections are
`s_lshr_b32` (834 containers, always of a `v_readlane_b32` result), `s_lshl_b32` (692),
`s_sub_i32` (614, of an `s_lshl_b32` result), `s_and_b32` (35), `s_mov_b32` (12, 8 of them
writing EXEC), `s_bfm_b64`/`s_bitreplicate_b64_b32` (16), `s_bfm_b32` (10),
`s_bfe_u32`, `s_max_u32`, `s_mul_i32`, `s_or_b32` (5 each) and `s_cmp_ge_i32` (1). Of the 606,
513 now translate and 93 are refused later for reasons of their own (a descriptor read only as
data 40, a lane mask holding lanes elsewhere read as data 32, a buffer's dword 1 read as data 10,
a lane-mask join of an untracked mask 7, `v_readlane_b32` of a constant lane in a pixel program
4). 169 more pixel programs with discards translate: their first refusal was the gate, and the
retry that kills discarded lanes (`structure::killing`) was then refused for a lane mask. No
container that translated changed outcome or output. Tests:
`emit::wave32_tests::a_scalar_shift_of_a_whole_wave_sum_lowers_after_the_sum` and its
neighbours, `emit::gfx_refusal_tests::whole_wave_sections_refuse_unmodeled_effects_at_the_instruction`;
on Metal, `split_wave_tests::a_whole_wave_sum_shifted_inside_the_section_reaches_every_lane`
(`(0 + ... + 39) >> 4 = 48` in every lane of two split 64-lane waves) and its 32-lane twin.

A whole-wave section (`emit::wave`, decision 0003) is simulated on the console's lanes, and a
value it leaves is lowered by the reduction or prefix it turns out to be. A value without such a
shape was refused as "a whole-wave section step the simulation does not follow". That text is
now followed by a colon and the first step of the section the simulation does not model: "an
EXEC write that is no constant", "a scalar ALU result", "an instruction that is no VALU
operation", "a v_readlane at a lane it does not know", "a VALU result in an SGPR", "a DPP step
with lanes off", "a DPP control it does not model", "an operand or result modifier", "a
v_permlane with computed lane selects" or "a VALU operation it does not model"; or, when it
models every step, "a value that is no reduction or prefix". The first step not modelled is a
hint, not proof: the value refused may not depend on it. `pipeline::pieces_tests::
the_host_refuses_a_whole_wave_section_naming_its_step` (`victory-gpu`) checks the refusal on the
native host's own path: the container made from the title's pieces, the host's options. The
story-load log of issue #110 (Series S) has three compute programs refused with the old message.
The simulator now follows a constant loaded by `s_mov_b32` inside the section. For example, a
signed minimum can use `INT_MAX` from an SGPR as its inactive-lane identity. Whether the three
logged programs use this pattern is unknown.
Both `v_permlane16_b32` and `v_permlanex16_b32` also use those tracked SGPR constants as lane
selectors. A selector with a runtime value still produces the computed-lane-select refusal.

The simulator keeps the original source lane of a VGPR value through a shuffle. A constant
`v_readlane_b32` of that value reads the original lane with `WaveReadLaneAt`, or through the
group-shared exchange when a console wave spans two host waves. Uniform values and whole-wave
reductions already have the same result in every lane and need no extra lane read.
That also holds when the read comes after the section: the G-buffer's pixel programs
end a whole-wave minimum by restoring EXEC, then read lane 31 of it in a second section or
outside one. That read was refused as "v_readlane_b32 of a constant lane in a pixel program"
(132 draws a frame in the G-buffer's warm log). A section's value shaped as a constant, a
reduction or one lane's value is now that value at any lane (`Lower::section_uniform`).
Test: `emit::gfx_refusal_tests::a_pixel_program_reads_a_lane_of_a_whole_wave_reduction_as_the_reduction`.

A section of `v_mul_f32` steps is now followed: it is the product of the lanes
(`WaveActiveProduct`, identity 1.0), lowered to `waveActiveOp` with the product kind, and the two
host waves of a console wave multiply their results (`split_wave_tests::
a_whole_wave_product_multiplies_both_halves` runs it on Metal). As with the other float
reductions, the host multiplies in its own order, so the last bits may differ from the console's.
Prefix products and integer products (`v_mul_lo_u32`) are still refused. Whether any title shader
needs a product is not known: no run log names the operation.

When a wave64 reduction combines its two 32-lane halves into only one lane of a VGPR (for example
through `v_readlane_b32` and `v_writelane_b32` into lane 63, or when only the upper half combines
with the lower half's `v_readlane_b32` result) and a constant-lane `v_readlane_b32` reads that lane
after the section (including after narrowing `EXEC`), `Section::lane_shapes` and
`Lower::section_lanes` evaluate that lane's reduction at the section site while keeping reads of
incomplete lanes refused (`NO_SHAPE`). The simulator also follows associative SALU combinations of
reduction terms (`s_add_u32`/`s_add_i32`, `s_min`/`s_max`, `s_or_b32`/`s_and_b32`/`s_xor_b32`),
`v_writelane_b32`, and `v_sub_co_u32`/`v_subrev_*` exclusive prefix differences
(`emit::wave::tests::wave64_single_lane_and_salu_reductions_lower_while_partial_lanes_stay_refused`).

## Groups whose lanes are not a multiple of 64 (wave32 host)

With `Options::wave32_host`, what crosses the two host waves of a console wave goes through the
`xchg` group-shared array (`lower/halves.rs`, `docs/metal-backend.md`). A group of 96 lanes has a
last console wave of 32 lanes: one host wave, no upper half, and nothing wrote that half's slots,
so its ballot's high dword, its reductions and lane reads took whatever an earlier exchange (or
nothing) left there. Now a slot no thread writes is not used: a ballot's missing half is 0, a
reduction is the lower half's alone (the console's lanes past the group are off, so a whole-wave
section adds the `v_cndmask` 0 they hold) and a lane read of a missing lane gives 0. Guess: the
console's `v_readlane` of a lane the group lacks reads whatever that lane's VGPR holds; 0 is ours.
`split_wave_tests::a_group_of_96_lanes_exchanges_nothing_with_the_lanes_it_lacks` (`victory-gpu`)
runs a ballot and a whole-wave sum in a 96-lane group on Metal.

## ExecuteIndirect on the native host

The prologue world load (frame ~2112) is the first place the title uses `ExecuteIndirect`. It creates five command signatures, each with one argument and no count buffer, and passes `max` 1 every time:

| Stride | Argument type | Record | Native host |
|---|---|---|---|
| 12 | 2, `DISPATCH` | `D3D12_DISPATCH_ARGUMENTS`: three group counts | `dispatchThreadgroupsWithIndirectBuffer` |
| 12 | 105, console single-pass dispatch | three group counts (guess, below) | as `DISPATCH` |
| 16 | 0, `DRAW` | `D3D12_DRAW_ARGUMENTS` | `drawPrimitives:indirectBuffer:` |
| 20 | 1, `DRAW_INDEXED` | `D3D12_DRAW_INDEXED_ARGUMENTS` | `drawIndexedPrimitives:...indirectBuffer:` |
| 12 | 10, `DISPATCH_MESH` | `D3D12_DISPATCH_MESH_ARGUMENTS`: three group counts | `drawMeshThreadgroupsWithIndirectBuffer` (a guessed mesh pipeline) |

The words the log prints after a dispatch's type (`[2, 1, 0, 0]`, `[105, 0, 60000, 0]`) are not part of its argument description; only root-constant, view and vertex-buffer arguments use them.

How it runs (`signature::command`, `native::glue::execute_indirect`): each of the `max` records becomes one draw or dispatch command whose counts are the title address `arguments + offset + i * stride`. At submission that address is resolved to its pool buffer like any other (`NativeHost::resolve`), and the record is read on the GPU when the command runs (through a bounded copy, below), so records a culling pass writes earlier in the same submission are honoured, and nothing is copied on the CPU. D3D12's draw, indexed-draw and dispatch records are word for word Metal's `MTLDrawPrimitivesIndirectArguments`, `MTLDrawIndexedPrimitivesIndirectArguments` and `MTLDispatchThreadgroupsIndirectArguments`, and Metal's base vertex and base instance semantics are D3D12's (Metal adds the base instance to `instance_id` and D3D12 does not add it to `SV_InstanceID`; the converted shader corrects for that from the draw arguments it reads, below). The converted vertex shader reads the draw's own arguments from buffer 4 (`IRRuntimeDrawParams`), so an indirect draw binds the record itself there, which is what the converter runtime's indirect `IRRuntimeDrawPrimitives` does; direct draws keep writing their counts with `setVertexBytes`. An indexed record's start index counts from the bound index buffer's address. GPU tests: `victory-metal` `indirect_draws_read_their_records_from_title_memory` and `indirect_dispatch_reads_its_group_counts_from_title_memory`, and `victory-gpu` `an_indirect_dispatch_reads_a_record_written_earlier_on_the_gpu`.

A count buffer runs too. D3D12 runs `min(count, max)` records, the count read on the GPU when the work runs. Each record still becomes one command, which also names the count's title address and its own index `i` (`NativeList::dispatch_indirect_counted`, `draw_indirect_counted`). Before it runs, `victory-metal` encodes a one-thread kernel (`gfx.rs`, `GATE`) that copies the record into a small buffer of its own (Metal-tracked, so what reads it waits for the write), or writes zeros there when `i` is not below the count; the indirect command then reads that buffer. A zeroed record dispatches no groups and draws no vertices. Dispatches are gated in their own compute encoder, between memory barriers; draws in a compute pass encoded just before their render pass, ordered with the rest by the same fence. So a count written earlier in the same submission (a culling pass) is honoured, and the CPU never reads it. Tests: `victory-metal` `a_count_buffer_limits_the_indirect_draws_that_run` and `a_count_buffer_limits_the_indirect_dispatches_that_run`, `victory-gpu` `a_count_written_earlier_on_the_gpu_limits_the_indirect_dispatches`. An indirect command buffer was the other choice; the converted shaders' argument-buffer bindings make encoding them there larger than a gate per record.

Indirect rectangle lists (topology 17, a guessed or a described pipeline, "Rectangle lists of described pipelines"; `NativeList::draw_rects_indirect`, `victory_backend::resources::RectList`, `victory-metal` `gfx.rs` `RECTS`). The title's record counts vertices of three-corner rectangles, and the host draws a rectangle list as instances of four vertices, so each record is rewritten on the GPU, in the compute pass encoded just before the render pass (the one that gates counted draws, behind the same fence, so a record or count a culling pass wrote earlier in the submission is honoured). A one-thread kernel writes the host's record into a buffer of its own: `(4, vertex_count / 3, 0, start_vertex / 3)`, what the direct draw of the same counts draws, or zeros when the record's index is not below the count or its instance count is 0. Its start instance and any instance count above 1 are ignored, as on the direct path. An indexed record (the title's stride-20 signature, which the world frame runs, 73 draws a frame in one measurement) draws `(4, index_count / 3, 0, 0)` without indices: a second kernel, one thread an index, first copies vertex `base_vertex + index[start_index + j]` of each bound stream to place `j` of a stream of the host's, which the draw binds in place of the title's (an index past the bound view reads 0, a vertex past its pool buffer reads zeros). Those streams are sized on the CPU before the GPU reads the record: for the view's indices, at most `MAX_RECT_INDICES` (49,152, 16,384 rectangles; shortcut: a larger record draws only its first rectangles, and a view larger than that warns once). A stream must have a stride and address of whole words, or the draw drops as "an indirect rectangle-list draw the host cannot rewrite". A vertex-id expansion with no rewrite would need the translated vertex shader to fetch its own vertices through the index buffer, and an indirect command buffer cannot change a record's counts; a small kernel beside the existing gate is the smallest exact choice. Tests: `victory-gpu` `rect_tests` (one and several rectangles against the direct draw, 16- and 32-bit indexed, a record a dispatch wrote, a count, zero records).

Indirect records bounded on the GPU (`victory-metal` `indirect.rs`, `SANITIZE`). Metal reads an indirect record's counts as they are: `drawMeshThreadgroupsWithIndirectBuffer`, `dispatchThreadgroupsWithIndirectBuffer` and the indirect draws took them straight from title memory, and nothing on the CPU or in Metal checked them. A culling pass that did not run (its shader refused, or not compiled yet) leaves its records as the memory held them, `0xffffffff` included. Apple's Metal feature set tables limit the threadgroups of a mesh shader grid (1,024 on Apple7 and Apple8, 1,048,575 on Apple9, 4,194,303 on Apple10 and Apple11; indirect mesh draw arguments need Apple9) and state no limit for compute grids or draw counts; a grid of four billion groups runs until macOS ends the command buffer ("Caused GPU Hang Error"), and after a few such errors macOS ignores the process's submissions ("Ignored (for causing prior/excessive GPU errors)"). So every indirect record is now copied, just before the work that reads it, into a buffer of the host's by one kernel that also applies the count buffer (taking over from `GATE`) and these bounds, the Wine-route sibling's argument clamp (pragyaangaur/VIctory-macOS, `crates/victory-gpu/src/indirect.rs` and `indirect-clamp.hlsl`, commit 71d02103) with Metal's mesh-grid limit added:

- Draws and indexed draws: a vertex or index count of 2^23 or more is an unfilled record and runs empty; the instance count is cut to 2^26 / count. The rest of the record (first vertex, base vertex, first instance) is copied as it is.
- Dispatches: a group count above 2^20 on any axis runs empty; one in x above the ceiling (2^20 by default) is cut to it, one in y or z above 65,535 (D3D12's per-dimension limit, or the ceiling if lower) is cut to that; more than 2^20 groups in all (or than the ceiling, if higher) runs empty. The ceiling was 65,535 until the title's tile lists were found wider: two classes of the picture's 8x4 tiles ask for 67,440 and 47,760 groups at 2560x1440 (cool_fox's measurement, programs 2dc364df5d3278b8 and 940c2635dc1312f4), and a cut drops the last tiles, the bottom of the picture. On this host 859 records a run were cut at 65,535; with 2^20, none, and no GPU error.
- Mesh dispatches: a group count above 65,535 (or the ceiling if lower) on any axis runs empty, not cut (as in the sibling: an unfilled slot must not run 65,535 groups of garbage), and so does a grid above the device's mesh-grid limit.
- Indirect rectangle lists: the rewrite kernel (`RECTS`) gives no rectangles to a record of 2^23 vertices or more.

A render pass's records are sanitized in one dispatch, in the compute pass encoded just before it (the one that gates counted draws, behind the same fence), so a record a culling pass wrote earlier in the submission is the one checked. A compute pass sanitizes each indirect dispatch's record just before it, between memory barriers, since a dispatch earlier in the same pass may write it; all of a pass's records share one buffer. The GPU counts the records it cut and those it ran empty (records that would have run something) with atomics in a small shared buffer, which the 64-frame line reads without waiting: `native draws so far ... indirect_sanitized=<records> indirect_cut=<n> indirect_emptied=<n>`. Nonzero `indirect_emptied` in the world means unwritten records reached Metal. Switches: `VICTORY_INDIRECT_SANITIZE=0` reads the title's records directly again (counted ones gated by `GATE` as before), `VICTORY_INDIRECT_CEILING=<n>` sets the per-axis ceiling for experiments; the start of a run logs both (`metal: indirect records sanitized on the GPU`). Shortcut: the bounds cut legitimate work beyond them (more than 2^20 groups, or more than 65,535 in y or z). Tests: `victory-gpu` `indirect_tests` (each kind's bounds and the counters, bit for bit; unwritten mesh, draw and dispatch records run empty and their command buffers complete; a normal record draws the pixels of the direct dispatch or draw; a record a dispatch wrote earlier in the same list is checked after the write; executed records above a low ceiling). No test executes an unbounded `0xffffffff` record: each first checks that sanitizing is on.

### An estimate of the indirect light (`VICTORY_AMBIENT`, `VICTORY_AMBIENT_AIR`)

The title's diffuse indirect light comes from its screen probes, whose rays walk a BVH in compute (`image_bvh*_intersect_ray`, emulated by the translator). On this host the traced passes run with host pipelines, yet the probes' resolve (`CS_ScreenProbes_TemporalResolve_*`, its R9G9B9E5 output held as R32_UINT at root table entry (1, 176)) leaves zero indoors, the sky's light outdoors and magenta blocks of stale probe memory. Measured on a captured frame of the cell scene: 51 % of its texels zero, the walls' mean luminance 0.003 against 0.06 through the window. Interiors and the shadowed side of faces are black. The Windows forks that show the reference picture do not run the rays either: they write an estimate over that output, on by default in their launchers.

`native::ambient` finds three programs by their names in the container (the resolve; `CS_CacheScreenSpaceRadiance`, the light visible surfaces send out; `CS_AccumulateLocalLightInscatteringVolume`, the light the air scatters) and marks their compute pipelines. After a dispatch of one of them the host ends the compute pass and adds `Pass::Ambient` with the image at the program's table entry ((1, 176), (1, 16), (1, 32)) and, for the resolve, the depth at (0, 464) (its colour twin if compute writes it). `victory_metal::ambient` runs the forks' method in MSL: the radiance averaged in 64x36 cells with a slow mean, spread to 160x90 points as a mean and a first-order direction, taken between them by depth at each texel, shaded in creases found in the depth; the program's own light counts up to 4 times the estimate, magenta texels count for nothing, and the larger of the two is written. The air's volume is bounded at `VICTORY_AMBIENT_AIR` times the light around. An image of another format or size is skipped, said once.

Switches: `VICTORY_AMBIENT=<share>` (default 0.8; `0` or `off`: the title's output untouched; `constant:<level>`: a constant instead), `VICTORY_AMBIENT_AIR=<multiple>` (default 1.5; `0`: off), `VICTORY_AMBIENT_SHADE=<strength>,<radius m>` (default 1,0.6). The log says the settings once and the first lookups (`the indirect light's estimate after a title program`). Credits: beloooo (VIctory-Belobug-AMD, the stand-in and the crease shade), codec_d / avatarmanz (cool_fox, the estimate from the frame and the bounds), VIctory-7900XTX (the magenta scrub); GPL-3.0. Guess: their camera constants (near plane 0.1, vertical half-angle tangent 0.45) and bounds are used as they are. Tests: `victory-gpu` `ambient_tests` (a constant fills the output; one colour of radiance gives that colour where the program left black, bounds a bright stale texel, drops a magenta one and keeps a dimmer one; with `VICTORY_AMBIENT=0` no pass runs and the output is bit for bit the title's).

Still dropped, logged once per signature ("indirect execution dropped"):

- Signatures with more than one argument: root constants, root views, vertex or index buffers changed per record. Their values are per record in GPU memory, so they cannot be read on the CPU at submission time. None seen yet.
- Mesh dispatches (type 10) under a pipeline that is not a mesh pipeline, and draws of a mesh pipeline ("a mesh dispatch of a vertex pipeline", "a draw of a mesh pipeline"). A guessed pipeline whose vertex program exports primitives is a mesh pipeline (see the guessed-pipelines list); its type-10 records run as `drawMeshThreadgroupsWithIndirectBuffer`, counted ones gated like the rest. Test: `victory-gpu` `a_counted_indirect_mesh_dispatch_runs_only_the_records_below_the_count`.

Guess: type 105 is not a D3D12 argument type. It is taken to be the console's single-pass dispatch, with the same three-word record as `DISPATCH` (its flags live in the signature, the title passes none); its stride, 12, fits that.

## `DispatchX` with thread counts

`DispatchX(x, y, z, flags)` (list slot 0x270) is how the title's ray-tracing builder runs its node writers. The host ignored the flags and ran `x * y * z` groups. With flag 0x20 the counts are threads, not groups: a dispatch for 45 nodes of a 64-lane program ran 45 groups, 2,880 lanes, and wrote 2,835 empty nodes (child pointers -1, infinite boxes) past the acceleration structure, over whatever the title had mapped after it: texture chunks and the CPU structures of drawables. That was the crash on the way into the prologue (Series S, about 141 s in, frame ~1860: image+0x55ceb22, or the fatal-error path at image+0x55e56f8).

What was measured (Series S, headless, 2026-11-27):

- The two writers (compute `28918b7150a7aad5` and `caa78b8ca62bc3d6`, 64 lanes a group) are always dispatched with flags 0x20 and `x` = 45, 3, 51, 27, 38, ... . A third shader (`4ddd6f9702fab2a7`, 32 lanes a group) always gets 0x8020 and 1 x 1 x 1. No other flags value occurs.
- `x` is a node count: in one structure, the second writer's region starts exactly `x * 128` bytes after the first's (128 bytes a node).
- Both writers count their nodes with `s_bcnt1_i32_b64 exec` at entry, so run as whole groups they would each count 64.
- Dropping the two writers' dispatches alone removes the crash (two full 320 s runs); dropping a third builder shader instead does not.

Guess: the flags are the GPU's dispatch initiator bits as AMD's register headers name them, 0x20 `USE_THREAD_DIMENSIONS` and 0x8000 `CS_W32_EN`. The second fits: the one shader dispatched with it is the one built for 32-lane waves. Guess: the console's lanes past the counts exist with EXEC off, they are not missing. The writers force EXEC on for their whole-wave sums and mask the operand with the EXEC they saved, which is what the compiler does for lanes that are off.

How it runs now (`list::dispatch_x`, `native::glue::dispatch_threads`):

1. The pipeline's shader is translated a second time with `Options::thread_counts` (`pipeline::native_threads`), at the first such dispatch, and cached on disk like any translation. Its host pipeline is kept by title pipeline (`Title::thread_pipes`). The first translation let the container go (keeping every compute shader's would hold 121 MB for the three that need it), so the second reads it again from title memory, where the title last held it when it made a pipeline of it, and uses it only if it still hashes to the shader. Guess: the title keeps its shader containers where they were; in the runs so far it did.
2. The host dispatches `ceil(count / group size)` groups in each dimension and passes the three counts in user-data dwords after the root signature's own (`emit::DISPATCH_THREADS`, filled in `NativeHost::translated_args`).
3. In the translation, EXEC on entry is a lane mask of its own instead of "every lane" (`ir::Program::thread_counts`, `structure::masks_in_order`). The lane's bit is `group id * group size + thread id < count`, for each dimension with more than one lane a group (`Lower::launched`). Every host thread still runs, so whole-wave sections and the exchange between the two host waves of a console wave (`lower/halves.rs`) see all 64 lanes; lanes past the counts store nothing and are off in ballots.

Limits:

- If there is no second translation (refused, or the container is gone or changed), the shader is logged as refused ("compute <hash> by thread counts") and the dispatch is dropped and logged once ("a dispatch of thread counts without a host compute pipeline"): run as groups it would write over other memory.
- A compute pipeline made of pieces (device method 0x218) cannot be translated again: the host put its container together, so the title holds it nowhere. None of the game's dispatches of thread counts is of one.
- The D3D12 host (Windows) still runs the counts as groups and logs that once. It needs the same translation.
- `ExecuteIndirect` has no flags argument. A type-105 record's counts are run as groups (the guess above in "ExecuteIndirect on the native host"); whether the console ever takes them as threads is not known.
- Other flag bits are ignored. `VICTORY_TRACE_DISPATCH_FLAGS=1` logs each flags value once, with its unknown bits.

Tests: `split_wave_tests::a_dispatch_of_thread_counts_starts_the_lanes_past_them_off`, `a_dispatch_of_thread_counts_in_32_lane_waves` and `a_whole_wave_sum_under_thread_counts_leaves_out_the_lanes_past_them` run our own programs on Metal (`victory-gpu`); `structure::tests::exec_on_entry_is_a_lane_mask_under_thread_counts` and `lower::tests::a_program_for_thread_counts_reads_the_count_of_each_dimension_with_lanes` need no GPU (`victory-shader`), nor do `pipeline::pieces_tests::a_compute_shader_is_translated_again_for_thread_counts` and `list::tests::dispatch_x_flags_say_when_the_counts_are_threads` (`victory-gpu`).

## G-buffer and upscale pipelines refused (guessed path)

A census of the world's frames found the G-buffer (1280x720, DXGI 29/28/34, six and three targets
with D32S8) 1-11% non-black, with about 700 of its 1,600-1,900 draws a frame dropped. Three causes
are fixed here:

- **Extra parameters beside a `HALF` of their index.** A pixel shader that reads a `TEXCOORD<n>` its
  vertex shader does not write gets the vertex shader translated again with that parameter added
  (`Options::extra_params`, undefined values). The check for one already there matched any element
  of index n, so a `HALF<n>` (the low or high half of parameter n / 2, "16-bit parameters of guessed
  pipelines") hid it, the parameter was never added, and the converter refused the pipeline:
  "Fragment input(s) `user(texcoord8)` ... not written by vertex shader" (five pipelines, about 219
  dropped draws a frame). The check is by name now.
- **Root constants of a guessed pixel program.** The metadata record of root constants names only
  their first user SGPR; graphics stage data, which would give the count, is not decoded for guessed
  programs. Guess: like compute's (`constants_to_the_end`), root constants that are a pixel program's
  last user data take the SGPRs after them that it reads on entry, up to one that only reaches M0
  (the primitive mask, which follows the user SGPRs). Observed: the upscale program (pixel
  `41e09588771fe7a0`, which writes the 1920x1080 DXGI 10 target that tonemapping and present read)
  reads b500 as s9 to s12 and interpolates nothing; s10 to s12 were refused as "a hardware SGPR
  input". When the program reads a primitive mask, the constants reach up to it, also past
  SGPRs the program writes before reading (two G-buffer programs read b500 as s10 to s14, the mask in
  s15, s13 read on entry).
- **Descriptor dwords swapped by XORs.** The title's compiler swaps SGPRs in three XORs (`a ^= b;
  b ^= a; a ^= b`, in 32 and 64 bits, `vcc` as the other register too), descriptor dwords included.
  The tracer follows a value through `s_xor_b32/b64 d, x, y` when `x` is an XOR of `a` and `b` and
  `y` holds what one of them does: `d` is the other (`Tracer::xor_undone`). Four vertex programs
  refused as "a descriptor neither loaded nor built" or "outside the heaps" get past their
  descriptors; three now stop at "a lane mask read as data", one at a lane-mask join.

### The G-buffer's mesh draws dispatch no groups: their culling shaders were refused (#182)

Measured on a warm Series S run (M5 Pro), with `VICTORY_TRACE_CONTENT=<dir>,<s>,29` (the draws into
the G-buffer's sRGB target): of 600 G-buffer draws traced, 578 were `ExecuteIndirect` mesh dispatches
and 22 indexed indirect draws, and every record read, when it was encoded, a group count of
`[0, 1, 1]` (an instance count of 0 for the indexed ones). The G-buffer stayed 0.000 non-black in
every dump, also with `VICTORY_DEBUG_NO_DEPTH=1`: the draws were encoded, but no mesh group ran.

The records (32 bytes each, 32 KiB) are written on the GPU. One compute shader (`e85d0ba6846a5b5e`)
starts each frame's records as `[0, 1, 1]`, and six culling shaders then count the visible groups
into them, in three pairs over the same buffers: `b30937e9de066fa9` with `4e2edbd69fe414f1`,
`5833c0c20c5bec9b` with `f44473ebe75e0047`, `ff826810673a0198` with `898d9c1a5605ad81`. All six
were refused, so their dispatches were dropped and every count stayed 0.

- The first of each pair (an occlusion test: `image_gather4_l` of a depth pyramid) was refused as "a
  gather at a level that may not be whole". The level is whole: `ceil(log2(...)) - 1`, clamped at 0,
  minus 1, clamped at 0, then `v_cmpx_le_i32` and a `v_mov_b32` of another whole level. But those
  writes are guarded, and `Lower::whole` also asked the value each one keeps where it is skipped to be
  whole: here an unrelated product, kept only in lanes that never reach the gathers. `whole` now takes
  the gather's site and looks at a guarded write's kept value only when a lane that runs the gather may
  have skipped the write (`avoids`). Every step it follows is the lane's own, and a lane that reads
  the value at the gather went through the write's block. All three translate. In game they run, and
  the first non-zero group counts appear (`[1, 1, 1]`, `[5, 1, 1]`, `[24, 1, 1]`). Test:
  `sample_tests::gathers_at_a_level_whole_in_the_lanes_that_gather_translate`.
- The second of each pair was refused as "a cross-lane operation between host waves in divergent
  code". Each is a group of 128 threads (two console waves, so not the lockstep fallback) that ORs a
  flag over its wave (a whole-wave section: `s_or_saveexec_b64 -1`, DPP, `v_permlanex16_b32`,
  `v_readlane_b32` of lane 0). It then reads lane 63 with EXEC set to lane 0 alone, ORs the result
  into LDS word 0, and reads it back after the title's own `s_barrier`. Those reads cross the host
  waves, so they need group barriers, which went only in blocks every thread runs once. This block is
  reached by uniform branches, and a culled wave ends early (`s_cbranch_scc1` to `s_endpgm`). But the
  title's barrier in the same block already needs every live wave there together (the console's
  waits for each wave that has not ended, and the host's group barrier for it relies on the same).
  So a block outside any loop that holds one of the title's `s_barrier`s is now an exchange site too
  (`barrier_blocks`). All three translate. Over the same 3,338 dumped containers, four more compute
  shaders translate and no other outcome changes. Test, on the GPU:
  `split_wave_tests::a_whole_wave_or_one_lane_puts_in_lds_reaches_the_group_at_its_barrier` (the
  title's words, the second console wave ending early, flags in both host halves).

`VICTORY_TRACE_TARGETS=1` cannot show this: an indirect draw counts as drawn when it is encoded,
whatever the GPU later reads as its count.

## Heap buffer views not linear in one pool (#258)

A buffer view in a descriptor heap is written as a view of the pool buffer that holds its range
(`NativeHost::mirror`, through `PoolTable::resolve`), which needs the range to be one linear run
of one pool. The title maps its physical pages one 64 KiB page at a time, often in descending pool
order, so a large buffer is seldom one run. Such a view used to be written as the null view, and
the shader read zeros through it (the "a descriptor was not mirrored ... is not in a mapped pool"
lines, about 500 to 3,000 a run).

The culling shaders of the world's G-buffer read their instances that way. With
`VICTORY_TRACE_DISPATCH_INPUTS` (a local diagnostic) on culler `ff826810673a0198`, its root constants
`[32, 17]` name heap entry 17, a buffer of 182,452,224 bytes (174 MB) the title had filled (a third
of its first 64 KiB non-zero). The host nulled it, so the culler read all-zero instances. Heap entry
9936 (52 MB) was nulled too.

Title memory is mapped at its own addresses in this process. A view whose range the title maps
without a gap, but not as one run of a pool, now wraps those addresses (`NativeHost::title_alias`:
the backend's `wrap_title_memory` over whole 16 KiB host pages, the alignment the no-copy wrap
needs). The wrap is an allocation the heap entry names, so it is resident as the pool buffers are,
with residency sets or by per-encoder naming (`heap_entry`). A wrap is reused while the mappings
under it are the same (`PoolTable::signature`, a hash of the mappings the range crosses), made
again when they change. Every wrap a heap entry shows stays in that cache, with 64 others at most,
and the wraps over a released pool's pages are dropped from it (the heap entries that show one keep
it alive themselves). Dropping the whole cache at each pool release, as the first version did, made
a new wrap of the same range each time the entry was mirrored again, while the old ones stayed
alive in heap entries and work in flight: in the 80 s after the world loaded, the 174 MiB view was
wrapped 5 times with the same signature, the 50 MiB one 10 times and a 24 MiB one 17 times (the
log stops at 32), and that run ended in GPU timeouts and an out-of-memory error. A view with a real gap (part of its range not
mapped) stays the null view, logged at info level (`a buffer view over title memory with a gap
stays the null view`, first 64). Test: `tests::a_buffer_view_across_title_pages_out_of_pool_order_reads_the_title_mapping`.
Two title pages, mapped for real at a title address from pool pages 2 then 1, hold 64 words across
the page boundary. A compute shader reads them through a heap view: it now gets them, and was
refused the view before.

What a wrap costs: it shows the title's own physical pages, so it adds no memory to the process
and takes no process address space (Metal gives it a GPU address range of its size). Measured on a
174 MiB view of title pages mapped in descending pool order (a local test): the process footprint
(`phys_footprint`) stayed at 241 MiB through the wrap and two dispatches that read through it.
Metal's `currentAllocatedSize` counts the wrap once more (+174 MiB), as it counts each pool buffer
over the same pages. In game (M5 Pro, Series S), each large wrap is logged with both numbers
before and after (`a large buffer view wraps the title's own pages`, views from 16 MiB, first 32):
the 174 MiB view (entry 17) at +4 s, footprint 769,473,040 bytes before and after, Metal's count
+182,452,224; the 50 MiB view (entry 9936) at +29 s, footprint 4,156,533,456 before and after,
Metal's count +52,428,800.

What a wrap reads once the title changes its pages: the no-copy wrap keeps the physical pages it
was made over. After the title maps other pool pages at those addresses, or unmaps them, the GPU
still reads and writes the old pages through it, with no fault and no zeros (M5 Pro, macOS 27).
So the host follows the title's pages (`NativeHost::follow_title_pages`): at each submission, if the
pool table changed since it last looked (one comparison otherwise), every heap entry that shows a
wrap, or that was left null for a gap, is mirrored again when the signature of the mappings under
it has changed (`NativeHeap::title_views` keeps each one's range and signature). A remapped range
gets a new wrap, a range with a page unmapped becomes the null view, and a gap the title maps later
is wrapped then (logged: `a heap buffer view's title pages changed: mirrored again`, the first 64
of views from 16 MiB and of smaller ones each). An entry the title has since filled with another
record (plain stores) is dropped from the list. It
matters for entries a shader loads from the heap itself, which no bound table brings back to
`remirror_tables` (the cullers' entry 17), and for an entry the title writes once while it keeps
mapping pages into the range (Ketan-Kapse's fork saw that, #258). Here the title does not remap
entry 17: in a 300 s world run its signature was the same at the 1st, 10th, 100th and 1,000th look
(`following the title's pages under heap buffer views`, logged at those looks with the views from
16 MiB; pool-table generation 6,742 to 321,276), and each of the three large views was wrapped once.
The pool table changed about 2,600 times a second in that run, so a look runs at most once per
submission. The title copies one view into many entries (54 copies of the 174 MiB view, 12 of the 50
MiB one at the 1,000th look), so a look walks the pool table once for each distinct range, not
once an entry: a look like that one took 2.7-3.1 ms with the pool table locked, and 60-90 us now
(about 12 looks a second in that run; measured by `memory::signature_timing`, an ignored test run
by hand). Test: `tests::copies_of_a_wrapped_view_are_followed_with_one_walk`. Test:
`tests::a_wrapped_view_follows_title_pages_remapped_or_unmapped_under_it` maps a view's second
page to another pool page, then unmaps it: the view reads the new page, then zeros. Without the
step it read the old page both times. Limits: work submitted before the change still reads the old
pages; a range partly unmapped reads zeros as a whole, where a reserved resource reads zeros only
at its unmapped tiles (marked shortcut in `title_alias`).

In game, the G-buffer's mesh records stayed zero after the GPU ran the frame with this change
alone, as read from the CPU (a read the reset pass makes meaningless, #258). With #253 and the
view-stride table (#264) as well, the G-buffer's targets are 11 to 15 % covered in a warm world
run, against 0 to 8 % before.

## Descriptor dwords read as data

The console compiler computes sizes from descriptor bits instead of querying them; those fields
are rebuilt from the host view (`Lower::descriptor_data`). Other dwords have no host value and
were refused as "a descriptor's address or format read as data". That text is now followed by a
colon and the dword: "a buffer's base address (dword 0)", "a buffer's dword 1 (address high
bits, stride, swizzle)", "a buffer's dword 3 (format and type)", "an image's base address (dword
0)", "an image's dwords 5 to 7" or "a dword outside the descriptor". Nothing is lowered: the
native Metal host serves no formats to shaders (it serves view addresses since 2026-11-27: see
"View addresses on the native host").
`pipeline::pieces_tests::the_host_refuses_a_descriptor_dword_read_as_data_naming_it`
(`victory-gpu`) checks the refusal on the native host's own path: the container made from the
title's pieces, the host's options. The story-load log of issue #110 (Series S) has three
compute programs refused with the old message.

## View addresses on the native host (`VICTORY_VIEW_MARKS=0` turns them off)

A translated shader with `HostShader::view_addresses` reads a descriptor's dwords as numbers: a
buffer view's dwords 0-1 as a pointer to title memory (the BVH tracers' structure base) or an
image descriptor loaded whole for its size fields only (dwords 1-3: width, height, levels, type),
as the console compiler turns a texture-size query of a texture the program never samples into bit
extracts (`victory_shader::emit`, "View addresses"; `Lower::view_addresses`). Those dwords come
from the root SRV `t1` of the memory space: four dwords per heap index. Until 2026-11-27 the native
host had no such table and refused the shader (`native::shaders::unsupported`: "needs view
addresses or write marks"), so every dispatch and draw of it was dropped. In a world run of
2026-11-27 that was the largest refusal group: 14 compute pipelines (`compute/compute x14`) and 3
stream mesh pipelines (`stream/mesh x3`), every frame; in the run2-stream corpus, 92 containers
(57 compute, 35 pixel).

Each resource heap now has a view-address table (`NativeHeap::addresses`, made by
`NativeHost::view_addresses` the first time a shader needs it, from the title's descriptor records
as they are then, and kept current by `NativeHost::mirror`, as the view-stride table is).
`Binding::view_addresses` adds `t1` after the page table in the stage's root layout, and
`NativeHost::view_address_args` fills it with the table of the heap the work indexes (the host's
own heap, all zeros, when it has none). The words (`native::descriptors::address_words`) are the
D3D12 host's (`descriptor::host::write_address`): a texture view's size fields
(`descriptor::texture_words`, moved out of the Windows-only module to serve both), else a buffer
view's title address (dword 0 the low half, dword 1 bits 0-15 the high), zeros for anything else.
On this host a title address is the address the GPU reads (`zero_copy_memory`), so a pointer
taken from a view goes through the page table as any other.

Write marks (`HostShader::view_marks`) are not served and still refused: the host never asks for
them (`shaders::options` leaves `Options::view_marks` off), because with `zero_copy_memory` every
view is of the title's own memory and there is no copy to bring back. No shader of the corpus sets
them.

Shortcuts: an entry the title copied as bytes outside a bound table keeps its old words until it
is mirrored, and an entry cleared because its texture was released keeps that texture's size. The
dword 3 swizzle is the identity and the address, format and tiling fields read 0, as on the D3D12
host. `VICTORY_VIEW_MARKS=0` refuses these shaders again, as before.

Offline evidence (2026-11-27, M5 Pro): `corpus_view_addresses` (`view_address_tests.rs`, ignored,
run with `VICTORY_VIEW_CORPUS` and `VICTORY_VIEW_LIST`) made Metal compute pipelines of all 57
compute containers of the corpus that the host refused for this reason, and the host no longer
refuses any of the 35 pixel ones (their render pipelines were not built offline). Tests:
`a_compute_shader_reads_a_texture_size_from_its_descriptor` (a placed 16x8 texture's size words,
then 32x4 after the title writes another view there) and
`a_compute_shader_stores_at_the_address_of_a_view_from_its_descriptor` (a store through the page
table at the address a raw view's descriptor gives) fail with `VICTORY_VIEW_MARKS=0` (the pipeline
is refused); `address_words_of_buffer_and_texture_views` checks the words. Not yet checked: what
the game draws with these shaders running.

## The device's own memory ceiling, logged at native host startup (issue #8)

16 GB Macs still run the title out of GPU memory past the menus (`kIOGPUCommandBufferCallbackErrorOutOfMemory`),
even with `--console series-s` (#12) and per-encoder residency (#76, which cut real usage from
12+ GB to about 9.4 GB on an 18 GB Mac). Nobody has set a real threshold for when that is a problem
on a given Mac, because nobody has the numbers from a run that hits it on current `main` yet.

Rather than guess a threshold (an earlier version of this change tried a 90%-of-recommendation
warning; worked out against this M2 Pro 16 GB's own real numbers it was silent exactly on the
Series S default #12 steers 16 GB Macs to — `Metal` here reports `recommendedMaxWorkingSet: 12,124
MiB`, and Series S's 7,776 MiB budget is 64% of that even before any host overhead, so a fixed
10% margin never fires where it matters), `native::glue::with_title`
(`crates/victory-gpu/src/native/glue.rs`), the one place the native Metal device is made (lazily,
on first GPU use), now always logs `MTLDevice.recommendedMaxWorkingSetSize`
(`Metal::recommended_working_set`, `crates/victory-metal/src/metal.rs`) alongside the console
name and its declared `title_memory` (GPU-optimal plus standard), in the existing "native host:
Metal" line. No switch is needed: it is a log line, not a behaviour change ("dropped work is
logged loudly", above). Every tester's log now carries the numbers needed to work out a real
threshold, or to see the host's own overhead (texture copies, heaps) once compared against a
run's actual peak Metal memory.

Tests: `victory_metal::metal::tests::recommended_working_set_is_nonzero_on_real_hardware` (the
real device on whatever Mac runs the test suite; on this M2 Pro it reported 12,124 MiB).

## Reverb and convolution DSP (`chad.dll`), a CPU fallback (`VICTORY_GUESS_DSP=1`)

The title's audio DSP coprocessor convolves blocks of float samples with an impulse response
(`crates/victory-hle/src/modules/dsp.rs`). `XDspActivate`'s `StreamDesc::ir` holds that response,
but in the hardware's own partitioned frequency-domain layout, which is not documented anywhere
we have found, so it is not read. Issue #17: outputs were always zeroed, so reverb and
convolution effects played back silent (dry sound, which does not go through this path, was
unaffected).

Guess, marked in code (`synthetic_ir`, `convolve_merged`), off by default behind
`VICTORY_GUESS_DSP=1` since it is unverified against a real run (without the variable, behaviour
is unchanged: silence, as before): a convolution stream (`StreamDesc::kind == CONVOLUTION`) gets a
fixed, deterministic ~100 ms (4,800 tap at 48 kHz) synthetic decaying-noise impulse, unrelated to
the title's own response, convolved with the input per channel and scaled by the command's
`gains`. `gains` is itself a second guess: it is read as one gain per output channel, as likely to
actually be `[dry, wet]`, in which case a mono stream's second element is never read.

The tail is carried across blocks (`Stream::history`, the last `ir.len() - 1` frames of input,
fed back in as the start of the next block) rather than reset at every boundary, so a continuous
input does not click at the block rate. This is still a CPU-fallback coloration, not the title's
actual reverb: a real room's decay is 300 ms or more, well past what a per-sample scalar
convolution can do without an FFT-based engine. `Stream::scratch` is reused every call instead of
allocating, and the title's input is always copied into it before any write to the output buffer,
in case the two happen to alias.

`VICTORY_TRACE_DSP=1` logs the leading floats of a convolution stream's own `StreamDesc::ir` at
activation (`trace_ir`). It exists to let a future run with the real game settle what format that
data is actually in (time-domain samples, in which case `ir_floats` for a given `ir_seconds` would
land near `ir_seconds * 48000`, or something else) and replace this guess with the real thing.

Tests (`modules::dsp::tests`): `convolve_merged_is_a_causal_fir_per_channel_scaled_by_gain` and
`convolve_merged_reads_history_as_the_frames_before_the_block` (the convolution math against
hand-computed values), `a_block_split_matches_one_convolution_over_the_whole_signal` (splitting one
signal into two blocks and carrying history gives the same result as convolving it in one go — the
property that stops the tail from clicking at block boundaries), and
`convolution_stream_as_the_title_drives_it` (the exported `XDspSubmitCommand` path, with
`VICTORY_GUESS_DSP` set, no longer returns digital silence for a convolution stream with real
input).

## Depth-stencil textures are not watched or uploaded from CPU memory

Depth and depth-stencil textures (`Format::D32Float`, `Format::D32FloatS8`, `Format::D16Unorm`,
including placed or typeless depth resources such as DXGI formats `19`/`20`/`45` and `118..=120`)
are GPU targets whose CPU tile layout in `resource::native_info` describes plane 0 alone (4 or
2 bytes per texel), whereas Metal backs combined depth-stencil formats as `MTLPixelFormat(260)`
(`Depth32Float_Stencil8`, 8 bytes per texel). Watching or uploading CPU memory for those textures
previously caused `victory_metal::gfx: upload_texture skipped: D32FloatS8` warnings in
`transfer_fits` (`row_pitch` smaller than Metal's combined depth-stencil row bytes) and wasted
CPU hashing/detiling work. `Title::realize` and `Title::sync_keys` now exclude `desc.format.is_depth()`
from `watch`, `VICTORY_MAGENTA`, `unloaded`, and CPU detile/upload (test: `victory-gpu`
`native::texture_tests::depth_textures_are_not_watched_or_uploaded_from_cpu_memory`).

## Unordered-access clears

`ClearUnorderedAccessViewUint` and `...Float` did nothing on the native host (both slots were the
empty `ignored_state`), while the D3D12 host clears the view. A UAV-cleared texture kept its earlier
shot and a UAV-cleared buffer (tile light lists, counters) was never reset. They are now recorded
in the list where the title made them (`glue::clear_unordered`) and run as a pass of their own,
in order with the list's other work:

- A texture view: a view of its one mip and its slices (D3D12's null description: mip 0, every
  slice), cleared by a kernel (`victory-metal` `gfx.rs`, `UAV_CLEAR`) inside the rectangles if
  any. A kernel and not a render pass: UAV textures have no render-target usage, and it writes
  integer values exactly. `...Uint` of a float, normalized or packed format writes the value's
  low bits through an integer view of the same layout, as D3D12 does
  (`native::uav_clear::texture_value`). The texture is marked written through a host view, so
  title memory is not uploaded over it.
- A buffer view: its range set to one element of the view's format repeated
  (`native::uav_clear::buffer_pattern`; raw and structured views take value 0 in every dword),
  as a byte fill when the element is one byte repeated, else a kernel. Rectangles are ignored.

They count in `uav_clears` in `native draws so far` and, for textures, in `clears` of the
`frame targets` lines (`VICTORY_TRACE_TARGETS=1`). `VICTORY_UAV_CLEARS=0` makes them do nothing
again. Tests: `victory-gpu` `native::tests::uav_clear_tests`.

## Heap samplers: comparison and LOD bounds

A console sampler's comparison function and `MinLOD`/`MaxLOD` reach the Metal sampler
(`SamplerDesc::compare`, `lod_min`, `lod_max`; `native::descriptors::sampler`), as the D3D12
host's `sampler.rs` sets them: less to greater-or-equal (2 to 7) make a comparison sampler, never,
always and none a plain one; NaN bounds become 0 and the minimum; without a mip filter sampling
is clamped to `MinLOD`. Before, a shadow lookup through a heap sampler compared with Metal's
default (never) and a sampler with no mip filter read lower levels by LOD. The LOD bias stays in
the heap entry (`write_sampler`, which the converted shader adds), not `MTLSamplerDescriptor.lodBias`
(macOS 26), which would add it twice. Minimum and maximum reduction (`mode`) is still not passed:
`reductionMode` also needs macOS 26. Test: `victory-metal`
`gfx::sampler_tests::dynamic_samplers_compare_and_clamp_their_lod`.

## Depth textures compute writes: colour twins (#258)

The tiled light draws test equal against a 1280x720 depth target of DXGI format 118, the console's `D16_UNORM_S8_UINT` (119 and 120 are its `R16_UNORM_X8` and `X16_G8_UINT` reads; the host keeps it as 32-bit float depth with stencil). Compute programs write that material depth through unordered views: `R16_UNORM` views of its depth plane and `R8_UINT` views of its stencil plane (`VICTORY_TRACE_TARGETS=1` lists it among the UAVs of `f0c91b4d2578f5bf`, 160x90 groups, `570f1473f4641b30` and `bad01f53f53248e5`). A colour view of a depth texture is the depth texture itself (`create_texture_view` keeps its own format), so compute wrote the depth texture directly. Metal does not support shader writes to a depth texture, and on an M4 Pro the result is this: a blit copy of the depth plane reads what compute wrote, but a later render pass's depth test does not see it. A full-screen draw tested `LessEqual` against compute-written depths failed at every pixel, where it should have passed at 10 of 16 columns (the test below, run on main).

Now a depth texture gets a colour twin at the first unordered view of its depth plane (`NativeHost::depth_twin`; `VICTORY_DEPTH_TWINS=0` turns it off): `R16Unorm` for a 16-bit depth texture (the shadow maps, DXGI 53 as a depth target), `R32Float` for a 32-bit one. An `R16_UNORM` view of a 32-bit depth plane writes the twin as 32-bit floats. Its one-channel colour views of the depth plane made after that read the twin too; entries mirrored before it are mirrored again. The newer contents move between the two where the use changes (`NativeHost::twin_copies`), as VIctory's `twin.rs` does on the D3D12 path: into the twin before a compute pass, and into the depth texture before a render pass whose depth target it is, or a copy to or from it. Each copy happens once per change, through a buffer of the twin's (`DepthFromDepthStencil`). A depth clear makes the depth texture the newer side without a copy.

Guesses:
* The title writes `k / 65535` through an `R16_UNORM` view of the 32-bit plane, the very float its draws rasterise for that depth. VIctory's D3D12 path converts `k` to `k * 0x37800080`; the host writes the float the shader stores.
* A render pass that only reads the twin (a colour view of a shadow map sampled by a draw) after draws into its depth texture, with no compute pass between, reads the twin's older contents. In the frames we looked at, compute runs between the shadow draws and the lighting.
* Entries are mirrored again only where the host checks them at submission (the bound tables' entries): a shader that indexes the heap may read an entry still showing the depth texture.
* The stencil plane (27 November): a depth and stencil texture's twin also gets an `R8Uint` twin of plane 1, which its one-byte unordered views (`R8_UINT`, `R8_UNORM`) write. It moves with the depth twin, at the same points (decided by passes, not barriers), through a buffer of a byte a texel (`StencilFromDepthStencil`, `ResourceBackend::stencil_plane`, `Format::S8Plane`). A depth clear that leaves the stencil plane counts as a partial write. `VICTORY_STENCIL_TWINS=0`: none, as before. Test: `native::tests::a_draw_tests_against_the_stencil_compute_wrote_through_an_unordered_view` (a draw with reference 6, `LessEqual`, lands at columns 6 to 15; without the twin, nowhere).

Cost: one twin and one buffer of its size for each depth texture compute writes. One world run made 108 twins: the material depth, 3 other depth targets of 1280x720 to 1920x1080, and 104 shadow maps of 512x384 to 1536x1536. Had they all been alive at once, that would be about 97 MB of twins and as much in buffers.

Measured on one Mac (M4 Pro, 48 GB, Series S, warm cache), on a working branch (main of 27 November morning, plus a placed-view alias like the one main has now, and other changes of ours), not on this main:
* Before the twin of the material depth (r162), the prologue's window scene was washed out: in the screen captures from 199 s to 423 s, the mean luminance was 164 to 174 of 255, and no pixel was dark (below 16). With it (r163, r164), the scene was lit at sunset, close to the Wine route's picture of the same scene: a mean of 26 to 29, with 67 to 72% of pixels dark. We did not measure why the scene was washed out without the twin; the light draws then tested against a depth plane compute had not written.
* With twins both ways (r164): 480 s with no GPU error, 1.8 to 1.9 world frames a second.

Tests: `tests::a_draw_tests_against_the_depth_compute_wrote_through_an_unordered_view` (needs the Shader Converter: in one list, a depth clear, a `tex_fill` dispatch that writes x / 255 through an `R32_FLOAT` unordered view of a `D32_FLOAT` texture, then a full-screen draw at depth 0.02 tested `LessEqual`; it passes at columns 6 and up, and on main it passes nowhere), `texture_tests::an_unordered_view_of_a_depth_texture_writes_a_colour_twin`, and `texture_tests::a_depth_twin_and_its_depth_plane_hold_the_same_texels` (DXGI 118 and a 16-bit depth texture: what the twin holds goes into the depth plane and back bit for bit).

## Command buffers of at most N passes

macOS stops a command buffer that runs too long on the GPU (`kIOGPUCommandBufferCallbackErrorTimeout`). With the ray-traced passes running, a world submission of 72 to 80 passes ran 6 to 21 s on an M4 Pro and failed so again and again (13 time-outs in 600 s of one run), although none of its passes alone took more than 1.4 s when each was timed in a command buffer of its own. With `VICTORY_PASSES_PER_BUFFER=<n>`, `submit_passes` (`victory-metal`, `gfx.rs`) commits a submission's passes in command buffers of at most `n` passes. The default is 0, the whole submission in one command buffer as before: the split has only run on that one Mac. 1 is the safest value: with 8, three runs of 490 to 800 s had no time-out, but a later run with more of the world's passes running had one piece of 8 take 6.3 s and time out (11 time-outs in 339 s), while one pass per command buffer had no GPU error in 337 s. A slower GPU, or a heavier pass, may need fewer passes a piece than a faster one; the cost of 1 is more command buffers.

The earlier pieces are committed as they fill: each gets the submission's waits again (values already reached, since the host keeps unsatisfied waits on the CPU) and the heaps' residency sets again (`Metal::next_piece`): a residency set keeps its allocations resident only for the command buffers it is given to. A first version that attached them to the first piece alone faulted the GPU (`kIOGPUCommandBufferCallbackErrorPageFault`) in the world's later passes, the tiled cascade shadows and the final gather, 90 to 135 s into every run; it did not with every submission waited for on the CPU, and two runs of 307 and 339 s with the sets attached per piece had no fault; encoders stay in order across pieces through the order fence where it is in play, and through Metal's tracking otherwise.

What a submission owes if the GPU fails it (`Owed`: its bottom-of-pipe value writes, its fence signals, the queue's order event) is split among its pieces. Each piece owes the value writes of its own passes and ends by raising the submission's piece event to its number; the next piece waits for that value. The last piece owes the fence signals and the order event too. A piece the GPU fails pays its own share on the CPU, once (the writes, then the event), so the next piece still runs, the later pieces' writes and signals come from the GPU, and nothing is paid twice. Each piece is in flight on its own (`recover_lost` pays one Metal never reports on, which also lets the next piece go). Guess: a failed piece does not raise the piece event itself; if Metal did run that signal, the next piece could start before the CPU has written the failed piece's values. Tests: `owed_tests::a_long_submission_is_cut_into_command_buffers_of_at_most_n_passes`, `owed_tests::a_failed_earlier_piece_pays_its_own_writes_and_the_later_pieces_still_run` (the test drops the first piece's command buffer, as the GPU would fail it: no real GPU failure is made), `heap_set_tests::the_next_piece_of_a_split_submission_attaches_the_heaps_again`.

## Zero-count dispatches, draws and buffer blits

D3D12 treats zero-sized dispatches (`Dispatch`, `DispatchX` with thread counts), draws with zero
vertices/indices/instances/mesh groups, zero-width/height viewports, and zero-length buffer copies
or fills as no-ops, whereas Metal's validation layer asserts on `dispatchThreadgroups` with a zero
grid dimension, `fillBuffer`/`copyFromBuffer` with a zero byte length, and `drawPrimitives`/
`drawIndexedPrimitives` with `instanceCount == 0`. `NativeList` now skips recording empty direct
commands (after checking the bound pipeline), and `victory-metal` skips encoding zero-sized direct
dispatches, blits, draws and non-positive viewports (tests: `victory-metal`
`zero_sized_dispatch_and_blit_do_not_fail_validation` and `zero_count_draws_do_not_fail_validation`,
`victory-gpu` `native::tests::zero_count_commands_are_not_recorded_and_still_check_pipeline`).

## Rectangle lists of described pipelines

A rectangle-list draw (topology 17) of a described pipeline (not guessed: every pipeline with `VICTORY_STREAM_PIPELINES=1`, whose vertex shader is the title's own stream container, its inputs declared by the title's input layout, or none but the vertex id) draws the whole rectangle, as the guessed path does. Before, it warned "a rectangle-list draw of a described pipeline, drawn without its fourth corner" and drew the three vertices as one triangle, so each full-screen pass of the title (loading art, composite, tone map, blur, lighting) covered half its target.

The console completes a rectangle after the vertex shader: the fourth corner's position and outputs are those of the parallelogram of the three corners' outputs. The guessed path completes the fetched attributes instead (right for affine shaders only), which a shader that makes its corners from the vertex id cannot use. So a described vertex shader translated with `Options::rect_list` (`victory-shader` `lower::RectOut`) runs its body three times, in a loop over the corners, inside one invocation of the host's strip vertex:

* Corner c reads the vertex id `3 * rectangle + c` (rectangle counted from 0 in the draw, see "Vertex and instance ids" below) and attribute elements of its own: each title element is declared again for corners 1 and 2 (index `c << 28 | index`), and the host gives corner c's element at `c` vertices on, every stream stepped per instance by three vertices (`Graphics::for_rect`). The instance id reads 0 (title instancing is not drawn).
* The rectangle's index comes from a stream of the host's: the translation declares the input `RECTINDEX` (uint, `victory_shader::emit::RECT_INDEX`), which the host binds at slot 24 (`list::RECT_INDEX_SLOT`, Metal's last vertex buffer), a buffer whose word n is n (1,048,576 of them), stepped per instance. Metal steps a per-instance stream from the base instance (`first / 3` in `NativeList::draw_rects`), so a direct draw binds the buffer `first / 3` rectangles back (address `list::RECT_INDEX - back`, `list::rect_index_back`; the buffer holds `n - 2^20` at word n, for 2^21 words, and is bound from word `2^20 - back`): the index is 0 for the draw's first rectangle and then one an instance. With `VICTORY_VERTEX_ID_BASE=0` the buffer is bound with no shift (the old behaviour: the index starts at `first / 3`, so the ids start at the draw's first vertex). Now that the ids start at 0, the index is the converter's own `SV_InstanceID`, and the host's stream is no longer needed for direct draws; it is kept for now.
* The exports go to a thread-private array (`Module::private_global`) instead of the outputs. After the third corner the strip vertex's corner is exported: strip order p, r, the fourth, q, with r the right angle picked from the exported position (xy / w) as `vertex_fetch` picks it from the fetched position (opposite the longest side, else corner 1), the fourth `p + q - r` for float components (exactly the value when two corners share it) and q for integer ones.

The host makes these pipelines at the draw (`glue::described_rects`): the vertex shader's rect translation (`Shader::native_rect`, cached on disk like the others), the pixel shader's usual one, the described state with the title's formats (or the bound targets for a console state), cached per title pipeline, targets and bound strides (`Title::rect_pipes`). Past the frame's budget the translation is put off to a worker and the draw dropped, as for guessed pipelines. The integer render-target mask is the backend's, from the formats, as for every render pipeline. Draws of other topologies of the same pipeline are unchanged (its plain pipeline, its vertices as they are).

Covered: direct draws (`draw_rects`), and indirect ones (the records rewritten on the GPU as for guessed pipelines, "Indirect rectangle lists" under `ExecuteIndirect`, with the host's rectangle indices bound too). Direct indexed rectangle lists are dropped, as for guessed pipelines. shortcuts: a draw whose first vertex is no multiple of 3 starts at the multiple below (as its vertex streams do); a non-indexed indirect record's corners read ids from its first vertex, not from 0 (its first rectangle, the base instance of the rewritten record, is on the GPU, and the rectangle indices are bound on the CPU); an indexed indirect record's corners read the vertex ids of their place in the gathered order (`3 * rectangle + c`), not the index values; a title element stepped per instance is read per corner like the others; a title stream at slot 24 is not read in such a draw. A pipeline the host did not make from the title's stages (one a test installed) has no container to translate again and still draws the three vertices as a triangle, warning "a rectangle-list draw of a pipeline without the title's stages, drawn as one triangle".


Tests (`victory-gpu`, Metal): `described_rect_tests::a_described_rectangle_list_with_vertex_buffers_draws_the_whole_rectangle`, `a_described_rectangle_list_by_vertex_id_draws_the_whole_rectangle`, `an_indirect_described_rectangle_list_draws_the_whole_rectangle` (every pixel of the rectangle, the varying at the fourth corner, the plain translation's triangle for contrast), `the_draws_of_a_described_pipeline_by_topology` (what the list records for a stream pipeline by topology); `texture_tests::described_rectangle_list_draw_uses_supplied_triangles` (a test pipeline without stages). `victory-shader`: `emit::rect::stream_tests`. Stream containers for tests: `victory_shader::emit::graphics::stream_vertex_container`.

### Vertex and instance ids

What the console's vertex code reads, and what it gets here (draw forms: direct, indexed, instanced, indirect):

* D3D: `SV_VertexID` starts at 0 for `Draw*` whatever `StartVertexLocation`, and is the index value (without `BaseVertexLocation`) for `DrawIndexed*`; `SV_InstanceID` starts at 0 for the first instance, whatever `StartInstanceLocation` (D3D11.3 functional spec, 8.16 VertexID and 8.18 InstanceID; D3D12 keeps them).
* The console's GFX10 code agrees: v0 is the vertex id and v3 the instance id without the bases. Its fetch adds the base vertex itself: in the guessed corpus (`corpus/run1`, 8,843 vertex containers) 412 vertex programs first add s2 (the base vertex) to v0 and read the sum only as the index of their vertex fetches (`idxen` buffer loads); in the stream corpus (`run2-stream`, 1,164) no program adds an SGPR to v0, and where the instance id gets an SGPR added, the SGPR is the title's own (a root constant, or a value made from a constant buffer). So a translated shader must read D3D's values in v0 and v3.
* The converter gives exactly those: its `SV_VertexID` and `SV_InstanceID` take the bases off with the draw arguments at buffer 4 (`IRRuntimeDrawParams`: `startVertexLocation` or `baseVertexLocation`, `startInstanceLocation`; `metal_irconverter_runtime.h`, `IRRuntimeDrawArgument`, `IRRuntimeDrawIndexedArgument`, and `IRRuntimeDrawPrimitives`, which `setVertexBytes` them at `kIRArgumentBufferDrawArgumentsBindPoint` = 4 and the index type at 5). The host already binds them as the runtime does (`victory-metal` `gfx.rs`: `set_draw_bytes` for direct draws, the record itself at 4 for indirect ones, as the runtime's indirect `IRRuntimeDrawPrimitives` does). Attributes fetched through stage-in are read by Metal from the first vertex, base vertex and base instance, so the base vertex and instance the guessed path's s2 and s3 read as 0 are right there.
* So plain draws needed no change. The one place that gave other ids was the rectangle-list path of described pipelines, whose corners read `3 * rectangle + c` with the rectangle counted from the draw's first one: a direct draw from vertex 3 gave ids 3 to 5 where the console gives 0 to 2. It now counts from 0 (above, `VICTORY_VERTEX_ID_BASE`, default on, `0` restores the old ids). The earlier note that the converter's vertex id "leaves out the first vertex" as a defect was wrong: that is the console's value.
* Left as they were: a non-indexed indirect rectangle list's corners still count from its first vertex (shortcut above); an indexed indirect one's corners read their place in the gathered order, not the index values; mesh pipelines have no vertex ids.

Tests (`victory-gpu`, Metal, `vertex_id_tests`): `a_draw_from_a_later_first_vertex_reads_vertex_ids_from_0`, `an_indexed_draw_with_a_base_vertex_reads_the_index_values`, `an_instanced_draw_from_a_later_first_instance_reads_instance_ids_from_0`, `indirect_draws_read_the_same_vertex_and_instance_ids` (a stream vertex shader that draws its triangle only for the ids it expects; they pin the converter's behaviour and do not depend on the switch). `described_rect_tests::a_described_rectangle_list_by_vertex_id_draws_the_whole_rectangle` draws ids 0 to 2 from vertex 3 and fails with `VICTORY_VERTEX_ID_BASE=0`.

## Texture copies on the native Metal host

`CopyResource` between textures and `CopyTextureRegion` (subresource-to-subresource, buffer
footprint-to-subresource, and subresource-to-buffer footprint) now record `BlitOp::CopyTexture`,
`BlitOp::CopyBufferToTexture`, and `BlitOp::CopyTextureToBuffer` on `Pass::Blit` and encode them
into `MTLBlitCommandEncoder` in order with adjacent GPU work (format casting via
`newTextureViewWithPixelFormat` where formats differ within a castable family; depth/stencil and
`B4G4R4A4_UNORM` buffer transfers still fall back to `dropped_op` rather than tripping Metal
validation). Previously all texture copy calls incremented `texture_copies` (`DROPPED_KINDS[3]`)
and left destination textures empty (tests: `victory-metal`
`texture_blit_ops_copy_between_textures_and_buffers` and `victory-gpu`
`native::texture_tests::copy_resource_and_copy_texture_region_run_on_the_gpu`).

What the world needs on top of that (`fix/texture-copies-port`):

* **Formats no view joins** but D3D12 copies between go through a scratch buffer of the host's
  own, texture to buffer to texture: plain texels against compressed blocks of the same byte size
  (one texel a 4x4 block; the world copies `R32G32B32A32_UINT` into BC3 and `R32G32_UINT` into
  BC1, a GPU encoder's output), and a depth plane against a plain 4-byte format
  (`victory_metal::gfx::direct_copy` decides; the region given is in source texels, the
  destination's is scaled). The checks sit in `glue::copy_formats` and `glue::dest_size` too, so a
  copy the host cannot do is refused at record time and counted, not skipped silently by the
  encoder.
* **Depth and stencil to and from buffer rows.** A `D32FloatS8` texture moves its 4-byte depth
  plane (`MTLBlitOptionDepthFromDepthStencil`); `D32Float` and `D16Unorm` copy as they are. A
  footprint naming both planes in one element (`D32_FLOAT_S8X24`) is still refused; the rows of
  a depth plane come as `R32_TYPELESS` and the like. Rows and texture must have texels of one
  size (`glue::rows_match`).
* **`ResolveSubresource`.** Host textures have one sample, so a resolve copies what both
  subresources hold (the console clips a larger source to the destination, as the D3D12 host
  does).
* **The destination is the GPU's** (`Title::gpu_written`), as a render target's is: the CPU-side
  sync (`sync_keys`, fed by the scanner and the hot and blank probes) never fills it from title
  memory again, which holds none of what the copy wrote. A sampled texture not uploaded yet still
  takes its first upload at that submission, before the copy runs, so a region copy keeps the
  rest. Guess, marked in `textures.rs`: a title does not refill a copy's destination from the CPU
  later; if one does, that write is not seen.
* **Counters.** "native draws so far" has `copies_recorded` next to `texture_copies` (refused);
  with `VICTORY_TRACE_TARGETS=1` the frame line has `copies=` (since the last present) and each
  kind is logged once ("a texture copy (first of its kind)"). A refused copy warns once per
  operation and pair of title formats ("a texture copy refused (first of this kind)").

Tests (`victory-gpu`, `native::texture_tests`, each failing before): `copy_resource_copies_a_texture_on_the_gpu`
(and its destination keeps the copy when its title memory changes),
`copy_texture_region_moves_plain_texels_into_compressed_blocks`,
`resolve_subresource_copies_what_both_hold`, `depth_stencil_rows_go_in_and_out_as_the_depth_plane`.

## Descriptor-heap 64-bit offsets, carries, joins, and SALU-shifted waterfall loops

Programs that index a 32-bit `Table`, `ResourceHeap`, or `SamplerHeap` root parameter with an
unmasked 32-bit index or across control-flow branches form a 64-bit SMEM or global-load address
whose high dword carries the upper bits of the shifted/sign-extended 32-bit byte offset (`s_lshr_b32`,
`s_bfe_u32`, `s_ashr_i32`, `s_lshl_b64` / `v_lshlrev_b64` high dword, `v_add_co_ci_u32`, `v_mad_u64_u32`),
masks the 64-bit pair (`s_and_b64`, 40/48-bit `s_bfe_u32` / `v_bfe_u32`), or joins `0` and
`s_addc_u32` across phis and selects (`#182`). `Tracer::high_half_with`, `Tracer::sum_seen`, and
`infer_roots` now trace those high halves when they share their 32-bit offset source with the low
half (while still rejecting unrelated 64-bit pointer high SGPRs), follow heap low halves across
phis whose taken edges address the same heap parameter, and recognize waterfall loops whose
`v_readfirstlane_b32` index is shifted in SALU inside the loop (`Tracer::first_lane_in_offset`).
Tests: `victory-shader` `resource::tests::heap_addresses_with_shifted_offsets_carries_and_joins_trace_cleanly`
and `emit::gfx_refusal_tests::guessed_wave64_pixel_salu_shifted_heap_waterfall_translates`.
Integer render targets never blend (Metal refuses a pipeline that blends one), whatever the state says. B5G5R5A1_UNORM (86, a 1024x4096 render target) and B4G4R4A4_UNORM (115, a 2560x1440 render target) map to Metal's packed formats. A GPU test (`victory-metal` `packed_16_bit_channel_order`) pins their bit order. `BGR5A1Unorm` matches DXGI: blue in bits 0-4, green in 5-9, red in 10-14, alpha in bit 15. `ABGR4Unorm` holds alpha in bits 0-3, blue in 4-7, green in 8-11 and red in 12-15, where DXGI has blue, green, red, alpha from the low nibble up. So title bytes of format 115 are rotated left by 4 bits as they are uploaded (`textures::to_host`). The host's own render writes and samples agree with each other, and host textures never go back to title memory, so only uploads need the conversion. Before the story loads, no draw or dispatch binds any of these textures (the targets traced are formats 28, 29 and 19), so which shaders write and read them is still to be seen. With the mapping, the presented images up to the loading screen look the same.

### Scaled byte vertex fetches

The shared shader translator supports GFX10 `8`, `8_8`, and `8_8_8_8` USCALED/SSCALED
vertex fetches, including partial channel loads. The existing unsigned/signed integer
stage-in formats supply zero/sign-extended values, which the shader converts to float
before rectangle reconstruction. Scaling here is numeric conversion, not normalization:
unsigned 255 becomes 255.0 and signed byte 0x80 becomes -128.0. The GFX10 encodings were
checked with LLVM's `gfx1030` assembler; the conversion also follows the existing
`Numeric::Uscaled`/`Sscaled` buffer decoding in `emit/lower.rs`.

Synthetic tests cover translation in wave32/wave64 and rectangle modes, all 256 byte
values in every loaded channel through Metal readback, preserved registers after partial
loads, and reconstructed rectangles compared with explicit floating-point quads. 16-bit
and packed scaled formats remain unsupported by vertex fetches. No game shaders were
used, so this does not establish which of issue #4's reported title shaders now translate.
## Output stores follow their values (#181)

The export lowering (`Lower::export`) makes every channel's value first and then emits the
`storeOutput`, `storeVertexOutput` or `storePrimitiveOutput` calls of the export back to back. It
used to store each channel as soon as its value was made, so a float cast or a 16-bit conversion
of the next channel sat between two stores of one output. Apple's Metal Shader Converter gathers
the component stores of one output into a vector at the first of them, and the library it wrote
then used that later value before its definition: `metal-as` refuses such a module ("Instruction
does not dominate all uses"), and Metal's compiler failed on mesh programs whose outputs a pixel
stage reads. Only the order of instructions inside the export's block changes, so the DXIL of
most programs with exports differs byte for byte from before while what they compute does not.
Tests: `emit::export_tests` (the order, for pixel, vertex and mesh programs) and
`native::mesh_tests::a_converted_mesh_program_with_run_time_parameters_is_valid_ir` (a converted
mesh program listed with `metal-objdump` and assembled again with `metal-as`; skipped without the
converter or the Metal toolchain).

## Frame capture (`VICTORY_CAPTURE_FRAME`)

One title frame written down, to run again without the title (the replay is the next step: `victory replay`, not written yet). Code: `crates/victory-gpu/src/native/capture/`, after 64bitmango's replay recorder for the Wine route (VIctory-macOS, `crates/victory-gpu/src/replay`, `docs/replay.md`). Off unless the variable is set; then `Title::new` makes a recorder, shader containers are kept after their translation (`pipeline::Shader::native`, a few hundred MB for a whole run), every execution carries one more fence signal, and every present one more held item. Off, the cost is one `RefCell` check per execution and per present.

`VICTORY_CAPTURE_FRAME=<dir>[,<trigger>][,all]`, `<dir>` outside the repo (a capture is game data):

| trigger | captures |
|---|---|
| `w<n>` (default `w20`) | the first frame after `n` frames that ran world work (a mesh dispatch or an `ExecuteIndirect` record), so that the world's pipelines are made by then |
| `f<n>` | the frame that starts at the `n`th present |
| `<s>s` | the first frame that starts `s` seconds after the host started |
| file `<dir>/go` | the next frame, whatever the trigger (looked for every 16 presents, deleted when seen) |

`all` reads every page of every pool instead of those `mincore` reports resident (a check of the residency rule). A frame is what the GPU is given between two presents, in the GPU's order: a present puts a mark on its queue's held FIFO (`QueuedAction::Mark`), and the capture starts or ends when the mark runs. One capture per process, into `<dir>/capture-<present>`:

- `frame.bin` (`capture::rec::FrameFile`): the events in order. First the state the frame starts from (pools, title mappings, shader-visible heaps, the descriptor views their records name, registered resources, title textures with host textures and what they were made from: the resource description words and memory address, or the placed view's), then every `NativeHost::execute` (title queue, each list's commands with all their arguments, fences signalled), every `ExecuteCommandLists` and present, and before the execution that first meets them, the registries' changes. Host objects are named by what the title made them from: textures by title key (and render-target view), heaps by their first descriptor's address, pipelines by an index into a table of title pipeline (address, origin, stages with container hashes, graphics state, `capture/graphics.rs`) and variant (plain, console for these target formats, thread counts, a guessed pipeline's key), so that a replay makes them again with its own translator. Then the `ExecuteIndirect` records and count words the commands read, with their bytes at the frame's end.
- `bulk.bin`: records of bytes, deflated (`miniz_oxide`, level 1) on the scanning threads. Title memory by pool and offset, 16 KiB pages: at the start every resident page that is not zero; before each execution the pages that changed while the GPU was idle (the CPU's writes); after it the pages that changed while it ran (its GPU writes, and what other title threads wrote meanwhile); at the end what changed since. Shader containers by BLAKE3. The GPU's textures (render, depth and unordered-access targets, textures a GPU copy wrote), every mip and slice, read back at the start (inputs carried over from earlier frames) and at the end (the baseline). Descriptor bytes and texture memory outside every pool.
- `manifest.txt`: `key = value` lines (commit, translator hash, switches, counts and sizes, file hashes); `complete = true` is the last line once both files are written.

Why all of memory: what a frame's shaders reach cannot be bounded. Translated shaders that find memory through the page table (`Binding::memory`) load and store any mapped pool page at addresses they read from memory, and heap views are bindless. So every resident page is kept once, and after that only pages whose digest (`native::digest`, 128 bits) changed. Pages are kept by pool offset, so pages the title maps at several addresses stay aliases.

How it holds the frame: everything runs on the thread that holds the host's lock (`glue::TITLE`), where the work goes to the GPU, except the file writes (a `frame-capture-writer` thread). Each execution of the frame runs alone: a scan with the GPU idle, the execution, a wait for its own fence, a scan again. The GPU never waits on the lock (title fence waits stay on the CPU), Metal's completion handlers do not take it, and the scans hold only the pool table's lifetime lock (`PoolTable::pools_held`, which `pool_released` waits for) without calling `PoolTable::read`, which takes it again. Every wait for the GPU has a 60 s deadline (`gpu_timeouts` in the manifest). The title stands still meanwhile; run with `VICTORY_NO_HANG_WATCHDOG=1`.

Limits: depth with stencil (`D32FloatS8`) is not read back (`textures_not_read`; Metal's plain read cannot give two planes). A sampled texture's host contents are not kept: they are made from title memory again, so one whose last upload lagged its memory in the run differs. What other title threads write while an execution runs is kept with that execution's GPU writes, not with the CPU's. Tests: `cargo test -p victory-gpu capture` (the layout of every command, event, view and graphics state read back as written; a page scan; a synthetic frame through a `Title` on Metal, read back whole).

### Replaying a capture (`victory replay`)

`victory replay <capture dir> [--out <dir>] [--times n] [--apply-post]` runs a capture again without the title, with the build's own translator and host (`native/capture/replay.rs`); `victory replay <baseline result.tsv> --compare <new result.tsv>` lists the targets whose hash changed; `tools/macos/replay.sh <worktree> [capture] [baseline]` builds a checkout on the M5 Pro and replays there (arm64). The switches the capture ran with (the manifest's `switches`) are set again unless the replay's environment sets them. Steps: title memory again at the title's addresses (each pool a `PagePool`, the starting mappings mapped over reservations made before anything else of the process's; a range the process cannot have, its own image or an arm64 process's 4 GiB `__PAGEZERO`, is known to the pool table only, which is enough for the GPU and the host's pool reads; a heap there is made over its pool's own mapping instead, `heap_moved` in `result.tsv`); the base pages; views (`descriptor::restore_view`), registered resources, title textures from their description words (`resource::placed_info`; texture objects' descriptions are served from the capture, `capture::replayed_descs`, as there are no objects), heaps; the GPU's textures as the frame found them; the frame's pipelines from the captured containers (`pipeline::rebuild` and `glue::make_pipe`, asked for all without waiting so Metal compiles them side by side, then until none is put off); then the events in order: each execution after putting back what the CPU wrote before it, mirroring the heap records that changed, texture sync at each `ExecuteCommandLists`, each execution waited for. Output: a PNG per GPU texture (and `.capture.png` of the baseline where they differ), `index.html` (a contact sheet) and `result.tsv`: `target` (key, format, size, hash, lit share, max, equal to the capture's end readback, share of texels that differ, `presented`), `pipeline` (made or refused, why), `dropped` (commands the replay could not make, by why), `host` counters, `records` (indirect records equal to the capture's end and zero), `time`. Exit status 3 on a GPU error.

Since then a capture also holds, for each execution of the frame, a digest of every GPU texture and depth twin as that execution left it (`Event::Digests`; `digest_seconds` in the manifest), the stencil plane of depth-and-stencil targets (`S8Plane` records), the depth twins' contents and which side is newer (`REC_TWIN`), which textures were made as views of a GPU-written one (`Event::Aliases`), and the unordered-access clears. The replay makes those aliases and twins as recorded, makes only the textures a view or a command of the frame names (and the GPU's), compares its textures with the capture's after each execution (`textures_after` rows) and names the first execution that leaves the capture and its textures (`first_divergence`). `replay.sh` builds on the Pro and replays on this Mac under `rosetta.lock` then `replay.lock`. The synthetic frame test replays its own capture in a process of its own (a replay sets process-wide state: the view table, the captured resource descriptions).
