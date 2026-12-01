# Working on Native VIctory for macOS (for AI coding agents)

A native macOS port of VIctory, the Xbox Series emulator. The target is the Xbox Series build (1.0.2.1) of a 2026
open-world title. Its x86-64 code runs in our own process (under Rosetta, or recompiled to arm64). Its Windows and Xbox
system calls are reimplemented in Rust (`crates/victory-hle`). Its Direct3D 12 work and GFX10 shaders go to Metal.
`CLAUDE.md` imports this file. Human contributors: read [CONTRIBUTING.md](CONTRIBUTING.md).

## Hard rules

1. **Nothing from the game goes in the repo or anywhere outside the owner's machines:** no executables, lifted code,
   captures, snapshots, strings, images, audio, shaders or disassembly. Never send game bytes to an external service.
2. **No SDK material.** No files, text, tables or constants copied from Microsoft's or Apple's SDKs or documentation
   that are not public. Private reference material stays outside every repository; code stays our own work.
3. **No personal data:** no names, email addresses, absolute paths of a person's machine, host names, IP addresses or
   tokens in code, scripts, docs, commits or issues. Use `NV_WORK` and similar variables.
4. **Nothing irreversible or outward without the owner's go-ahead:** no push, pull request, post, history rewrite or
   deletion. Move files you do not need into a discard folder instead of deleting them.
5. **`scripts/guard.sh` must pass** on every commit you make: `scripts/guard.sh --range origin/main..HEAD`.
6. New behaviour is behind a `VICTORY_*` switch, **default off**, documented in `docs/native-host.md`.
7. Commits: one change each, in English, saying what, why and how tested, with numbers. Follow the owner's instruction
   on trailers; this repository's history carries a `Co-Authored-By` trailer for agent-made commits.

## How we work (learned the hard way)

- **Native Apple port first.** For every problem, write the Apple-native design first: unified memory, Metal bindless, MetalFX, hardware RT, QoS/P-cores, `MTLSharedEvent`, `AUSpatialMixer`. Emulating the console faithfully is the fallback.
- **Build for easy optimisation.** A change is done only when it ships with:
  - its own counters;
  - an environment switch for A/B;
  - a replay or bench path;
  - per-object ownership (no new global lock);
  - a visible cost per frame stage.
- **Cheapest check first.** Before building a fix, run the one measurement that can reject the idea: one run with existing counters, an existing log, or a replay.
- **Numbers carry provenance:** build, date, method and number of runs. A number from another build is stale.
  - In game, use at least 5 runs per arm. Run-to-run noise is about 25 %.
  - Every tool is checked against an independent measure before its numbers are trusted.
- **Configuration claims come from what actually runs** (build script, binary), not from source defaults.

## Work order

- **Design before tests.** For a change that touches locks, memory or thread ordering: write the design note
  (paths, locks, order, why it works, expected milliseconds and from where), check it against the real code, and for
  risky changes give an independent reviewer only the diff and the note, not your conclusion. Unit tests first; a game
  run is the last confirmation, not the first.
- **Profile first.** Every speed change starts from `VICTORY_PROFILE=1` and ends with the same profile showing the bound
  moved.
- **Batch.** Collect validated changes into one integration branch, one build, one test session. Smoke-test new
  switches in combination before measuring any.
- **Work-in-progress limit:** at most one speed item, one crash item and one shader item open at a time. Finish with a
  number or a verdict before opening another.
- **Write down every certainty** the moment you learn it: one line, date, source.
- **Hypotheses are hypotheses.** Hold one at a time and prove it with a trace or a dump before changing code.

## Claims

Every result is stated with its number, its configuration and where it was measured: game, replay, or unmeasured. No
"fixed" without a number. Same-session comparisons only; the same configuration varies by about 25 % between sessions.
Replay for host-only changes (`--bench N`, outputs compared); in game, a fixed window, the median next to the cost per
1,000 list commands, at least 3 runs per arm for gains under 15 %. Do a warm-up run after every new binary (new
shader-cache key).

## Running things

- One game run answers one question. Use the shortest run that answers it, logging off except the counters it needs,
  and never read whole logs: grep or summarise to the few numbers.
- Game runs go through the canonical launcher script with the switches that work; serialise runs on a machine with a
  lock; never run two game instances at once, and never kill a process you did not start.
- A run that overlaps another must not share writable state with it (its own data folder and shader cache).
- Series of runs: dry-run first, check within 2 minutes that the first run actually started, stop an arm after 2 runs that
  never reach the world, and always write a done marker. Wait on the marker or a PID, **never on `pgrep -f <pattern>` when
  your own command line contains the pattern**: it matches itself and waits forever.
- Do not poll to say you are still waiting. Queue the run, let its completion notify you once, and do other work.
- Do not read pictures into your context. Compare pictures with tools (pixel difference: max, mean, share over a
  threshold, per region) and report numbers.
- Bulk data (builds, dumps, captures, caches) goes on a data disk, not the system disk. Use `CARGO_TARGET_DIR` per
  branch and share compiled crates with a compiler cache where available.

## How we measure

Order matters, and each step is cheaper than the next:

1. A microbenchmark of just the thing being changed, a few seconds, no game.
2. The smallest change that does it, behind a switch.
3. The replay gate: the captured frame must still match, and the host time must move.
4. Only then a live check: an in-run A/B that flips the switch every 20 seconds or so in one run, or bench rows on a
   fixed scene with scripted input and at least three runs. A single hand-made run, or a replay number, is not an fps
   claim. The method follows BareMetalVI's fixed-scene approach.

One pass instead of many: if one replay, microbenchmark or static check answers the question, do that. Use the live
game only for what only it shows (races, title-side effects), and the fewest runs that decide. Warm shader caches
before the timed run; a build that changes the shader hash starts with a cold cache.

## Issues, pull requests and CI

Follow the `issues-and-prs` skill (`.claude/skills/issues-and-prs/SKILL.md`). In short:

- Evidence leaves the machine only through `scripts/report.sh` (safe summary of a run log); never paste a raw log.
- Search before filing; a result about a known problem is a comment on its issue. The pinned tracking issue lists
  open problems by priority (`P0 - critical` blocks publishing ... `P3 - low`); maintainers set priorities.
- Pull requests: one topic, about 400 changed lines at most, `Fixes #n`, the template filled with numbers, draft until
  the checklist is done, switch default off, guard clean.
- CI never runs by itself: a maintainer starts it with the `ci-approved` label or by hand.

## Scripts

macOS `/bin/bash` is 3.2: no `declare -A`, no `mapfile`. Dry-run a script (echo the commands) once before a series of
runs. Never hardcode paths of a person's machine.

## Build and check

The toolchain is pinned in `rust-toolchain.toml`. Put its own `bin` first on PATH, or Homebrew's rustc breaks the build.

```bash
export PATH="$(rustup run 1.98.1 rustc --print sysroot)/bin:$PATH"
cargo build --release -p victory
cargo test --locked -p victory-gfx10-interp -p victory-shader -p victory-hle -p victory-platform -p victory-formats -p victory-loader -p xtask
cargo run -p xtask -- policy
scripts/guard.sh --range origin/main..HEAD
```

The `victory-gpu` and `victory-metal` tests need a Metal device; run them on the Mac, not in CI.

## Where things are

- Status for users: `docs/KNOWN-ISSUES.md`; priorities: `docs/ROADMAP.md` and the pinned tracking issue; history: `CHANGELOG.md`. Keep all three current when a result changes an issue.

| Area | Code |
|---|---|
| Loader, threads, SEH, TEB | `crates/victory-loader/src/native/` |
| Recompiler and runtime (arm64) | `crates/victory-recomp`, `crates/victory-rt` |
| System calls (HLE) | `crates/victory-hle/src/modules/`, `src/host_posix/` |
| GPU host, pipelines, textures, lists | `crates/victory-gpu/src/native/` |
| Capture, replay, oracle | `crates/victory-gpu/src/native/capture/` |
| Shader translation (GFX10 to DXIL) | `crates/victory-shader/src/emit/` |
| GFX10 reference interpreter | `crates/victory-gfx10-interp` |
| Metal backend | `crates/victory-metal/src/` |
| Profiler and frame timeline | `crates/victory-platform/src/{profile,frame}` |
| Setup, run, replay and bench scripts | `tools/macos/` |

## Lock ordering in the native host

The host has one global lock (TITLE) and several shared maps. Take them in a fixed order and never hold a read lock of
a map while code that can take its write lock runs: `once` before `strides` before `resources`. The standard
`RwLock` queues readers behind a waiting writer, so nested reads deadlock. Describe any new lock in
`docs/native-host.md` before using it.
