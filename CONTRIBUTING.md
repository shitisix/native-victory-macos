# Contributing

The goal: the Xbox Series build (1.0.2.1) of a 2026 open-world title running natively on an Apple Silicon Mac, from a
copy the player owns. This file says how changes are made and what evidence a change needs.

## The one rule

**Nothing from the game is ever committed, posted or attached.** That covers executables, DLLs, shaders, textures, audio,
keys, dumps, captures, snapshots, lifted code, disassembly, and screenshots of game content. The same goes for
Microsoft or Apple SDK files. Captures, snapshots and dumps stay on your disk, outside the repository.
`scripts/guard.sh` and `cargo xtask policy` enforce this; CI runs both. If either blocks your commit, fix the commit.
Do not weaken the check.

## Issues

- Search first: open issues and [docs/ROADMAP.md](docs/ROADMAP.md). Add your numbers to an existing issue instead of
  opening a duplicate.
- One problem per issue. Use a form (visual defect, crash, measurement, idea); blank issues are off.
- Give the commit (`git rev-parse --short HEAD`), every `VICTORY_*` switch set, the console profile, and the Mac
  (chip, memory, macOS). `scripts/report.sh <victory.log> [--profile <dir>]` prints all of that plus the stats,
  refused shaders and crash offset, with paths, names and dumps dropped. Paste its output, not the log.
- Evidence is numbers and log lines: frame times, refused shader hashes and counts, oracle verdicts, crash address.
  No screenshots or recordings of game content, no game files, no shader code from the game.
- Say what you measured and what you only suspect. A hypothesis is welcome when it is marked as one.
- Priority labels (`P0 - critical` to `P3 - low`) are set by maintainers: P0 blocks publishing (picture, shaders),
  P1 is stability and visible defects, P2 comes after publishing (speed, Series S), P3 is nice to have.

## Set up

Follow the build steps in [README.md](README.md#build-and-run). Then check that the tests pass before you change
anything:

```bash
cargo test --locked -p victory-gfx10-interp -p victory-shader -p victory-hle -p victory-platform -p victory-formats -p victory-loader -p xtask
```

The tests for `victory-gpu` and `victory-metal` need a real Metal device and are not run in CI.

## One change per pull request

- One pull request is one change, one feature area, one reason. A speed switch, a shader fix and a doc rewrite are
  three pull requests.
- A fix comes with a unit test that fails without the fix, where it can be tested without the game.
- Commit messages say what, why and how it was tested, with numbers (see Evidence below).

## Pull request limits

- Link the issue it addresses (`Fixes #12` or `Part of #12`). A change with no issue gets one first.
- At most about 400 changed lines, tests and docs excluded. Larger changes: open an issue with a design note first and
  split the work into pull requests that each build and pass on their own.
- One topic. Formatting, renames and moves go in their own pull request, never mixed with behaviour changes.
- Open it as a draft while work is in progress; mark it ready only when the checklist below is done.
- CI never runs by itself: a maintainer starts it by adding the `ci-approved` label (again after new commits) or by
  hand. CI must be green before merge. One maintainer review is required; answer review comments with commits, do not force-push after
  review starts.
- Merges are squash merges; the pull request title becomes the commit title, so write it as one: what changes, in the
  imperative, under 72 characters.
- A pull request with no activity for 30 days is closed; reopen it any time.

## Switches: default off

- Anything that changes behaviour in a way that is not proven is behind a `VICTORY_*` environment variable, **default
  off**. It is documented in [docs/native-host.md](docs/native-host.md) with its default and what it was measured to do.
- Diagnostics are off by default and cost nothing when off.
- A switch is promoted to default on in a separate pull request, with the evidence below for the default configuration.
- A new switch is tested together with the other switches that are on (all on, reaches the world) before it is
  measured alone. A lock removed in one place moves the wait to the next one.

## Design note

For anything that touches locks, shared state, memory or thread ordering, the pull request has a short design note
before any game run:

1. the code paths touched and the locks or shared state they use;
2. the ordering (which lock before which), and why there is no cycle;
3. why it works, and what milliseconds are expected and from where;
4. checked against the code, not from memory.

The standard-library `RwLock` queues readers behind a waiting writer: nested read locks deadlock as soon as a writer
queues (this happened with `VICTORY_DESC_ONCE` and `VICTORY_ENCODE_OFF_TITLE`). Say which locks are held when you take
another one.

## Evidence rules

Every claim in a pull request or commit message has: **the number, the configuration, and where it was measured**
(game, replay, or unmeasured). "Fixed" without a number is not accepted.

- **What** changed, **why** (the profile, the log line, the oracle result that pointed at it), **how tested**.
- Say what was *not* tested.
- Quote counts, hashes and refusal messages, never log excerpts, and never game data.
- A negative result is a result. Say "no gain" with the numbers.

## Measuring rules

- **Profile first.** A speed change starts from a frame profile (`VICTORY_PROFILE=1`) that names the bottleneck, and ends
  with the same profile showing the bound moved. Target the bottleneck the profile names.
- **Host-only changes** are measured on a replay (`--bench N`, about 2 % spread), with `--compare` showing the outputs are
  unchanged.
- **In game:** the same session, a fixed window of the run (for example w60 to w150), the median and the cost per 1,000
  list commands side by side, frames with pipeline compiles or CPU texture loads dropped, and **at least 3 runs per arm**
  when the expected gain is under 15 %. Runs alternate between arms.
- **Do a warm-up run first.** A new binary has a new shader cache key; the first run compiles and is not comparable.
- **The same configuration varies by about 25 % between sessions.** Never compare numbers from different binaries,
  scenes or sessions.
- **Crash rates need runs.** State the runs (for example 1 of 4) and do not call a result significant that is not.
- **One question per run.** Use the shortest run that answers it and turn off logging except the counters needed.

## Shader and ISA changes

The interpreter (`victory-gfx10-interp`) and the translator (`victory-shader`) must agree with the console's RDNA2
semantics. A translator change cites the ISA rule it follows and is checked by a unit test with a CPU model, by the
oracle on real inputs, or both. Guesses about undocumented console behaviour are marked as guesses in the code and in
docs/native-host.md.

## Scripts

Scripts must run on macOS's `/bin/bash` 3.2: no `declare -A`, no `mapfile`, no `${var,,}`. Never wait with `pgrep -f
<pattern>` when the waiting command line itself contains `<pattern>` (it matches itself and loops forever); wait on a
marker file or a PID. Do not hardcode personal paths or host names: use environment variables such as `NV_WORK`.

## Pull request checklist

The template asks for What, Why, How tested, and Risks and switch. Before you open it:

- [ ] one change, with a test where it is testable without the game
- [ ] new behaviour behind a `VICTORY_*` switch, default off, documented
- [ ] numbers, configuration and where they were measured
- [ ] `scripts/guard.sh --range origin/main..HEAD` is clean
- [ ] no game data of any kind

By contributing, you agree to license your work under the GPL-3.0.

## Be kind

Be patient with newcomers, assume good faith, and keep discussion about the code.
