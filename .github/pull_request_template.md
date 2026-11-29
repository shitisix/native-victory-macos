Fixes #

<!-- Link the issue (Fixes #n or Part of #n). About 400 changed lines at most, tests and docs excluded: see CONTRIBUTING.md. -->

## What

<!-- One change per pull request. What changes, in a sentence or two. -->

## Why

<!-- The profile line, log line, oracle result or bug that pointed here. -->

## How tested

<!-- Numbers, configuration, and where measured (game, replay, unmeasured). Say what was NOT tested.
     Speed: same session, >= 3 runs per arm when the gain is under 15 %, warm-up run first. -->

- [ ] unit tests (command and result)
- [ ] replay or oracle (command, targets changed)
- [ ] in game (config, window, runs per arm, median)

## Risks & switch

<!-- New behaviour is behind a VICTORY_* switch, default off. Name it. Locks, memory or thread ordering touched?
     Link the design note. -->

- Switch: `VICTORY_...` (default off)
- [ ] `scripts/guard.sh --range origin/main..HEAD` is clean
- [ ] no game data of any kind (binaries, captures, snapshots, lifted code, strings, images, audio)
- [ ] documented in docs/native-host.md
