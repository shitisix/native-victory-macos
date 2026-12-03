<p align="center"><img src="docs/images/banner.jpg" alt="Native VIctory for macOS banner" width="100%"></p>

<h1 align="center">Native VIctory for macOS</h1>

<p align="center">
A native macOS port of <a href="https://github.com/Marvisak/VIctory">VIctory</a>, the Xbox Series emulator.<br>
The target is the Xbox Series build (1.0.2.1) of a 2026 open-world title. No Wine, no CrossOver, no Game Porting Toolkit:
the title's code runs in our own process and its GPU work goes straight to Metal.
</p>

> [!IMPORTANT]
> **Playable, still slow** (about 13 fps in a window on an M5 Max, Series S profile). No game files are included here, ever. You need your own legally obtained copy.

## Status, 3 December 2026

The title runs in the open world on Apple Silicon, natively, with no Wine and no Rosetta in the path. It is playable
with a controller.

Measured on an M5 Max (128 GB), Series S profile, 1280x720 render upscaled with MetalFX, warm shader cache:

| Scene | Median fps | 10th percentile | How |
| --- | --- | --- | --- |
| Prologue cell, windowed, played with a controller | 13.4 | 10.1 | one 15-minute session |
| Prologue cell, fixed camera | 13.3 | 10.5 | one 60 s run |
| Prologue corridor | 10.5 | 8.9 | one 60 s run |

These are single runs (n=1); the same configuration varies by about 10 % between launches. On 1 December the figure was
4.2 to 4.3 fps (Series X profile, open-world scene), so the two are not the same measurement.

What's new since 1 December:

- The prison cell walls, window frame, bunk and posters now have their textures. They were drawn black because the
  host ran out of texture slots.
- The Series S profile is back and is now the one we measure.
- Learned shader pipelines are kept between sessions, so an area that compiled once does not pause again.

Next milestones: steady 15 fps with no pauses, then memory under 16 GB, then 30 fps.

> [!NOTE]
> From this update on, the techniques behind the speed work stay private for now. There's a lot of noise and
> speculation around these ports, and we'd rather publish measured results than half-finished methods. The
> numbers above are dated and reproducible on our side; methods will be published later.

Known problems, in short (full list in [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md)):

- Memory grows during play (about 2 GB per minute). Long sessions need a lot of RAM; we are fixing it now.
- Pauses of several seconds the first time a new area is entered, while shaders compile.
- Interiors lit only by bounced light are darker than on the console.
- Some faces and skin render dark or speckled, and mouths do not animate in cutscenes.
- TV and phone screens do not show their video yet.

This repository builds on the
[Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) history, which is kept intact, and adds
the work listed in [CHANGELOG.md](CHANGELOG.md): speed switches, a sync fix, a GFX10 interpreter and shader judge, a
frame profiler, capture and replay tools, and the guard that keeps game data out.

> [!NOTE]
> **Published early, on purpose.** The port runs in the world but is slow and the picture still has known defects.
> It is public now so people can help: start with the pinned tracking issue, [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md)
> and [CONTRIBUTING.md](CONTRIBUTING.md).

## Native, and what is not native yet

<p align="center"><img src="docs/images/architecture.svg" alt="Architecture: title code, recompiler, system calls, native host, shader translator, Metal" width="100%"></p>

**Native today:** the title's x86-64 code is recompiled ahead of time to arm64 and runs in our own process (Rosetta
is the fallback, not a requirement). Its system calls are our Rust code, its GPU work goes to Metal through our own
host. No Wine, no CrossOver, no Game Porting Toolkit, no emulator layer between the game and macOS.

**Not native yet:**

- Shaders take a detour: GFX10 code is translated to DXIL, then Apple's Metal Shader Converter turns DXIL into Metal.
  A direct GFX10 to Metal IR path does not exist yet, and a few shaders are still refused.
- A few title functions are not lifted to arm64 yet; reaching one stops the run with a clear trap message.
- The Series X upscaler is not replaced by MetalFX yet, and the Series S profile is being rebuilt.

## What we measured and how we attack each problem

| Problem | What we measured | Where | Next step |
| --- | --- | --- | --- |
| Faces and hair (#1) | Face network shaders match the console on the oracle; waiting for pipelines cuts dropped draws 7,328 to 644, glitches remain | oracle; game, cold cache | A/B the heap-defrag shader fix (`VICTORY_LDS_ORDER_RELAX=1`), then capture a bad frame and map it to shaders |
| Refused shaders (#5) | 4 kinds in game: LDS atomics order (fixed behind a switch), first-lane read across host waves, descriptor read as data, mesh output over 32 KB | game logs | One design note and translator test per kind, oracle verdict before merge |
| Shader correctness (#6) | Compute: 680 strict / 693 interval pass of 773; pixel: 301 of 386 judged pass | oracle, one captured frame | Triage the 33 large pixel mismatches; judge vertex and mesh shaders |
| Audio (#2) | Stutter while loading, voices ahead of the picture | game, by ear | Warm-cache run to separate loading from the audio path; XMA timing |
| Crash at world entry (#4) | No crashes in recent runs with ray tracing off (1 December); with ray tracing on it still crashes | game | Private for now |
| Series S (#3) | Measured profile now: 13.4 fps median in a window, prologue cell (3 December, n=1) | in-game, windowed | More scenes, n>=3 |
| Speed (#7) | Series S: 13.4 fps cell (windowed), 10.5 fps corridor (3 December, n=1); Series X: 4.2 to 4.3 fps open world (1 December) | in-game | Private for now, see the status note above |

## Measured status (older build, 28 to 29 November)

This table predates the descriptor redesign; the current figures are in Status at the top. Every number says where it was measured. "Replay" means a captured frame run without the game; "in game" means a real
run in the world, same session, at least 3 runs per arm.

| Area | State | Evidence |
| --- | --- | --- |
| Boot, menus, story load, world entry | Works on Apple Silicon (M-series, macOS 15 and newer) | native arm64 build reached the world cell in 8 of 8 starts |
| World frame rate, stable configuration | About 2.65 fps (median 377 ms per frame) | in game, `VICTORY_SUBMIT_THREAD=1`, all speed switches off |
| World frame rate, speed switches on | About 3.6 to 3.8 fps (median 262 to 278 ms) | in game, same session as above; -30 % in one session, 1 crash in 4 in the final configuration |
| Descriptor preparation with `VICTORY_DESC_ONCE=1` | -43 % (26.06 to 14.98 ms), host frame -18 % | replay, 3 runs per arm, outputs identical |
| Sync crash fix (wait-all) | 0 of 6 runs crashed to world+60 s, was about 8 of 10 | in game |
| Compute shaders, judged on real inputs | 773 shaders of one frame: strict compare 680 pass, interval compare (transcendentals within 2 ULP) 693 pass | GFX10 oracle, per-channel compare, see [docs/native-host.md](docs/native-host.md) |
| Shader translation, synthetic sweep | 2,734 programs: 1,702 MATCH, 0 confirmed translator bugs, 1 interpreter bug (fixed) | interpreter against translator |
| Pixel shaders, judged on real per-draw inputs | 442 shaders: 423 extracted, 386 judged, 301 pass with the interval rule and a filtered-texel tolerance. The gate rule for pixel shaders is still provisional | oracle, [docs/ps-real-inputs.md](docs/ps-real-inputs.md) |
| Graphics shaders (vertex, mesh) | Not judged by the oracle in this tree | not started |
| Cube maps | Fixed: cube and cube-array views are real cube views, they were bound as 2D arrays and read zeros | oracle; fixed picture in game (environment and reflections) |
| Series S build | Reaches the world only with the stable configuration (submit thread off) and shows black; the upscaler's pipelines are refused | in game, 3.7 fps, CPU bound: Series S does not help speed |
| Speed work | Active: descriptor redesign done, GPU bound at about 4 fps | in-run A/B, see Status above and [docs/ROADMAP.md](docs/ROADMAP.md) |

The speed gain needs `VICTORY_SUBMIT_THREAD=1`, which still crashes in about 4 of 21 runs. The switches are therefore
off by default. Speed figures between different sessions, binaries or scenes are not comparable (the same
configuration varies by about 25 % between runs); only same-session comparisons are quoted.

## Requirements

- An Apple Silicon Mac (M1 or newer), macOS 15 or newer, about 20 GB of free disk.
- [rustup](https://rustup.rs) (not Homebrew's `rust` package). The toolchain is pinned in `rust-toolchain.toml`.
- Apple's free [Metal Shader Converter](https://developer.apple.com/metal/shader-converter/).
- Your own copy of the Xbox Series build of the title.

## Build and run

```bash
git clone https://github.com/shitisix/native-victory-macos.git && cd native-victory-macos
```

```bash
tools/macos/native-setup.sh
```

```bash
tools/macos/run-native.sh /path/to/your/game/folder
```

The setup script checks Rosetta, the Xcode command line tools, rustup and the Metal Shader Converter, then builds
`victory`. The run script opens a window and writes the full log under `runs/`. Everything else is in
[docs/native-host.md](docs/native-host.md): every `VICTORY_*` switch, its default and the measurement behind it.

## Speed switches (all default off)

| Switch | What it does | Measured |
| --- | --- | --- |
| `VICTORY_DESC_ONCE=1` | Keeps each descriptor record's translation across frames | replay: descriptors -43 %, host frame -18 % |
| `VICTORY_UPLOAD_OFF_TITLE=1` | Texture uploads on the submit thread | -9.5 %, one run per arm, inside the noise |
| `VICTORY_ENCODE_OFF_TITLE=1` | Prepare, encode and commit outside the TITLE lock | -17 %, inside the noise |
| `VICTORY_LOCK_SPLIT=1` | Translated-record map in 64 read-write shards | moves the wait, frame inside the noise |
| `VICTORY_RECORD_NO_TITLE=1` | Command-list recording without the TITLE lock | -7 %, raises the crash rate (kept as a reproducer) |

Together, with `VICTORY_SUBMIT_THREAD=1`: 377 to 262 ms median in game (see [CHANGELOG.md](CHANGELOG.md)).

## Known issues

- Crashes with ray tracing on. With ray tracing off (the default for now) recent runs had none.
- The picture is incomplete: compute shaders that the translator refuses (15 of 773 in the judged frame) leave their
  work undone, and vertex and mesh shaders have not been judged against the interpreter.
- Series S build: the presented frame is black (the upscaler passes are refused). MetalFX is planned instead of FSR.
- Faces/hair glitch intermittently and audio is wrong: see [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md) for the full list.
- Float edge cases: denormal handling differs from the console in a few shaders (Metal Shader Converter ignores the
  DXIL flush-to-zero mode, so only per-operation flushing works).
- The unit tests that run translated shaders on the GPU need a Mac with a working Metal device.
- Only same-session or in-run A/B speed comparisons are meaningful; see the measuring rules in [CONTRIBUTING.md](CONTRIBUTING.md).
- Upstream main after 76f1757f is recorded as merged but its changes are not in the tree (see the TODO in
  [CHANGELOG.md](CHANGELOG.md)).

## Help wanted

- **Crash hunt:** a reproducer exists (`VICTORY_RECORD_NO_TITLE=1`, about 40 % of runs). The writer is title code
  itself; a page watch on the overwritten object at world entry is the next step.
- **Speed:** the host is bound by one global lock (TITLE). The title's main thread holds it about 125 ms of a frame.
- **Shaders:** the 15 refused and 37 unsupported compute shaders, vertex and mesh shader judging, the pixel-shader gate rule, denormal rules.
- **Testers:** runs on other Macs (8 GB to 128 GB), macOS 15 to 27, with the profiler on (`VICTORY_PROFILE=1`).

Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

- [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md): what you will see today, by issue.
- [docs/ROADMAP.md](docs/ROADMAP.md): priorities for the first public release (live list: the pinned tracking issue).
- [CHANGELOG.md](CHANGELOG.md): what changed, with numbers.

| Document | What it covers |
| --- | --- |
| [docs/native-host.md](docs/native-host.md) | The native host in depth, every diagnostic switch |
| [docs/metal-backend.md](docs/metal-backend.md) | The Metal backend and the Metal Shader Converter |
| [docs/recompiler.md](docs/recompiler.md) | The arm64 recompiler and runtime |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Open problems |
| [docs/asset-policy.md](docs/asset-policy.md) | What may and may not be committed |
| [AGENTS.md](AGENTS.md) | Rules for AI agents working here |

## Legal

This project contains no game code, assets, keys, or Microsoft or Apple SDK files, and never will. Emulation is built
from documentation, observation and clean-room analysis. You must supply your own legally obtained copy of the game.
It is not affiliated with or endorsed by the game's publisher, Microsoft or Apple. Licensed under the GPL-3.0
([LICENSE](LICENSE)). `scripts/guard.sh` and `cargo xtask policy` enforce the rules above on every commit.

## Acknowledgements

This work stands on other people's. Items are marked **ported** (code or a fix taken over, with its source commit named
in our history or in a code comment) or **idea / reference** (read, measured against, or used as a design hint; the code
is ours). Where a name is a git author rather than a GitHub account, it is written as the author appears in the log.

### Upstream project and its contributors

[LakshanSivakumar/Native-Victory-macOS](https://github.com/LakshanSivakumar/Native-Victory-macOS) is the base. Its full
history is in this repository, with every commit under its author. The arm64 recompiler and runtime, the native
host, the Metal path and most of the shader translator come from it. Contributors by GitHub handle, from the
repository's contributor list (most commits first):

LakshanSivakumar, Marvisak, pragyaangaur, Olima34, brainbudt, Sheffy007, m0rff, lucasferreira1610, Dufftwt,
Sandile-0511, earpjonathan, AnastasisKon, Repla09, tiagonogueiraa-bit, romainhedouin, shabouwcaw, ShadyUnderLight,
lautarocherro, AndyLatimer, Maraco91, TG0000, geiyiliyabumo, LouisRiverstone, marquezinii, Quat3rnion, ItsMariusBC,
r4tedx, maaalrey, curethra, Makto94, ifBars, tedin7, nathanbzrr, fuzeofficlal, 9hvn9yt2vk-netizen, AnoHunted,
enzoduarte1, FIocker, Tarraga, AwsAli05, BastienRodz, EatCodeSleep2, Texbirds, gagarinyury, mgunes1311-lab,
evan-kolberg, wz11wz, us3r40456, sys-skye, raffclar, Yaekai, ShivamCodesBS, peter-bonanni, marcus-4, Luizbc2,
AlanQiang0418, nickorlabs, Rareuncommon, SAitken91, Vanthys, Vaximous, broccolize, hophaver, lameloball2813-ui,
mimaslifetree, pes7, pushkarreddyy, theappartment, LaunchDoesntCode, Calvix2k, claytonblythe, dhruv0807, Exorion1er,
GDemay, HailLucifer666, Hayyan612, HenriqueSBueno, jeremygold02, Ketan-Kapse, KoLolX3, catminou4, mikebuckets171,
divyeshganta, cirddan, davutsimsekk, bvtterbroot, bartikele, booomxd, artor410, alessiodeia, venglov, askharoun,
ThiagoAlexsander, omeyasawant, Abdellah-Khanani, fluffyflattershy-afk, heromike405-arch, imjustprism, ismailchaka1,
itsRevela, jsthope, juliocesarshopify-maker, lordon1a, a55uka, nino-exe, sklsp, tjthebigbearcat-hub, zhaibingye,
AdvaitPalve11, AgneyaK, Alpaca-exe, jamesn-xt, ZekkJJ, CaravelaLabs, SantannaCarlos, Dathinel, dpalacios69, rouges78,
GeorgiyDemo, DiegoFR20, DocBlack89, DoubleD17, EduBertozzi, giusepperainone, fiestorra, JFIREonFIRE, KLVSH-1,
KevinPratap, Luislariosss, Lyrnc, npanu420, Nixitov, Nostyxx, and the automated accounts that appear in the
list. Pull request authors merged upstream count too, for example Sheffy007 (#556, WaitOnAddress).

Work by other authors that this tree carries over by cherry-pick keeps their author name in the commit that folds it
in (see each commit body): Bahadir (arm64 jump-table recovery, native host, input), Olima34, Sheffy007, Tarraga,
64bitMango, Carver, lowtide, maaalrey, shabouwcaw, Deliu Alexandru-Darius, Ketan-Kapse, Dhruv Rajput, gdemontalivet.

### Ported

| Source | What it gave us |
| --- | --- |
| [Marvisak/VIctory](https://github.com/Marvisak/VIctory) | The original emulator this all grows from. Cube-map coordinate denormal fix 77fd8195 (upstream #1766). |
| [pragyaangaur/VIctory-macOS](https://github.com/pragyaangaur/VIctory-macOS) | 17b3f900 (flush denormal operands before v_fract/floor/ceil, one hunk), e69981f6 (explicit null root buffers bind null descriptors), #511 (halves of a wave64 meet inside divergent code, extended), #526 by hackgods, the indirect clamp 71d02103. |
| [64bitMango/VIctory-macOS](https://github.com/64bitMango/VIctory-macOS) | 734af2b: the idle-skips retry in wave sections; design of the replay recorder. |
| Upstream main, d46c4e29 and others | Each section evaluated once per wave half (fixes #262), by Lakshan Sivakumar. |

### Idea / reference

| Source | What it gave us |
| --- | --- |
| pragyaangaur/VIctory-macOS: 0c92fc36 and 6403a071 | RDNA2 `v_fma_legacy_f32` and `v_fmac_legacy_f32` are fused (confirmed in AMD's ISA XML and `llvm-mc`); fixed in this tree (CHANGELOG 0.2). |
| pragyaangaur/VIctory-macOS: 4a53da72 (#2306), 720a6450, c52c59aa, 9ece6503, 6c682873, 51b1d12b | Structuriser fix for no-colour-output pixel shaders; a no-draw bench switch; the span refresh bug in copy spans; XMem physical page numbers that alias past 25 bits; early depth/stencil; the 512 MiB raw-view limit. Read and checked against our code. |
| Marvisak/VIctory: d0fa75e (`VICTORY_RELAX_FLOAT`) | Dropping the console's exact float rules per pass; per-pass numbers guided where Metal time goes. Not implemented. |
| victory-fork (fxceless; darkworldhm's fork): `ir::whole_sections`, `ir::without_skips`, cbb50b8 | The model for our section lowering (idea, our code), and: a null texture UAV takes the title's view dimension. |
| [LibsMQG/hle-d3d12-amd](https://github.com/LibsMQG/hle-d3d12-amd) | 7bc5acb (refcounted APU heap allocations against use-after-free), thread-affinity stubs (affinity.rs), texture-sync and submit-thread study: the proof that the host target is reachable. |
| [507kaz/Project-507](https://github.com/507kaz/Project-507) | Run-ahead submits, the guard-lock split, batching; its own credits list in `docs/credits.md` names the people whose work it carries, and it keeps their authorship. |
| Morf (m0rff), upstream a0fbd51a | List snapshots under the title lock (candidate for the submit-thread crash). |
| [64bitMango](https://github.com/64bitMango), halfwave50 | Opt-in switch design (`VICTORY_ALIAS_BUFFERS`), and measured evidence that wired GPU memory un-wiring slows submits 3 to 4 times. |
| ScarlettMac | A patch queue on pragya's tree; read for what it avoided. |
| [ProjectLeonida](https://github.com/ProjectLeonida) (NotRexed, Mandy) and Mandy-MacOS (coinbaselarper) | RDNA2 hardware measurements used as the model for float edge cases, the ISA coverage metric, and the host-lock write-ups. Mandy's Windows numbers also showed how much a real D3D12 driver absorbs for free, which shaped the precooked-host plan. |
| kylepelham/El1xr | Picture and shader fix catalogue (D16_INT, LDS_SUBWORD_CAS, SCC_SIGNED_ADD, sample mask). Read, not ported. |
| [Deya012's macOS Metal port](https://github.com/Deya012/gta6-macos-metal) | Autorelease pools around Metal submits and 16 MiB pool windows; a second Metal-native data point for the direction in the roadmap. Read, not ported. |
| BareMetalVI | A fixed scene with scripted input and bench rows as the way to measure; a shader fallback path whose idea we followed; and a record of the same world-entry crash on their side. |
| [jussisma/VIctory-Metal](https://github.com/jussisma/VIctory-Metal) | Rect-list expansion and position export checks. Read, not ported. |

### Tools and documentation we rely on

- [LLVM AMDGPU backend](https://llvm.org/docs/AMDGPUUsage.html) (`llvm-mc` for gfx1030) to confirm instruction encodings.
- [Mesa](https://www.mesa3d.org) (RADV and the ACO compiler) as a second reading of RDNA2 semantics.
- AMD's RDNA2 ISA documentation and machine-readable ISA XML (used by `tools/isa_coverage.py`).
- Apple's Metal Shader Converter and Metal documentation.

Made with love, frustration, sausage-dog licks and millions of tokens.
