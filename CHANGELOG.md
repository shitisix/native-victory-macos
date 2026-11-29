# Changelog

## 0.2

Numbers say where they were measured (game, oracle, unit test).

### Picture

- Cube and cube-array views: cube shader resource views were created as the whole 2D array while the shader declares a
  cube, so every cube sample read zeros (environment maps, reflections, ambient light). They are now Metal cube views
  over 6 or 6N faces. The picture changed in game. Format mapping gained snorm, sint, BC2 sRGB and BC4/BC5 snorm; two
  counters report unmapped formats and dropped views by reason.
- Picture switches, all off by default: `VICTORY_SKIP_MOTION_BLUR`, `VICTORY_AMBIENT_ALPHA=<x>`,
  `VICTORY_REFLECT_MOST=<x>`.
- `VICTORY_WAIT_PIPELINES=1`: a draw waits up to 2 s for a pipeline that is still compiling. Cold cache, 2 runs: dropped
  draws 7,328 to 644, median frame 269 ms against 407 ms. Warm frame time is unchanged within noise.

### Shaders and recompiler

- RDNA2 legacy multiply-add (`v_fma_legacy_f32`, `v_fmac_legacy_f32`) is fused in the decoder, interpreter and lowering.
- LDS atomics that return a value (defrag heap relocation) translate with one console wave at a time instead of being
  refused.
- Recompiler: `int3` and `int 0x29` end a path, so a jump table after a call that never returns is not decoded as code.

### Oracle

- Compute judge: per-channel compare (bytes within 1, f16 pairs as f16), an interval verdict for transcendental chains,
  deterministic seeds, a gate summary (`tools/oracle/gate.py`). 773 shaders: strict 680 pass, interval 693 pass.
- Interpreter: pixel-shader launch, levels of detail, depth-compare sampling, cube and MSAA images, exact BC decode,
  null descriptors, image atomics, 16-bit interpolation. An interpreter bug in cube sampling (coordinates taken in
  [0, 1] instead of [1, 2]) and in `s_andn2_wrexec` is fixed. 70 interpreter tests pass.
- Pixel-shader judge on real per-draw inputs: 442 shaders, 423 extracted, 386 judged, 301 pass with the interval rule
  and a filtered-texel tolerance. The gate rule is provisional.

### Memory and stability

- Autorelease pools on every thread that makes Metal objects; a live command-buffer count in the stats line stays at
  0 to 13 over about 50,000 buffers.

### Known

- Series S reaches the world only with the stable configuration and shows black (upscaler passes refused).
- Face and hair rendering, and audio, are known issues. Speed work is paused.
- 15 compute shaders are refused; vertex and mesh shaders are not judged.

## 0.1 (first curated release of this tree)

Built on the public Native-Victory-macOS history up to its commit 76f1757f. Sections follow the commits of this series.
Every number says where it was measured (game, replay, unmeasured).

### Picture

- Stencil view: depth/stencil SRVs the console marks by format (22, 47, 120) now get an `X32_Stencil8` view with an
  R to RGBA swizzle. On the oracle two shaders go from MISMATCH to MATCH (regression 50 of 50 MATCH). Not yet confirmed in
  the game picture.
- `VICTORY_F16_RNE=1` (default off): f32 to f16 stores of 16-bit float views round to nearest even. A fog frame off versus
  on changes 49 targets (23 by 1 ULP, 26 downstream by up to 22/255), so it stays off.
- Null root buffers bind null descriptors; the view-stride table; depth textures get colour twins.

### Shaders

- Translator fixes from the oracle: cube-map denormal coordinates, f32 denormal flush before `v_fract`/floor/ceil,
  wave64 sections evaluated per half and met in divergent code, scalar mask operations, 16-bit DPP compares, scaled
  byte vertex fetches, partial-channel stores, typed-buffer views.
- GFX10 reference interpreter (`victory-gfx10-interp`) and ISA coverage tool (`tools/isa_coverage.py`).
- Oracle on real inputs, one frame: 773 shaders judged, 642 MATCH, 0 confirmed translator bugs. Synthetic sweep: 2,734
  programs, 1,702 MATCH, 0 confirmed translator bugs, 1 interpreter bug (fixed).

### Speed (all default off)

- `VICTORY_DESC_ONCE`: replay descriptors -43 % (26.06 to 14.98 ms), host frame -18 % (67.3 to 55.0 ms), outputs identical.
- `VICTORY_UPLOAD_OFF_TITLE`, `VICTORY_ENCODE_OFF_TITLE`, `VICTORY_LOCK_SPLIT`, `VICTORY_RECORD_NO_TITLE`,
  `VICTORY_MIRROR_FAST`: see README.md. Together, in game, same session: 377 to 262 ms median (2.65 to 3.8 fps), -30 %;
  with the final configuration (`LOCK_CHANGES=0`) 264/278/305 ms. Needs `VICTORY_SUBMIT_THREAD=1`.
- Parked, no gain: `VICTORY_MIRROR_LAZY` (lazy 380 ms median against 334 on), the lock-contention switches
  (326 against 254 ms, worse).

### Stability

- Sync: wait-all takes every object or none and never resurrects a reset manual-reset event (874 of 3,000 stress
  iterations failed before). In game, 0 of 6 runs crashed to world+60 s, against about 8 of 10.
- Deadlock between the descriptor-reuse and encode-off-title switches fixed (7 of 7 hangs before the world).
- `list_release` retires behind the submit line. No measurable effect on the crash rate (3 of 6 against 2 of 6).
- DirectStorage held reads start; persistent read cache; XMem pool commits.

### Tools

- Frame profiler and lock table (`VICTORY_PROFILE=1`), frame timeline, watchdog, `tools/profile/frames.py`.
- Capture, replay and oracle: `tools/macos/{replay,snap,bench,gputrace,mesh-pairs}.sh`.
- `scripts/guard.sh`, CI, issue and pull request templates, `.coderabbit.yaml`.

### Known

- Crash family with `VICTORY_SUBMIT_THREAD=1`: about 4 of 21 runs (a title object's first qword overwritten after world
  entry). With `VICTORY_SUBMIT_THREAD=0`, 0 of 8. A thread-affinity stub fix (branch `fx/affinity-mask`, not in this tree) showed no effect on the
  reproducer in an A/B (1 of 4 crashes with it, 2 of 4 without).
- 15 compute shaders refused and 37 unsupported in the judged frame; vertex and mesh shaders are not
  judged in this tree (pixel shaders are judged from 0.2).
- Lint debt: `cargo fmt --check` and `cargo clippy -D warnings` do not pass on the macOS target (the upstream base was
  checked on Windows only); the CI jobs for them are advisory.
- `victory-gpu` and `victory-metal` tests need a Metal device and do not run in CI.

### TODO (not in this tree yet)

- **Upstream main after 76f1757f:** 427 upstream commits are recorded as merged by an `ours` merge, but their changes are
  **not** in the tree. Merge them for real (49 conflicting files at the time of writing).
- Page watch on the overwritten title object at world entry (crash hunt).
