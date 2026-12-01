# Roadmap

Updated 30 November 2026 (evening). Priorities match the labels on the issues; the pinned tracking issue (#8) is the live list.
The earlier roadmap of the public history is kept as [ROADMAP-upstream-2026-11-27.md](ROADMAP-upstream-2026-11-27.md).

## Direction: a native Apple port, not a faster emulator

Measured on 29-30 November (arm64 build, Series X profile):
- The frame is bound by the host, not by the game's code. The "title stage" (about 143 ms per frame with GPU submission stubbed) is mostly our own command-recording code waiting on one global lock on the title's recorder threads.
- On native x86 PCs the same title code costs about 20 ms per frame.
- Removing that lock alone moves the wait into shared host maps. The real fix is to stop mirroring descriptors every frame (about 14,000 per frame today).

Each piece is designed for Apple Silicon first. Faithful emulation is only the fallback.
- **Descriptors:**
  - buffers are read through Metal GPU addresses of the title's memory, which is unified memory with no copy;
  - image views are made once per unique descriptor and looked up on the GPU, with no per-frame mirror.
- **Command encoding:** parallel command buffers on performance cores; `MTLSharedEvent` for fences.
- **Memory:** wrap only the ranges in use, never the whole console pool. This also lets 16-24 GB Macs run it.
- **Audio:** the title mixes 7.1.4 plus 128 spatial objects in software. Keep it, render it with `AUSpatialMixer`, run the title's audio thread on performance cores, and inline the AVX2 math as NEON.
- **GPU:** a lower internal resolution with MetalFX; Metal hardware ray tracing later. Today ray tracing is emulated in shader code.

## Where we are (30 November, evening)

The descriptor heap the title fills is now the table the GPU reads, so nothing is mirrored per frame and recording no
longer takes a global lock. In a replay of one frame the host time went from 60 ms to 14 ms (-76 %). In the live world the
host is no longer the bottleneck: the frame is GPU bound at about 250 ms, steady around 4 fps on an M5 Max (Series X
profile). The console does the same frame in under 33 ms. The difference is our translation layer, not the Mac.

The direction came partly from other people's work: mandy's Windows numbers showed what a real D3D12 driver absorbs,
Deya012's Metal port confirmed the Metal-native angle, and BareMetalVI's measuring method and shader fallback shaped
how we test and what we translate.

## What the first per-pass measurement changed

A captured heavy frame was replayed one pass per command buffer and timed on the GPU. One ray-tracing (BVH) compute pass
is about half of the frame's GPU time; the upscaler is negligible. So the order for speed is: ray tracing off, or Metal's
hardware ray tracing, then native shaders. MetalFX is still wanted for the Series S black frame, but it is not a speed item.

Done recently: a release race in six host object types (the last reference could skip teardown) and Series X texture tiling
(it used the Series S pipe count), both with credit to BareMetalVI for the idea; and about 325 fewer refused shaders, with
translator ideas from BareMetalVI.

Next for shaders: a direct GFX10 to Metal Shading Language translator. The DXIL route is inherited from the Windows
project and is behind most refusals and part of the GPU cost.

Measurement comes first: an open-world fixed scene, and one bench row per change.

## Next: a precooked Metal host

Today the host re-derives every frame what never changes. The plan is to cook the static parts once and, per frame, only
read the title's packets, update constants and pointers, and encode or reuse. In order:

1. **Ahead-of-time Metal shaders.** Compile the whole shader corpus to Metal Shading Language and metallibs offline, and
   drop the DXIL and Shader Converter hop.
2. **A pipeline binary archive.** One archive with every pipeline, loaded at boot. The current prewarm is step one.
3. **Metal ray tracing for the BVH.** Replace the emulated ray tracing in shader code.
4. **MetalFX instead of FSR.** Also the fix for the Series S black frame.
5. **Fixed argument-buffer layouts.** One layout per root signature, computed once.
6. **Cached repeated command lists.** Reuse encoded work when a list's bytes did not change.

Resource-state tracking moves to Metal's own hazard tracking and fences along the way. Each step starts with a
microbenchmark (see AGENTS.md, "How we measure").

## Goal of the first public release

The picture looks right in the world with either console profile (Series X or Series S), the shader oracle is at the
agreed gate, and no P0 issue is open. Speed comes after, with help.

## P0 - critical (blocks publishing)

- **Faces and hair** (#1): intermittent bad frames. The face network matches the console; the lead is the heap
  defragmentation shader, refused until now (fix behind `VICTORY_LDS_ORDER_RELAX`, in-game A/B pending).
- **Shaders refused in game** (#5): first-lane read across host waves in divergent code; a descriptor read only as
  data; two mesh shaders over Metal's 32 KB mesh output limit.

## P1 - high

- **Shader oracle gate** (#6): compute 693 of 773 pass (interval rule); pixel 301 of 386 judged pass. Open: 33 pixel
  shaders with large mismatches, 26 implicit-LOD pixel shaders, vertex and mesh shaders not judged yet.
- **Audio** (#2): the output never underruns (measured 0 per minute); the chop is inside the title's software mixer, whose thread is about 97 % busy. Plan above.
- **Crash at world entry** (#4): about half of the runs. A teardown-versus-reader race that our timing exposes; root cause in progress.

## P2 - medium (after publishing)

- **Series S black frame** (#3): replace the FSR 4 upscaler with MetalFX (step 4 above).
- **Speed** (#7): the host bottleneck is gone, the frame is GPU bound at about 4 fps. The precooked host above is the plan.

## How to pick something

Read the issue, then [docs/native-host.md](native-host.md) for the switches and diagnostics it names. Report results
with `scripts/report.sh` (see CONTRIBUTING.md).
