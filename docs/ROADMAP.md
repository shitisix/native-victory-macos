# Roadmap

Updated 30 November 2026. Priorities match the labels on the issues; the pinned tracking issue (#8) is the live list.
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
- **Submit-thread crash** (#4): blocks the speed switches.

## P2 - medium (after publishing)

- **Series S black screen** (#3): replace the FSR 4 upscaler with MetalFX.
- **Speed** (#7): host bound (see Direction). The global lock in recording, the per-frame descriptor mirror and the texture scan are the measured costs.

## How to pick something

Read the issue, then [docs/native-host.md](native-host.md) for the switches and diagnostics it names. Report results
with `scripts/report.sh` (see CONTRIBUTING.md).
