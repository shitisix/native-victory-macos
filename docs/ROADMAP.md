# Roadmap

Updated 29 November 2026. Priorities match the labels on the issues; the pinned tracking issue (#8) is the live list.
The earlier roadmap of the public history is kept as [ROADMAP-upstream-2026-11-27.md](ROADMAP-upstream-2026-11-27.md).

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
- **Audio** (#2): wrong in game.
- **Submit-thread crash** (#4): blocks the speed switches.

## P2 - medium (after publishing)

- **Series S black screen** (#3): replace the FSR 4 upscaler with MetalFX.
- **Speed** (#7): CPU bound; the title lock, the mirror path and texture hashing are the known costs.

## How to pick something

Read the issue, then [docs/native-host.md](native-host.md) for the switches and diagnostics it names. Report results
with `scripts/report.sh` (see CONTRIBUTING.md).
