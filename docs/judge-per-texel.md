# Judge: per-texel comparison

Design note for `close_in` / `ulp_in` in `crates/victory-gpu/src/native/capture/snapshot.rs`.

1. The snapshot judge compares console and GPU outputs one dword at a time. A dword of a packed view is not one number.
2. Packed byte views (R8, Rg8, Rgba8, Bgra8, also sRGB, Uint, Snorm) compare per byte channel: a channel off by at most 1 unit is within tolerance; the ULP figure is the largest channel distance. A carry between bytes is not a small step.
3. f16 formats and 32-bit integer views (R32Uint, Rg32Uint, Rgba32Uint: a shader stores two halves through them) compare as two f16 values by ULP in f16 (ordered-integer distance; zero and denormal halves are equal, the GPU flushes them). R16Uint and Rg16Uint likewise.
4. A 32-bit integer view is read as two halves only: an f32 reading would pass a 3 ULP half difference (the pair 0x4200_3C03 vs 0x4200_3C00 is 3 f32 ULPs apart). Format None (raw buffer) stays one f32.
5. The old half tolerance "or 2^-8 of the magnitude" is gone: it passed 3 ULP differences that the gate (maxulp <= 2) then failed, so verdict and gate disagreed. The tolerance is now the gate's 2 ULP.
6. maxulp counts only the console's tainted (approximate) dwords. Only those can make a mismatch APPROX, so the gate number is no longer raised by dwords outside the approximation.
7. Unchanged: formats with no packing (R32Float, Rgba32Float...) compare as f32 with `oracle::compare::close`; Rgb10a2 and Rg11b10 keep their channel widths and tolerances.
8. Tests (`per_texel_tests`): bytes off by 1 in each channel pass, off by 2 or a byte carry fail; an f16 pair off by 1 ULP passes, off by 3 fails, in R32Uint and in f16 formats.
