# Known issues

What a user of this tree will see today, measured on Apple Silicon. Each line links its issue; numbers say where they
were measured.

| Issue | What you see | State |
| --- | --- | --- |
| #1 Faces and hair | Intermittent corrupt frames on faces and hair, also after shaders finish compiling | Lead under test (heap defrag shader, `VICTORY_LDS_ORDER_RELAX=1`) |
| #2 Audio | Choppy sound in the world; TV, phone and radio sound and reverb missing | Output ring never underruns; the title's software spatial mixer is about 97 % of a core; the DSP convolution (missing sound) is being ported |
| #3 Series S profile | The presented frame is black | The upscaler passes are refused; MetalFX replacement planned |
| #4 Crash at world entry | About half of the runs crash shortly after entering the world | A CPU-side race between an object being torn down and job threads that still read it; our timing exposes it, and slow configurations never show it. Root-cause work in progress; a release race in six host object types was fixed, effect on the crash rate not yet shown |
| #5 Refused shaders | Some compute and mesh shaders are skipped (their work is dropped) | About 325 fewer refused than before; a direct GFX10 to Metal Shading Language translator is planned to remove the DXIL route |
| #7 Speed | About 4 fps steady on an M5 Max, about 250 ms per frame (the console needs under 33 ms) | Now GPU bound: the descriptor redesign removed the host bottleneck. One ray-tracing compute pass is about half of the GPU time on a heavy frame; ray tracing off or Metal hardware ray tracing comes first, see the roadmap |
| - | First world entry with a cold shader cache waits for pipelines (`VICTORY_WAIT_PIPELINES=1`) | Expected; a warm cache starts faster |

| - | Replaying a captured frame on a 24 GB Mac can exhaust wired memory and restart the machine | The replay maps the whole console memory; being changed to map only the ranges in use |

Report anything new with the issue forms and the output of `scripts/report.sh`.
