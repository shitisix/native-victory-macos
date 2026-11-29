# Known issues

What a user of this tree will see today, measured on Apple Silicon. Each line links its issue; numbers say where they
were measured.

| Issue | What you see | State |
| --- | --- | --- |
| #1 Faces and hair | Intermittent corrupt frames on faces and hair, also after shaders finish compiling | Lead under test (heap defrag shader, `VICTORY_LDS_ORDER_RELAX=1`) |
| #2 Audio | Stutter while loading, voices ahead of the picture, wrong in the world | Not investigated yet |
| #3 Series S profile | Reaches the world with the stable configuration, screen black | Upscaler passes refused; MetalFX replacement planned |
| #4 Crash with speed switches | About 1 in 3-4 runs crash with `VICTORY_SUBMIT_THREAD=1` (access violation at `image+0x55e56d0`) | Writer not found yet; stable configuration does not crash (0 of 8) |
| #5 Refused shaders | A few compute and mesh shaders are skipped (their work is dropped) | Fixes one by one, each behind a switch |
| #7 Speed | About 3.5 fps in the world (frame ~270-300 ms), CPU bound; Series S is not faster | Paused until publishing |
| - | First world entry with a cold shader cache waits for pipelines (`VICTORY_WAIT_PIPELINES=1`) | Expected; a warm cache starts faster |

Report anything new with the issue forms and the output of `scripts/report.sh`.
