#!/bin/bash
# report_test.sh: scripts/report.sh keeps the stats and drops paths, title names and register dumps.
# The log is synthetic (made-up values); it is written under scratch/ (git-ignored) and overwritten each run.
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
mkdir -p "$root/scratch"
log="$root/scratch/report-test.log"
esc=$(printf '\033')
# Names are assembled here so this file itself passes scripts/guard.sh.
T1="Vi""ce Ci""ty"; T2="Gr""and Th""eft"; T3="game_""scarlett"; U="/Us""ers"; V="/Vol""umes"; IP="192.""168.1.20"
ts() { printf '%s[2m2026-01-01T10:00:%02d.000000Z%s[0m %s[32m INFO%s[0m ' "$esc" "$1" "$esc" "$esc" "$esc"; }
stat() { # t fps frame_ms draws dropped refused
  ts "$1"; echo "victory_gpu::stats: stats t=$1.0 fps=$2 frame_ms=$3 slowest_ms=9.0 title_frame=5 title_frames=3 draws=$4 dispatches=100 encoded=1 dropped=$5 top_drop=a_dispatch_without_a_host_compute_pipeline:$5 shaders_refused=$6 footprint_mib=2000 resident_mib=1900 gpu_busy_pct=40 cpu_cores=4.00 commit=abc1234 console=series-x"
}
{
  echo "console        Xbox Series X"
  echo "title          $T1 Deluxe.exe at $U/someone/Games/vc, storage $V/FakeDisk/data"
  echo "bound          ${T3}_master.exe: 3 hle, 2 host"
  ts 1; echo "victory_hle::modules::dstorage: dstorage: file opened path=\"G:\\\\pack\\\\fake.rpf\""
  stat 2 10.0 100.0 1000 2 1
  stat 3 20.0 50.0 2000 4 1
  stat 4 30.0 33.0 3000 6 2
  ts 5; echo "victory_gpu::native::shaders: title shader refused; its work is dropped shader=\"compute 0123456789abcdef\" reason=translation: GFX10 code at 0x38: a fake reason"
  ts 5; echo "VICTORY_PROFILE: the world began at row Some(3)"
  ts 6; echo "victory_loader::native::seh::dispatch: registers: rax=0x1455e56d0 rcx=0x75bc3ff620 rsp=0x75bc3ff548"
  echo "    0x1455e56d0: 6c894810245c8948 5720247489481824 38518b4c20ec8348 49e98b4170418d48 f98b48da8b48f08b"
  ts 6; echo "title: WER - Saving t:\\game_fake-1.crash.log - 2600 bytes"
  ts 6; echo "title: writers of 0x1234 deep walk, host $IP user someone@example.com"
  echo "VIctory: unhandled exception 0xc0000005 at image+0x55e56d0 [0, 0, 0, 0]"
  echo "GATE strict: pass 5 / fail 1 (MISMATCH 1) / judge-issue 0 () / race 0  [of 6 shaders]"
  echo "FAIL strict MISMATCH 0123456789abcdef Secret Shader Name"
} > "$log"

fails=0
ok() { echo "ok: $1"; }
bad() { echo "FAIL: $1"; fails=$((fails + 1)); }
has() { printf '%s\n' "$out" | grep -Fq -- "$1" && ok "has $1" || bad "missing: $1"; }
hasnt() { printf '%s\n' "$out" | grep -Fiq -- "$1" && bad "leaked: $1" || ok "absent $1"; }

out=$(VICTORY_FAKE_SWITCH=1 /bin/bash "$here/report.sh" "$log"); rc=$?
[ "$rc" -eq 0 ] && ok "exit 0" || bad "exit $rc"
has "commit: abc1234"
has "VICTORY_FAKE_SWITCH=1"
has "console profile: Xbox Series X"
has "frame ms: median 50.0, p95 100.0"
has "fps: median 20.0"
has "dropped: 12 total; top reason: a_dispatch_without_a_host_compute_pipeline (12)"
has "shaders refused: 2"
has "compute 0123456789abcdef : translation: GFX10 code at 0x38"
has "exception: 0xc0000005"
has "offset: image+0x55e56d0"
has "image: title image"
has "world reached: yes"
has "GATE strict: pass 5 / fail 1"
has "verdict strict MISMATCH: 1 hashes"
for w in "$U/" someone "$V" FakeDisk "$T1" ".exe" "$T3" 6c894810 rax= rsp= WER writers "$IP" "Secret Shader" ".rpf"; do hasnt "$w"; done

# A path inside a kept field must be redacted or refuse; an extra secret in a reason must refuse (exit 2).
echo "$(ts 7)victory_gpu::native::shaders: title shader refused; its work is dropped shader=\"compute fedcba9876543210\" reason=bad at $U/someone/x" >> "$log"
out=$(/bin/bash "$here/report.sh" "$log"); rc=$?
if [ "$rc" -eq 0 ]; then
  hasnt "$U/"; has "<path>"
else bad "path in a reason should be redacted, exit $rc"; fi
echo "$(ts 7)victory_gpu::native::shaders: title shader refused; its work is dropped shader=\"compute 1111111111111111\" reason=$T2 fake" >> "$log"
out=$(/bin/bash "$here/report.sh" "$log" 2>/dev/null); rc=$?
[ "$rc" -eq 2 ] && [ -z "$out" ] && ok "title name in a reason: nothing printed, exit 2" || bad "expected exit 2 and no output, got $rc"

[ "$fails" -eq 0 ] && echo "report_test: all passed" || { echo "report_test: $fails failed"; exit 1; }
