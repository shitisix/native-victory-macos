#!/bin/bash
# The host's CPU cost of a snapshot's range (or a whole capture's frame), without the game
# (crates/victory-gpu/src/native/capture/bench.rs).
#   tools/macos/bench.sh <worktree> <snapshot dir> [iterations] [switches|threads|all]
# Runs on the M5 Pro by default (BENCH_ON=max: on this Mac, through gamelock.sh image; a whole
# capture needs ~28 GB: max only). Each measurement runs twice (stability).
#   switches: launcher defaults against VICTORY_MIRROR_FROM_SPAN=1, VICTORY_TABLE_CHECK_EXACT=1,
#             VICTORY_VIEW_CACHE=0; `--no-gpu` and with the GPU.
#   threads:  K threads sharing the one host behind one lock (as title threads share it), and K
#             processes side by side with a share of the lists each (K hosts, no lock): K = 1, 2,
#             4, ... up to the machine's logical cores (performance cores read at start).
# Output: <snapshot>/bench-<commit>-<where>/<label>.{log,tsv} and summary.tsv.
set -u
wt="$(cd "${1:?worktree}" && pwd)"
snap="$(cd "${2:?snapshot or capture dir}" && pwd)"
n="${3:-20}"
what="${4:-all}"
data="${NV_WORK:-$HOME/native-victory}"
host="${NV_PRO_HOST:-second-mac.local}"
where="${BENCH_ON:-pro}"
tdir="${CARGO_TARGET_DIR:-${NV_WORK:-$HOME/native-victory}/targets/$(git -C "$wt" rev-parse --abbrev-ref HEAD | tr / -)}"
local_bin="$tdir/x86_64-apple-darwin/release/victory"
pro_bin='native-victory/bin-workbench/victory'
bash "$wt/tools/macos/snap.sh" build "$wt" || exit 5
commit=$(git -C "$wt" rev-parse --short HEAD)
dirty=$(git -C "$wt" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
out="$snap/bench-$commit$([[ $dirty != 0 ]] && echo -dirty)-$where"
mkdir -p "$out"
play=""; grep -q '^snapshot = ' "$snap/manifest.txt" && play="--play"
if [[ "$where" == max ]]; then
  bin="$local_bin"
  on() { "$data/tools/gamelock.sh" image env VICTORY_CACHE_DIR="$data/replay-cache" "$@"; }
  sh_on() { "$data/tools/gamelock.sh" image env VICTORY_CACHE_DIR="$data/replay-cache" bash -c "$1"; }
  cores() { sysctl -n "$1"; }
else
  ssh "$host" "mkdir -p '$snap' \$(dirname $pro_bin)" && rsync -a "$local_bin" "$host:$pro_bin" && rsync -a --exclude 'play-*' --exclude 'bench-*' "$snap/" "$host:$snap/" || exit 7
  bin="$(ssh "$host" 'echo $HOME')/$pro_bin"
  on() { local a=""; for x in "$@"; do a="$a $(printf '%q' "$x")"; done; ssh "$host" "export VICTORY_CACHE_DIR=\$HOME/native-victory/replay-cache; nice $a"; }
  sh_on() { ssh "$host" "export VICTORY_CACHE_DIR=\$HOME/native-victory/replay-cache; $1"; }
  cores() { ssh "$host" sysctl -n "$1"; }
fi
pcores=$(cores hw.perflevel0.physicalcpu); logical=$(cores hw.ncpu)
echo "where $where: performance cores $pcores, logical cores $logical" | tee "$out/summary.tsv"
# One bench: label, then env assignments and options.
one() {
  local label="$1"; shift
  local envs=() opts=()
  for a in "$@"; do if [[ "$a" == VICTORY_*=* ]]; then envs+=("$a"); else opts+=("$a"); fi; done
  on env "${envs[@]}" /usr/bin/time -l "$bin" replay "$snap" $play --out "$out/$label" --bench "$n" "${opts[@]}" > "$out/$label.log" 2>&1
  local line; line=$(grep -h 'bench host_us\|bench per_command_us\|bench per_draw_us\|bench per_dispatch_us\|bench per_entry_us\|bench wall_us' "$out/$label.log" | tr '\n' ' ')
  echo -e "$label\t$line" | tee -a "$out/summary.tsv"
}
if [[ "$what" == switches || "$what" == all ]]; then
  for gpu in --no-gpu ""; do
    g=${gpu:-gpu}; g=${g#--}
    for rep in 1 2; do
      one "base-$g-$rep" $gpu
      one "fromspan-$g-$rep" VICTORY_MIRROR_FROM_SPAN=1 $gpu
      one "exact-$g-$rep" VICTORY_TABLE_CHECK_EXACT=1 $gpu
      one "viewcache0-$g-$rep" VICTORY_VIEW_CACHE=0 $gpu
    done
  done
fi
if [[ "$what" == threads || "$what" == all ]]; then
  k=1
  while [[ $k -le $logical ]]; do
    one "lock-$k" --no-gpu --bench-threads "$k"
    # K processes, a share of the lists each, started together.
    sync="$out/sync-$k-$(date +%s)"
    cmds=""
    for ((i = 0; i < k; i++)); do
      cmds="$cmds VICTORY_CACHE_DIR=\${VICTORY_CACHE_DIR} '$bin' replay '$snap' $play --out '$out/proc-$k-$i' --bench $n --no-gpu --bench-share $i/$k --bench-sync '$sync' > '$out/proc-$k-$i.log' 2>&1 &"
    done
    sh_on "mkdir -p '$out'; $cmds wait"
    [[ "$where" != max ]] && rsync -a "$host:$out/" "$out/" 2>/dev/null
    tot=$(cat "$out"/proc-$k-*.log | awk '/bench commands/{for(i=1;i<=NF;i++){if($i=="draws")d+=$(i+1);if($i=="dispatches")p+=$(i+1)}} /bench host_us/{for(i=1;i<=NF;i++) if($i=="median" && $(i+1)>m) m=$(i+1)} END{printf "draws+dispatches %d slowest host_us %d commands_per_s %.0f", d+p, m, (d+p)/(m/1e6)}')
    echo -e "procs-$k\t$tot" | tee -a "$out/summary.tsv"
    k=$((k * 2))
  done
fi
echo "summary: $out/summary.tsv"
