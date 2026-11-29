#!/bin/bash
# Pass snapshots: a range of a captured frame's commands with only the state it reads, played by
# itself in seconds (crates/victory-gpu/src/native/capture/cut.rs).
#   tools/macos/snap.sh cut <worktree> <capture dir> <from>..<to> <snapshot dir>
#       One full replay up to the range on THIS Mac (~28 GB, through gamelock.sh image and
#       replay.lock, as replay.sh), then the snapshot. <from>/<to>: exec:list:cmd or exec:cmd
#       (`victory replay <capture> --find <hash>` lists where a program runs).
#   tools/macos/snap.sh play <worktree> <snapshot dir> [-- victory replay options]
#       Plays the range alone, on the M5 Pro by default (PLAY_ON=max: on this Mac). Options:
#       --repeat N (noise between plays), --compare <earlier result.tsv>, --watch <keys>,
#       --per-execution (each execution's textures against the capture's digests).
#   tools/macos/snap.sh build <worktree>      only builds `victory` (x86_64).
# Builds on this Mac into ${NV_WORK:-$HOME/native-victory}/targets/<branch> (AGENT-RULES 10);
# a play on the Pro gets the binary copied there. Output of a play:
# <snapshot>/play-<commit>-<where>[-<OUT_SUFFIX>]/ (result.tsv, PNGs, index.html, noise.tsv).
# Snapshots are game data: they stay under ${NV_WORK:-$HOME/native-victory}/snapshots (a copy
# under the same path on the Pro for its plays), never in a repo.
set -u
what="${1:?usage: snap.sh cut|play|build <worktree> ...}"; shift
wt="$(cd "${1:?worktree}" && pwd)"; shift
data="${NV_WORK:-$HOME/native-victory}"
host="${NV_PRO_HOST:-second-mac.local}"
# Builds on this Mac (AGENT-RULES 10), into the external disk.
tdir="${CARGO_TARGET_DIR:-${NV_WORK:-$HOME/native-victory}/targets/$(git -C "$wt" rev-parse --abbrev-ref HEAD | tr / -)}"
bin="$tdir/x86_64-apple-darwin/release/victory"
# The binary on the Pro (light Metal jobs only: plays and benches of snapshots).
pro_bin='native-victory/bin-workbench/victory'
pro_free() { ssh "$host" 'memory_pressure | tail -1' | grep -o '[0-9]*%' | tr -d %; }
build() {
  (cd "$wt" && CARGO_TARGET_DIR="$tdir" nice cargo +1.98.1 build --release -j8 --target x86_64-apple-darwin -p victory 2>&1 | grep -E '^error' -A8)
  test -x "$bin" || exit 5
}
to_pro() { ssh "$host" "mkdir -p \$(dirname $pro_bin)" && rsync -a "$bin" "$host:$pro_bin" || exit 6; }
commit=$(git -C "$wt" rev-parse --short HEAD)
dirty=$(git -C "$wt" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
tag="$commit$([[ $dirty != 0 ]] && echo -dirty)"
case "$what" in
  build) build ;;
  cut)
    capture="$(cd "${1:?capture dir}" && pwd)"; range="${2:?<from>..<to>}"; snap="${3:?snapshot dir}"
    build
    export VICTORY_CACHE_DIR="$data/replay-cache"
    mkdir -p "$(dirname "$snap")"
    "$data/tools/gamelock.sh" image /usr/bin/lockf -k "$data/replay.lock" /usr/bin/time -l "$bin" replay "$capture" --cut "$range" --out "$snap" > "$snap.cut.log" 2>&1
    rc=$?
    grep -E '^(cut:|snapshot |Error)|real|peak memory footprint' "$snap.cut.log"
    exit $rc ;;
  play)
    snap="$(cd "${1:?snapshot dir}" && pwd)"; shift
    [[ "${1:-}" == "--" ]] && shift
    where="${PLAY_ON:-pro}"
    out="$snap/play-$tag-$where${OUT_SUFFIX:+-$OUT_SUFFIX}"
    build
    if [[ "$where" == max ]]; then
      export VICTORY_CACHE_DIR="$data/replay-cache"
      "$data/tools/gamelock.sh" image /usr/bin/time -l "$bin" replay "$snap" --play --out "$out" "$@" > "$out.log" 2>&1
      rc=$?
    else
      free=$(pro_free)
      if [[ -z "$free" || "$free" -lt 30 ]]; then echo "the Pro has ${free:-?}% of its memory free (30% needed); try later" >&2; exit 4; fi
      to_pro
      # On the Pro (no external disk): $NV_WORK/snapshots/<name>.
      rsnap="native-victory/snapshots/$(basename "$snap")"
      rout="$rsnap/$(basename "$out")"
      ssh "$host" "mkdir -p '$rsnap'" && rsync -a --exclude 'play-*' --exclude 'bench-*' "$snap/" "$host:$rsnap/" || exit 7
      args=""; for a in "$@"; do args="$args $(printf '%q' "$a")"; done
      ssh "$host" "export VICTORY_CACHE_DIR=\$HOME/native-victory/replay-cache; cd; nice /usr/bin/time -l \$HOME/$pro_bin replay '$rsnap' --play --out '$rout' $args" > "$out.log" 2>&1
      rc=$?
      mkdir -p "$out" && rsync -a "$host:$rout/" "$out/" 2>/dev/null
    fi
    grep -E '^(play [0-9]|noise:|reference:|changed|new|gone|watched|[0-9]+ targets|summary|time |snapshot |Error)|real|peak memory footprint' "$out.log"
    echo "results: $out/result.tsv"
    echo "contact sheet: $out/index.html"
    exit $rc ;;
  *) echo "usage: snap.sh cut|play|build <worktree> ..." >&2; exit 2 ;;
esac
