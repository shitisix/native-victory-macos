#!/bin/bash
# Replays a captured frame (VICTORY_CAPTURE_FRAME) with a checkout's code, and lists the targets that
# changed visibly against a baseline replay's result.tsv.
#   tools/macos/replay.sh <worktree> [capture dir] [baseline result.tsv] [-- replay options]
# NOISE=1 with a baseline of the same code: adds this replay's moves to the baseline's noise.tsv.
# WATCH=<key>,<key>: print how far those targets moved too (capture-1780's lit HDR target before
# the temporal resolve: see captures/README.md). PASSES=2: the frame twice, each after the last.
# Builds `victory` on THIS Mac into ${NV_WORK:-$HOME/native-victory}/targets/<branch> and
# replays on THIS Mac (never the Pro: a world frame needs ~28 GB), through gamelock.sh image, one
# replay at a time (replay.lock). REPLAY_ARCH=x86_64 (default: the game's own, under Rosetta: it
# matches a capture) or arm64 (native; integer clears of `inf` convert otherwise there).
# The capture is game data: it stays under $NV_WORK. Default capture: capture-1780.
set -u
wt="$(cd "${1:?usage: replay.sh <worktree> [capture] [baseline result.tsv] [-- options]}" && pwd)"; shift
data="${NV_WORK:-$HOME/native-victory}"
capture="${1:-$data/captures/capture-1780}"; [[ $# -gt 0 ]] && shift
capture="${capture%/}"
baseline="${1:-}"; [[ $# -gt 0 ]] && shift
[[ "${1:-}" == "--" ]] && shift
arch="${REPLAY_ARCH:-x86_64}"
# SCRUB=1 (default): textures the frame writes start as 0xab bytes, not as the previous frame left
# them (a dropped writer then shows). Baseline and changed run must use the same setting.
scrub=""; [[ "${SCRUB:-1}" == 1 ]] && scrub="--scrub-written"
# Built on this Mac into the external disk (AGENT-RULES 10).
tdir="${CARGO_TARGET_DIR:-${NV_WORK:-$HOME/native-victory}/targets/$(git -C "$wt" rev-parse --abbrev-ref HEAD | tr / -)}"
if [[ "$arch" == arm64 ]]; then target=""; built="$tdir/release/victory"; else target="--target x86_64-apple-darwin"; built="$tdir/x86_64-apple-darwin/release/victory"; fi
(cd "$wt" && CARGO_TARGET_DIR="$tdir" nice cargo +1.98.1 build --release -j8 $target -p victory 2>&1 | grep -E '^error' -A8)
test -x "$built" || exit 5
bin="$built"
# The replay's own shader cache (translations, Metal libraries, pipeline archive): game runs beside
# it rewrite theirs. Seeded once from the user's (an APFS clone, no copy).
export VICTORY_CACHE_DIR="$data/replay-cache"
if [[ ! -d "$VICTORY_CACHE_DIR/native-shaders" ]]; then
  mkdir -p "$VICTORY_CACHE_DIR"
  cp -cR "$HOME/.cache/victory/cache/native-shaders" "$VICTORY_CACHE_DIR/" 2>/dev/null || mkdir -p "$VICTORY_CACHE_DIR/native-shaders"
fi
commit=$(git -C "$wt" rev-parse --short HEAD)
dirty=$(git -C "$wt" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
# Outputs on the external disk (AGENT-RULES 9): <OUT_ROOT>/<capture name>/replay-...
mkdir -p "${OUT_ROOT:-${NV_WORK:-$HOME/native-victory}/replays}/$(basename "$capture")"
out="${OUT_ROOT:-${NV_WORK:-$HOME/native-victory}/replays}/$(basename "$capture")/replay-$commit$([[ $dirty != 0 ]] && echo "-dirty")-$arch${scrub:+-scrub}${OUT_SUFFIX:+-$OUT_SUFFIX}"
# Through the shared game lock (a replay counts as one game instance), never two replays at once.
"$data/tools/gamelock.sh" image /usr/bin/lockf -k "$data/replay.lock" /usr/bin/time -l "$bin" replay "$capture" --out "$out" $scrub --passes "${PASSES:-1}" "$@" \
  > "$out.log" 2>&1
rc=$?
grep -E '^(replay [0-9]|Error)|real|peak memory footprint' "$out.log"
grep -E '^(summary|time|first_divergence)' "$out/result.tsv" 2>/dev/null
# NOISE=1: this replay ran the baseline's own code; what it moved is noise to allow from now on.
[[ -n "$baseline" && "${NOISE:-0}" == 1 ]] && "$bin" replay "$baseline" --noise "$out/result.tsv"
[[ -n "$baseline" ]] && "$bin" replay "$baseline" --compare "$out/result.tsv" ${WATCH:+--watch "$WATCH"}
echo "results: $out/result.tsv"
echo "contact sheet: $out/index.html"
exit $rc
