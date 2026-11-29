#!/bin/bash
# An Xcode GPU frame capture (.gputrace) of a replay: every draw and dispatch of the frame (or of
# a pass snapshot), the bound textures and buffers, shader source and GPU timings, in Xcode's
# Metal debugger. Each title list is a command buffer in a debug group named
# "exec <n> list <m>: <programs>"; program names come from a TSV read at run time.
#   tools/macos/gputrace.sh <worktree> <capture or snapshot dir> <out.gputrace> [names.tsv] [-- replay options]
# A snapshot (made by snap.sh cut) is played (`--play`); a capture is replayed whole (~28 GB).
# Runs on THIS Mac through gamelock.sh image and replay.lock, with MTL_CAPTURE_ENABLED=1 (Metal
# only writes a trace document when that is set). Builds into the external disk (AGENT-RULES 10).
# The trace holds game data: keep it on the external disk (${NV_WORK:-$HOME/native-victory}/gputrace),
# never in a repository, and open it yourself: `open -a Xcode <file.gputrace>`.
set -u
wt="$(cd "${1:?usage: gputrace.sh <worktree> <capture or snapshot dir> <out.gputrace> [names.tsv] [-- options]}" && pwd)"; shift
src="$(cd "${1:?capture or snapshot dir}" && pwd)"; shift
trace="${1:?out.gputrace}"; shift
names=""; if [[ $# -gt 0 && "$1" != "--" ]]; then names="$1"; shift; fi
[[ "${1:-}" == "--" ]] && shift
data="${NV_WORK:-$HOME/native-victory}"
tdir="${CARGO_TARGET_DIR:-${NV_WORK:-$HOME/native-victory}/targets/$(git -C "$wt" rev-parse --abbrev-ref HEAD | tr / -)}"
bin="$tdir/x86_64-apple-darwin/release/victory"
(cd "$wt" && CARGO_TARGET_DIR="$tdir" nice cargo +1.98.1 build --release -j8 --target x86_64-apple-darwin -p victory 2>&1 | grep -E '^error' -A8)
test -x "$bin" || exit 5
export VICTORY_CACHE_DIR="$data/replay-cache"
export MTL_CAPTURE_ENABLED=1
play=""; grep -q '^snapshot = ' "$src/manifest.txt" 2>/dev/null && play="--play"
mkdir -p "$(dirname "$trace")"
log="${trace%.gputrace}.log"
"$data/tools/gamelock.sh" image /usr/bin/lockf -k "$data/replay.lock" /usr/bin/time -l "$bin" replay "$src" $play --out "${trace%.gputrace}.replay" --gputrace "$trace" ${names:+--names "$names"} "$@" > "$log" 2>&1
rc=$?
grep -E '^(replay|play|Error)|GPU capture|real|peak memory footprint' "$log"
echo "trace: $trace ($(du -sh "$trace" 2>/dev/null | cut -f1))"
exit $rc
