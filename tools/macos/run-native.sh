#!/bin/bash
# Runs the game natively and keeps a log you can attach to a tester report.
# Usage: tools/macos/run-native.sh [--headless] [--seconds N] [--console series-x|series-s] <game folder or .exe>
#   --headless            no window; frames go to an offscreen layer
#   --seconds N, --seconds=N stop the run after N decimal seconds (default: run until you close it)
#   --console MODEL       console model reported to the game (default: series-s on <=16 GB Macs, else series-x)
# Not to make the Mac unusable: the game runs under `nice -n 5` (VICTORY_NICE=0 turns it off) and
# VICTORY_CPU_BUDGET=10 caps every host thread pool and the processor count the title sees
# (set it to another number, or empty for no cap). tools/gamelock.sh fps runs set both off.
# Extra VICTORY_* variables in your environment are passed through
# (see docs/native-host.md, "Bring-up diagnostics").
set -uo pipefail

headless=()
seconds=0
console=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) headless=(--headless); shift ;;
    --seconds)
      [[ $# -ge 2 ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
      seconds="$2"; shift 2 ;;
    --seconds=*) seconds="${1#--seconds=}"; shift ;;
    --console)
      [[ -n "${2:-}" && "$2" != -* ]] || { echo "--console requires a model" >&2; exit 2; }
      console="$2"; shift 2 ;;
    --console=) echo "--console requires a model" >&2; exit 2 ;;
    --console=*) console="${1#--console=}"; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) break ;;
  esac
done
[[ "$seconds" =~ ^[0-9]+$ ]] || { echo "--seconds requires a non-negative decimal integer" >&2; exit 2; }
decimal_seconds=$((10#$seconds))
# Bash silently wraps overflowing integers, which could disable or shorten the timer.
[[ "$seconds" =~ ^0*$decimal_seconds$ ]] || { echo "--seconds exceeds the timer range" >&2; exit 2; }
[[ $# -eq 1 ]] || { sed -n 2,12p "$0"; exit 2; }

ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
if [[ -z "$console" ]]; then
  # Series X reports 13.5 GiB of title memory, which exceeds Metal's working
  # set on 16 GB Macs (#8). Default <=16 GB Macs to Series S (7.6 GiB).
  if (( ram_gb <= 16 )); then
    console="series-s"
  else
    console="series-x"
  fi
fi

target="$1"
if [[ -d "$target" ]]; then
  exe=$(find "$target" -maxdepth 1 -iname 'game_*master.exe' | head -1)
  [[ -n "$exe" ]] || { echo "No game_*master.exe found in $target"; exit 2; }
else
  exe="$target"
fi
[[ -f "$exe" ]] || { echo "Not a file: $exe"; exit 2; }
# Absolute before moving to the repo root, so a relative game path still works.
exe="$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")"
cd "$(dirname "$0")/../.."

source tools/macos/native-binary.sh
bin=$(native_binary) || exit 2
[[ -x "$bin" ]] || { echo "victory is not executable at $bin: run tools/macos/native-setup.sh first"; exit 2; }

# Host speed (measured 2.42 -> 2.76 fps mean on one binary, picture unchanged): the submit thread
# and the lock changes only help together. Set either empty to turn it off.
export VICTORY_SUBMIT_THREAD="${VICTORY_SUBMIT_THREAD-1}"
export VICTORY_LOCK_CHANGES="${VICTORY_LOCK_CHANGES-1}"
# Changes that move work out of the host's one lock, and the timer's wake-ups, did not raise the
# frame rate when measured (1.9 against 2.0 fps, 27 Nov) and one unit test fails now and then with
# them on: off here unless asked for, until the change that needs them is in. The table memo
# stays on (same output, tested). VICTORY_LOCK_CHANGES=1 turns them all on.
if [[ "${VICTORY_LOCK_CHANGES:-0}" != 1 ]]; then
  for v in VICTORY_DEFER_MIRRORS VICTORY_UNLOCKED_ROOT_ARGS VICTORY_DEFER_LIST_RESETS \
           VICTORY_TABLE_CHECK_ONCE VICTORY_TIMER_WAKES VICTORY_RAISE_BEFORE_PUMP \
           VICTORY_MEMORY_TABLE_ONCE VICTORY_PLAIN_RECORD_READS; do
    [[ -n "${!v:-}" ]] || export "$v=0"
  done
fi

mkdir -p runs || exit 1
run_dir=$(mktemp -d "runs/$(date +%Y%m%d-%H%M%S)-XXXXXX") || exit 1
log="$run_dir/victory.log"
{
  echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${ram_gb} GB, console=${console}"
  echo "# commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} > "$log"

# Picture defaults, each measured in the game (set the variable empty to turn one off):
# - two compute programs run in the 32-lane fallback, by hash: 0c028454b58543f0 (chosen depth
#   and the per-tile range; exact there with the slot merges) and fb9c7f430da14c4c (a 128x128
#   target the lit scene's warm light depends on). A reference interpreter of the console's
#   code finds both bit-for-bit equal to the console in that mode.
# - the mesh programs over Metal's 32,768-byte output limit are fitted.
# - compute dispatches overlap between the title's barriers, as on the console.
export VICTORY_WAVE_FALLBACK_HASHES="${VICTORY_WAVE_FALLBACK_HASHES-0c028454b58543f0,fb9c7f430da14c4c}"
export VICTORY_MESH_FIT="${VICTORY_MESH_FIT-1}"
export VICTORY_CONCURRENT_DISPATCH="${VICTORY_CONCURRENT_DISPATCH-1}"
# Integer clear colours follow D3D's rule in the host (inf into R32Uint is 0xFFFFFFFF), which is
# what the console and a native arm64 Metal process do. A replay of one frame both ways shows the
# x86 Metal values (inf becomes 0) leave a per-tile buffer's downstream target empty.
# VICTORY_INT_CLEAR=x86 restores those values.
export VICTORY_GUESS_GRAPHICS="${VICTORY_GUESS_GRAPHICS:-1}"
# Press Enter (the pad's A) every 2 s from 4 s to 80 s unless VICTORY_KEYS is set.
export VICTORY_KEYS="${VICTORY_KEYS:-$(seq 4 2 80 | sed 's/$/:Enter/' | paste -sd, -)}"
export VICTORY_CPU_BUDGET="${VICTORY_CPU_BUDGET-10}"
export VICTORY_MUTE="${VICTORY_MUTE-1}"
nice_cmd=()
[[ "${VICTORY_NICE-5}" == 0 ]] || nice_cmd=(nice -n "${VICTORY_NICE-5}")
echo "Running $exe (console=$console)"
echo "Log: $log"

${nice_cmd[@]+"${nice_cmd[@]}"} "$bin" run --execute --console "$console" ${headless[@]+"${headless[@]}"} --unimplemented zero "$exe" >> "$log" 2>&1 &
pid=$!
timer=""
if (( decimal_seconds > 0 )); then
  ( sleep "$decimal_seconds"; kill "$pid" 2>/dev/null ) &
  timer=$!
fi
# A background job ignores Ctrl-C in a script, so pass it on: stop the game, its
# children (a restarted game) and the timer, or they outlive the script.
stop_timer() {
  [[ -z "$timer" ]] || { pkill -P "$timer" 2>/dev/null; kill "$timer" 2>/dev/null; }
}
trap 'pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null; stop_timer; wait "$pid"; echo; echo "Stopped. Log: $log"; exit 130' INT TERM
wait "$pid"
rc=$?
stop_timer

echo
echo "Exit code $rc. Last lines of the log:"
sed 's/\x1b\[[0-9;]*m//g' "$log" | tail -15 | cut -c1-200
echo
echo "To report: open a Tester report issue and attach $log"
exit "$rc"
