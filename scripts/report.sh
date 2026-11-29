#!/bin/bash
# report.sh: turns a run log into a short report that is safe to paste in an issue.
#
#   scripts/report.sh <victory.log> [--profile <dir>]
#
# Allowlist, not denylist: only the facts below are extracted; every other line of the log is
# ignored. Nothing is copied from the log verbatim except refused-shader reasons and oracle GATE
# lines, and the final output goes through the same name/path/secret patterns as scripts/guard.sh.
# If anything matches, nothing is printed and the exit status is 2.
#
# Kept: commit, VICTORY_* switches (values of a safe shape only), console profile, chip/memory/
# macOS (sysctl, sw_vers), stats summary from the victory_gpu::stats lines, refused shaders
# (stage, hash, reason), crash (exception code, image offset, which image, world reached, seconds),
# oracle GATE lines and verdict counts, and the numeric table of a profile directory.
# Works with bash 3.2 (macOS). No mapfile, no associative arrays.
set -u
export LC_ALL=C

here=$(cd "$(dirname "$0")" && pwd)
log=""; prof=""
while [ $# -gt 0 ]; do
  case "$1" in
    --profile) prof="${2:-}"; shift 2 || break ;;
    -h|--help) echo "usage: report.sh <victory.log> [--profile <dir>]"; exit 0 ;;
    *) log="$1"; shift ;;
  esac
done
[ -n "$log" ] && [ -f "$log" ] || { echo "usage: report.sh <victory.log> [--profile <dir>]" >&2; exit 64; }

esc=$(printf '\033')
clean() { sed "s/${esc}\\[[0-9;]*m//g" "$log"; }

# ---- stats: one "metric value" line per stats row and metric -------------------------------------
rows=$(clean | awk '
/victory_gpu::stats: stats / {
  delete kv
  for (i = 1; i <= NF; i++) { p = index($i, "="); if (p > 1) kv[substr($i, 1, p - 1)] = substr($i, p + 1) }
  n++
  if (kv["fps"] + 0 > 0) {
    live++
    print "frame_ms", kv["frame_ms"]; print "fps", kv["fps"]; print "draws", kv["draws"]
    print "dispatches", kv["dispatches"]; print "gpu_busy_pct", kv["gpu_busy_pct"]
    print "cpu_cores", kv["cpu_cores"]
  }
  print "footprint_mib", kv["footprint_mib"]; print "resident_mib", kv["resident_mib"]
  print "refused", kv["shaders_refused"]; print "dropped_sum", kv["dropped"]
  if (kv["commit"] ~ /^[0-9a-f]{7,40}$/) commit = kv["commit"]
  if (kv["console"] ~ /^[a-z0-9-]+$/) console = kv["console"]
  td = kv["top_drop"]
  if (td != "none" && match(td, /^[A-Za-z0-9_]+:[0-9]+$/)) { split(td, a, ":"); drop[a[1]] += a[2] }
}
END {
  print "n_rows", n + 0; print "n_live", live + 0
  if (commit != "") print "commit", commit
  if (console != "") print "console_tag", console
  for (k in drop) print "dropreason " k, drop[k]
}')

val() { printf '%s\n' "$rows" | awk -v m="$1" '$1 == m { print $2 }'; }
# quantile of metric $1 at fraction $2 (nearest rank)
quant() { val "$1" | sort -n | awk -v q="$2" '{ v[NR] = $1 } END { if (NR) { i = int((NR - 1) * q + 0.5) + 1; printf "%.1f", v[i] } else printf "n/a" }'; }
maxv() { val "$1" | sort -n | tail -1; }
sumv() { val "$1" | awk '{ s += $1 } END { printf "%d", s }'; }

nrows=$(val n_rows); nlive=$(val n_live)
commit=$(val commit | tail -1)
if [ -z "$commit" ]; then commit=$(git -C "$here" rev-parse --short HEAD 2>/dev/null || true); fi
[ -n "$commit" ] || commit="unknown"

out=$(
echo "== report.sh: run summary =="
echo "commit: $commit"
sw=""
for v in $(env | sed -n 's/^\(VICTORY_[A-Z0-9_]*\)=.*/\1/p' | sort); do
  x=$(printenv "$v")
  if printf '%s' "$x" | grep -Eq '^[A-Za-z0-9_.,:+-]{0,40}$'; then sw="$sw $v=$x"; fi
done
echo "switches:${sw:- (none set in this shell)}"
console=$(clean | sed -n 's/^console  *\(Xbox Series [SX]\)$/\1/p' | head -1)
[ -n "$console" ] || console=$(val console_tag | tail -1)
echo "console profile: ${console:-unknown}"
chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)
mem=$(sysctl -n hw.memsize 2>/dev/null | awk '{ printf "%d GB", $1 / 1073741824 }')
osv=$(sw_vers -productVersion 2>/dev/null || echo unknown)
echo "machine: $chip, ${mem:-unknown}, macOS $osv"

echo
echo "== stats ($nlive live rows of ${nrows:-0}) =="
if [ "${nrows:-0}" -eq 0 ]; then
  echo "no victory_gpu::stats lines (run with VICTORY_STATS_LOG=1)"
else
  echo "frame ms: median $(quant frame_ms 0.5), p95 $(quant frame_ms 0.95)"
  echo "fps: median $(quant fps 0.5)"
  echo "draws per row: median $(quant draws 0.5); dispatches per row: median $(quant dispatches 0.5)"
  top=$(printf '%s\n' "$rows" | awk '$1 == "dropreason" { print $3, $2 }' | sort -rn | head -1)
  if [ -n "$top" ]; then topr="${top#* } (${top%% *})"; else topr="none"; fi
  echo "dropped: $(sumv dropped_sum) total; top reason: $topr"
  echo "shaders refused: $(maxv refused)"
  echo "memory MiB: footprint max $(maxv footprint_mib), resident max $(maxv resident_mib)"
  echo "busy: GPU median $(quant gpu_busy_pct 0.5) %, CPU median $(quant cpu_cores 0.5) cores"
fi

echo
echo "== refused shaders (stage, hash, reason) =="
clean | awk '
/title shader refused; its work is dropped/ {
  s = $0; sub(/^.*shader="/, "", s); q = index(s, "\""); sh = substr(s, 1, q - 1)
  r = $0; sub(/^.*reason=/, "", r)
  # "mesh <hash> pixel <hash>" or "compute <hash>": stage/hash pairs only
  if (sh !~ /^([a-z]+ [0-9a-f]+ ?)+$/) next
  print "- " sh " : " r
}' | sort -u | head -40

echo
echo "== crash =="
clean | awk '
/^20[0-9][0-9]-[0-9][0-9]-[0-9][0-9]T/ {
  t = substr($1, 12, 12); split(t, h, ":"); cur = h[1] * 3600 + h[2] * 60 + h[3]
  if (!first) first = cur
}
/the world began at row/ && !world { world = cur; hasworld = 1 }
/panicked at crates\/[a-z0-9_-]+\/src\// {
  if (match($0, /crates\/[a-z0-9_-]+\/src\/[A-Za-z0-9_\/]+\.rs:[0-9]+/)) panic = substr($0, RSTART, RLENGTH)
}
/VIctory: unhandled exception 0x[0-9a-fA-F]+ at / {
  code = $0; sub(/^.*exception /, "", code); sub(/ .*$/, "", code)
  where = $0; sub(/^.*exception 0x[0-9a-fA-F]+ at /, "", where); sub(/[ \[].*$/, "", where)
  crashed = 1; ct = cur
  if (where ~ /^image\+0x[0-9a-fA-F]+$/) { off = where; img = "title image" }
  else if (match(where, /^[A-Za-z0-9_.-]+\.dylib\+0x[0-9a-fA-F]+$/)) { off = where; sub(/^[^+]*/, "", off); img = where; sub(/\+.*$/, "", img); img = "runtime " img; off = "image" off }
  else { off = "unknown"; img = "unknown" }
}
END {
  if (!crashed && panic == "") { print "no crash line found"; exit }
  if (crashed) {
    print "exception: " code
    print "offset: " off
    print "image: " img
    if (hasworld) printf "world reached: yes, crash %d s after it\n", ct - world
    else printf "world reached: no marker in the log (needs VICTORY_PROFILE=1); crash %d s after the first log line\n", ct - first
  }
  if (panic != "") print "panic at: " panic
}'

echo
echo "== oracle =="
og=$(clean | grep -E '^GATE (strict|interval): pass [0-9]+ / fail [0-9]+ ' | head -4)
fv=$(clean | awk '/^FAIL (strict|interval) [A-Za-z0-9_<>=.-]+ [0-9a-f]+( |$)/ { c[$2 " " $3]++ } END { for (k in c) print "verdict " k ": " c[k] " hashes" }' | sort)
if [ -n "$og$fv" ]; then
  [ -n "$og" ] && echo "$og"
  [ -n "$fv" ] && echo "$fv"
else
  echo "none in the log"
fi

if [ -n "$prof" ]; then
  echo
  echo "== profile summary =="
  if [ -f "$prof/profile-summary.txt" ]; then
    grep -E '^(frames [0-9]+|world frames from row [0-9]+|[A-Za-z_ ()/.-]{1,40}([[:space:]]+[0-9]+(\.[0-9]+)?){1,3})$' "$prof/profile-summary.txt" | head -60
  else
    echo "no profile-summary.txt in the profile directory"
  fi
fi
)

# ---- redact, then self-check with guard.sh's own patterns ----------------------------------------
out=$(printf '%s\n' "$out" | sed -E 's#(/Users|/Volumes|/home|/private|/var|/tmp|/opt|/System)(/[^ ,;:"'"'"')]*)+#<path>#g; s#[A-Za-z]:\\[^ ,;"]*#<path>#g')

fail() { echo "report.sh: refusing to print: $1" >&2; exit 2; }
for var in BAD_TITLE BAD_NAMES BAD_PATHS BAD_IP BAD_EMAIL OK_EMAIL BAD_SECRET BAD_EXT; do
  line=$(grep "^$var='" "$here/guard.sh") || fail "pattern $var missing from scripts/guard.sh"
  eval "$line"
done
printf '%s\n' "$out" | grep -Eq "$BAD_TITLE" && fail "game title or studio name (BAD_TITLE)"
printf '%s\n' "$out" | grep -Eq "$BAD_NAMES" && fail "game or SDK internal name (BAD_NAMES)"
printf '%s\n' "$out" | grep -Eq "$BAD_PATHS" && fail "absolute personal path (BAD_PATHS)"
printf '%s\n' "$out" | grep -Eq "$BAD_IP" && fail "private IP address (BAD_IP)"
if printf '%s\n' "$out" | grep -Eo "$BAD_EMAIL" | grep -Eqv "$OK_EMAIL"; then fail "email address (BAD_EMAIL)"; fi
printf '%s\n' "$out" | grep -Eq "$BAD_SECRET" && fail "secret-looking token (BAD_SECRET)"
printf '%s\n' "$out" | grep -Eiq '[A-Za-z0-9_-]+\.(exe|dll|rpf|xvd|xvc|pak|ttpf|pdb|pkg)\b' && fail "title file name (extension rule)"
printf '%s\n' "$out" | grep -Eq '[0-9a-f]{16}( [0-9a-f]{16}){3,}' && fail "hex dump (runs of qwords)"
printf '%s\n' "$out" | grep -Eq 'writers of|WER|r[a-d]x=|rsp=' && fail "register dump, writers-of or WER text"
for w in "${USER:-}" "$(hostname -s 2>/dev/null)" "$(id -un 2>/dev/null)"; do
  [ ${#w} -ge 3 ] && printf '%s\n' "$out" | grep -Fiq -- "$w" && fail "user or host name"
done
printf '%s\n' "$out" | grep -Eiq '[A-Za-z0-9-]+\.local\b' && fail "host name (.local)"

printf '%s\n' "$out"
