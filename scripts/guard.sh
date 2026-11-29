#!/bin/bash
# guard.sh: keeps game data, SDK material, personal data and secrets out of the repository.
# Works with bash 3.2 (macOS). No pgrep, no mapfile, no associative arrays.
#
# Usage:
#   scripts/guard.sh --range <rev-range>   check every commit in the range (added lines and files)
#   scripts/guard.sh --commit <rev>        check one commit
#   scripts/guard.sh --tree [<rev>]        check file names, sizes and entropy of a whole tree (default HEAD)
#
# Exit status 0 = clean, 1 = findings. Findings are printed as "commit path: reason".

MAX_BYTES=512000          # 500 KB, binary files
MAX_TEXT_BYTES=2000000    # source and text files
ENTROPY_MIN_BYTES=16384   # entropy is measured on files at least this large
ENTROPY_LIMIT=7.2         # bits per byte; compressed or encrypted data sits above this

# Names that must never appear in added text. Kept as a regex on purpose: this file is the only
# place that lists them, and it is excluded from the content scan (see SELF).
SELF="scripts/guard.sh"
BAD_EXT='\.(exe|dll|rpf|xvd|xvc|pak|snap|dds|bin|ips|xex|msixvc|pdb|pkg)$'
BAD_NAMES='GDKX|Microsoft\.Gaming|XboxGameRuntime|Gaming\.Xbox|GameCore|game_scarlett|MicrosoftGame\.config|Scarlett(Dev|Kit)|XDK'
BAD_TITLE='Grand[ _-]?Theft|GTA[ _-]?(VI|6|V)\b|GTAVI|GTA6|Rockstar|Take[- ]Two|(^|[^t])Leonida|Vice[ _-]City'
BAD_PATHS='/Users/[A-Za-z0-9._-]+|/Volumes/[A-Za-z0-9._-]+|C:\\Users\\|/home/[a-z][a-z0-9_-]+/'
BAD_IP='(^|[^0-9.])(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]{1,3}\.[0-9]{1,3}([^0-9]|$)'
BAD_EMAIL='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}'
OK_EMAIL='@[A-Za-z0-9_]+\.(rs|c|h|py|sh|md|toml)(:|$)|@users\.noreply\.github\.com|noreply@anthropic\.com|@example\.(com|org)|git@github\.com'
BAD_SECRET='gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[A-Za-z0-9]{32,}'
# Mass lifted functions: f_<rva>.<ext> (hex address in the file name)
BAD_LIFT='(^|/)f_[0-9a-fA-F]{5,}\.(c|cc|cpp|h|rs|s|asm|txt)$'
LIFT_LIMIT=1

report() { echo "GUARD $1 $2: $3"; echo x >> "$WORK/fail"; }

entropy() { # $1 = file; prints bits per byte; empty if python3 is missing
  command -v python3 >/dev/null 2>&1 || return 0
  python3 -I - "$1" <<'PY'
import sys, math, collections
d = open(sys.argv[1], 'rb').read()
if not d: print(0); sys.exit()
c = collections.Counter(d)
n = len(d)
print("%.2f" % -sum(v / n * math.log2(v / n) for v in c.values()))
PY
}

# Files that look like data but are the project's own constant tables (docs/asset-policy.md).
ALLOWED_DATA='^crates/victory-formats/src/bcpack-tables\.bin$'

check_blob() { # $1 = label  $2 = path  $3 = blob id
  local label="$1" path="$2" blob="$3" size
  if echo "$path" | grep -Eq "$ALLOWED_DATA"; then return 0; fi
  # Maintainer-reviewed assets, matched by exact content (blob id) and path (.github/reviewed-assets.txt).
  if [ -f .github/reviewed-assets.txt ] && grep -Eq "^$blob $path( |$)" .github/reviewed-assets.txt; then return 0; fi
  size=$(git cat-file -s "$blob" 2>/dev/null) || return 0
  if echo "$path" | grep -Eiq "$BAD_EXT"; then report "$label" "$path" "forbidden extension"; fi
  if [ "$size" -gt "$MAX_BYTES" ]; then
    # Binary files are limited to 500 KB. Source text may be larger, up to MAX_TEXT_BYTES.
    nul=$(git cat-file blob "$blob" | head -c 65536 | LC_ALL=C tr -dc '\000' | wc -c | tr -d ' ')
    if [ "$nul" -gt 0 ]; then report "$label" "$path" "binary blob is $size bytes (limit $MAX_BYTES)"
    elif [ "$size" -gt "$MAX_TEXT_BYTES" ]; then report "$label" "$path" "text blob is $size bytes (limit $MAX_TEXT_BYTES)"; fi
  fi
  if [ "$size" -ge "$ENTROPY_MIN_BYTES" ] && [ "$size" -le 20000000 ]; then
    local f e
    f=$(mktemp "${TMPDIR:-/tmp}/guard.XXXXXX") || return 0
    git cat-file blob "$blob" > "$f"
    if LC_ALL=C grep -q "$(printf '\000')" "$f" 2>/dev/null || [ -n "$(LC_ALL=C tr -d '\11\12\15\40-\176' < "$f" | head -c 64)" ]; then
      e=$(entropy "$f")
      if [ -n "$e" ] && awk -v e="$e" -v l="$ENTROPY_LIMIT" 'BEGIN{exit !(e>l)}'; then
        report "$label" "$path" "high-entropy blob ($e bits/byte)"
      fi
    fi
    rm -f "$f"
  fi
}

check_names_of() { # reads "path" lines on stdin, label in $1
  local label="$1" n=0 p
  while IFS= read -r p; do
    [ -z "$p" ] && continue
    if echo "$p" | grep -Eq "$BAD_LIFT"; then n=$((n + 1)); [ "$n" -gt "$LIFT_LIMIT" ] && report "$label" "$p" "lifted-function file (f_<rva>)"; fi
    if echo "$p" | grep -Eiq "$BAD_TITLE|$BAD_NAMES"; then report "$label" "$p" "game or SDK name in a path"; fi
  done
}

scan_text() { # stdin: "+" lines; $1 label, $2 path
  local label="$1" path="$2" txt
  txt=$(cat)
  [ -z "$txt" ] && return 0
  echo "$txt" | grep -Eq "$BAD_TITLE" && report "$label" "$path" "game title or studio name"
  echo "$txt" | grep -Eq "$BAD_NAMES" && report "$label" "$path" "game or SDK internal name"
  echo "$txt" | grep -Eq "$BAD_PATHS" && report "$label" "$path" "absolute personal path"
  echo "$txt" | grep -Eq "$BAD_IP" && report "$label" "$path" "private IP address"
  if echo "$txt" | grep -Eo "$BAD_EMAIL" | grep -Eqv "$OK_EMAIL"; then report "$label" "$path" "email address"; fi
  echo "$txt" | grep -Eq "$BAD_SECRET" && report "$label" "$path" "secret-looking token"
}

check_commit() {
  local c="$1" label p status blob
  label=$(git rev-parse --short "$c")
  # file-level checks
  git diff-tree --no-commit-id -r --root -M --diff-filter=AMR "$c" | awk '{print $4 "\t" $NF}' > "$WORK/files" 
  cut -f2 "$WORK/files" | check_names_of "$label"
  while IFS="$(printf '\t')" read -r blob p; do
    [ -z "$p" ] && continue
    check_blob "$label" "$p" "$blob"
  done < "$WORK/files"
  # content checks, file by file, added lines only
  cut -f2 "$WORK/files" | while IFS= read -r p; do
    [ "$p" = "$SELF" ] && continue
    case "$p" in .coderabbit.yaml|.gitleaks.toml) continue ;; esac
    git diff-tree -p --no-commit-id --root -M "$c" -- "$p" | grep '^+' | grep -v '^+++' | sed 's/^+//' | scan_text "$label" "$p"
  done
  # gitleaks, when installed
  if command -v gitleaks >/dev/null 2>&1; then
    gitleaks git --log-opts="-1 $c" --no-banner --redact >/dev/null 2>&1 || report "$label" "-" "gitleaks found a secret"
  fi
}

WORK=$(mktemp -d "${TMPDIR:-/tmp}/guard.XXXXXX") || exit 2
trap 'rm -rf "$WORK"' EXIT

mode="${1:---tree}"
case "$mode" in
  --range)
    [ -n "$2" ] || { echo "usage: guard.sh --range <rev-range>"; exit 2; }
    for c in $(git rev-list --reverse "$2"); do check_commit "$c"; done ;;
  --commit)
    [ -n "$2" ] || { echo "usage: guard.sh --commit <rev>"; exit 2; }
    check_commit "$2" ;;
  --tree)
    rev="${2:-HEAD}"
    label=$(git rev-parse --short "$rev")
    git ls-tree -r "$rev" | awk '{print $3 "\t" $4}' > "$WORK/tree"
    cut -f2 "$WORK/tree" | check_names_of "$label"
    while IFS="$(printf '\t')" read -r blob p; do check_blob "$label" "$p" "$blob"; done < "$WORK/tree"
    if command -v gitleaks >/dev/null 2>&1; then
      gitleaks dir . --no-banner --redact >/dev/null 2>&1 || report "$label" "-" "gitleaks found a secret"
    fi ;;
  *) echo "usage: guard.sh --range <revs> | --commit <rev> | --tree [rev]"; exit 2 ;;
esac

if [ -s "$WORK/fail" ]; then echo "guard: FINDINGS"; exit 1; fi
echo "guard: clean"
