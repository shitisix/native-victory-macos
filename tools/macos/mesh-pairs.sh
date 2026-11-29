#!/bin/bash
# The mesh and pixel pairs a native run logged (`shader="mesh <hash> pixel <hash>"`), one
# `mesh <hash> pixel <hash>` a line, sorted and unique: the `--pairs` file of
# `victory translate --cache --check`.
#   tools/macos/mesh-pairs.sh <run log>... > pairs.txt
# Also takes the meshsize bench's "<mesh> <pixel>" lines.
set -eu
grep -hoE 'mesh [0-9a-f]{16} pixel [0-9a-f]{16}|^[0-9a-f]{16} [0-9a-f]{16}$' "$@" \
  | awk 'NF == 2 { print "mesh " $1 " pixel " $2; next } { print }' | sort -u
