#!/bin/bash
# Check the runtime bundle end to end without a GPU: clone HEAD, build and package it afresh, then run the tests.
#
#   rdna3/runtime/verify.sh       everything goes to <repo>/build-runtime-gfx1100/, which git ignores
#
# The engine comes from a clean clone of HEAD, so uncommitted work in this tree is never in the binary; bundle.py and the
# probe are the ones next to this script, and the manifest says whether they equal the commit's (packager.from_same_commit).
# Kept for the next run: the pinned cmake, ninja and llama.cpp (the first run downloads them), and the last bundle.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd -P)
SRC=$(cd "$HERE/../.." && pwd -P)
W=$SRC/build-runtime-gfx1100
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$W"
exec 9> "$W/lock"
flock -n 9 || { echo "verify: another run is using $W" >&2; exit 1; }
# only what this script and create made
rm -rf "$W/src" "$W/build/out" "$W/bundle"
git clone -q --shared --no-checkout "$SRC" "$W/src"
git -C "$W/src" checkout -q --detach "$(git -C "$SRC" rev-parse HEAD)"

# the strictest umask, and the portable build that the tests expect
(umask 077; STRATA_PORTABLE=ON python3 "$HERE/bundle.py" create --source "$W/src" --build-dir "$W/build" --out "$W/bundle")
python3 "$HERE/tests/test_timeout.py"
BUNDLE=$W/bundle BUNDLE_SOURCE=$W/src python3 "$HERE/tests/runtime_tests.py"
[ -z "$(git -C "$SRC" status --porcelain -- "$W")" ] || { echo "verify: the output is not ignored by git" >&2; exit 1; }
echo "verified; not run on a GPU. On the 8-GPU host: python3 bundle.py smoke <bundle>"
