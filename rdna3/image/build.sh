#!/bin/bash
# Build the image from the committed HEAD and its verified engine bundle. Never pushes.
#
#   rdna3/runtime/verify.sh && rdna3/image/build.sh [TAG]     default tag: strata-dsv41-flash1214:<commit>
#   CONTEXT_ONLY=DIR rdna3/image/build.sh                     only write the build context, to the new folder DIR
set -euo pipefail
SRC=$(cd "$(dirname "$0")/../.." && pwd -P)
BUNDLE=${BUNDLE:-$SRC/build-runtime-gfx1100/bundle}
export PYTHONDONTWRITEBYTECODE=1

python3 "$SRC/rdna3/runtime/bundle.py" check "$BUNDLE" --source "$SRC"   # a clean checkout, at the bundle's commit
COMMIT=$(git -C "$SRC" rev-parse HEAD)
if [ -n "${CONTEXT_ONLY:-}" ]; then
    CTX=$CONTEXT_ONLY
    mkdir "$CTX"
else
    CTX=$(mktemp -d)
    trap 'rm -rf "$CTX"' EXIT
fi
mkdir "$CTX/app"
git -C "$SRC" archive "$COMMIT" -- serve strata_control tools rdna3 third_party/project-maya LICENSE requirements.txt \
    | tar -x -C "$CTX/app"
cp -a "$BUNDLE" "$CTX/bundle"
cp "$CTX/app/rdna3/image/Dockerfile" "$CTX/Dockerfile"
chmod -R u=rwX,go=rX "$CTX"   # whatever the umask: the container's user may be another one
[ -z "${CONTEXT_ONLY:-}" ] || { echo "context $CTX"; exit 0; }

TAG=${1:-strata-dsv41-flash1214:$COMMIT}
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --label "org.opencontainers.image.revision=$COMMIT" -t "$TAG" "$CTX"
docker image inspect --format "image $TAG {{.Id}}" "$TAG"
