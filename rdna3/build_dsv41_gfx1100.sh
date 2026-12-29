#!/bin/bash
# Build the DeepSeek-V4.1 engine (strata-dsv41, src/dsv41) for Linux gfx1100 (HIP), with the native CPU experts.
#
#   rdna3/build_dsv41_gfx1100.sh            build (incremental)
#   rdna3/build_dsv41_gfx1100.sh --verify   build, then check the binary; no GPU, no model
#
# Pinned: ROCm 7.1.0, llvm/HIP from it; cmake and ninja by wheel hash; llama.cpp (ggml) by the commit in
# third_party/ggml/VERSION.txt. The first run downloads the last three (PyPI, GitHub) into BUILD_DIR.
# A llama.cpp or tools directory in BUILD_DIR that is not the pinned one stops the build; it is never deleted.
# Needs to build: ROCm 7.1.0 with hip-dev, hipblas-dev, rocm-llvm and rocm-device-libs, g++, git, python3 with venv.
# Needs to run: hip-runtime-amd and hipblas; hipblas loads rocblas, rocsolver and hipblaslt, so these are needed too.
# --verify prints every library the binary resolves to and fails if one is missing.
#
# Environment:
#   ROCM_ROOT        default /opt/rocm
#   ROCM_VERSION     default 7.1.0; another value builds with that ROCm instead (not checked here)
#   BUILD_DIR        default <repo>/build-dsv41-gfx1100
#   JOBS             default 16; a positive decimal integer, anything else is refused. Lowered to the number of
#                    available CPUs and to 32, the most this script starts on a shared machine
#   BUILD_TIMEOUT    seconds for the compile, default 3600
#   STRATA_PORTABLE  default ON: ggml's CPU rows for any AVX2 CPU (Strata's own AVX-512 kernels are chosen at run
#                    time). OFF compiles ggml for this machine's CPU: the binary may not run on another one.
set -euo pipefail

ARCH=gfx1100
VERIFY=0
case "${1:-}" in
  "") ;;
  --verify) VERIFY=1 ;;
  *) echo "usage: $0 [--verify]" >&2; exit 2 ;;
esac
die() { echo "build_dsv41: $*" >&2; exit 1; }

# checked as text before any arithmetic, and before anything is created
JOBS=${JOBS-16}
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive decimal integer, not '$JOBS'"
MAX_JOBS=32; CPUS=$(nproc); [ "$CPUS" -ge "$MAX_JOBS" ] || MAX_JOBS=$CPUS
# more than 4 digits is above the maximum, and may be too long for the shell's integers
[ "${#JOBS}" -le 4 ] && [ "$JOBS" -le "$MAX_JOBS" ] || JOBS=$MAX_JOBS

SRC=$(cd "$(dirname "$0")/.." && pwd -P)
R=$(readlink -f "${ROCM_ROOT:-/opt/rocm}") || die "no ROCm at ${ROCM_ROOT:-/opt/rocm}"
WANT_ROCM=${ROCM_VERSION:-7.1.0}
B=${BUILD_DIR:-$SRC/build-dsv41-gfx1100}
mkdir -p "$B"; B=$(cd "$B" && pwd -P)   # physical, as git reports it
PORTABLE=${STRATA_PORTABLE:-ON}
BIN=$B/out/strata-dsv41

# ---- prerequisites
for t in git python3 g++ readelf timeout; do command -v "$t" >/dev/null || die "$t not found"; done
CLANG=$R/lib/llvm/bin/clang++
BITCODE=$R/amdgcn/bitcode; [ -d "$BITCODE" ] || BITCODE=$R/lib/llvm/amdgcn/bitcode
for f in "$CLANG" "$BITCODE" "$R/lib/cmake/hip-lang/hip-lang-config.cmake" "$R/lib/cmake/hipblas/hipblas-config.cmake"; do
  [ -e "$f" ] || die "ROCm at $R has no ${f#"$R"/}"
done
HAVE_ROCM=$(cut -d- -f1 "$R/.info/version" 2>/dev/null || echo unknown)
[ "$HAVE_ROCM" = "$WANT_ROCM" ] || die "ROCm at $R is $HAVE_ROCM, not $WANT_ROCM (set ROCM_ROOT or ROCM_VERSION)"

# removed on exit: only a directory this run created itself (an unfinished download, the scratch of --verify)
OWN=
trap '[ -z "$OWN" ] || rm -rf "$OWN"' EXIT

T=$B/tools
if ! "$T/bin/cmake" --version 2>/dev/null | grep '4\.4\.3' >/dev/null || ! "$T/bin/ninja" --version 2>/dev/null | grep '^1\.13\.2' >/dev/null; then
  [ ! -e "$T" ] && [ ! -L "$T" ] || die "$T exists without the pinned cmake and ninja; move it away or set another BUILD_DIR"
  OWN=$T
  python3 -m venv "$T"
  # the versions of requirements-build.txt, x86_64 Linux wheels
  "$T/bin/pip" install -q --disable-pip-version-check --require-hashes --only-binary :all: -r /dev/stdin <<'EOF'
cmake==4.4.3 --hash=sha256:bae3c4954623ec4d62e62c70443f0da7988b733111c2871fcc6a31ead5137e20
ninja==1.13.2 --hash=sha256:65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c
EOF
  OWN=
fi

GGML=$B/llama.cpp
GGML_COMMIT=$(cut -d' ' -f1 "$SRC/third_party/ggml/VERSION.txt")
if [ ! -e "$GGML" ] && [ ! -L "$GGML" ]; then
  OWN=$(mktemp -d "$B/llama.cpp.new.XXXXXX")
  git init -q "$OWN"
  git -C "$OWN" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$GGML_COMMIT"
  git -C "$OWN" checkout -q --detach "$GGML_COMMIT"
  mv -T "$OWN" "$GGML"; OWN=
fi
[ "$(git -C "$GGML" rev-parse --show-toplevel HEAD 2>/dev/null)" = "$GGML"$'\n'"$GGML_COMMIT" ] ||
  die "$GGML is not a git checkout of commit $GGML_COMMIT; left as it is: move it away or set another BUILD_DIR"
[ -z "$(git -C "$GGML" status --porcelain)" ] || die "$GGML differs from commit $GGML_COMMIT"

# ---- configure and build
BUILD_ID=$(git -C "$SRC" describe --always --dirty --abbrev=9 --exclude='*' 2>/dev/null || echo unknown)
LOG=$B/build.log
{
  echo "== $(date -u +%FT%TZ) source $BUILD_ID, ROCm $HAVE_ROCM at $R, arch $ARCH, ggml $GGML_COMMIT, portable $PORTABLE, jobs $JOBS"
  "$CLANG" --version | sed -n 1p
  g++ --version | sed -n 1p
  "$T/bin/cmake" --version | sed -n 1p
} | tee -a "$LOG"   # appended: an incremental run keeps the full build above it
START=$SECONDS
run() { "$@" >> "$LOG" 2>&1 || { rc=$?; tail -n 40 "$LOG" >&2; die "failed ($rc): $1 ${2:-}; log $LOG"; }; }
run "$T/bin/cmake" -S "$SRC" -B "$B/out" -G Ninja -DCMAKE_MAKE_PROGRAM="$T/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=$ARCH \
  -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE="$PORTABLE" -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GGML_DIR="$GGML" -DSTRATA_BUILD_ID="$BUILD_ID" \
  -DCMAKE_HIP_COMPILER="$CLANG" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$BITCODE"
run timeout "${BUILD_TIMEOUT:-3600}" nice -n 10 "$T/bin/cmake" --build "$B/out" --target strata-dsv41 -j "$JOBS"
echo "built in $((SECONDS - START)) s" | tee -a "$LOG"
echo "binary $BIN"
echo "log    $LOG"
[ "$VERIFY" = 1 ] || exit 0

# ---- verify: what the file is, not what it does on a GPU
X=$(mktemp -d); OWN=$X
ok() { echo "ok: $*"; }

V=$("$BIN" --version) || die "--version failed"
[[ "$V" == "strata-dsv41 "*" build $BUILD_ID" ]] || die "unexpected version: $V"
ok "$V, sha256 $(sha256sum "$BIN" | cut -d' ' -f1)"

readelf -dW "$BIN" > "$X/dyn"
for l in libamdhip64 libhipblas; do grep -q "NEEDED.*\[$l\.so" "$X/dyn" || die "$l is not linked"; done
! grep -Eqi 'NEEDED.*(cuda|cublas|nvidia)' "$X/dyn" || die "a CUDA library is linked"
ldd "$BIN" > "$X/ldd" || die "ldd failed"
! grep 'not found' "$X/ldd" >&2 || die "unresolved runtime libraries"
for l in libamdhip64 libhipblas librocblas librocsolver libhipblaslt; do
  grep -q "^[[:space:]]*$l\.so.* => /" "$X/ldd" || die "$l is not among the runtime libraries"
done
ok "all $(grep -c ' => /' "$X/ldd") runtime libraries resolve:"
awk '$2 == "=>" {print "    " $1 " " $3}' "$X/ldd"

# every device code object in the file, taken out of the fat binary
ln -s "$BIN" "$X/engine"
(cd "$X" && "$R/lib/llvm/bin/llvm-objdump" --offloading engine > objs 2>&1) || die "llvm-objdump --offloading failed"
N=0; K=0
for o in "$X"/engine.*amdgcn*; do
  [ -s "$o" ] || continue
  "$R/lib/llvm/bin/llvm-readelf" -h "$o" > "$X/head"
  grep -Eq "Flags:.*[ ,]$ARCH(,|\$)" "$X/head" || die "a code object is not $ARCH: $(grep Flags "$X/head")"
  N=$((N + 1))
  K=$((K + $("$R/lib/llvm/bin/llvm-readelf" -sW --dyn-syms "$o" | awk '$8 ~ /\.kd$/ {print $8}' | sort -u | wc -l)))
done
[ "$N" -gt 0 ] && [ "$K" -gt 0 ] || die "no $ARCH device code in the binary"
ok "$N device code objects, all $ARCH, $K kernels"

# the CPU lane: ggml's rows and Strata's own kernels are in the file
nm -C "$BIN" > "$X/sym"
for s in ggml_get_type_traits_cpu 'strata::kernels::cpu::cpu_avx512_ok'; do
  grep -q " [Tt] $s" "$X/sym" || die "native CPU experts: no $s"
done
ok "native CPU experts linked (ggml-cpu, strata_kernels_cpu)"
echo "verified; not run on a GPU"
