#!/usr/bin/env python3
"""Package the DeepSeek-V4.1 engine for gfx1100 with a manifest, and prove a bundle before it is used.  No weights.

    python3 rdna3/runtime/bundle.py create                build the engine afresh from a clean checkout, and package it
    python3 rdna3/runtime/bundle.py check DIR             files, provenance and runtime libraries on this host; no GPU
    python3 rdna3/runtime/bundle.py smoke DIR             check, then run the probe on the GPUs (--devices, default 8)

create runs rdna3/build_dsv41_gfx1100.sh --verify, whose settings (ROCM_ROOT, ROCM_VERSION, JOBS, ...) apply, except
that BUILD_DIR is --build-dir.  It refuses a checkout with any change or untracked file, and a build directory that
already has engine output.  By default everything goes to <repo>/build-runtime-gfx1100/, which git ignores.

A bundle is bin/strata-dsv41, bin/hip_smoke, bundle.py and manifest.json.  The ROCm libraries are NOT in it: the manifest
lists them, and check demands the same ROCm version, every library, and ROCm's own gfx1100 kernel files on the host.
Exit: 0 good, 1 rejected, 2 usage.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = "gfx1100"
SCHEMA = 1
ENGINE, PROBE = "bin/strata-dsv41", "bin/hip_smoke"
FILES = {ENGINE, PROBE, "bundle.py"}
# opened by the libraries at run time, so ldd does not show them
KERNEL_DATA = {"librocblas": "rocblas/library", "libhipblaslt": "hipblaslt/library"}


class Reject(Exception):
    pass


def supervise(argv: list, timeout: float, grace: float, **kw) -> tuple:
    """(exit code, stdout, stderr, None), or (None, stdout so far, stderr so far, what became of it) after the timeout.

    Returns within timeout + grace even if the kill does not end the process, as when the GPU driver does not release it.
    So no pipes, whose end would come only with the process, and no subprocess.run or `with Popen`, which wait for it.
    """
    with open(os.memfd_create("stdout"), "rb") as out, open(os.memfd_create("stderr"), "rb") as err:
        p = subprocess.Popen(argv, stdout=out, stderr=err, **kw)
        fate = None
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            try:
                p.wait(grace)
                fate = "it was killed"
            except subprocess.TimeoutExpired:
                fate = f"cleanup is uncertain: PID {p.pid} may still be running, it did not end {grace} s after the kill"
        except BaseException:
            p.kill()
            raise
        # pread: a surviving process still writes at the offset it shares with us
        texts = [os.pread(f.fileno(), os.fstat(f.fileno()).st_size, 0).decode(errors="replace") for f in (out, err)]
    return (None if fate else p.returncode, *texts, fate)


def run(*argv, timeout=120, grace=15, **kw) -> str:
    argv = [str(a) for a in argv]
    try:
        code, out, err, fate = supervise(argv, timeout, grace, **kw)
    except OSError as e:
        raise Reject(f"{argv[0]} did not run: {e}") from None
    if fate:
        raise Reject(f"{' '.join(argv[:4])} did not end within {timeout} s; {fate}. {(err or out).strip()[-600:]}")
    if code:
        raise Reject(f"{' '.join(argv[:4])} failed ({code}): {(err or out).strip()[-600:]}")
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---- provenance

def checkout_commit(src: Path) -> str:
    """The full commit of a checkout without any change; git-ignored files do not count."""
    top, commit = run("git", "-C", src, "rev-parse", "--show-toplevel", "HEAD").split("\n")[:2]
    if Path(top) != src.resolve():
        raise Reject(f"{src} is not the top of a git checkout")
    dirty = run("git", "-C", src, "status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise Reject(f"the checkout {src} is dirty:\n{dirty[:600].rstrip()}")
    return commit


def check_stamp(version: str, commit: str) -> str:
    """The build id in the engine's --version line, which must be exactly this commit."""
    m = re.fullmatch(r"strata-dsv41 (\S+) build (\S+)", version.strip())
    if not m:
        raise Reject(f"unexpected engine version line: {version.strip()[:200]!r}")
    build_id = m[2]
    if build_id.endswith("-dirty"):
        raise Reject(f"dirty stamp: the engine was built from {build_id}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise Reject(f"not a full commit: {commit!r}")
    if not re.fullmatch(r"[0-9a-f]{9,40}", build_id) or not commit.startswith(build_id):
        raise Reject(f"stale stamp: the engine was built from {build_id}, not from {commit}")
    return build_id


# ---- what the binaries are and need

def check_device_code(binary: Path, rocm: Path) -> int:
    """Every device code object in the file must be for gfx1100."""
    with tempfile.TemporaryDirectory() as t:   # llvm-objdump writes the objects next to its input
        (Path(t) / "x").symlink_to(binary.resolve())
        run(rocm / "lib/llvm/bin/llvm-objdump", "--offloading", "x", cwd=t)
        targets = [p.name.split("amdhsa--", 1)[1] for p in Path(t).iterdir() if "amdhsa--" in p.name]
    wrong = sorted({a for a in targets if a != ARCH})
    if wrong or not targets:
        raise Reject(f"{binary.name} has device code for {', '.join(wrong) or 'no GPU'}, expected {ARCH} only")
    return len(targets)


def libraries(binary: Path) -> dict:
    """soname -> real path of every shared library, as the loader finds them on this host."""
    libs, missing = {}, []
    for line in run("ldd", binary).splitlines():
        m = re.match(r"\s*(\S+) => (not found|/\S+)", line)
        if m and m[2] == "not found":
            missing.append(m[1])
        elif m:
            libs[m[1]] = Path(m[2]).resolve()
    if missing:
        raise Reject(f"{binary.name}: missing runtime libraries: {', '.join(missing)}")
    if not any(s.startswith("libamdhip64.so") for s in libs):
        raise Reject(f"{binary.name} does not load libamdhip64")
    return libs


def rocm_version(lib: Path) -> str | None:
    """The version of the ROCm tree a library lies in; None for a system library."""
    for d in lib.parents:
        f = d / ".info/version"
        if f.is_file():
            return f.read_text().strip().split("-")[0]
    return None


def portable_build(cache: Path) -> bool:
    """Whether the engine was configured for any AVX2 CPU, not for the build machine's: from CMakeCache.txt."""
    m = re.search(r"^STRATA_PORTABLE:\w+=(.*)$", cache.read_text(), re.M)
    if not m:
        raise Reject(f"{cache} does not say STRATA_PORTABLE")
    return m[1].strip().upper() in ("ON", "1", "TRUE", "YES", "Y")


def cpu_model() -> str:
    m = re.search(r"^model name\s*: (.*)$", Path("/proc/cpuinfo").read_text(), re.M)
    return m[1].strip() if m else "unknown"


def package(lib: Path) -> str | None:
    for path in (str(lib), re.sub("^/usr/", "/", str(lib))):   # dpkg may know a file of a merged /usr as /lib/...
        try:
            name = run("dpkg-query", "-S", path).split(": ")[0].split(",")[0]
            return run("dpkg-query", "-W", "-f", "${Package} ${Version}", name)
        except Reject:
            pass
    return None   # not a Debian system, or not from a package


def runtime(binaries: list) -> dict:
    """The libraries of the binaries, the one ROCm version they come from, and ROCm's kernel files for gfx1100."""
    libs = {}
    for b in binaries:
        libs.update(libraries(b))
    versions = {s: rocm_version(p) for s, p in libs.items()}
    hip = next(s for s in libs if s.startswith("libamdhip64.so"))
    found = {v for v in versions.values() if v}
    if not versions[hip] or len(found) != 1:
        raise Reject(f"the libraries do not come from one ROCm version: {versions}")
    data = {}
    for s, p in libs.items():
        sub = KERNEL_DATA.get(s.split(".so")[0])
        if sub:
            data[sub] = sum(ARCH in f.name for f in (p.parent / sub).glob("*"))
            if not data[sub]:
                raise Reject(f"{p.parent / sub} has no {ARCH} kernel files")
    return {"rocm": found.pop(), "libraries": libs, "from_rocm": {s for s, v in versions.items() if v}, "data": data}


# ---- commands

def create(a) -> None:
    src = a.source.resolve()
    build = (a.build_dir or src / "build-runtime-gfx1100/build").resolve()
    out = (a.out or src / "build-runtime-gfx1100/bundle").resolve()
    commit = checkout_commit(src)
    if out.exists():
        raise Reject(f"{out} exists; move it away or set another --out")
    if (build / "out").exists():
        raise Reject(f"{build / 'out'} is the output of an earlier build; move it away or set another --build-dir")
    rocm = Path(os.environ.get("ROCM_ROOT") or "/opt/rocm").resolve()

    p = subprocess.run(["bash", str(src / "rdna3/build_dsv41_gfx1100.sh"), "--verify"], stdout=sys.stderr,
                       env={**os.environ, "BUILD_DIR": str(build)})
    if p.returncode:
        raise Reject(f"the engine build failed ({p.returncode}); log {build / 'build.log'}")
    if checkout_commit(src) != commit:
        raise Reject("the checkout moved to another commit during the build")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".new.", dir=out.parent))
    try:
        (tmp / "bin").mkdir()
        shutil.copy2(build / "out/strata-dsv41", tmp / ENGINE)
        shutil.copy2(HERE / "bundle.py", tmp / "bundle.py")
        clang = rocm / "lib/llvm/bin/clang++"
        run(clang, "-x", "hip", f"--offload-arch={ARCH}", f"--rocm-path={rocm}", "-std=c++17", "-O2", "-Wall", "-Wextra",
            "-Werror", "-o", tmp / PROBE, HERE / "hip_smoke.cpp")
        version = run(tmp / ENGINE, "--version").strip()
        build_id = check_stamp(version, commit)
        objects = {f: check_device_code(tmp / f, rocm) for f in (ENGINE, PROBE)}
        rt = runtime([tmp / ENGINE, tmp / PROBE])
        # the packager may be newer than the packaged checkout: say so
        own = ("bundle.py", "hip_smoke.cpp")
        same = all((src / "rdna3/runtime" / f).is_file() and sha256(src / "rdna3/runtime" / f) == sha256(HERE / f) for f in own)
        manifest = {
            "schema": SCHEMA,
            "created": datetime.datetime.now(datetime.timezone.utc).strftime("%FT%TZ"),
            "arch": ARCH,
            "source": {"commit": commit, "build_id": build_id, "engine_version": version,
                       "ggml_commit": (src / "third_party/ggml/VERSION.txt").read_text().split()[0]},
            "packager": {"from_same_commit": same, "sha256": {f: sha256(HERE / f) for f in own}},
            "files": {f: {"sha256": sha256(tmp / f), "bytes": (tmp / f).stat().st_size} for f in sorted(FILES)},
            "device_code_objects": objects,
            "build": {"portable": portable_build(build / "out/CMakeCache.txt"), "cpu": cpu_model(),
                      "rocm": rt["rocm"], "clang": run(clang, "--version").splitlines()[0],
                      "g++": run("g++", "--version").splitlines()[0]},
            "runtime": {
                "rocm": rt["rocm"],
                "rocm_kernel_files": rt["data"],
                "libraries": {s: {"path": str(p), "rocm": s in rt["from_rocm"], "package": package(p), "sha256": sha256(p)}
                              for s, p in sorted(rt["libraries"].items())},
            },
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        for f in (tmp, *tmp.rglob("*")):   # whatever the umask: the user who runs the bundle may be another one
            f.chmod(0o755 if f.is_dir() or f.parent.name == "bin" else 0o644)
        check_bundle(tmp, src)
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"bundle {out}\ncommit {commit}\nengine sha256 {manifest['files'][ENGINE]['sha256']}\n"
          f"probe  sha256 {manifest['files'][PROBE]['sha256']}\nROCm {rt['rocm']}, {len(rt['libraries'])} runtime libraries")


def check_bundle(d: Path, source: Path | None = None) -> dict:
    try:
        m = json.loads((d / "manifest.json").read_text())
        schema, arch, commit, build_id = m["schema"], m["arch"], m["source"]["commit"], m["source"]["build_id"]
        files = {f: v["sha256"] for f, v in m["files"].items()}
        rocm, sonames, data = m["runtime"]["rocm"], set(m["runtime"]["libraries"]), m["runtime"]["rocm_kernel_files"]
        rocm_libs = {s for s, v in m["runtime"]["libraries"].items() if v["rocm"]}
        portable, cpu = m["build"]["portable"], m["build"]["cpu"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise Reject(f"unusable manifest in {d}: {type(e).__name__}: {e}") from None
    if schema != SCHEMA or arch != ARCH:
        raise Reject(f"the manifest is schema {schema} for {arch}, expected {SCHEMA} for {ARCH}")
    have = {str(p.relative_to(d)) for p in d.rglob("*") if not p.is_dir() or p.is_symlink()} - {"manifest.json"}
    if have != FILES or set(files) != FILES:
        raise Reject(f"wrong set of files: on disk {sorted(have)}, in the manifest {sorted(files)}")
    for f, want in files.items():   # before anything from the bundle is started
        if (d / f).is_symlink() or sha256(d / f) != want:
            raise Reject(f"{f} is not the file in the manifest")
    if source and checkout_commit(source.resolve()) != commit:
        raise Reject(f"stale bundle: it is from {commit}, and {source} is at another commit")
    if portable is not True and cpu_model() != cpu:   # before the engine is started: it may die of an illegal instruction
        print(f"bundle: WARNING: not a portable build: made for the CPU {cpu!r}, this host has {cpu_model()!r}", file=sys.stderr)
    rt = runtime([d / ENGINE, d / PROBE])   # first: without its libraries the engine cannot even tell its version
    if rt["rocm"] != rocm:
        raise Reject(f"this host has ROCm {rt['rocm']}, the bundle needs {rocm}")
    if not rocm_libs or not rocm_libs <= rt["from_rocm"] or not rocm_libs <= sonames:
        raise Reject(f"not from ROCm on this host: {sorted(rocm_libs - rt['from_rocm'])}")
    if rt["data"] != data:
        raise Reject(f"ROCm's {ARCH} kernel files differ: {rt['data']} here, {data} in the manifest")
    if check_stamp(run(d / ENGINE, "--version"), commit) != build_id:
        raise Reject(f"the manifest's build id {build_id} is not the engine's")
    return m


PROBE_GRACE = 15   # seconds beyond the probe's own limit, and again for a killed probe to end


def run_probe(probe: Path, devices: int, limit: int, env=None) -> list:
    """The probe's device lines, after checking that they say what its exit code says."""
    # the probe has its own limit; this one is for a probe that cannot even take the signal
    code, out, err, fate = supervise([str(probe), "--devices", str(devices), "--timeout", str(limit)], limit + PROBE_GRACE,
                                     PROBE_GRACE, env=env)
    sys.stdout.write(out)
    if fate:
        raise Reject(f"the probe did not end {limit + PROBE_GRACE} s after its start; the device after the last one reported "
                     f"is stuck; {fate}. {err.strip()[-1000:]}")
    if code:
        raise Reject(f"smoke probe ({code}): {err.strip()[-1000:]}")
    try:
        *cards, total = [json.loads(line) for line in out.splitlines()]
        good = total == {"devices": devices, "passed": devices, "ok": True} and len(cards) == devices and \
            all(c["ok"] is True and c["arch"] == ARCH for c in cards) and len({c["pci"] for c in cards}) == devices
    except (ValueError, KeyError, TypeError):
        good = False
    if not good:
        raise Reject("the probe ended with 0, but its report is not one of a full pass")
    return cards


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--source", type=Path, default=HERE.parent.parent, help="clean checkout to build (default: this one)")
    c.add_argument("--build-dir", type=Path)
    c.add_argument("--out", type=Path)
    for name in ("check", "smoke"):
        s = sub.add_parser(name)
        s.add_argument("bundle", type=Path)
        s.add_argument("--source", type=Path, help="also demand that this checkout is clean and at the bundle's commit")
        if name == "smoke":
            s.add_argument("--devices", type=int, default=8, choices=range(1, 65), metavar="1..64")
            s.add_argument("--timeout", type=int, default=120, choices=range(1, 3601), metavar="SECONDS")
    a = ap.parse_args()
    try:
        if a.cmd == "create":
            create(a)
            return 0
        m = check_bundle(a.bundle.resolve(), a.source)
        print(f"bundle ok: commit {m['source']['commit']}, ROCm {m['runtime']['rocm']}", flush=True)
        if a.cmd == "smoke":
            run_probe(a.bundle.resolve() / PROBE, a.devices, a.timeout)
            print(f"smoke ok: {a.devices} {ARCH} devices")
        return 0
    except Reject as e:
        print(f"bundle: REJECTED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
