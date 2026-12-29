#!/usr/bin/env python3
"""Check everything that can be checked, then become the strict DSV4.1 server. Any failure ends the container with 1.

    entrypoint.py serve     all checks, the pack, then the server (default)
    entrypoint.py check     the same without the server

Order: settings, model file, scratch, GGUF header, eight GPUs, SHA-256, pack, server. The cheap checks come first: the
SHA-256 reads the whole file. README.md has the mounts and the settings.
"""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
BUNDLE = APP.parent / "bundle"
ENGINE = BUNDLE / "bin/strata-dsv41"

# OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF at 067f98c805a3eded6195e5a53087e1128f7c348f
NESTED = Path("/models/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf")   # as Prewarm lays it out
FLAT = Path("/models/DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf")
MODEL = NESTED   # start() sets the one that is there
MODEL_BYTES = 444894867968
MODEL_SHA256 = "944c80b10f4059e610d13183e290404f2aba733d6920b8e29f86d072d07b443f"

SCRATCH = Path("/scratch")
SCRATCH_FREE = 1 << 30
DEVICES = 8

# They hide or renumber cards, or make another card pass for a gfx1100. The server sets HIP_VISIBLE_DEVICES itself.
GPU_ENV = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION")
# What the packer would add to the model without being asked, from the model's folder or the one above.
EXTRAS = (("..", "dspark-*.gguf"), ("..", "mmproj*.gguf"), ("..", "dspark"), ("..", "vision"), ("..", "Engram"), (".", "Engram"))


class Reject(Exception):
    pass


def say(text: str) -> None:
    print(f"entrypoint: {text}", flush=True)


def settings(env) -> dict:
    bad = [k for k in GPU_ENV if k in env]
    if bad:
        raise Reject(f"unset {', '.join(bad)}: the container must see exactly the {DEVICES} cards it uses")
    out = {"host": env.get("DSV41_HOST", "127.0.0.1")}
    for name, default, low, high in (("port", 8080, 1, 65535), ("max_context", 32768, 1, 1 << 20)):
        text = env.get("DSV41_" + name.upper(), str(default))
        if not (text.isascii() and text.isdigit() and low <= int(text) <= high):
            raise Reject(f"DSV41_{name.upper()} must be a number from {low} to {high}, not {text!r}")
        out[name] = int(text)
    skip = env.get("DSV41_SKIP_SHA256", "0")
    if skip not in ("0", "1"):
        raise Reject(f"DSV41_SKIP_SHA256 must be 0 or 1, not {skip!r}")
    out["skip_sha256"] = skip == "1"
    key = env.get("STRATA_API_KEY", "")
    if out["host"] not in ("127.0.0.1", "::1", "localhost") and (key.strip().lower() == "none" or not key.strip(" ,\t\r\n")):
        raise Reject(f"DSV41_HOST={out['host']} is reachable from outside: set STRATA_API_KEY")
    tuning = sorted(k for k in env if k.startswith(("STRATA_", "DS4_")) and k != "STRATA_API_KEY")
    if tuning:
        say(f"WARNING: these change the server or the engine: {', '.join(tuning)}")
    return out


def find_model() -> Path:
    found = []
    for p in (NESTED, FLAT):
        try:
            p.lstat()   # a dangling link counts as there: it must not lead to the other file
            found.append(p)
        except FileNotFoundError:
            pass
        except OSError as e:
            raise Reject(f"no usable weights: {e}") from None
    if not found:
        raise Reject(f"no usable weights: neither {NESTED} nor {FLAT} is there")
    if len(found) > 1:
        raise Reject(f"ambiguous weights: both {NESTED} and {FLAT} are there, mount only one")
    return found[0]


def check_model() -> None:
    try:
        info = MODEL.stat()
        if not stat.S_ISREG(info.st_mode):
            raise Reject(f"{MODEL} is not a regular file")
        with MODEL.open("rb") as f:
            magic = f.read(4)
    except OSError as e:
        raise Reject(f"no usable weights: {e}") from None
    if info.st_size != MODEL_BYTES:
        raise Reject(f"{MODEL} has {info.st_size} bytes, expected {MODEL_BYTES}: another file or an unfinished copy")
    if magic != b"GGUF":
        raise Reject(f"{MODEL} is not a GGUF file")
    for p in (MODEL, MODEL.parent):
        if os.access(p, os.W_OK):
            raise Reject(f"{p} is writable: mount the model read-only")
    real = MODEL.resolve().parent
    extra = sorted({str(p) for d in {MODEL.parent, real} for up, name in EXTRAS for p in (d / up).resolve().glob(name)})
    if extra:
        raise Reject(f"the packer would add these to the model: {', '.join(extra)}")


def prepare_scratch() -> Path:
    work = SCRATCH / "dsv41"
    if not SCRATCH.is_dir():
        raise Reject(f"{SCRATCH} is missing: mount a writable folder there")
    if SCRATCH.resolve() in (MODEL.resolve().parent, *MODEL.resolve().parents):
        raise Reject(f"{SCRATCH} holds the model: it must be a separate folder")
    try:
        for d in (work, work / "home", work / "tmp"):
            d.mkdir(exist_ok=True)
        # held by the server after exec: a second container on this scratch must not replace the pack in use
        lock = os.open(work / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.set_inheritable(lock, True)
    except BlockingIOError:
        raise Reject(f"another container is using {work}") from None
    except OSError as e:
        raise Reject(f"the scratch is not writable: {e}") from None
    free = shutil.disk_usage(work).free
    if free < SCRATCH_FREE:
        raise Reject(f"{SCRATCH} has {free} bytes free, needs {SCRATCH_FREE}")
    return work


def run(what: str, *argv) -> None:
    say(what)
    code = subprocess.run([str(a) for a in argv], stdin=subprocess.DEVNULL).returncode
    if code:
        raise Reject(f"{what}: failed ({code})")


def check_sha256(skip: bool) -> None:
    if skip:
        say("WARNING: SHA-256 NOT CHECKED (DSV41_SKIP_SHA256=1): the weights may be damaged")
        return
    say(f"SHA-256 of {MODEL}, {MODEL_BYTES} bytes")
    digest, done, start = hashlib.sha256(), 0, time.monotonic()
    said, buf = start, memoryview(bytearray(16 << 20))
    try:
        with MODEL.open("rb", buffering=0) as f:
            while n := f.readinto(buf):
                digest.update(buf[:n])
                done += n
                if time.monotonic() - said >= 30:
                    said = time.monotonic()
                    say(f"SHA-256: {done / MODEL_BYTES:.0%} after {said - start:.0f} s")
    except OSError as e:
        raise Reject(f"cannot read the weights: {e}") from None
    if digest.hexdigest() != MODEL_SHA256:
        raise Reject(f"the SHA-256 is {digest.hexdigest()}, expected {MODEL_SHA256}")
    say(f"SHA-256 ok after {time.monotonic() - start:.0f} s")


def make_pack(work: Path) -> Path:
    pack = work / "pack"
    if pack.is_symlink() or pack.is_file():
        raise Reject(f"{pack} is not a folder")
    if pack.exists():
        shutil.rmtree(pack)   # ours, from an earlier start
    run("pack", sys.executable, APP / "tools/dsv41/pack_gguf.py", "--model", MODEL.parent, "--shards", MODEL.name, "--out", pack)
    run("pack info", ENGINE, "--pack", pack, "--pack-info")
    return pack


def server_config(work: Path, pack: Path, max_context: int) -> Path:
    path = work / "run.json"
    path.write_text(json.dumps({
        "exe": str(ENGINE), "cwd": str(work),
        "args": ["--pack", str(pack), "--max-context", str(max_context), "--eos", "1", "--dspark", "auto", "--tp", "1"],
        "tokenizer": str(pack / "tokenizer"), "arch": "deepseek41", "model_name": "deepseek-v4.1-flash",
        "backend": "hip", "gpu": list(range(DEVICES)), "gpu_order": "as_given", "layer_split": "auto",
        "strict_dsv41": True, "engine_ready_s": 3600, "log": str(work / "engine.log")}, indent=1) + "\n")
    return path


def start(mode: str) -> None:
    global MODEL
    s = settings(os.environ)
    MODEL = find_model()
    say(f"model {MODEL}")
    check_model()
    work = prepare_scratch()
    os.environ.update(HOME=str(work / "home"), TMPDIR=str(work / "tmp"))
    run("GGUF header", sys.executable, APP / "rdna3/check_dsv41_inventory.py", MODEL)
    run(f"{DEVICES} GPUs", sys.executable, BUNDLE / "bundle.py", "smoke", BUNDLE, "--devices", DEVICES)
    check_sha256(s["skip_sha256"])
    config = server_config(work, make_pack(work), s["max_context"])
    if mode == "check":
        say("all checks passed; no server asked for")
        return
    say(f"server on {s['host']}:{s['port']}")
    os.execv(sys.executable, [sys.executable, str(APP / "serve/server.py"), "--engine", "strata", "--config", str(config),
                              "--host", s["host"], "--port", str(s["port"])])


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) == 2 else "serve" if len(sys.argv) == 1 else ""
    if mode not in ("serve", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # process 1 has no default action for it
    try:
        start(mode)
        return 0
    except (Reject, OSError) as e:
        print(f"entrypoint: REJECTED: {e}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
