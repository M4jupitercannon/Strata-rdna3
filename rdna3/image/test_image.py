"""The entrypoint and build.sh against stubs of the tools they call: no GPU, no Docker, no weights.

    python3 -B -m unittest discover -s rdna3/image -v
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WEIGHTS = b"GGUF" + bytes(range(256)) * 16

# Each stub notes its name and arguments, then fails if its name is in $FAIL.
STUB = """#!{python}
import json, os, pathlib, sys, time
name = {name!r}
with open({calls!r}, "a") as f:
    f.write(json.dumps([name, sys.argv[1:], os.environ.get("HOME")]) + "\\n")
if os.environ.get("HANG") == name:
    time.sleep(60)
if os.environ.get("FAIL") == name:
    sys.exit(3)
if name == "pack":
    out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
    out.mkdir()
    (out / "ds4.txt").write_text("new")
"""

# Runs the real entrypoint with other constants. Permissions are read from the mode bits, so that root gets the same answers.
DRIVER = """
import os, pathlib, sys
sys.path.insert(0, sys.argv.pop(1))
import entrypoint as e
root = pathlib.Path(sys.argv.pop(1))
e.NESTED, e.FLAT, e.SCRATCH = root / "models/m/m.gguf", root / "models/m.gguf", root / "scratch"
e.MODEL_BYTES, e.MODEL_SHA256 = int(sys.argv.pop(1)), sys.argv.pop(1)
e.os.access = lambda p, mode: bool(os.stat(p).st_mode & 0o222)
sys.exit(e.main())
"""


class Entrypoint(unittest.TestCase):
    ORDER = ["inventory", "bundle", "pack", "engine", "server"]

    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.addCleanup(self.remove)
        self.calls_file = self.t / "calls"
        app = self.t / "opt/app"
        for name, path in {"inventory": app / "rdna3/check_dsv41_inventory.py", "bundle": self.t / "opt/bundle/bundle.py",
                           "pack": app / "tools/dsv41/pack_gguf.py", "engine": self.t / "opt/bundle/bin/strata-dsv41",
                           "server": app / "serve/server.py"}.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(STUB.format(python=sys.executable, name=name, calls=str(self.calls_file)))
            path.chmod(0o755)
        (app / "rdna3/image").mkdir()
        shutil.copy(HERE / "entrypoint.py", app / "rdna3/image")
        self.model = self.t / "models/m.gguf"
        self.model.parent.mkdir()
        self.scratch = self.t / "scratch"
        self.scratch.mkdir()
        self.write_model(WEIGHTS)

    def remove(self):
        for d in (self.t / "models", self.t / "models/m"):
            if d.is_dir():
                d.chmod(0o755)
        shutil.rmtree(self.t)

    def write_model(self, data):
        self.model.parent.chmod(0o755)
        self.model.unlink(missing_ok=True)
        self.model.write_bytes(data)
        self.model.chmod(0o444)
        self.model.parent.chmod(0o555)

    def nest(self):
        """Move the model from the flat path to the one Prewarm uses."""
        self.model.parent.chmod(0o755)
        self.model.unlink()
        self.model = self.t / "models/m/m.gguf"
        self.model.parent.mkdir()
        self.write_model(WEIGHTS)
        self.model.parent.parent.chmod(0o555)

    def argv(self, *args):
        return [sys.executable, "-B", "-c", DRIVER, str(self.t / "opt/app/rdna3/image"), str(self.t), str(len(WEIGHTS)),
                hashlib.sha256(WEIGHTS).hexdigest(), *args]

    def env(self, **env):
        return {"PATH": os.environ["PATH"], **env}

    def start(self, *args, **env):
        return subprocess.run(self.argv(*args), env=self.env(**env), capture_output=True, text=True, timeout=60)

    def calls(self):
        return [json.loads(line) for line in self.calls_file.read_text().splitlines()] if self.calls_file.exists() else []

    def names(self):
        return [c[0] for c in self.calls()]

    def rejected(self, reason, ran=(), *args, **env):
        self.calls_file.unlink(missing_ok=True)
        p = self.start(*args, **env)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertRegex(p.stderr, "REJECTED: .*" + reason)
        self.assertEqual(self.names(), list(ran))
        return p

    def test_order_and_server_command(self):
        p = self.start()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.names(), self.ORDER)
        self.assertLess(p.stdout.index("8 GPUs"), p.stdout.index("SHA-256 ok"))
        self.assertLess(p.stdout.index("SHA-256 ok"), p.stdout.index("entrypoint: pack"))
        work = self.scratch / "dsv41"
        by_name = {name: args for name, args, _ in self.calls()}
        bundle = str(self.t / "opt/bundle")
        self.assertEqual(by_name["bundle"], ["smoke", bundle, "--devices", "8"])
        self.assertEqual(by_name["pack"], ["--model", str(self.model.parent), "--shards", "m.gguf", "--out", str(work / "pack")])
        self.assertEqual(by_name["server"], ["--engine", "strata", "--config", str(work / "run.json"),
                                             "--host", "127.0.0.1", "--port", "8080"])
        self.assertEqual({home for _, _, home in self.calls()}, {str(work / "home")})
        cfg = json.loads((work / "run.json").read_text())
        self.assertIs(cfg["strict_dsv41"], True)
        self.assertEqual((cfg["backend"], cfg["gpu"], cfg["exe"]), ("hip", list(range(8)), bundle + "/bin/strata-dsv41"))
        self.assertEqual(cfg["args"][-2:], ["--tp", "1"])

    def test_default_paths(self):
        code = "import sys; sys.path.insert(0, sys.argv[1]); import entrypoint as e; print(e.NESTED, e.FLAT, e.MODEL_BYTES, e.MODEL_SHA256)"
        out = subprocess.run([sys.executable, "-B", "-c", code, str(HERE)], capture_output=True, text=True, check=True).stdout
        name = "DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf"
        self.assertEqual(out.split(), [f"/models/DeepSeek-V4.1-Flash-1214/{name}", f"/models/{name}", "444894867968",
                                       "944c80b10f4059e610d13183e290404f2aba733d6920b8e29f86d072d07b443f"])

    def test_nested_model(self):
        self.nest()
        p = self.start()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.names(), self.ORDER)
        self.assertIn(f"entrypoint: model {self.model}\n", p.stdout)
        by_name = {name: args for name, args, _ in self.calls()}
        self.assertEqual(by_name["inventory"], [str(self.model)])
        self.assertEqual(by_name["pack"], ["--model", str(self.t / "models/m"), "--shards", "m.gguf",
                                           "--out", str(self.scratch / "dsv41/pack")])

    def test_nested_model_gets_the_same_checks(self):
        self.nest()
        self.write_model(WEIGHTS[:-1] + b"X")
        self.rejected("SHA-256 is", ["inventory", "bundle"])
        self.write_model(WEIGHTS[:-1])
        self.rejected("unfinished copy")
        self.write_model(b"XXXX" + WEIGHTS[4:])
        self.rejected("not a GGUF")
        self.write_model(WEIGHTS)
        self.model.chmod(0o644)
        self.rejected("m/m.gguf is writable")
        self.model.chmod(0o444)
        self.model.parent.chmod(0o755)
        self.rejected("models/m is writable")
        self.model.parent.chmod(0o555)
        self.model.parent.parent.chmod(0o755)
        for extra in ("models/vision", "models/m/Engram"):
            with self.subTest(extra):
                self.model.parent.chmod(0o755)
                (self.t / extra).mkdir()
                self.model.parent.chmod(0o555)
                self.rejected("would add")
                self.model.parent.chmod(0o755)
                (self.t / extra).rmdir()

    def test_ambiguous_model(self):
        self.nest()
        flat = self.t / "models/m.gguf"
        flat.parent.chmod(0o755)
        flat.write_bytes(WEIGHTS)
        self.rejected("ambiguous weights")
        flat.unlink()
        flat.symlink_to("m/m.gguf")
        self.rejected("ambiguous weights")
        self.model.parent.chmod(0o755)
        self.model.unlink()
        self.model.symlink_to("gone")
        self.rejected("ambiguous weights")
        flat.unlink()
        self.rejected("no usable weights")   # a broken nested link alone

    def test_flat_model_is_used_only_without_a_nested_one(self):
        self.model.parent.chmod(0o755)
        folder = self.model.parent / "m"
        folder.mkdir()
        self.model.parent.chmod(0o555)
        p = self.start("check")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(f"entrypoint: model {self.model}\n", p.stdout)
        self.model.parent.chmod(0o755)
        folder.rmdir()
        folder.write_text("")   # the nested path cannot be looked up: not the same as absent
        self.rejected("no usable weights")

    def test_config_passes_the_real_strict_check(self):
        self.assertEqual(self.start(DSV41_MAX_CONTEXT="4096").returncode, 0)
        cfg = json.loads((self.scratch / "dsv41/run.json").read_text())
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "4096")
        sys.path.insert(0, str(REPO))
        self.addCleanup(sys.path.remove, str(REPO))
        from serve import server
        self.assertEqual(server.strict_dsv41_problems(cfg, {"HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}), [])

    def test_check_mode_starts_no_server(self):
        self.assertEqual(self.start("check").returncode, 0)
        self.assertEqual(self.names(), self.ORDER[:-1])

    def test_unknown_mode(self):
        self.assertEqual(self.start("bash").returncode, 2)
        self.assertEqual(self.names(), [])

    def test_absent_weights(self):
        self.model.parent.chmod(0o755)
        self.model.unlink()
        self.rejected("no usable weights")
        self.model.mkdir()
        self.rejected("not a regular file")
        self.model.rmdir()
        self.model.symlink_to("gone")
        self.rejected("no usable weights")
        self.model.unlink()
        self.model.parent.rmdir()
        self.rejected("no usable weights")
        self.model.parent.mkdir()

    def test_wrong_weights(self):
        for data, reason in ((WEIGHTS[:-1], "unfinished copy"), (b"", "unfinished copy"), (b"XXXX" + WEIGHTS[4:], "not a GGUF")):
            with self.subTest(reason):
                self.write_model(data)
                self.rejected(reason)

    def test_damaged_weights_are_not_packed(self):
        self.write_model(WEIGHTS[:-1] + b"X")
        self.rejected("SHA-256 is", ["inventory", "bundle"])
        p = self.start(DSV41_SKIP_SHA256="1")
        self.assertEqual(p.returncode, 0)
        self.assertIn("WARNING: SHA-256 NOT CHECKED", p.stdout)

    def test_writable_model(self):
        self.model.chmod(0o644)
        self.rejected("m.gguf is writable")
        self.model.chmod(0o444)
        self.model.parent.chmod(0o755)
        self.rejected("models is writable")

    def test_files_the_packer_would_add(self):
        for name in ("dspark-x.gguf", "mmproj-x.gguf", "dspark", "vision", "Engram"):
            with self.subTest(name):
                (self.t / name).mkdir()
                self.rejected("would add")
                (self.t / name).rmdir()

    def test_every_failed_step_stops_the_start(self):
        for i, name in enumerate(self.ORDER[:-1]):
            with self.subTest(name):   # "bundle" is the GPU smoke: a missing, extra or wrong card
                self.rejected(r"failed \(3\)", self.ORDER[:i + 1], FAIL=name)

    def test_variables_that_change_the_cards(self):
        for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
                     "HSA_OVERRIDE_GFX_VERSION"):
            for value in ("0,1", ""):
                with self.subTest(name, value=value):
                    self.rejected(name, **{name: value})

    def test_settings(self):
        for name, value in (("DSV41_PORT", "0"), ("DSV41_PORT", "x"), ("DSV41_MAX_CONTEXT", "-1"), ("DSV41_SKIP_SHA256", "yes")):
            with self.subTest(name, value=value):
                self.rejected(name, **{name: value})

    def test_no_open_server_without_a_key(self):
        for key in (None, "", " , ", "none"):
            with self.subTest(key=key):
                self.rejected("set STRATA_API_KEY", DSV41_HOST="0.0.0.0", **({} if key is None else {"STRATA_API_KEY": key}))
        p = self.start(DSV41_HOST="0.0.0.0", STRATA_API_KEY="hush-1")
        self.assertEqual(p.returncode, 0)
        self.assertNotIn("hush-1", p.stdout + p.stderr + (self.scratch / "dsv41/run.json").read_text() + self.calls_file.read_text())

    def test_scratch(self):
        self.scratch.rmdir()
        self.rejected("mount a writable folder")
        self.scratch.symlink_to(self.model.parent)
        self.rejected("holds the model")
        self.scratch.unlink()
        self.scratch.mkdir()
        (self.scratch / "dsv41").write_text("")
        self.rejected("not writable")

    def test_restart_replaces_only_the_pack(self):
        pack = self.scratch / "dsv41/pack"
        pack.mkdir(parents=True)
        (pack / "old").write_text("")
        (self.scratch / "other").write_text("")
        self.assertEqual(self.start().returncode, 0)
        self.assertEqual([p.name for p in pack.iterdir()], ["ds4.txt"])
        self.assertTrue((self.scratch / "other").exists())

    def test_scratch_in_use_and_sigterm(self):
        for step in ("server", "pack"):   # the lock outlives the exec; before it, SIGTERM must end the start
            with self.subTest(step):
                self.calls_file.unlink(missing_ok=True)
                with subprocess.Popen(self.argv(), env=self.env(HANG=step), stdout=subprocess.DEVNULL) as p:
                    try:
                        end = time.monotonic() + 30
                        while step not in self.names() and time.monotonic() < end:
                            time.sleep(0.05)
                        self.rejected("another container")
                        p.send_signal(signal.SIGTERM)
                        self.assertEqual(p.wait(10), -signal.SIGTERM if step == "server" else 143)
                    finally:
                        p.kill()


class Recipe(unittest.TestCase):
    def test_lock_has_the_repository_versions(self):
        def pins(path):
            lines = [line.split("#")[0].split(";")[0].split("--hash")[0].strip() for line in path.read_text().splitlines()
                     if 'sys_platform == "win32"' not in line]
            return dict(line.lower().replace("_", "-").split("==") for line in lines if line)
        self.assertEqual(pins(HERE / "requirements.lock"), pins(REPO / "requirements.txt"))
        for line in (HERE / "requirements.lock").read_text().splitlines():
            if not line.startswith("#"):
                self.assertRegex(line, r"^\S+==\S+ --hash=sha256:[0-9a-f]{64}$")

    def test_dockerfile_is_pinned(self):
        text = (HERE / "Dockerfile").read_text()
        for name in re.findall(r"^FROM (\S+)", text, re.M):
            self.assertRegex(name, r"@sha256:[0-9a-f]{64}$|^base$")
        for add in re.findall(r"^ADD (.*)", text, re.M):
            self.assertRegex(add, r"^--checksum=sha256:[0-9a-f]{64} ")
        self.assertRegex(text, r"snapshot\.ubuntu\.com/ubuntu/\d{8}T\d{6}Z ")


class Build(unittest.TestCase):
    """build.sh in a small repository, with stubs for docker and the bundle check."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.t = Path(t.name)
        self.repo = self.t / "repo"
        shutil.copytree(HERE, self.repo / "rdna3/image", ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("serve/server.py", "strata_control/x.py", "tools/x.py", "third_party/project-maya/LICENSE", "LICENSE",
                  "requirements.txt", "src/engine.cpp"):
            (self.repo / f).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / f).write_text("committed")
        self.calls = self.t / "calls"
        check = self.repo / "rdna3/runtime/bundle.py"
        check.parent.mkdir()
        check.write_text(STUB.format(python=sys.executable, name="bundle", calls=str(self.calls)))
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false"]
        self.git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for a in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
            subprocess.run([*git, *a], check=True, env=self.git_env)
        self.bundle = self.t / "bundle"
        self.bundle.mkdir()
        (self.bundle / "manifest.json").write_text("{}")
        (self.t / "bin").mkdir()
        docker = self.t / "bin/docker"
        docker.write_text(f'#!/bin/bash\necho "$*" >> {self.t}/docker\n[ "$1" != build ] || (cd "${{@: -1}}" && find . -type f | sort > {self.t}/context)\n')
        docker.chmod(0o755)

    def build(self, *args, **env):
        return subprocess.run(["bash", str(self.repo / "rdna3/image/build.sh"), *args], capture_output=True, text=True, timeout=60,
                              env={**self.git_env, "PATH": f"{self.t / 'bin'}:{os.environ['PATH']}", "BUNDLE": str(self.bundle), **env})

    def test_context(self):
        p = self.build("name:tag")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(self.calls.read_text())[1], ["check", str(self.bundle), "--source", str(self.repo)])
        files = (self.t / "context").read_text().split()
        for f in ("./Dockerfile", "./bundle/manifest.json", "./app/serve/server.py", "./app/rdna3/image/entrypoint.py",
                  "./app/rdna3/image/requirements.lock"):
            self.assertIn(f, files)
        self.assertFalse([f for f in files if "engine.cpp" in f or ".git/" in f])
        calls = (self.t / "docker").read_text().splitlines()
        self.assertEqual([c.split()[0] for c in calls], ["build", "image"])   # no push
        self.assertIn("-t name:tag", calls[0])
        self.assertFalse(Path(calls[0].split()[-1]).exists())   # the context is removed

    def test_rejected_bundle_builds_nothing(self):
        self.assertNotEqual(self.build(FAIL="bundle").returncode, 0)
        self.assertFalse((self.t / "docker").exists())


if __name__ == "__main__":
    unittest.main()
