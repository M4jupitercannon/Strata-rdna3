"""Tests of the runtime bundle and the smoke probe, on invented hardware and spoiled provenance.  Started by verify.sh:

    BUNDLE=<a bundle that create made>  BUNDLE_SOURCE=<its checkout>  python3 rdna3/runtime/tests/runtime_tests.py

Needs ROCm to compile, no GPU.  Not named test_*.py: the repository's pytest run has no ROCm and no bundle.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))
sys.dont_write_bytecode = True
import bundle  # noqa: E402

BUNDLE, SOURCE = Path(os.environ["BUNDLE"]).resolve(), Path(os.environ["BUNDLE_SOURCE"]).resolve()
ROCM = Path(os.environ.get("ROCM_ROOT") or "/opt/rocm").resolve()
G = "gfx1100"


def sh(*argv, **kw):
    subprocess.run([str(a) for a in argv], check=True, stdout=subprocess.DEVNULL, **kw)


class Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name).resolve()

    def rejects(self, text, f, *args, **kw):
        with self.assertRaises(bundle.Reject) as c:
            f(*args, **kw)
        self.assertIn(text, str(c.exception))


class Hardware(Case):
    """The bundle's own probe binary against a preloaded fake HIP runtime."""
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.fake = Path(cls.dir.name) / "fake_hip.so"
        sh("g++", "-shared", "-fPIC", "-std=c++17", "-O1", "-Wall", "-D__HIP_PLATFORM_AMD__", "-isystem", ROCM / "include",
           "-o", cls.fake, RUNTIME / "tests/fake_hip.cpp")

    def probe(self, archs, devices=8, limit=60, out=None, **fake):
        env = {**os.environ, "LD_PRELOAD": str(self.fake), "FAKE_ARCHS": ",".join(archs), **fake}
        with contextlib.redirect_stdout(out or io.StringIO()):   # invented devices must not appear in a log as if they were real
            return bundle.run_probe(BUNDLE / bundle.PROBE, devices, limit, env)

    def test_eight_good_devices_pass(self):
        self.assertEqual([c["device"] for c in self.probe([G] * 8)], list(range(8)))

    def test_architecture_with_features_passes(self):
        self.probe([G + ":xnack-"], devices=1)

    def test_no_device(self):
        self.rejects("no HIP device is visible", self.probe, [])

    def test_wrong_count(self):
        for n in (1, 7, 9):
            with self.subTest(n):
                self.rejects(f"{n} devices are visible, expected 8", self.probe, [G] * n)

    def test_wrong_architecture(self):
        for other in ("gfx1101", "gfx11000", "gfx110", "gfx942", ""):
            with self.subTest(other):
                archs = [G] * 5 + [other or " "] + [G] * 2
                self.rejects("device 5: architecture is", self.probe, archs)

    def test_same_card_twice(self):
        self.rejects("already another device's", self.probe, [G] * 8, FAKE_FAULT="same_pci")

    def test_device_faults(self):
        """Any faulty card is reported, with its own error, and no other card is."""
        for fault, text in (("malloc", "hipErrorOutOfMemory"), ("memset", "hipErrorInvalidValue"),
                            ("upload", "hipErrorInvalidValue"), ("launch", "hipGetLastError(): hipErrorLaunchFailure"),
                            ("sync", "hipErrorInvalidValue"), ("download", "hipErrorInvalidValue"),
                            ("free", "hipErrorInvalidValue"), ("kernel_noop", "wrong result at word 0"),
                            ("readback", "wrong result at word 16777215")):
            for bad in (3, 7):
                with self.subTest(fault, bad=bad):
                    out = io.StringIO()
                    with self.assertRaises(bundle.Reject) as c:
                        self.probe([G] * 8, out=out, FAKE_FAULT=fault, FAKE_BAD=str(bad))
                    self.assertIn(f"device {bad}: ", str(c.exception))
                    self.assertIn(text, str(c.exception))
                    self.assertEqual(str(c.exception).count("FAILED"), 1)
                    *cards, total = [json.loads(line) for line in out.getvalue().splitlines()]
                    self.assertEqual([x["device"] for x in cards if not x["ok"]], [bad])
                    self.assertEqual(total, {"devices": 8, "passed": 7, "ok": False})

    def test_hang_names_the_card_and_keeps_the_results_before_it(self):
        for devices, bad in ((8, 0), (8, 3), (12, 11)):
            with self.subTest(bad):
                out = io.StringIO()
                self.rejects(f"(124): hip_smoke: FAILED: device {bad}: time limit reached", self.probe, [G] * devices,
                             devices=devices, limit=5, out=out, FAKE_FAULT="hang", FAKE_BAD=str(bad))
                cards = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual([(c["device"], c["ok"]) for c in cards], [(d, True) for d in range(bad)])

    def test_hang_while_listing(self):
        self.rejects("time limit reached while listing", self.probe, [G], devices=1, limit=1, FAKE_FAULT="hang_list")

    def test_probe_that_ignores_its_limit(self):
        stuck = self.tmp / "probe"
        stuck.write_text("#!/bin/sh\necho device 0 line\necho a message >&2\nexec sleep 60\n")
        stuck.chmod(0o755)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(bundle, "PROBE_GRACE", 1):
            self.rejects("a message", bundle.run_probe, stuck, 8, 1)
        self.assertEqual(out.getvalue(), "device 0 line\n")

    def test_report_must_match_the_exit_code(self):
        liar = self.tmp / "probe"
        liar.write_text("#!/bin/sh\necho '{\"devices\": 8, \"passed\": 8, \"ok\": true}'\n")
        liar.chmod(0o755)
        with contextlib.redirect_stdout(io.StringIO()):
            self.rejects("not one of a full pass", bundle.run_probe, liar, 8, 5)

    def test_real_runtime_without_a_device(self):
        p = subprocess.run([sys.executable, str(BUNDLE / "bundle.py"), "smoke", str(BUNDLE)], text=True,
                           capture_output=True, env={**os.environ, "HIP_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("no HIP device is visible", p.stderr)


class Provenance(Case):
    def repo(self):
        r = self.tmp / "repo"
        sh("git", "init", "-q", r)
        (r / "a").write_text("1\n")
        (r / ".gitignore").write_text("build*/\n")
        self.commit(r)
        return r

    def commit(self, r):
        sh("git", "-C", r, "add", "-A")
        sh("git", "-C", r, "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-q", "-m", "x")

    def test_checkout(self):
        r = self.repo()
        self.assertRegex(bundle.checkout_commit(r), "^[0-9a-f]{40}$")
        (r / "build-x").mkdir()
        (r / "build-x/log").write_text("ignored\n")
        bundle.checkout_commit(r)
        (r / "new").write_text("untracked\n")
        self.rejects("is dirty", bundle.checkout_commit, r)
        sh("git", "-C", r, "add", "new")
        self.rejects("is dirty", bundle.checkout_commit, r)
        self.commit(r)
        (r / "a").write_text("2\n")
        self.rejects("is dirty", bundle.checkout_commit, r)
        self.rejects("not the top", bundle.checkout_commit, r / "build-x")

    def test_stamp(self):
        c = "0123456789abcdef0123456789abcdef01234567"
        self.assertEqual(bundle.check_stamp(f"strata-dsv41 1.2 build {c[:9]}\n", c), c[:9])
        for text, version in (("dirty stamp", f"strata-dsv41 1.2 build {c[:9]}-dirty"),
                              ("stale stamp", "strata-dsv41 1.2 build fedcba987"),
                              ("stale stamp", "strata-dsv41 1.2 build unknown"),
                              ("stale stamp", f"strata-dsv41 1.2 build {c[:4]}"),
                              ("unexpected", "something else")):
            with self.subTest(version):
                self.rejects(text, bundle.check_stamp, version, c)
        self.rejects("not a full commit", bundle.check_stamp, f"strata-dsv41 1.2 build {c[:9]}", c[:9])

    def create(self, **kw):
        a = {"source": self.tmp / "repo", "build_dir": self.tmp / "b", "out": self.tmp / "o", **kw}
        bundle.create(type("A", (), a))

    def test_create_refuses_before_building(self):
        r = self.repo()
        (self.tmp / "b/out").mkdir(parents=True)
        self.rejects("output of an earlier build", self.create)
        self.rejects("exists", self.create, build_dir=self.tmp / "b2", out=self.tmp / "b")
        (r / "a").write_text("2\n")
        self.rejects("is dirty", self.create, build_dir=self.tmp / "b2")


class Contents(Case):
    def copy(self):
        d = self.tmp / "bundle"
        shutil.copytree(BUNDLE, d)
        return d

    def edit(self, d, f):
        m = json.loads((d / "manifest.json").read_text())
        f(m)
        (d / "manifest.json").write_text(json.dumps(m))

    def test_good_bundle_matches_its_checkout(self):
        m = bundle.check_bundle(BUNDLE, SOURCE)
        head = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        self.assertEqual(m["source"]["commit"], head.stdout.strip())

    def test_bundle_directly_under_the_root(self):
        """The bundle's own bundle.py, told that it lies in /bundle as in a container image."""
        code = compile((BUNDLE / "bundle.py").read_text(), "bundle.py", "exec")
        main = {"__name__": "bundled", "__file__": "/bundle/bundle.py"}
        exec(code, main)
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["bundle.py", "check", str(BUNDLE)]), contextlib.redirect_stdout(out):
            self.assertEqual(main["main"](), 0)
        self.assertIn("bundle ok", out.getvalue())

    def test_changed_files(self):
        d = self.copy()
        with open(d / bundle.ENGINE, "ab") as f:
            f.write(b"\0")
        self.rejects("bin/strata-dsv41 is not the file", bundle.check_bundle, d)
        shutil.copy2(BUNDLE / bundle.ENGINE, d / bundle.ENGINE)
        bundle.check_bundle(d)
        (d / "bin/extra").write_text("x")
        self.rejects("wrong set of files", bundle.check_bundle, d)
        (d / "bin/extra").unlink()
        (d / bundle.PROBE).unlink()
        self.rejects("wrong set of files", bundle.check_bundle, d)

    def test_changed_manifest(self):
        for text, f in (("stale stamp", lambda m: m["source"].update(commit="f" * 40)),
                        ("not a full commit", lambda m: m["source"].update(commit=m["source"]["commit"][:9])),
                        ("build id", lambda m: m["source"].update(build_id=m["source"]["build_id"] + "-dirty")),
                        ("the bundle needs 6.4.0", lambda m: m["runtime"].update(rocm="6.4.0")),
                        ("kernel files differ", lambda m: m["runtime"]["rocm_kernel_files"].update({"rocblas/library": 1})),
                        ("for gfx942", lambda m: m.update(arch="gfx942")),
                        ("unusable manifest", lambda m: m.pop("runtime"))):
            with self.subTest(text):
                d = self.copy()
                self.edit(d, f)
                self.rejects(text, bundle.check_bundle, d)
                shutil.rmtree(d)

    def test_modes_do_not_depend_on_the_umask(self):   # verify.sh runs create with umask 077
        modes = {str(p.relative_to(BUNDLE)): p.stat().st_mode & 0o777 for p in (BUNDLE, *BUNDLE.rglob("*"))}
        self.assertEqual(modes, {".": 0o755, "bin": 0o755, bundle.ENGINE: 0o755, bundle.PROBE: 0o755,
                                 "bundle.py": 0o644, "manifest.json": 0o644})

    def test_portable_is_recorded(self):
        cache = self.tmp / "CMakeCache.txt"
        for value, want in (("ON", True), ("1", True), ("OFF", False), ("0", False), ("", False)):
            cache.write_text(f"A:BOOL=ON\nSTRATA_PORTABLE:BOOL={value}\n")
            self.assertIs(bundle.portable_build(cache), want, value)
        cache.write_text("A:BOOL=ON\n")
        self.rejects("does not say STRATA_PORTABLE", bundle.portable_build, cache)
        self.assertIs(json.loads((BUNDLE / "manifest.json").read_text())["build"]["portable"], True)

    def test_other_cpu(self):
        """A bundle made for the build machine's CPU warns on another one; a portable one does not."""
        for portable, cpu, warns in ((False, "Other CPU", True), (False, bundle.cpu_model(), False), (True, "Other CPU", False)):
            with self.subTest(portable=portable, cpu=cpu):
                d = self.copy()
                self.edit(d, lambda m: m["build"].update(portable=portable, cpu=cpu))
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    bundle.check_bundle(d)
                self.assertEqual("WARNING: not a portable build" in err.getvalue(), warns)
                shutil.rmtree(d)

    def test_other_checkout(self):
        Provenance.repo(self)
        self.rejects("stale bundle", bundle.check_bundle, BUNDLE, self.tmp / "repo")

    commit = Provenance.commit

    def test_missing_library(self):
        (self.tmp / "l.c").write_text("int f(void) { return 0; }\n")
        (self.tmp / "m.c").write_text("int f(void); int main(void) { return f(); }\n")
        lib = self.tmp / "libgone.so"
        sh("gcc", "-shared", "-fPIC", "-o", lib, self.tmp / "l.c")
        sh("gcc", "-o", self.tmp / "m", self.tmp / "m.c", lib)
        self.rejects("does not load libamdhip64", bundle.libraries, self.tmp / "m")
        lib.unlink()
        self.rejects("missing runtime libraries: ", bundle.libraries, self.tmp / "m")

    def test_wrong_device_code(self):
        self.assertEqual(bundle.check_device_code(BUNDLE / bundle.PROBE, ROCM), 1)
        both = self.tmp / "both"
        sh(ROCM / "lib/llvm/bin/clang++", "-x", "hip", f"--offload-arch={G}", "--offload-arch=gfx1030", f"--rocm-path={ROCM}",
           "-std=c++17", "-o", both, RUNTIME / "hip_smoke.cpp")
        self.rejects("gfx1030, expected gfx1100 only", bundle.check_device_code, both, ROCM)
        self.rejects("no GPU", bundle.check_device_code, Path("/bin/true"), ROCM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
