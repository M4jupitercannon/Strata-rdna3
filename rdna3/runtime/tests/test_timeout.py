"""Tests of the limits in bundle.py when a kill does not end the process, as with a card stuck in the driver.

    python3 -B rdna3/runtime/tests/test_timeout.py

Needs no ROCm, no GPU and no bundle.  The kill is replaced by nothing, so the "stuck" process is a sleep that lives on.
"""
import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

RUNTIME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNTIME))
sys.dont_write_bytecode = True
import bundle  # noqa: E402

LINES = "device 0 line\ndevice 1 line\n"
SLEEP = 30   # far beyond every limit here; also the end of a process that the cleanup missed
# the supervisor as a program of its own: its exit must not wait for the process either
PROGRAM = """
import subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import bundle
subprocess.Popen.kill = lambda self: None
bundle.PROBE_GRACE = 1
bundle.check_bundle = lambda *a: {"source": {"commit": "c"}, "runtime": {"rocm": "r"}}
bundle.PROBE = "probe"
sys.argv = ["bundle.py", "smoke", sys.argv[2], "--timeout", "1"]
sys.exit(bundle.main())
"""


class Timeout(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name).resolve()
        self.stuck = self.tmp / "probe"
        self.stuck.write_text(f"#!/bin/sh\necho $$ > '{self.tmp}/pid'\nprintf '{LINES}'\necho a message >&2\nexec sleep {SLEEP}\n")
        self.stuck.chmod(0o755)
        self.addCleanup(self.end_stuck)

    def pid(self):
        return int((self.tmp / "pid").read_text())

    def end_stuck(self):
        """Really kill the process; reap it if it is our child, else init does."""
        if not (self.tmp / "pid").exists():   # never started, or known to have ended
            return
        pid = self.pid()
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)

    def rejection(self, f, *args, **kw):
        """(message, stdout, seconds) of a call that must be rejected."""
        out, start = io.StringIO(), time.monotonic()
        with contextlib.redirect_stdout(out), self.assertRaises(bundle.Reject) as c:
            f(*args, **kw)
        return str(c.exception), out.getvalue(), time.monotonic() - start

    def assert_uncertain(self, message):
        self.assertIn("a message", message)
        self.assertIn(f"PID {self.pid()} may still be running", message)
        os.kill(self.pid(), 0)   # it does: the kill was ineffective

    def test_probe_survives_the_kill(self):
        with mock.patch.object(subprocess.Popen, "kill") as kill, mock.patch.object(bundle, "PROBE_GRACE", 1):
            message, out, seconds = self.rejection(bundle.run_probe, self.stuck, 8, 1)
        kill.assert_called_once_with()
        self.assertLess(seconds, 4)
        self.assertEqual(out, LINES)
        self.assert_uncertain(message)

    def test_program_ends_although_the_probe_survives(self):
        start = time.monotonic()
        # pipes: they reach their end only if the surviving probe does not hold them
        p = subprocess.run([sys.executable, "-B", "-c", PROGRAM, str(RUNTIME), str(self.tmp)], capture_output=True, text=True,
                           timeout=SLEEP + 10)
        self.assertLess(time.monotonic() - start, 4)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertTrue(p.stdout.endswith(LINES), p.stdout)
        self.assertIn("bundle: REJECTED: ", p.stderr)
        self.assert_uncertain(p.stderr)

    def test_effective_kill_reports_no_survivor(self):
        with mock.patch.object(bundle, "PROBE_GRACE", 1):
            message, out, seconds = self.rejection(bundle.run_probe, self.stuck, 8, 1)
        self.assertLess(seconds, 4)
        self.assertEqual(out, LINES)
        self.assertIn("a message", message)
        self.assertNotIn("may still be running", message)
        with self.assertRaises(ProcessLookupError):   # ended and reaped
            os.kill(self.pid(), 0)
        (self.tmp / "pid").unlink()

    def test_other_commands_survive_the_kill(self):
        """check starts the engine, which loads the HIP runtime, through run()."""
        with mock.patch.object(subprocess.Popen, "kill"):
            message, _, seconds = self.rejection(bundle.run, self.stuck, timeout=1, grace=1)
        self.assertLess(seconds, 4)
        self.assert_uncertain(message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
