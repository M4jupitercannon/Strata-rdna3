"""check_dsv41_remote_header.py against a fake server: no network, no weights, no GPU.

    python3 -m unittest discover -s rdna3 -p 'test*header*.py'
"""
from __future__ import annotations

import contextlib
import errno
import io
import pathlib
import sys
import tempfile
import unittest
import urllib.error
from email.message import Message
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_dsv41_remote_header as RH  # noqa: E402
import test_inventory as TI  # noqa: E402

SIGNED = "https://cdn.example/blob?X-Signature=SECRET"


def headers(**kw) -> Message:
    m = Message()
    for k, v in kw.items():
        m[k.replace("_", "-")] = v
    return m


class Body(io.BytesIO):
    """A response that counts what is read from it."""

    def __init__(self, server, status, head, data):
        super().__init__(data)
        self.server, self.status, self.headers = server, status, head

    def read(self, n=-1):
        data = super().read(n)
        self.server.sizes.append(n)
        self.server.sent += len(data)
        return data


class Server:
    """Opens like urllib: the first host redirects to a signed URL, which serves ranges of `data` padded with zeros."""

    def __init__(self, data=b"", status=206, location=SIGNED, **head):
        self.data, self.status, self.location, self.head = data, status, location, head
        self.ranges, self.sizes, self.sent = [], [], 0

    def __call__(self, req, timeout):
        assert timeout
        if req.full_url != SIGNED:
            raise urllib.error.HTTPError(req.full_url, 302, "Found", headers(Location=self.location), None)
        a, b = map(int, req.get_header("Range")[len("bytes="):].split("-"))
        self.ranges.append((a, b))
        if self.status >= 400:
            raise urllib.error.HTTPError(SIGNED, self.status, "refused " + SIGNED, headers(), None)
        head = {"Content_Range": "bytes %d-%d/%d" % (a, b, RH.SIZE), **self.head}
        return Body(self, self.status, headers(**head), self.data[a:b + 1].ljust(b + 1 - a, b"\0") + b"more")


class RemoteHeader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.kv, self.t = TI.model()

    def gguf(self) -> bytes:
        return TI.write(self.dir / "m.gguf", self.kv, self.t).read_bytes()

    def run_main(self, server, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = RH.main(list(map(str, argv)), server)
        for word in ("SECRET", "cdn.example"):
            self.assertNotIn(word, out.getvalue())
        return rc, out.getvalue()

    def no_verdict(self, server, *words):
        rc, out = self.run_main(server)
        self.assertEqual(rc, 2, out)
        self.assertNotIn("PASS", out)
        for w in words:
            self.assertIn(w, out)

    def test_supported_header_in_several_ranges(self):
        data = self.gguf()
        s = Server(data)
        with mock.patch.object(RH, "CHUNK", 1000):
            rc, out = self.run_main(s, "--keep", self.dir / "kept.gguf")
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS", out)
        n = -(-len(data) // 1000)
        self.assertGreater(n, 2)
        self.assertEqual(s.ranges, [(i * 1000, i * 1000 + 999) for i in range(n)])   # and none after the header's end
        self.assertEqual(s.sent, n * 1000)
        self.assertEqual((self.dir / "kept.gguf").read_bytes(), data.ljust(-(-len(data) // 32) * 32, b"\0"))   # no payload

    def test_unsupported_routed_tensor(self):
        name = TI.exps("down", 1)
        self.t[name] = ("Q5_K", self.t[name][1])
        rc, out = self.run_main(Server(self.gguf()))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL  %s: routed down Q5_K has no reader" % name, out)
        self.assertNotIn("PASS", out)

    def test_keep_that_cannot_be_written_is_no_verdict(self):
        """Exit code 2: 1 would say that the tensors have problems."""
        kept = self.dir / "kept.gguf"
        rc, out = self.run_main(Server(self.gguf()), "--keep", self.dir / "absent" / "kept.gguf")
        self.assertEqual(rc, 2, out)
        self.assertIn("NO VERDICT", out)
        self.assertNotIn("PASS", out)
        real = pathlib.Path.open

        def full(path, mode="r", *a, **k):
            f = real(path, mode, *a, **k)
            if path == kept:
                f.close()
                f = mock.MagicMock()
                f.__enter__.return_value.write.side_effect = OSError(errno.ENOSPC, "No space left on device")
                f.__exit__.return_value = False
            return f
        with mock.patch.object(pathlib.Path, "open", full):
            rc, out = self.run_main(Server(self.gguf()), "--keep", kept)
        self.assertEqual(rc, 2, out)
        self.assertIn("No space left", out)
        self.assertFalse(kept.exists())   # no partial file
        kept.write_bytes(b"mine")
        with self.assertRaises(SystemExit) as e:
            self.run_main(Server(), "--keep", kept)
        self.assertEqual((e.exception.code, kept.read_bytes()), (2, b"mine"))

    def test_temporary_file_error_is_no_verdict(self):
        with mock.patch.object(RH.tempfile, "TemporaryDirectory", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            self.no_verdict(Server(self.gguf()), "No space left")

    def test_stops_at_the_limit(self):
        self.assertEqual(RH.LIMIT, 64 * 1024 * 1024)
        s = Server(self.gguf())
        with mock.patch.object(RH, "CHUNK", 1000), mock.patch.object(RH, "LIMIT", 2500):
            self.no_verdict(s, "not complete within the limit of 2500")
        self.assertEqual(s.ranges, [(0, 999), (1000, 1999), (2000, 2499)])
        self.assertEqual(s.sent, 2500)

    def test_refused_before_the_body_is_read(self):
        data = self.gguf()
        for s, word in ((Server(data, status=200), "HTTP 200"),
                        (Server(data, Content_Range="bytes 0-9/10"), "another range"),
                        (Server(data, Content_Encoding="gzip"), "compressed")):
            with self.subTest(word):
                self.no_verdict(s, word)
                self.assertEqual((len(s.ranges), s.sizes), (1, []))

    def test_errors_do_not_show_the_signed_url(self):
        self.no_verdict(Server(status=403), "HTTP 403")
        self.no_verdict(Server(location=SIGNED.replace("https", "http")), "away from https")
        self.no_verdict(Server(location="https://other.example/?X-Signature=SECRET"), "redirects")
        self.no_verdict(mock.Mock(side_effect=urllib.error.URLError(SIGNED)), "URLError")
        self.no_verdict(mock.Mock(side_effect=ValueError(SIGNED)), "ValueError")

    def test_wrong_file_is_not_read_on(self):
        for data, word in ((b"PK", "not a GGUF"), (b"GGUF\x09" + self.gguf()[5:], "version 9")):
            with self.subTest(word):
                s = Server(data)
                self.no_verdict(s, word)
                self.assertEqual(len(s.ranges), 1)


if __name__ == "__main__":
    unittest.main()
