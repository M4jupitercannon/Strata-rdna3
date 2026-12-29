#!/usr/bin/env python3
"""Can the DSV4.1 engine run the released Flash-1214 Q4_K_M GGUF?  Asked of its header on Hugging Face, before the download.

    python3 rdna3/check_dsv41_remote_header.py [--keep header.gguf]

It reads the pinned file's metadata and tensor directory with HTTP range requests, at most LIMIT bytes in all, and hands them
to check_dsv41_inventory.py.  The last range runs less than CHUNK bytes into the weights; --keep leaves those out.  No login,
no token.  A server that answers with the whole file (HTTP 200) is refused before its body is read.  The download host's URLs
are signed: no message holds one.

Exit code 0: the inventory check found nothing.  1: it found problems.  2: no verdict - no complete header, or a file
(--keep, temporary) that could not be written.
"""
from __future__ import annotations

import argparse
import http.client
import pathlib
import struct
import sys
import tempfile
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlsplit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_dsv41_inventory as CI  # noqa: E402

REPO = "OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF"
REVISION = "067f98c805a3eded6195e5a53087e1128f7c348f"
FILE = "DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf"
SIZE = 444894867968
URL = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, REVISION, FILE)

LIMIT = 64 << 20   # bytes of the file, all ranges together
CHUNK = 1 << 20   # less than this much payload comes along behind the header
REDIRECTS = 5
TIMEOUT = 60


class FetchError(Exception):
    """Its text is ours alone: urllib's own messages can hold the signed URL."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect comes back as an HTTPError: urllib's own handling reads its whole body and may leave https."""

    def redirect_request(self, *args):
        return None


OPEN = urllib.request.build_opener(NoRedirect).open


def get_range(start: int, n: int, open_=None) -> bytes:
    """Exactly bytes start .. start+n-1 of the pinned file."""
    open_, url = open_ or OPEN, URL
    what = "bytes %d-%d" % (start, start + n - 1)
    try:
        for _ in range(REDIRECTS + 1):
            if urlsplit(url).scheme != "https":
                raise FetchError("%s: redirected away from https" % what)
            req = urllib.request.Request(url, headers={"Range": what.replace(" ", "="), "Accept-Encoding": "identity",
                                                       "User-Agent": "gguf-header-check"})
            try:
                resp = open_(req, timeout=TIMEOUT)
            except urllib.error.HTTPError as e:
                e.close()
                if e.code not in (301, 302, 303, 307, 308) or not e.headers.get("Location"):
                    raise FetchError("%s: HTTP %d" % (what, e.code)) from None
                url = urljoin(url, e.headers["Location"])
                continue
            with resp:
                if resp.status != 206:
                    raise FetchError("%s: HTTP %d instead of 206 - the range was ignored, body not read" % (what, resp.status))
                if resp.headers.get("Content-Range") != "%s/%d" % (what, SIZE):
                    raise FetchError("%s: another range or file size came back than the pinned %d bytes, body not read" %
                                     (what, SIZE))
                if resp.headers.get("Content-Encoding", "identity") != "identity":
                    raise FetchError("%s: the body is compressed, not read" % what)
                data = resp.read(n)
            if len(data) != n:
                raise FetchError("%s: only %d bytes came" % (what, len(data)))
            return data
        raise FetchError("%s: more than %d redirects" % (what, REDIRECTS))
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise FetchError("%s: %s" % (what, type(e).__name__)) from None


def fetch_header(path: pathlib.Path, open_=None) -> int:
    """Writes the file's first bytes to path until the header is whole; returns how many."""
    have = 0
    with path.open("wb") as f:
        while have < min(LIMIT, SIZE):
            data = get_range(have, min(CHUNK, LIMIT - have, SIZE - have), open_)
            if not have and data[:4] != b"GGUF":
                raise FetchError("not a GGUF file")
            f.write(data)
            f.flush()
            have += len(data)
            try:
                CI.read_header(path)
            except CI.HeaderError as e:
                if isinstance(e.__cause__, (struct.error, MemoryError, OverflowError)):
                    continue   # cut short: read on
                raise FetchError(str(e)) from None
            return have
    raise FetchError("the header is not complete within the limit of %d bytes" % LIMIT)


def keep(path: pathlib.Path, data: bytes):
    """Writes the new file whole or leaves none."""
    with path.open("xb") as f:
        try:
            f.write(data)
            f.flush()
        except OSError:
            path.unlink()
            raise


def main(argv=None, open_=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", type=pathlib.Path, help="also write the header, without the payload read behind it, to this new file")
    a = ap.parse_args(argv)
    try:
        if a.keep and a.keep.exists():
            ap.error("%s exists" % a.keep)
        print("%s @ %s\n%s, %d bytes" % (REPO, REVISION, FILE, SIZE))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / FILE
            n = fetch_header(path, open_)
            g = CI.read_header(path)
            print("read %d bytes; the header ends before byte %d; GGUF version %d, %d tensors" %
                  (n, g.data_start, g.version, len(g.tensors)))
            if a.keep:
                keep(a.keep, path.read_bytes()[:g.data_start])
            return CI.main([str(path)])
    except (FetchError, OSError) as e:   # (a traceback would exit with 1, which says problems were found)
        print("NO VERDICT  %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
