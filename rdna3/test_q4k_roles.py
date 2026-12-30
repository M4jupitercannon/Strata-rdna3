"""Q4_K in DSV4.1's float roles and Engram tables: the engine's own CPU code on synthetic superblocks, no weights, no GPU.

    python3 -B -m unittest -v rdna3.test_q4k_roles

Compiles src/dsv41/ds4_gg_cpu.cpp and the Engram reader (ds4_engram_io.hpp) with g++ and compares what they return, bit for
bit, with a decode written here from the format (third_party/ggml/ggml-common.h, block_q4_K).  STRATA_GGML_DIR=<a llama.cpp
checkout>: ggml's own to_float does the decode, as in the engine.  Without it a stand-in for ggml (SHIM below) does, so
that run checks the loader's chunks, sizes, offsets and errors, not ggml.
"""
from __future__ import annotations

import contextlib
import io
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "dsv41"))
import pack_gguf as PG  # noqa: E402
from rdna3 import test_inventory as TI  # noqa: E402

GGML = os.environ.get("STRATA_GGML_DIR")
BLOCK, VALUES = 144, 256

# Only what ds4_gg_cpu.cpp names; the parts these tests do not call return nothing.
SHIM = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
enum ggml_type { GGML_TYPE_Q4_K = 12 };
typedef uint16_t ggml_fp16_t;
struct ggml_type_traits {
    void (*to_float)(const void*, float*, int64_t);
    void (*from_float_ref)(const float*, void*, int64_t);
};
struct ggml_type_traits_cpu {
    void (*from_float)(const float*, void*, int64_t);
    void (*vec_dot)(int, float*, size_t, const void*, size_t, const void*, size_t, int);
    ggml_type vec_dot_type;
};
inline float shim_half(uint16_t h) {   // (normal halves and zero: all these tests write)
    const uint32_t e = h >> 10 & 31, u = (uint32_t) (h >> 15) << 31 | (e ? (e + 112) << 23 | (uint32_t) (h & 1023) << 13 : 0);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline void shim_q4k(const void* src, float* y, int64_t k) {
    const block_q4_K* x = (const block_q4_K*) src;
    for (int64_t i = 0; i < k; ++i) {
        const block_q4_K& b = x[i / 256];
        const int v = (int) (i % 256), j = v / 32, s = j & 3;
        const uint8_t* q = b.scales;
        const int hi = j < 4 ? q[s] & 63 : (q[8 + s] & 15) | (q[s] >> 6) << 4;
        const int lo = j < 4 ? q[4 + s] & 63 : q[8 + s] >> 4 | (q[4 + s] >> 6) << 4;
        const uint8_t c = b.qs[v / 64 * 32 + v % 32];
        y[i] = shim_half(b.d) * (float) hi * (float) (v % 64 < 32 ? c & 15 : c >> 4) - shim_half(b.dmin) * (float) lo;
    }
}
inline const ggml_type_traits* ggml_get_type_traits(ggml_type t) {
    static const ggml_type_traits q4k = {shim_q4k, nullptr}, none = {nullptr, nullptr};
    return t == GGML_TYPE_Q4_K ? &q4k : &none;
}
inline const ggml_type_traits_cpu* ggml_get_type_traits_cpu(ggml_type) { return nullptr; }
inline size_t ggml_row_size(ggml_type, int64_t) { return 0; }
inline size_t ggml_type_size(ggml_type) { return 0; }
inline uint16_t ggml_fp32_to_fp16(float) { return 0; }
inline void ggml_cpu_init() {}
inline int ggml_cpu_has_avx2() { return 0; }
inline int ggml_cpu_has_f16c() { return 0; }
inline int ggml_cpu_has_fma() { return 0; }
"""

# values <file> <bytes>: gg_q4k_values over the file -> stdout: F32; stderr: the largest read, or the error (exit 3)
# rows <file> <kind> <hd> <direct> <offset>..: the rows through EgReader -> stdout: codes then scales, a row at a time
HARNESS = r"""
#include "ds4_engram_io.hpp"
#ifdef REAL_GGML
extern "C" void ggml_cpu_init(void) {}   // (ggml-cpu's tables: not used by to_float)
#endif
using namespace strata::ds4;
int main(int argc, char** argv) {
    const std::string mode = argv[1];
    if (mode == "values") {
        std::FILE* f = std::fopen(argv[2], "rb");
        size_t most = 0;
        std::vector<float> v;
        std::string err;
        const bool ok = gguf::gg_q4k_values(std::strtoull(argv[3], nullptr, 10), [&](size_t off, size_t n, uint8_t* p) {
            most = std::max(most, n);
            return std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(p, 1, n, f) == n;
        }, v, err);
        std::fclose(f);
        if (!ok) { std::fprintf(stderr, "%s", err.c_str()); return 3; }
        std::fprintf(stderr, "%zu", most);
        std::fwrite(v.data(), 4, v.size(), stdout);
        return 0;
    }
    const std::string kind = argv[3];
    const int hd = std::atoi(argv[4]), n = argc - 6;
    EgBatch b;
    for (int i = 0; i < n; ++i) {
        EgRead r;
        r.file = 0;
        r.off = std::strtoull(argv[6 + i], nullptr, 10);
        if (kind == "q4k") { r.n = (uint32_t) (hd / 256 * gguf::kQ4kBytes); r.q4k = hd; }
        if (kind == "mxfp8") { r.n = (uint32_t) (hd / 32 * 33); r.mx8 = true; }
        if (kind == "q6k") r.n = (uint32_t) (hd / 256 * 210);
        if (kind == "iq4nl") r.n = (uint32_t) (hd / 32 * 18);
        if (kind == "split") { r.n = (uint32_t) hd; r.file2 = 0; r.off2 = r.off + r.n; r.n2 = (uint32_t) hd / 32; }
        b.reads.push_back(r);
    }
    const size_t c = b.reads[0].dst_bytes(hd), s = b.reads[0].scale_bytes(hd), row = c + s;
    std::vector<float> mem(((size_t) n * row + 3) / 4 + 1);
    uint8_t* out = (uint8_t*) mem.data();
    std::memset(out, 0xEE, mem.size() * 4);
    for (int i = 0; i < n; ++i) { b.reads[(size_t) i].dst = out + (size_t) i * row; b.reads[(size_t) i].scales = out + (size_t) i * row + c; }
    EgReader rd;
    rd.start({argv[2]}, 2, {(char) std::atoi(argv[5])});
    rd.submit(b);
    rd.wait(b);
    for (uint8_t ok : b.ok) if (!ok) return 3;
    std::fwrite(out, 1, (size_t) n * row, stdout);
}
"""


def superblocks(n: int, seed: int) -> bytes:
    """Random scales, mins and codes; halves of ordinary size, both signs, and some zero."""
    r = random.Random(seed)
    half = lambda: 0 if r.random() < 0.05 else r.randrange(2) << 15 | r.randrange(4, 16) << 10 | r.randrange(1024)  # noqa: E731
    return b"".join(struct.pack("<HH", half(), half()) + r.randbytes(12 + 128) for _ in range(n))


def decode(raw: bytes) -> bytes:
    """block_q4_K -> F32: d * scale * q - dmin * min.  Exact products, one rounding, as ggml's float arithmetic."""
    out = []
    for o in range(0, len(raw), BLOCK):
        d, dmin = struct.unpack_from("<ee", raw, o)
        s, qs = raw[o + 4:o + 16], raw[o + 16:o + BLOCK]
        scale = [x & 63 for x in s[:4]] + [s[8 + i] & 15 | s[i] >> 6 << 4 for i in range(4)]
        low = [x & 63 for x in s[4:8]] + [s[8 + i] >> 4 | s[4 + i] >> 6 << 4 for i in range(4)]
        for j in range(8):
            part, up = qs[j // 2 * 32:j // 2 * 32 + 32], 4 * (j % 2)
            out += [d * scale[j] * (c >> up & 15) - dmin * low[j] for c in part]
    return struct.pack("<%df" % len(out), *out)


class Q4KRoles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = pathlib.Path(tmp.name)
        shim = cls.dir / "shim"
        shim.mkdir()
        (cls.dir / "harness.cpp").write_text(HARNESS)
        inc = ["-I%s" % (ROOT / d) for d in ("src/dsv41", "include")]
        src = [str(cls.dir / "harness.cpp"), str(ROOT / "src/dsv41/ds4_gg_cpu.cpp")]
        # the expert lane's kernels are not linked: nothing here calls them
        cxx = [os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-pthread", "-Wl,--unresolved-symbols=ignore-all"]
        real = []
        if GGML:
            g = pathlib.Path(GGML).resolve() / "ggml"
            (shim / "ggml-version.h").write_text('#define GGML_VERSION "test"\n#define GGML_COMMIT "test"\n')   # (cmake's)
            inc += ["-I%s" % shim]
            inc += ["-I%s" % (g / "include"), "-I%s" % (g / "src")]
            for name in ("ggml.c", "ggml-quants.c"):
                real.append(str(cls.dir / (name + ".o")))
                cls.build([os.environ.get("CC", "gcc"), "-std=gnu11", "-O1", "-D_GNU_SOURCE", *inc, "-c", str(g / "src" / name), "-o", real[-1]])
            real.append("-DREAL_GGML")
        else:
            inc += ["-I%s" % shim, "-I%s" % (ROOT / "third_party/ggml")]
            (shim / "ggml.h").write_text(SHIM)
            (shim / "ggml-cpu.h").write_text('#include "ggml.h"\n')
        cls.exe, cls.stub = cls.dir / "with", cls.dir / "without"
        cls.build([*cxx, "-DSTRATA_DSV41_TQ_CPU=1", *inc, *src, *real, "-lm", "-o", str(cls.exe)])
        cls.build([*cxx, *inc, *src, "-o", str(cls.stub)])

    @staticmethod
    def build(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError("%s\n%s" % (" ".join(cmd), p.stderr[-3000:]))

    def run_on(self, data: bytes, mode: str, *args, exe=None):
        path = self.dir / "data.bin"
        path.write_bytes(data)
        p = subprocess.run([str(exe or self.exe), mode, str(path), *map(str, args)], capture_output=True)
        return p.returncode, p.stdout, p.stderr.decode()

    def test_float_roles_match_the_reference(self):
        for n in (1, 63, 64, 65, 150):
            with self.subTest(superblocks=n):
                raw = superblocks(n, n)
                rc, out, most = self.run_on(raw, "values", len(raw))
                self.assertEqual(rc, 0, most)
                self.assertTrue(out == decode(raw), "values differ from the reference")
                self.assertEqual(int(most), min(n, 64) * BLOCK)   # (never more of the file than 64 superblocks at once)

    def test_float_role_errors(self):
        raw = superblocks(65, 1)
        for size, why in ((0, "not whole"), (BLOCK - 1, "not whole"), (BLOCK + 16, "not whole"), (66 * BLOCK, "read failed")):
            with self.subTest(size=size):
                rc, out, err = self.run_on(raw, "values", size)
                self.assertEqual((rc, out), (3, b""))
                self.assertIn(why, err)

    def test_a_build_without_ggml_refuses(self):
        raw = superblocks(2, 2)
        rc, out, err = self.run_on(raw, "values", len(raw), exe=self.stub)
        self.assertEqual((rc, out), (3, b""))
        self.assertIn("no ggml decode for Q4_K", err)
        self.assertEqual(self.run_on(raw, "rows", "q4k", 256, 0, 0, exe=self.stub)[0], 3)

    def test_engram_rows_match_the_reference(self):
        for hd in (256, 512):
            size, lead = hd // VALUES * BLOCK, 48   # (a table starts anywhere in its file)
            raw = superblocks(40 * hd // VALUES, hd)
            rows = [7, 0, 39, 7, *range(10, 30)]
            want = b"".join(decode(raw[i * size:(i + 1) * size]) for i in rows)
            for direct in (0, 1):
                with self.subTest(hd=hd, direct=direct):
                    rc, out, _ = self.run_on(b"\xff" * lead + raw, "rows", "q4k", hd, direct, *(lead + i * size for i in rows))
                    self.assertEqual(rc, 0)
                    self.assertTrue(out == want, "rows differ from the reference")
        self.assertEqual(self.run_on(raw, "rows", "q4k", hd, 0, len(raw) - 16)[0], 3)   # past the file's end

    def test_the_packer_points_at_the_ggufs_q4k(self):
        kv, tensors = TI.model()
        roles = {"blk.0.ffn_gate_inp.weight": "layers.0.ffn.gate.weight", "blk.1.engram_embd.weight": "layers.1.engram.embed.weight"}
        for name in roles:
            tensors[name] = ("Q4_K", tensors[name][1])
        (self.dir / "m").mkdir()
        TI.write(self.dir / "m" / "model.gguf", kv, tensors)
        with mock.patch.object(sys, "argv", ["pack_gguf.py", "--model", str(self.dir / "m"), "--out", str(self.dir / "o")]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(PG.main(), 0)
        lines = {f[1]: f for f in map(str.split, (self.dir / "o" / "tensors.txt").read_text().splitlines()) if f[:1] == ["t"]}
        for name, ours in roles.items():
            k, n = tensors[name][1]
            self.assertEqual((lines[ours][2], int(lines[ours][5])), ("Q4_K", k * n // VALUES * BLOCK))

    def test_the_other_engram_types_are_read_as_before(self):
        hd = 256
        raw = random.Random(5).randbytes(20000)
        pad = lambda b: b + b"\xee" * (hd + hd // 32 - len(b))  # noqa: E731  (what the row's slot keeps)

        def mx8(o):
            blocks = [raw[o + 33 * k:o + 33 * k + 33] for k in range(hd // 32)]
            return b"".join(b[1:] for b in blocks) + b"".join(b[:1] for b in blocks)
        want = {"mxfp8": mx8, "q6k": lambda o: pad(raw[o:o + 210]), "iq4nl": lambda o: pad(raw[o:o + 144]),
                "split": lambda o: raw[o:o + hd + hd // 32]}
        at = [32, 5000, 32, 12345]
        for kind, f in want.items():
            with self.subTest(kind=kind):
                rc, out, _ = self.run_on(raw, "rows", kind, hd, 0, *at)
                self.assertEqual(rc, 0)
                self.assertTrue(out == b"".join(map(f, at)), "%s rows changed" % kind)


if __name__ == "__main__":
    unittest.main()
