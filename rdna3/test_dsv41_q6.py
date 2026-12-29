"""Offline Q4_K gate/up + Q6_K down. No model, ROCm installation or GPU required."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/dsv41"
IQ = (SRC / "ds4_iq.cu").read_text()


def section(start, end):
    i = IQ.index(start)
    return IQ[i:IQ.index(end, i)]


# PROTOTYPE: compile the actual scalar decoder templates and switches on the host.
# Supply CPU equivalents of the intrinsics Q6_K uses. No grid or device is simulated.
HOST = r"""
#include <cassert>
#include <cstring>
#include "strata/kernels/f16_bits.hpp"
#include "ds4_packinfo.cpp"
#include "ds4_gguf_cpu.hpp"
#define __device__
#define __forceinline__ inline
#define __ushort_as_half(h) (h)
#define __half2float(h) strata::kernels::f32_from_f16(h)
#define __fmul_rn(a,b) ((a)*(b))
#define __fadd_rn(a,b) ((a)+(b))
#define __fsub_rn(a,b) ((a)-(b))
struct int4 { int x,y,z,w; };
int __dp4a(unsigned a, unsigned b, int sum) {
    for (int i=0; i<32; i+=8) sum += int8_t(a >> i) * int8_t(b >> i);
    return sum;
}
unsigned __vsub4(unsigned a, unsigned b) {
    unsigned v = 0;
    for (int i=0; i<32; i+=8) v |= unsigned(uint8_t((a >> i) - (b >> i))) << i;
    return v;
}
// Declarations for other types' discarded branches.
struct uint2 { unsigned x,y; };
struct int2 { int x,y; };
int2 make_int2(int,int);
unsigned __byte_perm(unsigned,unsigned,unsigned);
float __uint_as_float(unsigned);
int __popc(unsigned);
#include "ds4_q6k.cuh"
namespace strata::ds4::gguf::iq {
"""

PROBE = r"""
}
using namespace strata::ds4::gguf::iq;
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--no-cpu") {
        strata::ds4::gguf::IqCpu fmt;
        std::string err;
        assert(!strata::ds4::gguf::iq_cpu_fmt(12, 14, 5120, 2304, fmt, err));
        assert(!err.empty());
        return 0;
    }
    if (argc == 2) return strata::ds4::pack_info(argv[1], stdout);
    assert(expert_supported(12, false) && expert_supported(12, true));
    assert(!expert_supported(14, false) && expert_supported(14, true));
    assert(supported(13) && !expert_supported(13, true) && !expert_supported(13, false));
    assert(!expert_supported(999, true));
    assert(row_bytes(12, 5120) == 2880 && row_bytes(14, 2304) == 1890);

    // Nine consecutive blocks, alternating alignment. Pack known codes independently
    // in ggml's four planes and keep the original floats for the reference.
    alignas(4) uint8_t row[9 * 210] = {};
    float ref[2304];
    for (int n=0; n<9; ++n) {
        uint8_t* b = row + n * 210;
        float d = (n+1) / 1024.f;
        uint16_t bits = strata::kernels::f16_from_f32(d);
        std::memcpy(b+208, &bits, 2);
        for (int i=0; i<256; ++i) {
            int code = (37*i + 13*n + i/32) % 64;
            int scale = (53*(i/16) + n) % 256 - 128;
            b[192 + i/16] = uint8_t(scale);
            b[(i/128)*64 + i%64] |= (code & 15) << (i%128 >= 64 ? 4 : 0);
            b[128 + (i/128)*32 + i%32] |= (code >> 4) << (2*((i/32)%4));
            ref[256*n+i] = d * scale * (code-32);
        }
    }
    for (int k=0; k<72; ++k) {
        Sub sub;
        decode<kQ6_K>(row, k, nullptr, sub);
        int8_t x[32];
        double want = 0;
        for (int p=0; p<4; ++p) {
            float w[8];
            deq8<kQ6_K>(row, k, p, nullptr, w);
            for (int j=0; j<8; ++j) {
                int i = 8*p+j;
                float value = ref[k*32+i];
                assert(w[j] == value);
                int q = int8_t(unsigned(sub.q[i/4]) >> (8*(i%4)));
                assert(sub.d * (i<16 ? sub.s0 : sub.s1) * q == value);
                x[i] = int8_t((19*i + 7*k) % 255 - 127);
                want += double(value) * x[i];
            }
        }
        int4 lo, hi;
        std::memcpy(&lo, x, 16);
        std::memcpy(&hi, x+16, 16);
        assert(sub_dot<kQ6_K>(sub, lo, hi) == float(want));
    }
}
"""


class RoutedQ6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        cls.exe = cls.path / "probe"
        (cls.path / "cuda_runtime.h").write_text("using cudaStream_t = void*;\n")
        (cls.path / "cuda_fp16.h").touch()
        source = "\n".join([
            HOST,
            section("template <int T>\nstruct Ty;", "static_assert(sizeof(block_iq2_xxs)"),
            section("__device__ __forceinline__ uint32_t ld2", "// --------------------------------"),
            section("#define DS4_IQ_SWITCH", "// CUDA: a persistent grid"),
            section("bool expert_supported(", "bool gate_up("),
            PROBE,
        ])
        cpu = [str(SRC / f"ds4_{kind}_cpu.cpp") for kind in ("iq", "gg", "tq")]
        subprocess.run(["g++", "-std=c++17", "-fno-strict-aliasing", *cpu, "-I", str(cls.path),
                        "-I", str(SRC), "-I", str(ROOT / "include"), "-x", "c++", "-", "-o", str(cls.exe)],
                       input=source, text=True, check=True)

    def test_decode_tiles_and_integer_dots(self):
        subprocess.run([self.exe], check=True, cwd=self.path)

    def test_spill_without_ggml_cpu(self):
        subprocess.run([self.exe, "--no-cpu"], check=True, cwd=self.path)
        model = (SRC / "ds4_model.cu").read_text()
        self.assertIn("l.n_vram < l.n_exp && l.lay.fmt == gg::kFmtMXFP4 && l.lay.K[2] == gg::iq::kQ6_K", model)
        self.assertIn("if (!gg::iq_cpu_fmt(l.lay.K[0], l.lay.K[2]", model)

    def test_dispatch_sites(self):
        for op in ("DN_", "LD_", "SD_"):
            self.assertIn(f"DS4_IQ_DOWN_SWITCH(a.td, {op})", IQ)
        for op in ("GU_", "LG_", "SG_"):
            self.assertIn(f"DS4_IQ_SWITCH(a.tg, {op})", IQ)
        gg = (SRC / "ds4_gguf.cu").read_text()
        for op in ("gate_up", "down"):
            self.assertEqual(gg.count(f"if (!iq::{op}(ia,"), 2)
            self.assertIn(f"if (!iq::set_{op}(q, s)) return fail(", gg)

    def test_pack_info_twenty_mixed_layers_and_negative_controls(self):
        (self.path / "ds4.txt").write_text(
            f"model_dir {self.path}\nnum_hidden_layers 20\nn_routed_experts 2\n"
            "num_experts_per_tok 1\nhidden_size 256\nmoe_intermediate_size 256\n")
        lines = ["file 0 synthetic.bin"]
        offset = 0
        for layer in range(20):
            for expert in range(2):
                for role, typ, size in [("w1", "Q4_K", 144), ("w3", "Q4_K", 144), ("w2", "Q6_K", 210)]:
                    name = f"layers.{layer}.ffn.experts.{expert}.{role}.weight"
                    lines.append(f"tensor {name} {typ} 0 {offset} {size*256} 256 256")
                    offset += size*256
        # PROTOTYPE: sparse file for pack-info's length check. Numerical data is in the decoder test.
        with (self.path / "synthetic.bin").open("wb") as f:
            f.truncate(offset)
        for old, new in [("", ""), ("w2.weight Q6_K", "w2.weight Q5_K"),
                         ("w3.weight Q4_K", "w3.weight Q6_K"), ("w1.weight Q4_K", "w1.weight Q6_K")]:
            with self.subTest(change=new):
                manifest = "\n".join(lines).replace(old, new, 1)
                (self.path / "tensors.txt").write_text(manifest)
                run = subprocess.run([self.exe, self.path], capture_output=True, text=True)
                self.assertEqual(run.returncode, int(bool(new)), run.stdout)
                if new:
                    self.assertIn("no fused expert kernel", run.stdout)
                else:
                    rows = [s.split() for s in run.stdout.splitlines() if s.strip() and s.split()[0].isdigit()]
                    self.assertEqual([r[:3] for r in rows], [[str(i), "Q4_K", "Q6_K"] for i in range(20)])


if __name__ == "__main__":
    unittest.main()
