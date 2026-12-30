"""check_dsv41_inventory.py on synthetic header-only GGUFs: no weights, no GPU, no network.

    python3 -B -m unittest -v rdna3.test_inventory
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import re
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rdna3"))
import check_dsv41_inventory as CI  # noqa: E402

ID = {name: typ for typ, (name, _, _) in CI.PG.TYPES.items() if typ != 43}
ID.update({name: typ for typ, name in CI.INT_TYPES.items()})
D, FF, NEXP, HEADS, HD, QL, OL, OG, HC, IXH, VOCAB = 512, 256, 4, 2, 512, 256, 128, 2, 2, 2, 6
NGRAM, EHEADS, EHD = 3, 2, 256
COLS = (NGRAM - 1) * EHEADS
A = "deepseek41."


def s(x: str) -> bytes:
    return struct.pack("<Q", len(x.encode())) + x.encode()


def value(v) -> bytes:
    if isinstance(v, str):
        return struct.pack("<I", 8) + s(v)
    if isinstance(v, list) and v and isinstance(v[0], str):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(map(s, v))
    if isinstance(v, list):
        return struct.pack("<IIQ%dq" % len(v), 9, 11, len(v), *v)
    if isinstance(v, float):
        return struct.pack("<Id", 12, v)
    return struct.pack("<Iq", 11, v)


def write(path: pathlib.Path, kv: dict, tensors: dict, version=3) -> pathlib.Path:
    """tensors: name -> (type name or id, dims innermost first).  Only the header is written."""
    b = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kv))
    for k, v in kv.items():
        b += s(k) + value(v)
    for name, (typ, dims) in tensors.items():
        b += s(name) + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, ID.get(typ, typ), 0)
    path.write_bytes(b)
    return path


def model():
    """A two-layer model the engine's rules accept: layer 0 a KV and index source, layer 1 with an Engram."""
    kv = {"general.architecture": "deepseek41", "tokenizer.ggml.tokens": ["t%d" % i for i in range(VOCAB)],
          "tokenizer.chat_template": "x", A + "block_count": 2, A + "embedding_length": D, A + "attention.head_count": HEADS,
          A + "attention.key_length": HD, A + "attention.q_lora_rank": QL, A + "attention.output_lora_rank": OL,
          A + "attention.output_group_count": OG, A + "expert_count": NEXP, A + "expert_used_count": 2,
          A + "expert_feed_forward_length": FF, A + "hyper_connection.count": HC, A + "attention.indexer.head_count": IXH,
          A + "attention.indexer.key_length": 128, A + "attention.compress_ratios": [4, 4],
          A + "attention.kv_source_layers": [0], A + "attention.indexer.source_layers": [0],
          A + "rope.dimension_count": 64, A + "attention.sliding_window": 128, A + "hyper_connection.sinkhorn_iterations": 5,
          A + "hyper_connection.epsilon": 1e-6, A + "attention.indexer.top_k": 16,
          A + "attention.indexer.candidate_source_layer": 0, A + "attention.indexer.candidate_top_k_blocks": 4,
          A + "attention.indexer.candidate_block_size": 8, A + "attention.layer_norm_rms_epsilon": 1e-20,
          A + "expert_weights_scale": 1.5, A + "swiglu_clamp_exp": [7, 7], A + "rope.freq_base": 10000.0,
          A + "attention.compress_rope_freq_base": 20000.0, A + "rope.scaling.original_context_length": 4096,
          A + "rope.scaling.factor": 16.0, A + "rope.scaling.yarn_beta_fast": 32.0, A + "rope.scaling.yarn_beta_slow": 1.0,
          "tokenizer.ggml.eos_token_id": 1,
          A + "engram.layers": [1], A + "engram.max_ngram_size": NGRAM, A + "engram.head_count": EHEADS,
          A + "engram.head_dim": EHD, A + "engram.pad_token_id": 0, A + "engram.token_map": list(range(VOCAB)),
          A + "engram.multipliers": [1] * NGRAM, A + "engram.primes": [5] * COLS,
          A + "engram.offsets": [5 * i for i in range(COLS)]}
    t = {"token_embd.weight": ("Q5_K", [D, VOCAB]), "output.weight": ("BF16", [D, VOCAB]), "output_norm.weight": ("F32", [D])}
    for il in range(2):
        p = "blk.%d." % il
        for part, typ, dims in (
                ("attn_norm", "F32", [D]), ("attn_sinks", "F32", [HEADS]), ("attn_q_a", "Q6_K", [D, QL]),
                ("attn_q_a_norm", "F32", [QL]), ("attn_q_b", "Q6_K", [QL, HEADS * HD]), ("attn_kv", "Q5_K", [D, HD]),
                ("attn_kv_a_norm", "F32", [HD]), ("attn_output_a", "Q8_0", [HEADS * HD // OG, OG * OL]),
                ("attn_output_b", "Q4_K", [OG * OL, D]), ("hc_attn_fn", "BF16", [HC * D, (2 + HC) * HC]),
                ("hc_attn_base", "F32", [(2 + HC) * HC]), ("hc_attn_scale", "F32", [3]),
                ("hc_ffn_fn", "BF16", [HC * D, (2 + HC) * HC]), ("hc_ffn_base", "F32", [(2 + HC) * HC]),
                ("hc_ffn_scale", "F32", [3]), ("ffn_norm", "F32", [D]), ("ffn_gate_inp", "F16", [D, NEXP]),
                ("ffn_gate_shexp", "Q6_K", [D, FF]), ("ffn_up_shexp", "Q6_K", [D, FF]), ("ffn_down_shexp", "Q6_K", [FF, D]),
                ("ffn_gate_exps", "IQ2_XXS", [D, FF, NEXP]), ("ffn_up_exps", "IQ2_XXS", [D, FF, NEXP]),
                ("ffn_down_exps", "Q3_K", [FF, D, NEXP])):
            t[p + part + ".weight"] = (typ, dims)
        t[p + "exp_probs_b.bias"] = ("F32", [NEXP])
    for part, typ, dims in (("attn_compressor_kv", "Q6_K", [D, HD]), ("attn_compressor_gate", "Q6_K", [D, HD]),
                            ("attn_compressor_norm", "F32", [HD]), ("indexer.attn_q_b", "Q6_K", [QL, IXH * 128]),
                            ("indexer.attn_k", "Q6_K", [HD, 128]), ("indexer.k_norm", "F32", [128]),
                            ("indexer.proj", "F16", [D, IXH])):
        t["blk.0.%s.weight" % part] = (typ, dims)
    t["blk.1.engram_embd.weight"] = ("IQ4_NL", [EHD, 5 * COLS])
    t["blk.1.engram_kv.weight"] = ("Q6_K", [COLS * EHD, (HC + 1) * D])
    t["blk.1.engram_gate.weight"] = ("F32", [D, HC])
    return kv, t


def exps(kind: str, il=0) -> str:
    return "blk.%d.ffn_%s_exps.weight" % (il, kind)


class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)
        self.kv, self.t = model()

    def retype(self, name, typ):
        self.t[name] = (typ, self.t[name][1])

    def problems(self, name="model.gguf", **kw):
        return CI.check([write(self.dir / name, self.kv, self.t)], **kw).problems

    def rejected(self, *words, **kw):
        """Exactly one problem, and it says all the words."""
        got = self.problems(**kw)
        self.assertEqual(len(got), 1, got)
        for w in words:
            self.assertIn(w, got[0])

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = CI.main(list(map(str, argv)))
        return rc, out.getvalue()

    # ---- what the engine runs stays accepted

    def test_supported_control(self):
        self.assertEqual(self.problems(), [])

    def test_every_fused_type_is_accepted(self):
        for typ in sorted(CI.FUSED):
            with self.subTest(typ):
                for kind in ("gate", "up", "down"):
                    self.retype(exps(kind), typ)
                self.assertEqual(self.problems(), [])

    def test_routed_q4_k_with_q6_k_down(self):
        for kind, typ in (("gate", "Q4_K"), ("up", "Q4_K"), ("down", "Q6_K")):
            self.retype(exps(kind), typ)
        self.assertEqual(self.problems(), [])
        rc, out = self.run_main(self.dir / "model.gguf")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"routed down +Q6_K +1 tensors +ok")

    def test_q4_k_float_roles_and_engram_table(self):
        floats = {n: dims for n, (_, dims) in self.t.items() if CI.role_of(CI.split_name(n)[1]) == "float"}
        whole = [n for n, dims in floats.items() if dims[0] % 256 == 0]
        self.assertIn("blk.0.indexer.proj.weight", whole)   # f16raw(); the others f32()
        for name in [*whole, "blk.1.engram_embd.weight"]:
            with self.subTest(name):
                self.kv, self.t = model()
                self.retype(name, "Q4_K")
                self.assertEqual(self.problems(), [])
        self.kv, self.t = model()
        self.retype("blk.0.attn_sinks.weight", "Q4_K")   # 2 values
        self.rejected("blk.0.attn_sinks.weight", "not whole Q4_K blocks")

    def test_file_name_does_not_decide(self):
        self.assertEqual(self.problems("model-Q6_K.gguf"), [])
        self.kv["general.file_type"] = 19   # says IQ2_XXS
        self.retype(exps("down"), "Q5_K")
        self.rejected(exps("down"), "Q5_K", name="model-IQ2_XXS.gguf")

    def test_cli_tells_dense_q6_k_from_routed(self):
        rc, out = self.run_main(write(self.dir / "m.gguf", self.kv, self.t))
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"dense +Q6_K +\d+ tensors +ok")
        self.assertIn("PASS", out)
        for kind in ("gate", "up", "down"):
            self.retype(exps(kind), "Q6_K")
        rc, out = self.run_main(write(self.dir / "m.gguf", self.kv, self.t))
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"dense +Q6_K +\d+ tensors +ok")
        self.assertRegex(out, r"routed gate/up +Q6_K +2 tensors +NOT SUPPORTED")
        self.assertRegex(out, r"routed down +Q6_K +1 tensors +ok")
        self.assertNotIn("PASS", out)

    # ---- routed experts

    def test_routed_q5_k_q6_k(self):
        self.retype(exps("down", 1), "Q5_K")
        self.rejected(exps("down", 1), "routed down Q5_K", "requantize")
        for typ in ("Q5_K", "Q6_K"):
            with self.subTest(typ + " gate/up"):
                self.kv, self.t = model()
                self.retype(exps("gate"), typ)
                self.retype(exps("up"), typ)
                got = self.problems()
                self.assertEqual([p.split(":")[0] for p in got], [exps("gate"), exps("up")])

    def test_gate_up_mismatch(self):
        self.retype(exps("up"), "IQ2_S")
        self.rejected("blk.0:", "gate is IQ2_XXS", "up is IQ2_S")

    def test_mxfp4_does_not_mix(self):
        self.retype(exps("gate"), "MXFP4")
        self.retype(exps("up"), "MXFP4")
        self.rejected("blk.0:", "MXFP4 does not mix")
        self.retype(exps("down"), "Q6_K")
        self.rejected("blk.0:", "MXFP4 does not mix")

    def test_missing_expert_tensor(self):
        for kind in ("gate", "up", "down"):
            with self.subTest(kind):
                self.kv, self.t = model()
                del self.t[exps(kind)]
                self.rejected(exps(kind), "missing")

    def test_expert_shape_the_kernel_cannot_take(self):
        def width(ff):
            self.kv, self.t = model()
            self.retype(exps("down", 1), "Q6_K")
            self.kv[A + "expert_feed_forward_length"] = ff
            for n, (typ, dims) in self.t.items():
                if "exps" in n or "shexp" in n:
                    self.t[n] = ("Q8_0" if "shexp" in n else typ, [ff if d == FF else d for d in dims])
            return self.problems()
        got = width(128)   # down's inputs: less than one 256-value block
        for typ in ("Q3_K", "Q6_K"):
            self.assertTrue(any("does not fit the fused %s kernel" % typ in p for p in got), got)
        self.assertEqual(width(8192), [])
        self.assertEqual(len(width(8192 + 256)), 6)   # every routed matrix, whatever its type

    def test_fused_list_matches_the_source(self):
        ids = dict(re.findall(r"\bk(I?Q\w+) = (\d+)", (ROOT / "src/dsv41/ds4_iq.cuh").read_text()))
        src = (ROOT / "src/dsv41/ds4_iq.cu").read_text()
        body = src[src.index("#define DS4_IQ_SWITCH"):]
        cases = re.findall(r"case k(\w+): F\(", body[:body.index("default")])
        self.assertEqual({CI.PG.TYPES[int(ids[c])][0] for c in cases}, CI.FUSED_IQ)
        body = src[src.index("#define DS4_IQ_DOWN_SWITCH"):]
        self.assertEqual(re.findall(r"F\(k(\w+)\)", body[:body.index("while (false)")]), sorted(CI.FUSED_DOWN - CI.FUSED))
        self.assertIn("constexpr int kMaxEmbd = %d;" % CI.MAX_WIDTH, (ROOT / "src/dsv41/ds4_gguf.cu").read_text())

    def test_float_and_engram_lists_match_the_source(self):
        src = (ROOT / "src/dsv41/ds4_model.cu").read_text()
        for start, end, role in (("bool f32(Dev& d", "bool f16raw(", "float"), ("bool f16raw(", "size_t mat_bytes(", "float"),
                                 ("if (tw->dtype == \"MXFP8\")", "engram.embed.scale", "engram table")):
            with self.subTest(start):
                body = src[src.index(start):]
                read = set(re.findall(r'dtype [!=]= "(\w+)"', body[:body.index(end)]))
                self.assertEqual(read, CI.ROLE_TYPES[role][0])

    # ---- the other roles

    def test_types_of_the_other_roles(self):
        for name, typ in (("blk.0.attn_q_a.weight", "Q3_K"), ("blk.0.attn_norm.weight", "Q6_K"), ("token_embd.weight", "F16"),
                          ("blk.1.engram_embd.weight", "Q8_0"), ("blk.0.attn_kv.weight", 999), ("blk.0.attn_kv.weight", 9)):
            with self.subTest(name=name, typ=typ):
                self.kv, self.t = model()
                self.retype(name, typ)
                self.rejected(name, CI.type_name(ID.get(typ, typ)))

    def test_embedding_types(self):
        """The host decodes the table with ggml's to_float: every block type but the trellis ones, which ggml does not have."""
        for typ in sorted(CI.FUSED | {"BF16", "Q8_0", "Q5_K", "Q6_K"}):
            with self.subTest(typ):
                self.kv, self.t = model()
                self.retype("token_embd.weight", typ)
                if typ.startswith("TQ"):
                    self.rejected("token_embd.weight", "embedding " + typ)
                else:
                    self.assertEqual(self.problems(), [])

    def test_weight_stored_as_integers_is_missing(self):
        self.retype("blk.0.attn_kv.weight", "I32")
        self.rejected("blk.0.attn_kv.weight", "missing")

    def test_every_tensor_is_needed(self):
        for name in model()[1]:
            with self.subTest(name):
                self.kv, self.t = model()
                del self.t[name]
                self.rejected(name.rsplit(".", 1)[0], "missing")

    def test_wrong_shape_unmapped_name_and_extra_layer(self):
        self.t["blk.0.attn_q_a.weight"] = ("Q6_K", [QL, D])
        self.rejected("blk.0.attn_q_a.weight", "shape")
        self.kv, self.t = model()
        self.t["blk.0.surprise.weight"] = ("F32", [4])
        self.rejected("blk.0.surprise.weight", "no mapping")
        self.kv, self.t = model()
        self.t["blk.2.attn_norm.weight"] = ("F32", [D])
        self.rejected("layers [2]")

    def test_metadata(self):
        """Without any one key of the control's header: rejected, by name (the Engram's keys: test_missing_engram_metadata)."""
        for key in model()[0]:
            if key == "general.architecture" or ".engram." in key:
                continue
            with self.subTest(key):
                self.kv, self.t = model()
                del self.kv[key]
                self.rejected(key, "missing")
                rc, out = self.run_main(self.dir / "model.gguf")
                self.assertEqual(rc, 1)
                self.assertNotIn("PASS", out)
        for key in ("rope.dimension_count", "attention.sliding_window", "hyper_connection.sinkhorn_iterations",
                    "attention.indexer.top_k", "rope.freq_base"):
            with self.subTest(key + " = 0"):
                self.kv, self.t = model()
                self.kv[A + key] = 0
                self.rejected(key, "is 0")
        for key, v in (("rope.scaling.factor", float("nan")), ("attention.sliding_window", 128.0), ("swiglu_clamp_exp", [-1]),
                       ("attention.indexer.candidate_source_layer", 99)):
            with self.subTest("%s = %r" % (key, v)):
                self.kv, self.t = model()
                self.kv[A + key] = v
                self.rejected(key, "is ")
        for key in ("general.architecture", "tokenizer.ggml.tokens", "tokenizer.chat_template"):
            with self.subTest(key):
                self.kv, self.t = model()
                del self.kv[key]
                self.rejected(key)
        self.kv, self.t = model()
        self.kv[A + "attention.compress_ratios"] = [4, 8]
        self.rejected("layer 1", "KV source")

    def test_source_layers_out_of_bounds(self):
        for key in ("attention.indexer.source_layers", "attention.kv_source_layers"):
            for bad in (-1, 2, 99):
                with self.subTest(key=key, layer=bad):
                    self.kv, self.t = model()
                    self.kv[A + key] = [0, bad]
                    self.rejected(A + key, "[%d]" % bad, "0 to 1")
                    rc, out = self.run_main(self.dir / "model.gguf")
                    self.assertEqual(rc, 1)
                    self.assertNotIn("PASS", out)
        self.kv, self.t = model()
        self.kv[A + "attention.indexer.source_layers"] = [0, 1]   # the last layer is in bounds
        self.t["blk.1.indexer.attn_q_b.weight"] = self.t["blk.0.indexer.attn_q_b.weight"]
        self.t["blk.1.indexer.proj.weight"] = self.t["blk.0.indexer.proj.weight"]
        self.assertEqual(self.problems(), [])

    def test_no_candidate_source(self):
        self.kv[A + "attention.indexer.candidate_source_layer"] = -1
        del self.kv[A + "attention.indexer.candidate_top_k_blocks"], self.kv[A + "attention.indexer.candidate_block_size"]
        self.assertEqual(self.problems(), [])

    def test_every_value_the_engine_reads_is_checked(self):
        src = (ROOT / "src/dsv41/ds4_model.cu").read_text()
        body = src[src.index("void from(const Pack& p)"):]
        read = set(re.findall(r'p\.(?:num|list)\("([^"]+)"', body[:body.index("n_mtp =")]))
        self.assertIn("sliding_window", read)
        other = {"vocab_size", "eos_token_id", "swiglu_limit", "candidate_source_layer_id", "engram_layer_ids"}   # by name
        drafter = {k for k in read if k.startswith("dspark_")}   # (not checked: absent means no drafter)
        self.assertEqual(read - drafter, other | {*CI.GEOMETRY, *CI.CANDIDATES, *CI.NUMBERS, *CI.LISTS})

    # ---- Engram

    def test_missing_engram_metadata(self):
        for key in ("layers", "max_ngram_size", "head_count", "head_dim", "pad_token_id", "token_map", "multipliers", "primes",
                    "offsets"):
            with self.subTest(key):
                self.kv, self.t = model()
                del self.kv[A + "engram." + key]
                self.rejected("Engram", key, "--engram-meta")

    def test_engram_lists_of_strings(self):
        for key in ("token_map", "multipliers", "primes", "offsets"):
            with self.subTest(key):
                self.kv, self.t = model()
                self.kv[A + "engram." + key] = [str(x) for x in self.kv[A + "engram." + key]]
                self.rejected("Engram", A + "engram." + key, "not integers")
                del self.t["blk.0.attn_kv.weight"]   # the file's other problems are still reported
                self.assertEqual(len(self.problems()), 2)

    def test_engram_table_smaller_than_its_hash(self):
        self.t["blk.1.engram_embd.weight"] = ("IQ4_NL", [EHD, 5 * COLS - 1])
        self.rejected("engram_embd", "different models")

    def test_engram_from_another_file(self):
        table = {"blk.1.engram_embd.weight": self.t.pop("blk.1.engram_embd.weight")}
        self.rejected("missing Engram table", "--engram")
        e = write(self.dir / "tables.gguf", {"general.architecture": "deepseek41-engram"}, table)
        self.assertEqual(self.problems(engram=e), [])
        (self.dir / "empty").mkdir()
        self.rejected("no .gguf files", engram=self.dir / "empty")
        e.write_bytes(e.read_bytes()[:-1])
        self.rejected("tables.gguf", "incomplete", engram=e)

    def test_real_engram_header_of_another_model(self):
        """The released table header has layers 1 and 14: its IQ4_NL table for layer 1 fits, layer 14 is not in this model."""
        del self.t["blk.1.engram_embd.weight"]
        self.rejected("layers [14]", engram=ROOT / "tests/fixtures/dsv41/engram-final-header.gguf")

    def test_engram_metadata_from_another_file(self):
        meta = {k: self.kv.pop(k) for k in list(self.kv) if ".engram." in k}
        m = write(self.dir / "meta.gguf", meta, {"x": ("F32", [1])})
        self.assertEqual(self.problems(engram_meta=m), [])

    def test_ist_das_layout(self):
        """Hash parameters as integer tensors, q / k / wkv apart, a 3-D attn_output_a, the scalar keys' other spelling."""
        for key, typ in (("token_map", "I32"), ("multipliers", "I64"), ("primes", "I64"), ("offsets", "I64")):
            self.t["engram_%s.weight" % key] = (typ, [len(self.kv.pop(A + "engram." + key))])
        for ours, theirs in (("engram.layers", "engram.layer_ids"), ("engram.max_ngram_size", "engram_max_ngram_size")):
            self.kv[A + theirs] = self.kv.pop(A + ours)
        self.t["blk.1.engram_wkv.weight"] = self.t.pop("blk.1.engram_kv.weight")
        self.t["blk.1.engram_q.weight"] = self.t["blk.1.engram_k.weight"] = self.t.pop("blk.1.engram_gate.weight")
        self.t["blk.0.attn_output_a.weight"] = ("Q8_0", [HEADS * HD // OG, OL, OG])
        self.assertEqual(self.problems(), [])
        self.t["engram_primes.weight"] = ("I64", [COLS - 1])
        self.rejected("primes")
        self.t["engram_primes.weight"] = ("I32", [COLS])
        self.rejected("engram_primes.weight", "I64")

    def test_llama_cpp_ple_layout(self):
        for k in [k for k in self.kv if ".engram." in k and "token_map" not in k and "pad_token" not in k]:
            del self.kv[k]
        self.kv.update({A + "ple.layers": [1], A + "ple.ngram_size": NGRAM, A + "ple.heads_per_ngram": EHEADS,
                        A + "ple.head_offsets": [5 * i for i in range(COLS)], A + "ple.head_vocab_sizes": [5] * COLS,
                        A + "ple.layer_multipliers": [1] * NGRAM, A + "embedding_length_per_layer_input": EHD})
        self.t["per_layer_token_embd.weight"] = self.t.pop("blk.1.engram_embd.weight")
        self.assertEqual(self.problems(), [])

    # ---- headers and shards

    def test_header_cut_anywhere(self):
        whole = write(self.dir / "m.gguf", self.kv, self.t).read_bytes()
        cut = self.dir / "cut.gguf"
        for n in [*range(0, 600), *range(600, len(whole), 97), len(whole) - 1]:
            cut.write_bytes(whole[:n])
            got = CI.check([cut]).problems
            self.assertEqual(len(got), 1, (n, got))
            self.assertIn("incomplete or unreadable GGUF header", got[0])

    def test_bad_version_and_empty_header(self):
        p = write(self.dir / "v.gguf", self.kv, self.t, version=9)
        self.assertIn("version 9", CI.check([p]).problems[0])
        p = write(self.dir / "e.gguf", self.kv, {})
        self.assertIn("no tensors", CI.check([p]).problems[0])
        self.assertTrue(CI.check([self.dir / "absent.gguf"]).problems)

    def test_shards(self):
        names = list(self.t)
        parts = [{n: self.t[n] for n in names[i::2]} for i in range(2)]
        split = {"split.count": 2, "split.tensors.count": len(names)}
        a = write(self.dir / "a.gguf", {**self.kv, **split, "split.no": 0}, parts[0])
        b = write(self.dir / "b.gguf", {**split, "split.no": 1}, parts[1])   # (later shards have no architecture)
        self.assertEqual(CI.check([self.dir]).problems, [])
        got = CI.check([a]).problems
        self.assertTrue(any("split.count" in p for p in got), got)
        self.assertTrue(any("split.no" in p for p in CI.check([a, a]).problems))
        self.assertTrue(any("first shard" in p for p in CI.check([b]).problems))
        write(self.dir / "b.gguf", {**split, "split.no": 1, "general.architecture": "llama"}, parts[1])
        self.assertTrue(any("'llama'" in p for p in CI.check([self.dir]).problems))


if __name__ == "__main__":
    unittest.main()
