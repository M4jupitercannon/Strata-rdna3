#!/usr/bin/env python3
"""Can the DSV4.1 engine run the tensors of this GGUF set?  Asked before tools/dsv41/pack_gguf.py packs it.

    python3 rdna3/check_dsv41_inventory.py <folder of the GGUF's shards> --engram <folder or file of the Engram tables>
    python3 rdna3/check_dsv41_inventory.py headers/*.gguf --engram-meta other-quant-00001.gguf

It reads GGUF headers only (metadata and tensor directory), so files cut off after the header are enough: no weights,
no GPU, no inference.  The verdict comes from each tensor's own type id, never from a file name or general.file_type.

Each role has its own list of types, because the engine reads each with other code (src/dsv41):
  dense    attention, shared experts, head, Engram projection: ds4_model.cu mat()   - Q5_K and Q6_K are fine here
  routed   ffn_{gate,up,down}_exps: the fused kernels of ds4_iq.cu expert_supported(), ds4_tq.cu, ds4_gguf.cu - Q6_K for
           down only, no Q5_K.  The engine refuses any other type when it loads the pack; this says so before packing.
  others   norms / router / mHC, the indexer's projection, the embedding, the Engram table: see ROLE_TYPES

Exit code 0: nothing found.  1: at least one problem, each with what to do.  A pass covers the inventory for a single-card
expert layout: not the payload, not the drafter or vision files, not whether the model answers correctly.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "dsv41"))
import pack_gguf as PG  # noqa: E402

ARCH = "deepseek41"
INT_TYPES = {24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64"}   # pack_gguf.py leaves these out: not weights

# the types with a fused routed-expert kernel; test_inventory.py compares FUSED_IQ with DS4_IQ_SWITCH's cases
FUSED_IQ = frozenset({"Q2_K", "Q3_K", "Q4_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS",
                      "IQ4_NL"})
FUSED_TQ = frozenset({"TQK6", "TQK7", "TQK5X", "TQK4X", "TQK5T", "TQK4T"})
FUSED = FUSED_IQ | FUSED_TQ | {"MXFP4"}
FUSED_DOWN = FUSED | {"Q6_K"}   # (DS4_IQ_DOWN_SWITCH)
MAX_WIDTH = 8192                # ds4_gguf.cu kMaxEmbd

ROLE_TYPES = {
    "dense": (frozenset({"BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K"}), "ds4_model.cu mat()"),
    "float": (frozenset({"F32", "F16", "BF16", "Q8_0", "Q4_K"}), "ds4_model.cu f32() / f16raw()"),
    # (no trellis types: the host decodes the table with ggml's own to_float, and ggml's tables have none of them)
    "embedding": (FUSED_IQ | {"MXFP4", "BF16", "Q8_0", "Q5_K", "Q6_K"}, "ds4_model.cu embed.weight / ds4_gg_cpu.cpp gg_row_to_bf16()"),
    "engram table": (frozenset({"MXFP8", "Q6_K", "IQ4_NL", "Q4_K"}), "ds4_model.cu Engram table"),
    "routed gate/up": (FUSED, "ds4_iq.cu DS4_IQ_SWITCH / ds4_tq.cu / ds4_gguf.cu"),
    "routed down": (FUSED_DOWN, "ds4_iq.cu DS4_IQ_DOWN_SWITCH / ds4_tq.cu / ds4_gguf.cu"),
}
DENSE = {"attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b", "attn_compressor_kv", "attn_compressor_gate",
         "indexer.attn_q_b", "indexer.attn_k", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "engram_kv", "engram_wkv"}
ROUTED = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")

# What the engine reads from ds4.txt (ds4_model.cu Geo::from()): pack_gguf.py geometry()'s name -> the GGUF key.  A value the
# header lacks is no error there: the pack leaves it out and the engine takes 0 or a default of its own, while the model's
# config has them all (tools/dsv41/ref.py reads them without a default).  So each must be in the header.
GEOMETRY = {   # positive integers
    "hidden_size": "embedding_length", "num_hidden_layers": "block_count", "num_attention_heads": "attention.head_count",
    "head_dim": "attention.key_length", "q_lora_rank": "attention.q_lora_rank",
    "o_lora_rank": "attention.output_lora_rank", "o_groups": "attention.output_group_count",
    "n_routed_experts": "expert_count", "num_experts_per_tok": "expert_used_count",
    "moe_intermediate_size": "expert_feed_forward_length", "hc_mult": "hyper_connection.count",
    "index_n_heads": "attention.indexer.head_count", "index_head_dim": "attention.indexer.key_length",
    "qk_rope_head_dim": "rope.dimension_count", "sliding_window": "attention.sliding_window",
    "hc_sinkhorn_iters": "hyper_connection.sinkhorn_iterations", "index_topk": "attention.indexer.top_k",
    "rope_scaling.original_max_position_embeddings": "rope.scaling.original_context_length",
}
CANDIDATES = {   # positive integers when there is a candidate source layer (-1: none)
    "candidate_topk_blocks": "attention.indexer.candidate_top_k_blocks",
    "candidate_block_size": "attention.indexer.candidate_block_size",
}
NUMBERS = {   # positive numbers
    "rms_norm_eps": "attention.layer_norm_rms_epsilon", "hc_eps": "hyper_connection.epsilon",
    "routed_scaling_factor": "expert_weights_scale", "rope_theta": "rope.freq_base",
    "compress_rope_theta": "attention.compress_rope_freq_base", "rope_scaling.factor": "rope.scaling.factor",
    "rope_scaling.beta_fast": "rope.scaling.yarn_beta_fast", "rope_scaling.beta_slow": "rope.scaling.yarn_beta_slow",
}
LISTS = {"compress_ratios": "attention.compress_ratios", "kv_source_layer_ids": "attention.kv_source_layers",
         "index_source_layer_ids": "attention.indexer.source_layers"}


class HeaderError(Exception):
    pass


def read_header(path: pathlib.Path) -> PG.Gguf:
    try:
        g = PG.Gguf(path)
    except (Exception, SystemExit) as e:   # noqa: BLE001 - a header cut short raises anything
        raise HeaderError("%s: incomplete or unreadable GGUF header (%s: %s) - fetch the file's metadata and tensor "
                          "directory whole" % (path.name, type(e).__name__, e)) from e
    if g.version not in (2, 3):
        raise HeaderError("%s: GGUF version %d, expected 2 or 3" % (path.name, g.version))
    if not g.tensors:
        raise HeaderError("%s: the header lists no tensors" % path.name)
    for name, _, dims, _ in g.tensors:
        if not dims or 0 in dims:
            raise HeaderError("%s: %s has the empty shape %s" % (path.name, name, dims))
    return g


def expand(paths) -> list[pathlib.Path]:
    out = []
    for p in map(pathlib.Path, paths):
        found = sorted(p.glob("*.gguf")) if p.is_dir() else [p]
        if not found:
            raise HeaderError("%s: no .gguf files" % p)
        out += found
    return out


def type_name(typ: int) -> str:
    return PG.TYPES[typ][0] if typ in PG.TYPES else INT_TYPES.get(typ, "ggml type %d" % typ)


def split_name(name: str):
    """blk.3.attn_q_a.weight -> (3, 'attn_q_a'); a tensor outside the layers -> (None, its name without .weight)."""
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    return (int(m[1]) if m else None), re.sub(r"\.(weight|bias)$", "", m[2] if m else name)


def role_of(part: str) -> str:
    if part in ROUTED:
        return "routed down" if part == "ffn_down_exps" else "routed gate/up"
    if part in DENSE or part == "output":
        return "dense"
    return {"token_embd": "embedding", "engram_embd": "engram table"}.get(part, "float")


class Check:
    def __init__(self):
        self.problems: list[str] = []
        self.notes: list[str] = []
        self.tensors: dict[str, tuple[int, list[int]]] = {}   # GGUF name -> (type id, dims, innermost first)
        self.ints: dict[str, tuple[int, int]] = {}            # integer tensors: name -> (type id, element count)
        self.kv: dict = {}

    def bad(self, msg: str):
        self.problems.append(msg)

    def packer(self, fn, *args):
        """A step of pack_gguf.py: what it refuses is a problem here."""
        try:
            return fn(*args)
        except (Exception, SystemExit) as e:   # noqa: BLE001 - incomplete metadata raises anything
            self.bad("metadata: pack_gguf.py %s() refuses it (%s: %s) - the header's metadata is incomplete or inconsistent"
                     % (fn.__name__, type(e).__name__, e))

    # ---- the files

    def shards(self, gs):
        """The rules of a split set: one split.count, that many files, each number once, all tensors there."""
        counts = {g.kv.get("split.count") for g in gs}
        if counts != {None}:
            nos = [g.kv.get("split.no") for g in gs]
            if len(counts) != 1 or counts != {len(gs)}:
                self.bad("incomplete set: %d model shards, split.count says %s - add the missing shards' headers" %
                         (len(gs), sorted(map(str, counts))))
            if len(set(nos)) != len(nos):
                self.bad("shards: split.no %s repeats - one file is there twice or from another set" % nos)
        elif len(gs) > 1:
            self.bad("shards: %d model files without split.count - they are not one split set" % len(gs))
        total = {g.kv["split.tensors.count"] for g in gs if "split.tensors.count" in g.kv}
        n = sum(len(g.tensors) for g in gs)
        if total and total != {n}:
            self.bad("incomplete set: %d tensors listed, split.tensors.count says %s" % (n, sorted(total)))

    def add(self, g, tensors):
        for name, typ, dims, _ in tensors:
            if name in self.tensors or name in self.ints:
                self.bad("%s: %s is listed twice" % (g.path.name, name))
            elif typ in INT_TYPES:
                n = 1
                for d in dims:
                    n *= d
                self.ints[name] = (typ, n)
            else:
                self.tensors[name] = (typ, dims)

    def merge_engram_kv(self, kv):
        for k, v in kv.items():
            if ".engram." in k or ".ple." in k or k.endswith(".embedding_length_per_layer_input"):
                self.kv.setdefault(k, v)

    def load(self, paths, engram, engram_meta) -> bool:
        """The files in pack_gguf.py main()'s order; False when there is nothing to check the tensors against."""
        try:
            gs = [read_header(p) for p in expand(paths)]
            egs = [read_header(p) for p in expand([engram])] if engram else []
            meta = read_header(pathlib.Path(engram_meta)) if engram_meta else None
        except HeaderError as e:
            self.bad(str(e))
            return False
        for g in [g for g in gs if PG.is_engram_file(g)]:
            self.notes.append("%s holds Engram tables, not model shards: left out, as pack_gguf.py does (use --engram)" %
                              g.path.name)
            gs.remove(g)
        for g in gs:
            arch = g.kv.get("general.architecture")
            if arch not in (None, ARCH):
                self.bad("%s: architecture %r, not %s - not a shard of this model" % (g.path.name, arch, ARCH))
        kv = PG.model_kv(gs)
        if kv is None:
            self.bad("metadata: no file has general.architecture %s - the first shard's header is missing" % ARCH)
            return False
        self.kv = dict(kv)
        self.shards(gs)
        if meta:
            self.merge_engram_kv(meta.kv)
        self.packer(PG.ple_to_engram, self.kv)
        for g in gs:
            self.packer(PG.split_ple, g, self.kv)
            self.add(g, g.tensors)
        if egs:
            for g in egs:
                self.merge_engram_kv(g.kv)
            self.packer(PG.ple_to_engram, self.kv)
            for g in egs:
                self.packer(PG.split_ple, g, self.kv)
            have = set(self.tensors)
            for g in egs:   # only what the shards leave out
                self.add(g, [t for t in g.tensors if re.match(r"blk\.\d+\.engram_", t[0]) and t[0] not in have
                             and (t[0].endswith("engram_embd.weight") or not self.has_engram(t[0], have))])
        self.packer(PG.int_tensors_to_engram, [], self.kv)   # (the scalar keys' other spelling; no tensor data is read)
        return True

    @staticmethod
    def has_engram(name: str, have) -> bool:
        """Whether `have` already covers name's part (the projection, or the gate whole or as q and k)."""
        il, part = split_name(name)
        n = "blk.%s.engram_%%s.weight" % il
        if part in ("engram_kv", "engram_wkv"):
            return n % "kv" in have or n % "wkv" in have
        return n % "gate" in have or (n % "q" in have and n % "k" in have)

    # ---- the tensors

    def types(self):
        for name, (typ, dims) in self.tensors.items():
            il, part = split_name(name)
            if (name if il is None else name.split(".", 2)[2]) not in (PG.GLOBAL if il is None else PG.LAYER):
                self.bad("%s: pack_gguf.py has no mapping for this tensor - not a DSV4.1 trunk tensor it packs" % name)
                continue
            role, tname = role_of(part), type_name(typ)
            allowed, where = ROLE_TYPES[role]
            if tname not in allowed:
                self.bad("%s: %s %s has no reader in %s - requantize this tensor to one of %s" %
                         (name, role, tname, where, ", ".join(sorted(allowed))))
            if typ in PG.TYPES and dims[0] % PG.TYPES[typ][1]:
                self.bad("%s: rows of %d are not whole %s blocks of %d" % (name, dims[0], tname, PG.TYPES[typ][1]))

    def routed_types(self):
        """Gate and up run in one kernel, and MXFP4 experts have a layout of their own (ds4_model.cu expert_layout_mx)."""
        for il in sorted({split_name(n)[0] for n in self.tensors if split_name(n)[1] in ROUTED} - {None}):
            t = [self.tensors.get("blk.%d.%s.weight" % (il, p)) for p in ROUTED]
            gate, up, down = (type_name(x[0]) if x else None for x in t)
            if gate and up and gate != up:
                self.bad("blk.%d: routed gate is %s, up is %s - the fused kernel reads both as one type: requantize one of "
                         "them" % (il, gate, up))
            elif gate and down and (gate == "MXFP4") != (down == "MXFP4"):
                self.bad("blk.%d: routed gate/up are %s, down is %s - MXFP4 does not mix with other types in a layer" %
                         (il, gate, down))

    def need(self, name: str, dims=None, count=None, optional=False):
        t = self.tensors.get(name)
        if t is None:
            if not optional:
                self.bad("%s: missing - the engine needs it: add the shard that holds it" % name)
            return
        n = 1
        for d in t[1]:
            n *= d
        if dims is not None and t[1] != list(dims):
            self.bad("%s: shape %s, the metadata implies %s (innermost first)" % (name, t[1], list(dims)))
        if count is not None and n != count:
            self.bad("%s: %d values, the metadata implies %d" % (name, n, count))

    def geometry(self):
        """The metadata as pack_gguf.py hands it to the engine, or None when the shapes cannot be derived from it."""
        vocab = self.kv.get("tokenizer.ggml.tokens")
        n_before = len(self.problems)
        if not isinstance(vocab, list) or not vocab:
            self.bad("metadata: tokenizer.ggml.tokens is missing - use the first shard's whole header")
            vocab = []
        elif len(set(vocab)) != len(vocab):
            self.bad("metadata: tokenizer.ggml.tokens has repeated entries, which pack_gguf.py refuses")
        if not self.kv.get("tokenizer.chat_template"):
            self.bad("metadata: tokenizer.chat_template is missing, which pack_gguf.py needs")
        g = self.packer(PG.geometry, self.kv, len(vocab))
        if g is None:
            return None

        def want(key, v, ok, what):
            if not ok:
                self.bad("metadata: %s is %s, expected %s%s: use the first shard's whole header"
                         % (key, "missing" if v is None else repr(v), what,
                            " - the pack would leave it out and the engine run with a default" if v is None else ""))

        cand, nl = g["candidate_source_layer_id"], g["num_hidden_layers"]
        want(ARCH + ".attention.indexer.candidate_source_layer", cand,
             type(cand) is int and -1 <= cand and (type(nl) is not int or cand < nl), "a layer of the trunk or -1")
        for k, key in {**GEOMETRY, **({} if cand == -1 else CANDIDATES)}.items():
            want("%s.%s" % (ARCH, key), g[k], type(g[k]) is int and g[k] > 0, "a positive integer")
        for k, key in NUMBERS.items():
            want("%s.%s" % (ARCH, key), g[k], type(g[k]) in (int, float) and math.isfinite(g[k]) and g[k] > 0,
                 "a positive number")
        for k, key in LISTS.items():
            want("%s.%s" % (ARCH, key), g[k] or None, g[k] and all(type(x) is int for x in g[k]), "a list of integers")
            if k != "compress_ratios" and g[k] and type(nl) is int:   # (the engine drops a layer it does not have in silence)
                out = [x for x in g[k] if type(x) is int and not 0 <= x < nl]
                if out:
                    self.bad("metadata: %s.%s names layers %s, the trunk has layers 0 to %d: the header is damaged or of "
                             "another model" % (ARCH, key, out, nl - 1))
        # (geometry() itself puts a default for these two)
        clamp, eos = self.kv.get(ARCH + ".swiglu_clamp_exp"), self.kv.get("tokenizer.ggml.eos_token_id")
        want(ARCH + ".swiglu_clamp_exp", clamp, isinstance(clamp, list) and clamp
             and type(clamp[0]) in (int, float) and math.isfinite(clamp[0]) and clamp[0] >= 0,
             "a list of numbers")
        want("tokenizer.ggml.eos_token_id", eos, type(eos) is int and 0 <= eos < (len(vocab) or eos + 1),
             "a token of the vocabulary")
        if len(self.problems) > n_before:
            return None
        for k, ok, takes in (("head_dim", g["head_dim"] == 512, "512"), ("index_head_dim", g["index_head_dim"] == 128, "128"),
                             ("num_experts_per_tok", g["num_experts_per_tok"] <= 8, "at most 8"),
                             ("hc_mult", g["hc_mult"] <= 8, "at most 8"), ("o_groups", g["o_groups"] <= 16, "at most 16"),
                             ("o_groups", g["num_attention_heads"] * g["head_dim"] % g["o_groups"] == 0,
                              "a divisor of the attention width")):
            if not ok:
                self.bad("metadata: %s.%s is %d, the engine takes %s" % (ARCH, GEOMETRY[k], g[k], takes))
        if len(g["compress_ratios"]) < g["num_hidden_layers"]:
            self.bad("metadata: %d attention.compress_ratios for %d layers" %
                     (len(g["compress_ratios"]), g["num_hidden_layers"]))
            return None
        return g

    def layers(self, g):
        D, HD, FF, QL, OL = (g[k] for k in ("hidden_size", "head_dim", "moe_intermediate_size", "q_lora_rank", "o_lora_rank"))
        nl, heads, n_exp, hc, og = (g[k] for k in ("num_hidden_layers", "num_attention_heads", "n_routed_experts", "hc_mult",
                                                   "o_groups"))
        ixw = g["index_n_heads"] * g["index_head_dim"]
        self.need("token_embd.weight", [D, g["vocab_size"]])
        self.need("output.weight", [D, g["vocab_size"]])
        self.need("output_norm.weight", count=D)
        src = None   # the compress ratio of the latest KV source
        for il in range(nl):
            p, ratio = "blk.%d." % il, g["compress_ratios"][il]
            kv_src, ix_src = il in g["kv_source_layer_ids"], il in g["index_source_layer_ids"]
            for part, dims in (("attn_q_a", [D, QL]), ("attn_q_b", [QL, heads * HD]), ("attn_kv", [D, HD]),
                               ("attn_output_b", [og * OL, D]), ("ffn_gate_shexp", [D, FF]), ("ffn_up_shexp", [D, FF]),
                               ("ffn_down_shexp", [FF, D]), ("ffn_gate_exps", [D, FF, n_exp]),
                               ("ffn_up_exps", [D, FF, n_exp]), ("ffn_down_exps", [FF, D, n_exp])):
                self.need(p + part + ".weight", dims)
            oa = self.tensors.get(p + "attn_output_a.weight")   # [in, groups * rank], or 3-D [in, rank, groups]
            per = heads * HD // og
            self.need(p + "attn_output_a.weight", [per, OL, og] if oa and len(oa[1]) == 3 else [per, og * OL])
            for part, n in (("attn_norm", D), ("attn_sinks", heads), ("attn_q_a_norm", QL), ("attn_kv_a_norm", HD),
                            ("ffn_norm", D), ("ffn_gate_inp", n_exp * D), ("hc_attn_fn", (2 + hc) * hc * hc * D),
                            ("hc_ffn_fn", (2 + hc) * hc * hc * D), ("hc_attn_base", None), ("hc_attn_scale", None),
                            ("hc_ffn_base", None), ("hc_ffn_scale", None)):
                self.need(p + part + ".weight", count=n)
            self.need(p + "exp_probs_b.bias", count=n_exp)
            self.need(p + "exp_probs_b_vl.bias", count=n_exp, optional=True)
            if kv_src:
                src = ratio
                if ratio <= 0:
                    self.bad("metadata: layer %d is a KV source with compress ratio %s" % (il, ratio))
                self.need(p + "attn_compressor_kv.weight", [D, HD])
                self.need(p + "attn_compressor_norm.weight", count=HD)
                if ratio > 1:
                    self.need(p + "attn_compressor_gate.weight", [D, HD])
            if ratio > 0 and src != ratio:
                self.bad("metadata: layer %d has compress ratio %s without a KV source of that ratio before it" % (il, ratio))
            if ix_src:
                self.need(p + "indexer.attn_q_b.weight", [QL, ixw])
                self.need(p + "indexer.proj.weight", count=D * g["index_n_heads"])
                if kv_src:
                    self.need(p + "indexer.attn_k.weight", [HD, g["index_head_dim"]])
                    self.need(p + "indexer.k_norm.weight", count=g["index_head_dim"])
            self.expert_shape(il, D, FF)
        beyond = sorted({i for i in (split_name(n)[0] for n in self.tensors) if i is not None and i >= nl})
        if beyond:
            self.bad("layers %s are listed, block_count is %d" % (beyond, nl))

    def expert_shape(self, il, D, FF):
        """The fused kernels' work-group sizes: gate_up_t / down_t of ds4_iq.cu and ds4_tq.cu, ds4_gguf.cu for MXFP4."""
        for part in ROUTED:
            t = self.tensors.get("blk.%d.%s.weight" % (il, part))
            tname = type_name(t[0]) if t else None
            if tname not in ROLE_TYPES[role_of(part)][0]:
                continue   # reported by need() or types()
            k, n = (FF, D) if part == "ffn_down_exps" else (D, FF)
            block = 128 if tname in FUSED_TQ else 64 if tname == "MXFP4" else 256
            if k % block or n % 64 or max(k, n) > MAX_WIDTH:
                self.bad("blk.%d.%s.weight: %d x %d does not fit the fused %s kernel (inputs in %ds, outputs in 64s, at most "
                         "%d wide)" % (il, part, k, n, tname, block, MAX_WIDTH))

    def engram(self, g):
        a = ARCH + ".engram."
        k = lambda x: self.kv.get(a + x)  # noqa: E731
        layers = k("layers")
        if not isinstance(layers, list) or not layers:
            self.bad("Engram: no %slayers in the metadata - pack_gguf.py would pack the model without its Engram: pass "
                     "--engram-meta with a GGUF of the same model that has the engram.* / ple.* keys" % a)
            return
        D, hc = g["hidden_size"], g["hc_mult"]
        if g["engram_layer_ids"] and g["engram_layer_ids"] != layers:
            self.bad("Engram: the metadata names layers %s and %s" % (g["engram_layer_ids"], layers))
        if any(type(il) is not int or not 0 <= il < g["num_hidden_layers"] for il in layers) or len(set(layers)) != len(layers):
            self.bad("Engram: layers %s are not distinct layers of the model" % layers)
            return
        ngram, heads, hd, pad = (k(x) for x in ("max_ngram_size", "head_count", "head_dim", "pad_token_id"))
        whole = True
        for key, v, low in (("max_ngram_size", ngram, 2), ("head_count", heads, 1), ("head_dim", hd, 1), ("pad_token_id", pad, 0)):
            if type(v) is not int or v < low:
                self.bad("Engram: %s%s is %r - pass --engram-meta with a GGUF that has it" % (a, key, v))
                whole = False
        cols = (ngram - 1) * heads if whole else None
        lists = {}
        for key, typ, n in (("token_map", 26, None), ("multipliers", 27, whole and len(layers) * ngram),
                            ("primes", 27, whole and len(layers) * cols), ("offsets", 27, whole and len(layers) * cols)):
            v, t = k(key), self.ints.get("engram_%s.weight" % key)
            if isinstance(v, list):
                have = len(v)
                if all(type(x) is int for x in v):
                    lists[key] = v
                else:
                    self.bad("Engram: %s%s holds values that are not integers - pass --engram-meta with a GGUF that has it"
                             % (a, key))
            elif t:
                have = t[1]
                self.notes.append("engram_%s.weight: type and size checked, its values are payload and were not read" % key)
                if t[0] != typ:
                    self.bad("engram_%s.weight: %s, pack_gguf.py reads it as %s" % (key, type_name(t[0]), type_name(typ)))
            else:
                self.bad("Engram: no %s%s and no engram_%s.weight - pass --engram-meta with a GGUF that has it" % (a, key, key))
                continue
            if whole and (have != n if n else have <= pad):
                self.bad("Engram: %s has %d values, expected %s" % (key, have, n or "more than pad_token_id %d" % pad))
        for i, il in enumerate(layers):
            p = "blk.%d." % il
            t = self.tensors.get(p + "engram_embd.weight")
            if t is None:
                self.bad("%sengram_embd.weight: missing Engram table - pass --engram with the Engram tables' GGUF" % p)
            elif len(t[1]) != 2 or (whole and t[1][0] != hd):
                self.bad("%sengram_embd.weight: shape %s, expected [head_dim %s, rows]" % (p, t[1], hd))
            elif whole and all(len(lists.get(x, ())) == len(layers) * cols for x in ("primes", "offsets")):
                rows = max(o + q for o, q in zip(lists["offsets"][i * cols:(i + 1) * cols], lists["primes"][i * cols:(i + 1) * cols]))
                if rows > t[1][1]:
                    self.bad("%sengram_embd.weight: %d rows, the hash heads reach row %d - table and metadata are of "
                             "different models" % (p, t[1][1], rows))
            both = [x for x in ("engram_kv", "engram_wkv") if p + x + ".weight" in self.tensors]
            if len(both) == 2:
                self.bad("%sengram_kv and engram_wkv are both there: pack_gguf.py maps them to one tensor" % p)
            self.need(p + (both or ["engram_kv"])[0] + ".weight", [cols * hd, (hc + 1) * D] if whole else None)
            split = [x for x in ("engram_q", "engram_k") if p + x + ".weight" in self.tensors]
            for x in ("engram_q", "engram_k") if split and p + "engram_gate.weight" not in self.tensors else ("engram_gate",):
                self.need(p + x + ".weight", count=hc * D)


def check(paths, engram=None, engram_meta=None) -> Check:
    c = Check()
    if c.load(paths, engram, engram_meta):
        c.types()
        c.routed_types()
        g = c.geometry()
        if g is not None:
            c.layers(g)
            c.engram(g)
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="+", help="the folder of the model's shards, or the files (header-only files are enough)")
    ap.add_argument("--engram", help="the Engram tables' GGUF (a folder or one file), when the shards leave them out")
    ap.add_argument("--engram-meta", help="a GGUF of the same model with the engram.* / ple.* metadata, when the shards have none")
    a = ap.parse_args(argv)
    c = check(a.gguf, a.engram, a.engram_meta)
    count = Counter((role_of(split_name(n)[1]), type_name(t)) for n, (t, _) in c.tensors.items())
    for (role, tname), n in sorted(count.items()):
        ok = tname in ROLE_TYPES[role][0]
        print("%-14s %-8s %5d tensors  %s" % (role, tname, n, "ok" if ok else "NOT SUPPORTED in this role"))
    for n in c.notes:
        print("NOTE  " + n)
    for p in c.problems:
        print("FAIL  " + p)
    if c.problems:
        print("%d problem(s): do not pack this set" % len(c.problems))
        return 1
    print("PASS  the tensor inventory matches the loader and the fused kernels (headers only: payload and output not checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
