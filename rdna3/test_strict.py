"""The strict DeepSeek-V4.1 mode ("strict_dsv41": true, or --strict-dsv41) of the real serving wrapper, over the stub engine of
rdna3/test_dsv41_serving.py.  No GPU, no weights: it proves what is refused and what is asked of the engine, not what a GPU does.

    python3 -B -m unittest -v rdna3.test_strict
"""
from __future__ import annotations

import json
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from rdna3.test_dsv41_serving import EIGHT, EOS, MODEL, Wrapper, finish, joined

ROUTES = ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses")


def strict(cfg: dict | None = None, *, tp=("--tp", "1"), on=True, **kw) -> Wrapper:
    """A wrapper in strict mode that starts, unless `cfg`, `tp` or `kw` break it."""
    w = Wrapper({**({"strict_dsv41": True} if on else {}), **(cfg or {})}, **kw)
    if isinstance(w.cfg.get("args"), list):
        w.cfg["args"] += tp
        (w.dir / "run.json").write_text(json.dumps(w.cfg))
    return w


class Launch(unittest.TestCase):
    def refused(self, cases, *, started: bool) -> None:
        """Each (words, settings) ends the wrapper with those words; `started`: the engine program was reached."""
        def run(case):
            with strict(**case[1]) as w:
                return w.url, w.proc.poll(), w.text, len(w.calls("argv")), w.calls("gen")
        with ThreadPoolExecutor(4) as pool:
            for (word, kw), (url, code, text, starts, gens) in zip(cases, pool.map(run, cases)):
                with self.subTest(kw=kw):
                    self.assertIsNone(url, text)
                    self.assertNotIn(code, (None, 0), text)
                    self.assertIn("strict_dsv41", text)
                    self.assertIn(word, text)
                    self.assertEqual((starts > 0, gens), (started, []), text)

    def test_wrong_backend_or_model(self):
        self.refused([
            ('"backend" must be "hip", not \'hpi\'', {"cfg": {"backend": "hpi"}}),
            ('"backend" must be "hip", not \'cuda\'', {"cfg": {"backend": "cuda"}}),
            ('"backend" must be "hip", not None', {"drop": ("backend",)}),
            ('"arch" must be "deepseek41", not \'qwen4exp\'', {"cfg": {"arch": "qwen4exp"}}),
            ('"arch" must be "deepseek41", not None', {"drop": ("arch",)}),
            ('"model_name" must be', {"cfg": {"model_name": "deepseek-v4"}}),
            ('"model_name" must be', {"drop": ("model_name",)}),
        ], started=False)

    def test_not_one_process_on_eight_devices(self):
        self.refused([
            ('"replicas" must not be set', {"cfg": {"replicas": 8}}),
            ('"replicas" must not be set', {"flags": ("--replicas", "2")}),
            ('"vision" must not be set', {"cfg": {"vision": {}}}),
            ('"images" must not be set', {"cfg": {"images": {"exe": "sd"}}}),
            ('"aliases" must not be set', {"cfg": {"aliases": ["other"]}}),
            ('"gpu" must name 8 different devices', {"cfg": {"gpu": EIGHT[:7]}}),
            ('"gpu" must name 8 different devices', {"cfg": {"gpu": [*EIGHT, 8]}}),
            ('"gpu" must name 8 different devices', {"cfg": {"gpu": [*EIGHT[:7], 0]}}),
            ('"gpu" must name 8 different devices', {"drop": ("gpu",)}),
            ('"gpu" must name 8 different devices', {"flags": ("--gpu", "0")}),
            ("HIP_VISIBLE_DEVICES=0,", {"cfg": {"env": {"HIP_VISIBLE_DEVICES": "0"}}}),
            ("ROCR_VISIBLE_DEVICES must not be set", {"cfg": {"env": {"ROCR_VISIBLE_DEVICES": "0"}}}),
            ("--gpus", {"tp": ("--tp", "1", "--gpus", "0")}),
        ], started=False)

    def test_tensor_parallel_must_be_an_explicit_one(self):
        self.refused([("--tp 1 exactly once", {"tp": tp}) for tp in (
            (), ("--tp", "2"), ("--tp", "8"), ("--tp",), ("--tp", "1", "--tp", "2"), ("--tp", "1", "--tp", "1"))], started=False)

    def test_wrong_engine_is_ended(self):
        self.refused([("the engine reports engine_kind=other, not ds4", {"kind": "other"}),
                      ("the engine reports engine_kind=nothing, not ds4", {"kind": ""})], started=True)

    def test_the_switch_itself(self):
        self.refused([("strict_dsv41 must be true or false", {"cfg": {"strict_dsv41": "yes"}}),
                      ('"backend" must be "hip"', {"cfg": {"backend": "hpi"}, "on": False, "flags": ("--strict-dsv41",)})],
                     started=False)

    def test_false_is_the_default_behaviour(self):
        with strict({"strict_dsv41": False, "backend": "hpi"}, tp=(), reply="</think>hello") as w:
            self.assertIsNotNone(w.url, w.text)
            self.assertNotIn("--tp", w.calls("argv")[0]["argv"])
            self.assertEqual(joined(w.stream(model="some-other-model"), "content"), "hello")


class Serve(unittest.TestCase):
    def test_launch_stream_and_mismatch(self):
        for how in ({}, {"on": False, "flags": ("--strict-dsv41",)}):
            with self.subTest(how=how), strict(reply="Let me think.</think>Hello, 世界!", **how) as w:
                self.assertIsNotNone(w.url, w.text)
                starts = w.calls("argv")
                self.assertEqual(len(starts), 1)
                self.assertEqual(starts[0]["argv"], ["--serve", "--pack", str(w.dir / "pack"), "--max-context", "4096", "--eos",
                                                     str(EOS), "--dspark", "auto", "--tp", "1", "--layer-split", "auto"])
                self.assertEqual(starts[0]["env"]["HIP_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
                self.assertIsNone(starts[0]["env"]["CUDA_VISIBLE_DEVICES"])
                self.mismatches(w)
                self.assertEqual(w.calls("gen"), [])                # the engine was not asked
                chunks = w.stream()                                 # ... and still answers the right name
                self.assertEqual({c["model"] for c in chunks}, {MODEL})
                self.assertEqual(joined(chunks, "reasoning_content"), "Let me think.")
                self.assertEqual(joined(chunks, "content"), "Hello, 世界!")
                self.assertEqual(finish(chunks), ["stop"])
                self.assertEqual((len(w.calls("gen")), len(w.calls("argv"))), (1, 1))

    def mismatches(self, w: Wrapper) -> None:
        for path in ROUTES:
            for name in ({"model": "some-other-model"}, {"model": MODEL.upper()}, {"model": None}, {"model": [MODEL]}, {}):
                body = {**name, "stream": True, "max_tokens": 8, "input": "hi", "messages": [{"role": "user", "content": "hi"}]}
                with self.subTest(path=path, name=name):
                    with self.assertRaises(urllib.error.HTTPError) as e:
                        w.request(path, body)
                    with e.exception as r:
                        self.assertEqual(r.code, 404)
                        self.assertIn('"model_not_found"', r.read().decode())

    def test_every_route_serves_the_right_name(self):
        with strict(reply="</think>Hello") as w:
            self.assertIsNotNone(w.url, w.text)
            for path in ROUTES:
                with self.subTest(path=path):
                    w.request(path, {"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "input": "hi"})
            self.assertEqual(len(w.calls("gen")), 3)                # (counting tokens does not run the model)

    def test_mismatch_does_not_load_the_model(self):
        with strict({"lazy_load": True}, reply="</think>Hello") as w:
            self.assertIsNotNone(w.url, w.text)
            self.mismatches(w)
            self.assertEqual(w.calls("argv"), [])
            self.assertEqual(joined(w.stream(), "content"), "Hello")
            self.assertEqual(len(w.calls("argv")), 1)

    def test_wrong_engine_at_a_lazy_load_answers_nothing(self):
        with strict({"lazy_load": True}, kind="other") as w:
            self.assertIsNotNone(w.url, w.text)
            with self.assertRaises(urllib.error.HTTPError) as e:
                w.request("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
            with e.exception as r:
                self.assertEqual(r.code, 503)
                self.assertIn("engine_kind=other", r.read().decode())
            self.assertEqual((len(w.calls("argv")), w.calls("gen")), (1, []))      # not started again and again


if __name__ == "__main__":
    unittest.main()
