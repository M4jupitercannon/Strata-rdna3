"""DeepSeek-V4.1 through the real serving wrapper, offline: `serve/server.py --engine strata` runs as its own process, and only
the engine program behind it (strata-dsv41) is a stub.  No GPU, no weights, no network beyond 127.0.0.1.

    python3 -B -m unittest -v rdna3.test_dsv41_serving

The stub takes exactly the options src/dsv41/ds4_main.cpp takes (read from that file, so the two cannot drift apart), records
its arguments and the devices it was given, and speaks the engine's stdin / stdout protocol.  It proves what the wrapper asks
for, never that a GPU did any work.  Tests named test_gap_* pin behaviour that is a gap today (rdna3/serving_dsv41.md): when
one of them fails because the wrapper got stricter, turn it round.  The opt-in strict mode is in rdna3/test_strict.py.
"""
from __future__ import annotations

import json
import os
import queue
import re
import signal
import site
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.test_dsv41 import EOS, SPECIALS, TEMPLATE, WEATHER, call, mini_tokenizer  # noqa: E402

MODEL = "deepseek-v4.1-flash"
EIGHT = list(range(8))
START_S = 60

STUB = r'''
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
spec = json.load(open(os.path.join(here, "stub.json")))
argv, opts = sys.argv[1:], {}
def die(text, code):
    sys.stderr.write(text + "\n")
    sys.exit(code)
def record(**kw):
    with open(os.path.join(here, "calls.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
env = {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "STRATA_DS4_SLOT_KEEP")}
record(argv=argv, env=env, pid=os.getpid())
i = 0
while i < len(argv):
    a = argv[i]
    if a not in spec["options"]:
        die("unknown option " + a, 2)
    if spec["options"][a]:
        i += 1
        if i >= len(argv):
            die(a + " needs a value", 2)
        opts[a] = argv[i]
    i += 1
if spec["mode"] == "hang":
    sys.stderr.write("stub: never ready\n")
    sys.stderr.flush()
    time.sleep(120)
if not os.path.isfile(os.path.join(opts.get("--pack", ""), "ds4.txt")):
    die("maya-ds4: " + opts.get("--pack", "") + "/ds4.txt: not found", 1)
ctx = int(opts["--max-context"])
print("INFO context=%d engine_kind=%s engine=stub" % (ctx, spec["kind"]))
print("READY %d stop" % ctx, flush=True)
for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "STOP":
        continue
    if f[0] == "QUIT":
        break
    if f[0] != "GEN":
        print("ERR unsupported command '%s'" % f[0], flush=True)
        continue
    record(gen=line.strip())
    eos = int(opts["--eos"])
    out = (spec["reply"] + [eos])[:int(f[1])]       # (the engine prints the end token too)
    for t in out:
        print("T %d" % t, flush=True)
    print("DONE %d %d 1.0 1.0 %s 0 0 0 0 0" % (len(out), len(f[-1].split(",")), "stop" if out[-1] == eos else "length"), flush=True)
'''


def engine_options() -> dict[str, bool]:
    """The options the real engine takes, from its source: {option: it needs a value}."""
    text = (ROOT / "src/dsv41/ds4_main.cpp").read_text(encoding="utf-8")
    valued = set(re.findall(r'val\("(--[\w-]+)"\)', text))
    return {o: o in valued for o in re.findall(r'\ba == "(--?[\w-]+)"', text)}


class Wrapper:
    """One run of the real server over the stub engine, in a folder of its own."""

    def __init__(self, cfg: dict | None = None, *, drop=(), reply: str = "", kind="ds4", mode="", pack=True, exe=True,
                 flags=()):
        self.flags = flags                          # more options for the server's command line
        self.tmp = tempfile.TemporaryDirectory(prefix="dsv41-wrapper-")
        self.dir = Path(self.tmp.name)
        self.tok = mini_tokenizer()
        (self.dir / "pack").mkdir()
        if pack:
            (self.dir / "pack/ds4.txt").write_text("stub\n")
        self._tokenizer(self.dir / "pack/tokenizer")
        self.exe = self.dir / "strata-dsv41"
        if exe:
            self.exe.write_text(f"#!{sys.executable}\n{STUB}")
            self.exe.chmod(0o755)
        (self.dir / "stub.json").write_text(json.dumps({
            "options": engine_options(), "mode": mode, "kind": kind,
            "reply": self.tok.encode(reply, parse_special=True)}))
        # the config setup.py writes for this family, with the eight cards of a W7900D node
        self.cfg = {"exe": str(self.exe), "cwd": str(self.dir), "tokenizer": str(self.dir / "pack/tokenizer"),
                    "args": ["--pack", str(self.dir / "pack"), "--max-context", "4096", "--eos", str(EOS), "--dspark", "auto"],
                    "model_name": MODEL, "arch": "deepseek41", "backend": "hip", "gpu": EIGHT, "gpu_order": "as_given",
                    "log": str(self.dir / "engine.log"), "engine_ready_s": 30, **(cfg or {})}
        for k in drop:
            del self.cfg[k]
        (self.dir / "run.json").write_text(json.dumps(self.cfg))
        self.out: list[str] = []
        self.url = None
        self.proc = None

    def _tokenizer(self, d: Path) -> None:
        d.mkdir()
        vocab = [s for s, _ in SPECIALS] + self.tok.tokens[len(SPECIALS):]
        (d / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}))
        # (the wrapper needs one merge at least: two bytes that no UTF-8 text has)
        (d / "merges.txt").write_text(f"{vocab[-1]} {vocab[-2]}", encoding="utf-8")
        (d / "token_type.json").write_text(json.dumps([t for _, t in SPECIALS] + [1] * 256))
        (d / "tokenizer.json").write_text(json.dumps({"pre": "deepseek3", "special_ids": {"bos": 0, "eos": EOS}}))
        (d / "chat_template.jinja").write_bytes(TEMPLATE.read_bytes())

    def __enter__(self) -> "Wrapper":
        # nothing of the caller's: no home folder, saved tunings, leases or device settings
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("STRATA_", "HIP_", "CUDA_", "ROCR_", "GPU_", "XDG_")) and not k.lower().endswith("_proxy")}
        env.update(HOME=str(self.dir), STRATA_NO_PRESET="1", STRATA_KEEP_LEFTOVERS="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUNBUFFERED="1", PYTHONUSERBASE=site.getuserbase())     # (the packages stay where they are)
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "serve/server.py"), "--engine", "strata", "--config", str(self.dir / "run.json"),
             "--host", "127.0.0.1", "--port", "0", *self.flags],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", start_new_session=True)
        self.lines: queue.Queue = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        deadline = time.monotonic() + START_S
        try:
            while self.url is None:
                line = self.lines.get(timeout=max(0.01, deadline - time.monotonic()))
                if line is None:                    # it ended before it was ready
                    self.proc.wait(timeout=10)
                    break
                m = re.match(r"ready: (http://\S+)/v1\b", line)
                self.url = m and m.group(1)
        except (queue.Empty, subprocess.TimeoutExpired):
            self.__exit__()
            raise AssertionError("the wrapper neither started nor stopped:\n" + self.text) from None
        return self

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.out.append(line)
            self.lines.put(line)
        self.lines.put(None)

    def __exit__(self, *exc) -> None:
        try:                                        # the whole group: the server and any stub it started
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait(timeout=10)
        self.reader.join(timeout=10)
        self.proc.stdout.close()
        self.tmp.cleanup()

    @property
    def text(self) -> str:
        log = self.dir / "engine.log"
        return "".join(self.out) + (log.read_text(encoding="utf-8") if log.exists() else "")

    def calls(self, key: str) -> list[dict]:
        p = self.dir / "calls.jsonl"
        return [c for c in map(json.loads, p.read_text().splitlines()) if key in c] if p.exists() else []

    def request(self, path: str, body: dict | None = None) -> bytes:
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as r:
            return r.read()

    def stream(self, **body) -> list[dict]:
        """The chunks of a streamed chat answer; the stream must end with [DONE]."""
        raw = self.request("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 512,
                                                    "messages": [{"role": "user", "content": "hi"}], **body}).decode()
        data = [x[6:] for x in raw.splitlines() if x.startswith("data: ")]
        assert data and data[-1] == "[DONE]", raw
        return [json.loads(x) for x in data[:-1]]

    def prompt(self) -> str:
        """What the engine was last asked to continue."""
        ids = self.calls("gen")[-1]["gen"].split()[-1]
        return self.tok.decode([int(x) for x in ids.split(",")])


def joined(chunks: list[dict], key: str) -> str:
    return "".join(c["choices"][0]["delta"].get(key) or "" for c in chunks if c["choices"])


def finish(chunks: list[dict]) -> list[str]:
    return [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0].get("finish_reason")]


class Launch(unittest.TestCase):
    def refused(self, *words: str, started: bool, **kw) -> None:
        """The wrapper ends with an error that says why; `started`: the engine program was reached."""
        with Wrapper(**kw) as w:
            self.assertIsNone(w.url, w.text)
            self.assertNotEqual(w.proc.returncode, 0, w.text)
            for word in words:
                self.assertIn(word, w.text)
            self.assertEqual(bool(w.calls("argv")), started, w.text)

    def test_option_table_is_the_engines(self):
        opts = engine_options()
        for o in ("--pack", "--max-context", "--eos", "--dspark", "--tp", "--gpus", "--layer-split", "--vision"):
            self.assertIs(opts.get(o), True, o)
        self.assertIs(opts.get("--serve"), False)
        for o in ("--batch", "--peer-device", "--vram-elastic"):
            self.assertNotIn(o, opts)

    def test_eight_cards_one_engine(self):
        with Wrapper() as w:
            self.assertIsNotNone(w.url, w.text)
            calls = w.calls("argv")
            self.assertEqual(len(calls), 1)                       # one process: one model over the eight cards
            self.assertEqual(calls[0]["argv"], ["--serve", *w.cfg["args"], "--layer-split", "auto"])
            self.assertEqual(calls[0]["env"]["HIP_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
            self.assertIsNone(calls[0]["env"]["CUDA_VISIBLE_DEVICES"])

    def test_replicas_are_not_one_model(self):
        with Wrapper({"replicas": 8}) as w:
            self.assertIsNotNone(w.url, w.text)
            calls = w.calls("argv")
            self.assertEqual(sorted(c["env"]["HIP_VISIBLE_DEVICES"] for c in calls), [str(i) for i in EIGHT])
            self.assertEqual(len({c["pid"] for c in calls}), 8)
            self.assertFalse(any("--layer-split" in c["argv"] for c in calls))

    def test_missing_engine(self):
        self.refused("strata-dsv41", exe=False, started=False)

    def test_engine_that_never_gets_ready(self):
        self.refused("did not report READY within 1 s", cfg={"engine_ready_s": 1}, mode="hang", started=True)

    def test_pack_of_another_model(self):
        self.refused("the engine exited before it was ready", "ds4.txt: not found", pack=False, started=True)

    def test_bad_settings_stop_before_the_engine(self):
        for cfg, word in (({"layer_split": "6,6,6,6,6,6,6"}, "does not rise"),      # layers per card, not first layers
                          ({"layer_split": [6, 12, 18]}, "3 number(s)"),            # a split for four cards
                          ({"engine_ready_s": 0}, "engine_ready_s"),
                          ({"replicas": 3}, "does not divide the 8 cards")):
            with self.subTest(cfg=cfg):
                self.refused(word, cfg=cfg, started=False)

    def test_settings_of_the_other_engine_stop_the_start(self):
        for cfg, option in (({"parallel": 4}, "--batch"), ({"vram_elastic": True}, "--vram-elastic")):
            with self.subTest(cfg=cfg):
                self.refused("unknown option " + option, cfg=cfg, started=True)

    def test_gap_vision_section_breaks_a_split(self):
        # the wrapper adds a bare --vision; this engine takes the next argument as its value and then trips over "auto"
        self.refused("unknown option auto", cfg={"vision": {}}, started=True)

    def test_gap_manual_split_is_passed_but_not_used(self):
        with Wrapper({"layer_split": "6,12,18,24,30,36,42"}) as w:
            self.assertIsNotNone(w.url, w.text)
            argv = w.calls("argv")[0]["argv"]
            self.assertEqual(argv[-2:], ["--layer-split", "6,12,18,24,30,36,42"])
        src = (ROOT / "src/dsv41/ds4_main.cpp").read_text(encoding="utf-8")
        self.assertIn('(void) val("--layer-split")', src)         # the engine drops the value

    def test_gap_config_env_hides_cards(self):
        with Wrapper({"env": {"HIP_VISIBLE_DEVICES": "0"}}) as w:
            self.assertIsNotNone(w.url, w.text)
            c = w.calls("argv")[0]
            self.assertEqual(c["env"]["HIP_VISIBLE_DEVICES"], "0")
            self.assertIn("--layer-split", c["argv"])             # still launched as a split over eight

    def test_gap_unknown_backend_is_not_refused(self):
        with Wrapper({"backend": "hpi"}) as w:                    # a typing error: the cards go to CUDA's variable
            self.assertIsNotNone(w.url, w.text)
            env = w.calls("argv")[0]["env"]
            self.assertIsNone(env["HIP_VISIBLE_DEVICES"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")


class Identity(unittest.TestCase):
    def names(self, w: Wrapper) -> list[str]:
        self.assertIsNotNone(w.url, w.text)
        return [m["id"] for m in json.loads(w.request("/v1/models"))["data"]]

    def test_model_name(self):
        for drop in ((), ("model_name",)):                        # from the config, and the family's own
            with self.subTest(drop=drop), Wrapper(drop=drop) as w:
                self.assertEqual(self.names(w), [MODEL])

    def test_gap_config_without_arch_is_another_model(self):
        with Wrapper(drop=("arch", "model_name")) as w:
            self.assertEqual(self.names(w), ["qwen3.8-flash-next"])

    def test_gap_engine_kind_is_not_checked(self):
        with Wrapper(kind="other") as w:                          # the engine says it is not ds4
            self.assertEqual(self.names(w), [MODEL])

    def test_gap_request_for_another_model_is_served(self):
        with Wrapper(reply="</think>hello") as w:
            chunks = w.stream(model="some-other-model")
            self.assertEqual({c["model"] for c in chunks}, {MODEL})     # answered, under the real name
            self.assertEqual(joined(chunks, "content"), "hello")


class Chat(unittest.TestCase):
    def test_stream_reasoning_and_answer(self):
        with Wrapper(reply="Let me think.</think>Hello, 世界!") as w:
            self.assertIsNotNone(w.url, w.text)
            chunks = w.stream()
            self.assertEqual({c["model"] for c in chunks}, {MODEL})
            self.assertEqual({c["object"] for c in chunks}, {"chat.completion.chunk"})
            self.assertEqual(joined(chunks, "reasoning_content"), "Let me think.")
            self.assertEqual(joined(chunks, "content"), "Hello, 世界!")
            self.assertGreater(sum(bool(c["choices"] and c["choices"][0]["delta"].get("content")) for c in chunks), 1)
            self.assertEqual(finish(chunks), ["stop"])
            self.assertTrue(w.prompt().endswith("<｜User｜>hi<｜Assistant｜><think>"), w.prompt())

    def test_stream_without_thinking(self):
        with Wrapper(reply="Hello") as w:
            self.assertIsNotNone(w.url, w.text)
            chunks = w.stream(chat_template_kwargs={"enable_thinking": False})
            self.assertEqual((joined(chunks, "reasoning_content"), joined(chunks, "content")), ("", "Hello"))
            self.assertTrue(w.prompt().endswith("<｜Assistant｜></think>"), w.prompt())

    def test_stream_cut_at_max_tokens(self):
        with Wrapper(reply="Hello") as w:
            self.assertIsNotNone(w.url, w.text)
            chunks = w.stream(max_tokens=3, chat_template_kwargs={"enable_thinking": False})
            self.assertEqual((joined(chunks, "content"), finish(chunks)), ("Hel", ["length"]))

    def test_stream_tool_call(self):
        with Wrapper(reply="Look it up.</think>" + call(("get_weather", [("city", "Paris", True), ("days", "2", False)]))) as w:
            self.assertIsNotNone(w.url, w.text)
            chunks = w.stream(tools=[WEATHER])
            calls = [t["function"] for c in chunks if c["choices"] for t in c["choices"][0]["delta"].get("tool_calls") or []]
            self.assertEqual("".join(f.get("name") or "" for f in calls), "get_weather")
            self.assertEqual(json.loads("".join(f.get("arguments") or "" for f in calls)), {"city": "Paris", "days": 2})
            self.assertEqual(finish(chunks), ["tool_calls"])
            self.assertNotIn("DSML", joined(chunks, "content"))
            self.assertIn("get_weather", w.prompt())

    def test_prompt_over_the_context_is_refused(self):
        with Wrapper(reply="</think>x") as w:
            self.assertIsNotNone(w.url, w.text)
            with self.assertRaises(urllib.error.HTTPError) as e:
                w.request("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "a" * 5000}]})
            with e.exception as r:
                self.assertEqual(r.code, 400)
            self.assertEqual(w.calls("gen"), [])                  # the engine was not asked


if __name__ == "__main__":
    unittest.main()
