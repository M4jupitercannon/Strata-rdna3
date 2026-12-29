# DeepSeek-V4.1 through the serving wrapper: what is checked offline

The engine source was read at `39c98a8`. `python3 -B -m unittest -v rdna3.test_dsv41_serving` runs the real `serve/server.py --engine strata` as its
own process, with a stub in place of the engine program (`strata-dsv41`). It needs no GPU, weights or network beyond 127.0.0.1.

It shows what the wrapper asks for and how it routes a chat. It does **not** show that a GPU computed anything, that the model
fits, that eight cards work, or any speed. The stub takes its option names from `src/dsv41/ds4_main.cpp`; its replies are written
by hand from that file's protocol, and the tokenizer is the small one of `serve/test_dsv41.py`, not the official files.

## The launch

    {"exe": ".../strata-dsv41", "args": ["--pack", P, "--max-context", "C", "--eos", "1", "--dspark", "auto"],
     "tokenizer": "P/tokenizer", "arch": "deepseek41", "model_name": "deepseek-v4.1-flash",
     "backend": "hip", "gpu": [0,1,2,3,4,5,6,7], "layer_split": "auto", "engine_ready_s": 3600}

This starts **one** engine process with `HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `--serve`, the args and `--layer-split auto`.
`setup.py` writes the same kind of config and adds its plan's own arguments. `"replicas": 8` is something else: eight processes,
one card and one whole copy of the model each.

For an experiment, add `--tp 1` to `args` and turn strict mode on (below). The steps for one real GGUF are in
[`launch_dsv41_flash1214.md`](launch_dsv41_flash1214.md).

- Keep `arch`, `model_name` and `backend` in the config: leaving them out or misspelling them is refused only in strict mode.
- The engine is an optional build (`STRATA_BUILD_DSV41`, off by default). `tools/dsv41/build_hip_linux.sh` builds for gfx1151
  unless `STRATA_HIP_ARCHS=gfx1100` is set.
- The wrapper may reorder the cards by speed; `"gpu_order": "as_given"` keeps the order.

## Strict mode

`"strict_dsv41": true` in the config, or `--strict-dsv41`. Off by default; without it nothing changes. `rdna3/test_strict.py` tests
it with the same stub.

Before the engine starts, the wrapper stops with all the reasons at once unless:

- `backend` is `hip`, `arch` is `deepseek41` and `model_name` is `deepseek-v4.1-flash`, all written out;
- `gpu` names eight different devices, the engine's final `HIP_VISIBLE_DEVICES` holds the same eight, and
  `ROCR_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL` and `CUDA_VISIBLE_DEVICES` are not set;
- the engine's final arguments hold `--tp 1` exactly once and no `--gpus`;
- `replicas`, `vision`, `images` and `aliases` are absent.

At every start, restart and reload, the engine must report `engine_kind=ds4`, else it is ended. With `lazy_load` that is at the first
request, not at launch. A chat, messages, token-count or responses request whose `model` is missing or not exactly
`deepseek-v4.1-flash` gets a 404 `model_not_found` before the engine is loaded or asked.

It checks what is asked of the engine, not what the engine did: eight visible devices are not eight devices at work.

## Refused

| setting | who refuses |
|---|---|
| engine program missing; a split that does not rise or does not fit the card count; `engine_ready_s` 0; `replicas` that does not divide the cards | the wrapper, before the engine starts |
| no READY within `engine_ready_s` | the wrapper |
| a pack without `ds4.txt` (another model's) | the engine; the wrapper passes its message on (the message is the stub's copy) |
| `parallel` (`--batch`), `vram_elastic` | the engine: unknown option. So one sequence at a time |
| a prompt longer than the context | the wrapper, for that request |

## Gaps without strict mode

Each is pinned by a `test_gap_*` test: this is the default behaviour, which other setups may rely on.

| gap | effect | strict mode |
|---|---|---|
| `engine_kind` from the engine is not compared with `arch` | another engine's model is served as `deepseek-v4.1-flash` | refused |
| no `arch` and no `model_name` | the server calls itself `qwen3.8-flash-next` | refused |
| unknown `backend` (`"hpi"`) | not refused; the cards go to `CUDA_VISIBLE_DEVICES`, and HIP's variable stays unset | refused |
| `env` in the config wins over `gpu` | `HIP_VISIBLE_DEVICES=0` there leaves one card while the launch still asks for a split over eight | refused |
| manual `layer_split` | checked and passed on, then dropped by the engine, which balances its own split | still a gap |
| `"vision": {}` with a split | the wrapper adds a bare `--vision`, the engine takes the next argument as its value, and the start fails | refused before the start |
| a request that names another model | answered, under the real name | refused |

## One model over eight cards

**In the code, yes; on eight W7900D, unproven.** From reading `src/dsv41/ds4_model.cu`:

- Without `--gpus` the engine takes every visible device and gives each group of cards its own layers. This is a layer split:
  it adds memory, and does not by itself make one sequence compute on all cards at once.
- `--tp N` shares each layer among N cards. **Without `--tp`, N is 2, not 1** (`ds4_model.h`), so leaving it out does not give
  the plain layer split. For a GGUF, N is then lowered one at a time until the matrices divide, so the same command can run at 2
  with one pack and at 1 with another; the only sign is a line on stderr (`ds4: tensor parallel A -> B`). With `n_ff` 2304 (the
  source's figure) and the default 128 alignment, 8 and 4 never hold, and 2 does not hold for packs with 256-value blocks. It
  also depends on the model's head and output-group counts, which are in its metadata (not read here;
  `strata_control/dsv41_fit.py` says 4 drops to 2). So `--tp 8` does not give one group of eight.
- `--tp 1` is the baseline: say it explicitly, and compare any other N with it on the same pack.
- `READY` and `INFO` carry no device count or layer placement, so the wrapper cannot tell that eight cards were used.
  `INFO` does carry `cpu_experts`: above 0, the CPU computes part of the model.
- `docs/DEEPSEEK41.md` reports runs on four R9700 cards. No run on eight cards or on gfx1100 was found in the DSV4.1 files read,
  and `rdna3/run.py` has no DSV4.1 setup.

The engine builds for gfx1100 (`rdna3/runtime/verify.sh`). Unknown until it runs on a node: whether it answers correctly there, whether a chosen pack and
context fit in 8 x 48 GiB, load time, and speed. What would settle it: that run, with activity and memory measured on each of
the eight devices during a request, the engine's stderr kept, `cpu_experts` read, and the answers compared with a reference.
