# Flash-1214 Q4_K_M on eight W7900D: offline pack and launch

One GGUF, already present and read-only under `/models`; nothing here downloads anything. **Not run on a GPU yet.** "Checked"
below means checked offline with the real GGUF header and tokenizer, a file of zeros in place of the weights, and a stub engine.
[`serving_dsv41.md`](serving_dsv41.md) explains the wrapper, strict mode and what they cannot prove.

## Needed on the node

| item | state |
|---|---|
| `/models/DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf`, 444894867968 bytes (414.3 GiB) | **missing here.** Larger than the ~360 GiB of node scratch recorded on 2026-12-24, so it needs a mount of its own |
| its SHA-256 and the licence of the weights | **unknown.** Take both from the publisher's repository at revision `067f98c805a3eded6195e5a53087e1128f7c348f` (`OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF`) |
| the engine bundle (16 MB): `bash rdna3/runtime/verify.sh` makes `build-runtime-gfx1100/bundle` from the **committed** HEAD | built and checked, not run on a GPU |
| ROCm user-space libraries of the version in the bundle's `manifest.json` (built with 7.1.0) | not in the bundle; the image must have them |
| this repository at the same revision: `serve/`, `strata_control/`, `tools/` and `rdna3/` are all used | not in the bundle |
| Python 3.10+ with `requirements.txt` | not in the bundle. The pack tool and the inventory check need only the standard library |
| DeepSeek's own tokenizer, template and config, and reference answers for this model | **missing**: without them the output cannot be called correct |
| a container image that holds all of this | **missing** |

The file has no DSpark drafter and no vision tower: no speculative decoding, text only.

## Pack

The pack is an index, not a copy: the engine reads the weights from the GGUF, by the absolute path written in `ds4.txt`. Pack
again if that path changes.

```bash
M=/models/DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf
W=/scratch/dsv41                      # writable; any path
B=$W/bundle                           # the bundle, copied here
mkdir -p $W/home
test "$(stat -c %s $M)" = 444894867968
sha256sum $M                          # compare with the publisher's; reads all 414 GiB
python3 rdna3/check_dsv41_inventory.py $M
python3 tools/dsv41/pack_gguf.py --model /models --shards "$(basename $M)" --out $W/pack
$B/bin/strata-dsv41 --pack $W/pack --pack-info
```

- `--out` is required: the default is inside `/models`, which is read-only.
- The packer also takes `dspark-*.gguf`, `mmproj*.gguf`, `dspark/` and `vision/` from the folder **above** the model's, here `/`.
  Keep them out of it.
- Checked: read-only `/models`, 47284 tensors, no type without a GPU kernel.

## Writable space

| what | size |
|---|---|
| pack | 8.7 MB (measured) |
| bundle | 16 MB (measured) |
| `$W/pack/expert-profile.bin`, engine log, server state in `$HOME` | small at the start; the log grows with use, without a limit found |
| `$W/pack/slots` (saved conversations) | 0: off by default |

**1 GiB is enough with the defaults**, if the log is watched. With `STRATA_DS4_SLOT_KEEP=1`, allow 32 GiB: the folder is capped at
16 GB (`STRATA_DS4_SLOT_GB`), but one conversation may exceed the cap, and nothing is saved with less than 8 GiB free.
The model itself is never copied to scratch.

## Launch

`$W/run.json` (JSON has no variables: write the paths out):

```json
{"exe": "/scratch/dsv41/bundle/bin/strata-dsv41", "cwd": "/scratch/dsv41",
 "args": ["--pack", "/scratch/dsv41/pack", "--max-context", "32768", "--eos", "1", "--dspark", "auto", "--tp", "1"],
 "tokenizer": "/scratch/dsv41/pack/tokenizer", "arch": "deepseek41", "model_name": "deepseek-v4.1-flash",
 "backend": "hip", "gpu": [0, 1, 2, 3, 4, 5, 6, 7], "gpu_order": "as_given", "layer_split": "auto",
 "strict_dsv41": true, "engine_ready_s": 3600, "log": "/scratch/dsv41/engine.log"}
```

```bash
python3 $B/bundle.py check $B
python3 $B/bundle.py smoke $B         # uses all eight GPUs
env -u ROCR_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL -u CUDA_VISIBLE_DEVICES HOME=$W/home \
  python3 serve/server.py --engine strata --config $W/run.json --host 127.0.0.1 --port 8080
```

- 32768 is the engine's default context, not a tested one. 3600 s is a guess: the load time is unknown.
- `--tp 1` gives eight groups of one card, each with its own layers. Prompts still run in chunks (1024 tokens by default);
  only `--prefill-chunk 0` or `DS4_WINDOWS` turns that off.

## Memory and CPU spill

Tensor bytes, from the pack:

| part | GiB | where |
|---|---|---|
| routed experts | 306.5 | VRAM first; the rest stays in the GGUF and the CPU computes it |
| Engram tables | 103.0 | neither: rows are read from the GGUF as needed, bypassing the page cache where the file system allows it, so the speed of `/models` matters |
| everything else | 4.8 | mostly VRAM |

Eight cards have 384 GiB nominal, so the experts may all fit. KV cache, prompt buffers and the 600 MiB kept free on each card
(`--reserve-mib`) also need room and are **not measured**, so expect either result.

- Spill is automatic, with no option to forbid it. After READY, `cpu_experts` in the engine's `INFO` line must be 0 for a run
  without spill; the engine log also gives `CPU lane N% of the experts` for each request.
- To test the spill path on purpose, add `"--vram-experts", "0.5"` (the share of the expert budget to use). The
  bundle is a portable CPU build, so do not take its CPU speed for the best this host can do.
- Spilled experts are read through the page cache; `--mmap-experts off` copies those that fit into RAM and leaves 8 GiB. Page cache
  counts towards a container's memory limit. The host RAM needed is unknown until `cpu_experts` is known; spilled experts
  are slow while their pages are cold.
- Eight visible cards are not eight working ones: record activity and memory on each card during a request.

## Tokenizer and template

The packer writes `tokenizer/` from the GGUF, and refuses a GGUF without `tokenizer.chat_template`. Checked with the real one:

- 129280 tokens, pre-tokenizer `deepseek3`, begin token 0, end token 1 (`--eos 1`). `<think>`, `</think>` and `｜DSML｜` are single
  tokens. On the golden prompts it gives the ids that llama.cpp gave; repeat that on the node with
  `STRATA_DSV41_PACK=$W/pack/tokenizer python3 -m unittest serve.test_dsv41.Tokenizer`.
- The template (SHA-256 `fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910`) is not the repository's test copy, but
  it gives the same text on every golden prompt of `serve/test_dsv41.py`. A chat, a tool call and a tool result pass through the
  real wrapper with it.
- One difference: `reasoning_effort: "medium"` becomes 75 with this template and 62 with the test copy. Which one DeepSeek
  intends is unknown; its own files would settle it.

## First hardware run

Stop at the first failure: size and SHA-256, `bundle.py smoke`, READY, `cpu_experts`, a short answer against the reference, a tool
call, activity on all eight cards. Only then measure speed, and also try cancel, restart and cleanup.
