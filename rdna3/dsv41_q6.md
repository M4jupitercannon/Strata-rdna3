# Flash-1214 routed down checks

From the repo root with Python 3 and g++ (C++17), run

```bash
python3 -B -m unittest discover -s rdna3 -p 'test*q6*.py' -v
```

The host test independently packs nine Q6_K blocks, checks both scalar decoders
and 72 integer sub-block dots, and runs pack-info on synthetic metadata.
It uses CPU equivalents of device intrinsics and checks that the build
without ggml-cpu rejects a Q4_K/Q6_K CPU format. Dispatch and placement
call sites are checked as source. No weights or device are needed.

A CPU placement alone cannot protect a missing kernel. Chunked prefill can
stream those experts to the GPU. Token, grouped and light down kernels use
the existing signed Q6_K decoder. The tiled down kernel reads the same 210-byte
blocks with q6k_value. Gate and up retain the common switch. This preserves
weight bits. Activation quantization and accumulation still vary by path.

## Conditional memory bound

T26 supplied no Flash-1214 dimensions. Use the example geometry in
`tests/dsv41/ds4_gguf_test.cu` only until the actual headers are checked.
For 20 layers with at most 384 experts each, D ≤ 5120 and F ≤ 2304, both
multiples of 256, an expert has D × F / 256 blocks per role.
At the upper bounds the raw matrix sizes are already 256-byte aligned.

| Packed weights | Bytes at the upper bounds |
| --- | ---: |
| One Q4_K gate or up | 6,635,520 |
| One Q6_K down | 9,676,800 |
| One complete expert slot without SSD cache | 22,947,840 |
| All 20 down tensors | 74,317,824,000 |
| All three roles across those layers | 176,239,411,200 |

Reproduce with the packer's byte table, including the extra bytes over
all Q4_K and the two scratch estimates below.

```bash
python3 -B -c 'from tools.dsv41.pack_gguf import TYPES; g,d=[5120*2304//TYPES[t][1]*TYPES[t][2] for t in (12,14)]; print(g,d,2*g+d,20*384*d,20*384*(2*g+d),20*384*(d-g),512*16*8192*9//8,16*8192*9*9//8+8*8192*4)'
```

There is no expanded weight copy for Q6_K. Count resident slots separately
per tier. Existing light scratch is 75,497,472 bytes per device stream for
K ≤ 8192. Token/window quantized inputs, scales and partial outputs use
1,589,248 bytes per stream. These bounds exclude dense GEMV scratch,
other weights, runtime buffers, staging, caches and KV. Total fit is unknown.

## Pending hardware validation

After approval, use a fresh build directory, a local llama.cpp checkout at
the revision in `third_party/ggml/VERSION.txt` in STRATA_GGML_DIR, and an
authorized pack directory in PACK. Integrate the parallel Q4_K loader first.
The separate `rdna3/check_dsv41_inventory.py` still rejects routed Q6_K.
Update its down-role rule separately and revalidate the actual inventory.
Check licenses, pack checksums, shapes and all role types before inference.

```bash
set -e
export BUILD_DIR="$PWD/build-dsv41-hip"
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ROCM_ROOT=/opt/rocm STRATA_HIP_ARCHS=gfx1100 STRATA_GGML_DIR="${STRATA_GGML_DIR:?}" \
  bash tools/dsv41/build_hip_linux.sh strata-dsv41
bin="$BUILD_DIR/strata-dsv41"
"$bin" --pack "${PACK:?}" --pack-info
```

Confirm the 20 expected Q4_K/Q4_K/Q6_K layers against the manifest.
With IDS pointing to a file of exactly 256 comma-separated reference token
IDs, run in the same Bash shell on the approved gfx1100 device.

```bash
out=$(mktemp -d)
echo "$out"
args=(--pack "$PACK" --gpus 0 --threads on --dspark off --vram-experts 0.5
      --no-expert-cache --expert-profile none --ssd-cache 0 --verbose --ids "@${IDS:?}" --n 4)
export DS4_DBG_GG=1 DS4_GG_IQ256=0
DS4_MOE_TOKEN=1 "$bin" "${args[@]}" --prefill-chunk 0 --window 1 --dump-logits "$out/token.f32"
DS4_MOE_TOKEN=0 "$bin" "${args[@]}" --prefill-chunk 0 --window 16 --dump-logits "$out/group.f32"
for disable in 0 1; do
  DS4_CHUNK_MIN=1 STRATA_DS4_NO_LIGHT=$disable "$bin" "${args[@]}" \
    --prefill-chunk 256 --window 256 --dump-logits "$out/set-$disable.f32"
done
```

Verify actual placement and CPU `gg dots type 14` calls. Capture kernel
traces for type 14 down, light and tiled work, plus measured activity on
the selected W7900D. The budget fraction alone proves no coverage. Compare
the 256 rows of finite logits and greedy tokens to a trusted same-pack
reference with matching activation rounding. Check per-layer outputs for
all affected layers and repeat the all-Q4_K control. Record peak RAM and
VRAM, verify a CPU-disabled build refuses a required spill, then remove
the generated dumps and empty temporary directory.
