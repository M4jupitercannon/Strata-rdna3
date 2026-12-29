# Container image: DeepSeek-V4.1-Flash-1214 Q4_K_M on eight gfx1100 cards

The runtime of [`launch_dsv41_flash1214.md`](../launch_dsv41_flash1214.md) in one image: ROCm 7.1.0, the engine bundle, the Python
packages and strict serving. The weights are not in it, and nothing is downloaded at run time.

The [overlay](#replace-only-the-entrypoint) and a run on a GPU are untested here. See [Untested](#untested).

## Build

Needs Docker with BuildKit, git, network access, and a host that can build the bundle (ROCm 7.1.0). In a clean checkout with everything
committed:

```bash
bash rdna3/runtime/verify.sh      # the engine bundle, from HEAD
bash rdna3/image/build.sh         # image strata-dsv41-flash1214:<commit>; prints its ID; never pushes
```

`build.sh` refuses a changed checkout and a bundle from another commit: after each commit, run `verify.sh` again.
`CONTEXT_ONLY=DIR` writes the build context without calling Docker.

Pinned: base image by digest, Ubuntu packages by snapshot date, AMD packages by version (signed repository, key by SHA-256), wheels
by SHA-256. The inputs are the same each time; the image ID is not, because layers hold file times.

### Replace only the entrypoint

For a change of `entrypoint.py` alone, on the host that has the image of `6feea4f29`. In a checkout with the change committed; no
bundle, no download:

```bash
BASE=strata-dsv41-flash1214:6feea4f296268fedf7ceb4bbf849098421a9b5c0
COMMIT=$(git rev-parse HEAD)
IMAGE=strata-dsv41-flash1214:6feea4f29-entrypoint-$COMMIT
git diff --quiet HEAD -- rdna3/image/entrypoint.py && docker image inspect --format 'base {{.Id}}' "$BASE" &&
DOCKER_BUILDKIT=1 docker build --label "strata.entrypoint.revision=$COMMIT" -t "$IMAGE" -f - rdna3/image <<EOF
FROM $BASE
COPY --chmod=644 entrypoint.py /opt/dsv41/app/rdna3/image/entrypoint.py
EOF
docker run --rm --network none --entrypoint sha256sum "$IMAGE" /opt/dsv41/app/rdna3/image/entrypoint.py
sha256sum rdna3/image/entrypoint.py      # must be the same
```

`org.opencontainers.image.revision` stays at `6feea4f29`, which is right for the engine and the rest of the image. To undo:
`docker image rm "$IMAGE"`; the base image is not changed.

## Run

`MODELS` is the folder that holds `DeepSeek-V4.1-Flash-1214/` (a file from Prewarm), or else the file itself.

```bash
IMAGE=strata-dsv41-flash1214:$(git rev-parse HEAD)      # or the overlay's tag
MODELS=/path/to/models
docker run --rm --init --name dsv41 --network host --read-only --cap-drop ALL --security-opt no-new-privileges \
  --device /dev/kfd --device /dev/dri \
  -v "$MODELS":/models:ro -v /path/to/scratch:/scratch \
  $IMAGE check        # all checks and the pack; no server
```

Leave out `check` to serve on `127.0.0.1:8080`. `GET /health` tells when the model is loaded.

| mount | content |
|---|---|
| `/models`, read-only | `DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf` or, only without it, `DeepSeek-V4.1-Flash-1214-Q4_K_M.gguf`; both at once are refused. Put there beforehand. 444894867968 bytes, SHA-256 `944c80b10f4059e610d13183e290404f2aba733d6920b8e29f86d072d07b443f`: the values published at revision `067f98c805a3eded6195e5a53087e1128f7c348f` of `OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF` |
| `/scratch`, writable | a separate folder with at least 1 GiB free, one per container. The image writes only to `/scratch/dsv41`. The engine log there grows without a limit. With `--cap-drop ALL`, the folder must belong to the container's user (root, unless `--user` is given) |

| variable | default | |
|---|---|---|
| `DSV41_HOST`, `DSV41_PORT` | `127.0.0.1`, `8080` | another host than loopback needs `STRATA_API_KEY` |
| `STRATA_API_KEY` | none | pass it with `--env-file` or a secret, not on the command line |
| `DSV41_MAX_CONTEXT` | `32768` | the engine's default, not a tested value |
| `DSV41_SKIP_SHA256` | `0` | `1` skips the SHA-256, with a warning. Only for a file that has already passed on this mount |

## Start order

The first failure ends the container with exit code 1 and a line `entrypoint: REJECTED: <reason>`; the server is not started.

1. Settings. Variables that hide, renumber or disguise cards are refused, even when empty: `HIP_VISIBLE_DEVICES`,
   `ROCR_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`, `CUDA_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`.
2. Model: at exactly one of the two paths, exact size, GGUF, not writable, and no drafter, vision or Engram files beside it that the packer would add.
3. Scratch: present, separate, writable, enough space, not in use by another container.
4. GGUF header: `rdna3/check_dsv41_inventory.py`.
5. Bundle and GPUs: `bundle.py smoke --devices 8`. Exactly eight different gfx1100 cards must each compute the right answer.
6. SHA-256 of the whole file, on **every** start. It reads 414 GiB; the time depends on the storage and is unknown.
7. Pack into `/scratch/dsv41/pack` (the old one is replaced), then the engine's `--pack-info`.
8. `serve/server.py` in strict mode, in the place of the entrypoint process.

A startup probe must allow for steps 6 to 8: hashing plus up to 3600 s of loading (a guess too).

## Licences

The model cards of the GGUF repository and of `deepseek-ai/DeepSeek-V4.1-Flash-1214` both say MIT. The licence files of this
repository are in the image. The licences of the AMD and Ubuntu packages have not been reviewed for redistribution: do that before
the image is pushed anywhere.

## Tests

```bash
python3 -B -m unittest discover -s rdna3/image -v     # no GPU, Docker or weights; stubs for the tools
```

Also checked on 2026-12-28, without Docker: the four `RUN` steps of the Dockerfile, run with `bwrap` in Ubuntu's 22.04.5 base archive
(not the pinned Docker image). The real bundle passed `bundle.py check` there, and the strict serving tests passed over a stub engine
with that Python. The real entrypoint, on a read-only root, rejected an absent model, a writable model and a set
`HIP_VISIBLE_DEVICES`; with a sparse stand-in for the model and no GPU it stopped at step 5, before the pack.

## Untested

- The overlay build. For the full build, this file has no record of a result: the pinned base image, `ADD --checksum`, `COPY --from`, the final image and its size (the unpacked root was
  about 8 GiB).
- `docker run` with the options above: whether these devices and dropped capabilities are enough for ROCm.
- Anything on a GPU: the smoke, a wrong or missing card on real hardware (tested only as a failing stub and with no GPU at all), the
  load, answers, tool calls, memory, speed, cancel and restart.
- The real weights: their SHA-256, the time to hash them, and steps 7 and 8 inside this image with them.
- Kubernetes: device plugin, probes, and a way to deliver an image and a 414 GiB file to the node.
