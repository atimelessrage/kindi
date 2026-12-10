# Troubleshooting

**`OutOfMemoryError` at start.** Something else holds GPU memory. `nvidia-smi` lists GPU processes (a desktop
session uses a few MB, which is fine; another CUDA or Vulkan program is not). Free the card, or lower `ctx`
(each 1,000 tokens of context is ~12 MB).

**`no model pack at ...`.** Run `kindi convert <model.gguf>` first, or point `pack` at the right directory.

**`needs the PTQ1_0 GGUF`.** Kindi reads the PTQ1_0 files of Ternary-Bonsai-2-2B, -4B, -9B and -27B, and since
2026-11-10 it also converts the `PQ2_0` (type 142) and `Q2_0` (type 42) files of the 2B to a byte-identical pack
(`kindi convert` records `source_format` in `kindi_pack.json`). Only the 2B PQ2_0/Q2_0 import was converted and verified; the
4B pack's PTQ1_0 conversion is also byte-verified (2026-11-15, `bench-logs/convert-4b-verify/RESULTS.md`). The
4B/9B/27B `PQ2_0`/`Q2_0` files use the same types but were not downloaded here (Hugging Face unreachable from this host).

**CUDA errors such as `no kernel image is available` or `CUDA driver version is insufficient`.** Use the NVIDIA 470
driver and the CUDA 10.2 stack in the Docker image.

**The first start is slow.** Kindi compiles its CUDA kernels with NVRTC on first use (about a minute) and caches them
under `state_dir/kernels`.

**A client times out or retries on the first request.** Kindi reads the first long prompt at about 25-33 tokens/s. Raise the
client's timeout and limit retries (see [AGENTS.md](AGENTS.md)); watch progress with `curl -s
localhost:8093/health`.

**Answers are slow on every turn of an agent.** Check that the agent sends the same tools and system prompt each
time. `/health` (send `Authorization: Bearer <api_key>` when a key is configured) and the server log show `prompt: N reused, M read` per request.

**`401 invalid API key`.** The server has `api_key` set; send `Authorization: Bearer <key>`.

**`the prompt has N tokens; the context is M`.** The conversation outgrew `ctx`. Let the client summarise older turns,
or raise `ctx` if memory allows.

**`could not select device driver "" with capabilities: [[gpu]]`.** The Docker daemon started before you installed the NVIDIA
Container Toolkit. Restart the daemon: `sudo systemctl restart docker`, or `systemctl --user restart docker`
for rootless Docker. Then `docker run --rm --gpus all ubuntu nvidia-smi` must show the cards.

**`PermissionError: [Errno 13] Permission denied: '/data/...'` on rootless Docker.** Remove `-u $(id -u):$(id -g)` from
the `docker run` command. Rootless Docker runs the container's root as your user (see [DOCKER.md](DOCKER.md)).

**`kindi verify` fails.** The pack is from a different model file, or the GPU stack differs from the tested one.
Re-run `kindi convert --force` from the official file and check the driver.

**The server answers `429` and `Retry-After: 1`.** Up to eight requests may wait behind the active one
(`KINDI_QUEUE_MAX`). Wait a second and retry once; do not open more parallel connections or retry in a loop.
Watch `queue.waiting`, `queue.max` and `queue.rejected` in `/health` (send `Authorization: Bearer <api_key>` when a key is configured).

**The server exits after a CUDA error, or keeps restarting.** Kindi exits instead of serving from a broken CUDA
context. Check `nvidia-smi`, `dmesg` and the container log; restart the container only after the GPU is healthy.
The installer uses `--restart unless-stopped`, so a persistent error becomes a restart loop rather than wrong output.

**`400 this pack has no vision weights; image input is not supported`.** The selected Bonsai pack is text-only.
Remove the image part or use a text-only prompt. A pack is vision-capable only when its `kindi_pack.json` names
`vision` or `mmproj` weights; this release does not load them.

**`/health` shows only `ok`, `kindi`, `commit`, `model` and `ctx`.** Detailed health fields are available with
`Authorization: Bearer <api_key>` when `api_key` is set. With no key, those details are loopback-only: a
non-loopback bind gets only liveness. If you need queue/GPU details from a monitor, set `api_key` and send the
header, or bind the server to loopback.

**The CPU engine cannot build.** The first CPU start needs `gcc` with OpenMP on Linux, or `clang` with `libomp` on
Windows. Check `gcc --version` or `clang --version`; the build uses `-march=native`, so a binary copied from another
CPU may not run. Kindi logs the exact compiler command it runs. Recovery knobs:

- `KINDI_CPU_CACHE=/path/to/writable/cache` - use a writable cache directory instead of `~/.cache/kindi`.
- `KINDI_CC=gcc` or `KINDI_CC=clang` - choose the compiler explicitly; it is part of the cached library key.
- `KINDI_LLVM=/path/to/llvm` - point at the LLVM installation that contains `lib/` and `bin/` on Windows.
- `KINDI_CPU_ISA=auto|avx2-fma-f16c|avx2-f16c-no-fma|avx2-fma|avx2|avx-only` - force an explicit ISA tier;
  an unsupported forced tier fails before building instead of running an illegal instruction.

`KINDI_CC` and `KINDI_LLVM` are operator-controlled local settings, not a security boundary: if the server process
inherits untrusted environment variables, they can choose which compiler runs at first CPU-library build.

## Bring-up on a new host (added 2026-11-27)

**No GPU is detected.** `kindi info` and `kindi caps` report what the host actually
has. With no CUDA card the CPU engine is the path, not an error: force it with
`KINDI_DEVICE=cpu`. The Docker path needs the NVIDIA runtime; without it the
container never sees the card ([DOCKER.md](DOCKER.md), [CARDS.md](CARDS.md)).

**`kindi convert` refuses the GGUF.** Kindi converts `qwen35` (ternary Bonsai),
`gemma4`, `llama` K/I-quant (Nanbeige profile), `nemotron_h_moe`, and
Cascade-2 small-MoE files; anything else is refused with the reason. Dory files
are recognized but not built: `kindi loop-info` prints the run order while
`convert` refuses with the missing-engine reason ([DORY.md](DORY.md)).

**`kindi verify` exits 2 with "no reference".** Exit 2 with `no llama.cpp
reference for this model in this version of Kindi` is the expected answer where
no reference ships -- currently Bonsai 2.5 27B, whose references are keyed by
release as well as size. 2B/4B/9B verify 4/4 against their bundled references;
the 27B 2.5 pack has load+generate checks instead
([BONSAI-2-SUPPORT.md](BONSAI-2-SUPPORT.md), section 1a).

**Out of memory on the planner, or a reduced context.** `kindi plan` sizes the
placement before `convert`/`serve` commits to it; pass the context you actually
want (`--ctx`) because the default may plan for more than fits. On one card
that is too small, `--assume-vram-gib` and the tandem `gdn:N` split are the
documented fallbacks, with the measured costs in [CARDS.md](CARDS.md). A
65,536/131,072-token request that auto-reduces is the planner protecting the
run, not a bug.

**The Arc run picks the wrong device.** The driver's OpenCL device order is not
stable (the iGPU has come back first), so every `kindi intel-*` probe takes
`--device-name Arc` to select by name instead of `--device` index. If the
loader itself is wrong, `--loader` names the OpenCL ICD explicitly.
`kindi intel-sycl` additionally needs oneAPI (`KINDI_ONEAPI_ROOT`) plus MSVC
vcvars; without them it reports the missing piece rather than falling back.

**Install one-liners 404.** The `v1.0.0-fork` release is unpublished, so the
README one-liners 404 until the owner runs
[RELEASE-CHECKLIST.md](RELEASE-CHECKLIST.md). That page is also the checklist
for stamping a release once it exists.

Another process holds the card's memory. The message lists the processes (pid, name, MiB). Stop them and start
Kindi again. Kindi does not move to the CPU by itself; set `KINDI_DEVICE=cpu` if you want the CPU. The exit code is 3.

## `kindi bench` or `kindi verify` stops with "not enough GPU memory" while the server runs

`kindi bench` and `kindi verify` load their own engine. A running Kindi server holds most of its card's memory, so
the second engine cannot fit. Stop the server (`docker stop kindi`, or the container name that the installer gave),
run the command, then start the server again (`docker start kindi`). `kindi bench` prints a note when a Kindi server
answers on the configured port.

## `kindi use` and `KINDI_PACK`

The installer's containers set `KINDI_PACK` to the pack of the model that you installed. `kindi use MODEL` in such a
container records its choice in `kindi-use.json` next to the packs. After a restart, that choice wins over
`KINDI_PACK` while `KINDI_PACK` has the same value. A new install removes the record. The server log
(`pack ..., selected by ...`) and `kindi info` say which setting selected the pack.

## `Failed to find CUDA headers` with a native CuPy install (not Docker)

The Docker images carry their own CUDA toolkit. If you run Kindi from a Python environment of your own, CuPy compiles Kindi's
kernels at the first start and needs the CUDA headers. A plain `pip install cupy-cuda12x` has no headers, and the first
kernel stops with `RuntimeError: Failed to find CUDA headers`. Install CuPy with its toolkit extra:

```sh
pip install "cupy-cuda12x[ctk]"
```

or point `CUDA_PATH` at a CUDA toolkit. We checked this setup with CuPy 14.2 and the CUDA 12.9 runtime on two Quadro K1200
cards (the 27B passes `kindi verify`, token-exact). On Windows, see the native install steps in [INSTALL.md](INSTALL.md).
