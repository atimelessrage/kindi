# Dory on the Arc A770: llama.cpp PR 30306 SYCL build (2026-11-29)

Status: **external-engine baseline, not Kindi support.** This closes the "llama.cpp SYCL baseline"
item of the M2 checklist: the pinned reference now builds and runs on the A770 itself.

## Build

The pinned worktree is `llama.cpp/.pr30306` at `8481bd0fd` (the same tree as the CPU capture).
oneAPI 2026.2's `setvars.bat` exports an empty `LIB` on this host, and redirecting `vcvars64.bat`'s
output also loses the environment, so the environment is set by hand:

```bat
rem vcvars64.bat from the VS install (this host's root is in WINDOWS-TOOLCHAIN.local.md)
call "<VS_ROOT>\VC\Auxiliary\Build\vcvars64.bat"
set "ONEAPI_ROOT=<ONEAPI_ROOT>"
set "PATH=%WindowsSdkVerBinPath%;%ONEAPI_ROOT%\compiler\2026.2\bin;%ONEAPI_ROOT%\compiler\2026.2\bin\compiler;%ONEAPI_ROOT%\tbb\2023.2\bin;%PATH%"
set "LIB=%ONEAPI_ROOT%\compiler\2026.2\lib;%ONEAPI_ROOT%\tbb\2023.2\lib;%LIB%"
set "INCLUDE=%ONEAPI_ROOT%\compiler\2026.2\include;%INCLUDE%"
```

`icx` builds **both** languages. CMake 4.4's `Platform/Windows-IntelLLVM.cmake` unconditionally
includes the MSVC platform module, so `-DCMAKE_CXX_COMPILER_FRONTEND_VARIANT=GNU` is not honored for
IntelLLVM on Windows; `icpx` (GNU-style driver) is then handed `/nologo /EHsc /MDd` and fails. The
MSVC-style driver accepts those flags, and the earlier failure was only the empty `LIB`.

```bat
cmake --fresh -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release ^
 -DCMAKE_C_COMPILER="%ONEAPI_ROOT%/compiler/2026.2/bin/icx.exe" ^
 -DCMAKE_CXX_COMPILER="%ONEAPI_ROOT%/compiler/2026.2/bin/icx.exe" ^
 -DCMAKE_CXX_COMPILER_FRONTEND_VARIANT=MSVC ^
 -DCMAKE_RC_COMPILER="%WindowsSdkVerBinPath%rc.exe" ^
 -DCMAKE_MT="%WindowsSdkVerBinPath%mt.exe" ^
 -DGGML_SYCL=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF
cmake --build build-sycl -j 6
```

Configure found `IntelSYCL`, oneMKL SYCL and oneDNN; the build is 500 Ninja targets and finished
with `BUILD_EXIT=0`. `build-sycl/bin/llama-cli.exe` reports `version: 1.0.0-dev (build 12641, commit
8481bd0fd)` and `built with IntelLLVM 2026.2.0 for Windows AMD64`.

At run time the loader needs the dnnl, MKL, TBB and compiler bins on `PATH`: a bin-only environment
exits `0xC0000135` before printing, because `dnnl.dll`, `mkl_sycl_blas.6.dll`, `libimalloc.dll`,
`libmmd.dll`, `sycl9.dll` and `svml_dispmd.dll` are not in the build tree.

## Run

The pinned capture's command, with all layers offloaded and Level Zero forced:

```bat
set ONEAPI_DEVICE_SELECTOR=level_zero:gpu
llama-cli.exe -m <MODELS>/dory-q5_k_m.gguf -p "The capital of France is" ^
  -n 32 -c 512 -ngl 99 -t 12 --temp 0 --seed 0 --no-warmup --verbose-prompt ^
  --show-timings --no-display-prompt --single-turn < nul
```

The model is the released `dory-q5_k_m.gguf`, 3,673,288,864 bytes, sha256 `96080be4…a660e0`.

| field | value |
|---|---|
| device | `SYCL0` — Intel(R) Arc(TM) A770 Graphics, 16,258 MiB (15,779 MiB free) |
| placement | **73/73 layers** offloaded; `SYCL0 model buffer size = 2,855.59 MiB`, `CPU_Mapped = 640.00 MiB` (the token embedding stays CPU) |
| prompt eval | 2,375.45 ms / 21 tokens — **8.84 t/s** |
| generation (32 tokens) | 2,803.89 ms / 32 tokens — **11.06 t/s** |
| generation (8-token repeat) | 638.67 ms / 8 tokens — **10.96 t/s** |
| continuation (8 tokens) | `[Start thinking]` then `The user is asking a simple factual question` — exactly the CPU capture's text |
| continuation (32 tokens) | the same prefix, then `: "The capital of France is". I need to provide the correct answer. …` |
| exit | 0 |

The binary's `prompt eval` counts 21 tokens for a 5-token prompt (the Dory graph's loop expansion);
the rate is computed by the binary and quoted as printed.

The first, cold invocation reported generation **2.8 t/s** in the one-line banner; warm runs settle at
10.96–11.06 t/s, so that first number includes SYCL kernel compilation, not steady state.

## Comparison

| path | prompt t/s | generation t/s |
|---|---|---|
| CPU reference, 12 threads (2026-11-29 capture) | 13.1 | 3.7 |
| Arc A770, 512 context, 73 layers | 8.84 | 11.06 |

Generation is **2.9x** the CPU reference; prompt processing on this tiny batch is **0.67x**, which is
consistent with launch overhead on a graph that applies 72 blocks in a loop (the 5-token prompt is
not enough work to fill the GPU). This is one model at one context and is not a Kindi backend or a
support claim.

Artifact: [`dory-arc-n32.txt`](dory-arc-n32.txt) (device/placement/timing lines, home paths sanitised).
