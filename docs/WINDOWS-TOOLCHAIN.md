# Windows toolchain registry

Where the compilers, SDKs and build tools on this Windows host live, what the repository uses each
one for, and what needs installing or updating. Verified by running each tool on 2026-11-29. Keep
this file current when a tool moves or is upgraded; `docs/MANUAL-HELP-NEEDED.md` §8 is the owner's
checklist for it.

System-root installs (`%ProgramFiles%`) are recorded literally. Non-system roots on this host are on
secondary volumes, and the repository's secret policy treats those as machine-local data
(`tools/secret_patterns.py`), so their exact values live in the git-ignored
`docs/WINDOWS-TOOLCHAIN.local.md` beside this file; the table gives a portable way to find each one.

## Installed

| tool | location | version (measured) | on PATH | used for |
|---|---|---|---|---|
| LLVM / clang-cl | `C:\Program Files\LLVM\bin` (`clang-cl.exe`, `clang.exe`) | **23.1.6**, target `x86_64-pc-windows-msvc` | no | C/C++ builds of upstream trees (the Dory pinned llama.cpp build), `kindi/kcpu.c` checks |
| LLVM (older copy) | `C:\Program Files\clang+llvm-18.1.8-x86_64-pc-windows-msvc\bin` | 18.1.8 | no | nothing — a second full LLVM; remove it unless a build pins 18 |
| Visual Studio / MSVC | the VS 18 Community install on a secondary volume; find it with `vswhere -latest -product * -property installationPath` (`%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe`) | MSVC **14.51.36231**; `vcvars64.bat` at `VC\Auxiliary\Build\vcvars64.bat` | no | MSVC headers, libraries and `cl.exe`; gives clang-cl its Windows SDK/CRT |
| CMake | `C:\Program Files\CMake\bin` | **4.4.2** | yes | configuring llama.cpp and other native builds |
| Ninja | `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Ninja-build.Ninja_Microsoft.Winget.Source_8wekyb3d8bbwe` | **1.13.2** | yes | the CMake generator for those builds |
| oneAPI (DPC++/OpenCL/SYCL) | `%ONEAPI_ROOT%` after `setvars.bat` (the 2026.2 tree, `bin\icx.exe`, `bin\icpx.exe`, `bin\dpcpp.exe`); `setvars.bat` at the install root | **2026.2** | no | `kindi intel-sycl` on Level Zero, and the Intel compiler path for Arc work |
| Cppcheck | `C:\Program Files\Cppcheck` | **2.22.0** | no | optional static analysis; the repo's quality ratchet uses Ruff/mypy/Pyright/Pylint instead |
| Python | the CPython 3.13 that runs `python -m kindi` | 3.13 | yes | the engine, tests and every tool here |

## Present but not usable: CUDA 12.9

- `%CUDA_PATH%` points at a directory on a secondary volume that **does not exist**.
- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9` contains only `extras` — no `bin`,
  `include` or `lib`.
- No `nvcc.exe` under the toolkit, and no `C:\Windows\System32\nvidia-smi.exe` on this host.

So the CUDA backend, `kindi verify` on an NVIDIA card and any `nvcc` build are unavailable until
either the toolkit is reinstalled from the CUDA 12.9.2 installer extraction on the tools volume
(9.3 GB; exact path in the local registry) and `CUDA_PATH` is fixed, or the dangling variable is
cleared if no NVIDIA card remains on this machine. An installer extraction is media, not an
installation: pointing `CUDA_PATH` at it does not work.

## Using them

MSVC + clang-cl (clang-cl needs the MSVC/Windows SDK environment, and LLVM is not on `PATH`, so pass
absolute compiler paths):

```bat
rem run vcvars64.bat from the VS install the local registry names
call "<VS_ROOT>\VC\Auxiliary\Build\vcvars64.bat"
cmake -B build -G Ninja ^
  -DCMAKE_C_COMPILER="C:\Program Files\LLVM\bin\clang-cl.exe" ^
  -DCMAKE_CXX_COMPILER="C:\Program Files\LLVM\bin\clang-cl.exe" ^
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
```

That combination is what the earlier pinned llama.cpp build (PR 30306) used, with
`-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF -DLLAMA_CURL=OFF`.

oneAPI (for `kindi intel-sycl`):

```bat
call "%ONEAPI_ROOT%\setvars.bat"
```

Known issues, all measured on 2026-11-29 while building llama.cpp against the A770: `setvars.bat`
leaves `LIB` empty here, and redirecting `vcvars64.bat`'s output loses the environment entirely, so
call it unredirected and set `PATH`/`LIB`/`INCLUDE` by hand. Build with `icx` for **both** C and C++:
CMake's `Platform/Windows-IntelLLVM.cmake` always includes the MSVC platform module, so
`-DCMAKE_CXX_COMPILER_FRONTEND_VARIANT=GNU` is not honored for IntelLLVM and `icpx` is handed
`/nologo /EHsc /MDd`. At run time `dnnl.dll`, the oneMKL SYCL DLLs, TBB and `sycl9.dll` must be on
`PATH` or the binary exits `0xC0000135` before printing. Working recipe and rates:
[the SYCL baseline](benchmarks/2026-11-29-i7-8086k-arc-a770-sycl-llamacpp/README.md). The Level Zero
path itself works (0 mismatches at 1,048,576 elements;
`docs/benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/`).

## When to update or install

- **LLVM 23.1.6 → newer:** only when a build needs a feature the tree does not have. 23 is the
  active one; the 18.1.8 copy is dead weight and a source of "which clang did CMake find" ambiguity.
- **MSVC 14.51 / VS 18:** update when a build refuses the toolset, or when the Windows SDK moves.
  The paths above are the ones to re-verify after any Visual Studio update (the `18\Community`
  segment changes with the VS major version).
- **CMake 4.4.2 / Ninja 1.13.2:** update when a project's `cmake_minimum_required` exceeds 4.4, which
  is unlikely soon; no action otherwise.
- **oneAPI 2026.2:** update when the Arc driver's Level Zero needs a newer DPC++ runtime. Re-verify
  `icx --version` and the `setvars.bat` `LIB` behaviour after any upgrade.
- **CUDA:** install (or remove the dangling `CUDA_PATH`) as above; a newer media than 12.9 is only
  needed if a driver or card requires it.
- **New tools the gates still want:** the Vulkan SDK (there is none on this host; the Dory Arc build
  has no Vulkan backend without it) and a Linux A770 host for M2/M3 (a separate machine, not a
  Windows tool).
- **After any move:** update the table above, the git-ignored local registry, and the owner row in
  [MANUAL-HELP-NEEDED.md](MANUAL-HELP-NEEDED.md), and tell the agent, because the build commands
  quote these roots.

Exact roots on this host, and the verification commands behind each version above, are in the
ignored `docs/WINDOWS-TOOLCHAIN.local.md`. It is ignored on purpose: a non-system drive path is a
machine layout, and the repository's secret scanner rejects those in tracked files. Copy it to a
new host and fix the roots there.

See also [WINDOWS.md](WINDOWS.md) for the supported Windows install route, and
[INTEL-ARC.md](INTEL-ARC.md) for the Arc kernels these tools build.
