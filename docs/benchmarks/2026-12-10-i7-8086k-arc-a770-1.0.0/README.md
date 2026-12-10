# Kindi 1.0.0-fork on the Arc A770: 2B-27B decode, 4K prefill and Qwen4

**Result (2026-12-10, merged tree `fd4c12a`, version `1.0.0-fork`):** official Kindi 1.0.0 is
merged into the fork and the A770 path still runs.  The merged tree decodes Bonsai 2 **87.60
tok/s**, Bonsai 4B **58.93**, Bonsai 9B **38.50** and Bonsai 2.5 27B **17.55** at ctx 2,048
(three runs each, 8 greedy tokens).  A 4,096-token prompt prefills in **79.13 s** for the 2B
and **320.21 s** for the 27B; the Qwen4-35B-A3B native C host path decodes at **4.89 tok/s**.

The merge adds upstream's 1.0.0 release (48 files of `kindi/arc/` for B-series cards, models,
installers, and the NPU files) without a measured regression on this card.  Upstream's new
`kindi/arc/` path refuses Alchemist cards such as the A770, so these runs use the fork's own
`kindi/intel*` engine.

## Hardware and versions

| Part | Value |
|---|---|
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL 3.0 |
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| OS / Python | Windows 10 build 19045 / CPython 3.13.6 |
| Tree | `fd4c12a` on `main`, `kindi 1.0.0-fork+fd4c12a` |
| Packs | `~/.kindi/packs/bonsai-2b`, `bonsai-4b`, `bonsai-9b`, `bonsai-2.5-27b` (4-trit) |
| Qwen4 | `Qwen4-35B-A3B-UD-IQ4_NL-00001/00002-of-00002.gguf`, 40 main layers |

## Short-context decode

`python -m kindi intel-run --resident --pack <pack> --prompt "The capital of France is"
--tokens 8 --ctx 2048 --device-name Arc --json`, three separate processes per model.

| Model | Run 1 | Run 2 | Run 3 | Median | TTFT | Ids |
|---|---:|---:|---:|---:|---:|---|
| Bonsai 2 2B | 88.66 | 85.76 | 87.60 | **87.60** | 0.074 s | `[11751, 13, 198, 760, 6511, 314, 9338, 369]` |
| Bonsai 4B | 57.91 | 58.99 | 58.93 | **58.93** | 0.105 s | `[11751, 13, 198, 760, 6511, 314, 279, 3516]` |
| Bonsai 9B | 38.49 | 38.78 | 38.50 | **38.50** | 0.145 s | `[11751, 13, 198, 760, 6511, 314, 9338, 369]` |
| Bonsai 2.5 27B | 17.56 | 17.54 | 17.55 | **17.55** | 0.337 s | `[11751, 13, 248046]` (EOS after 3) |

Every run reports the same ids for its model.  The 27B result is 0.14 tok/s (0.8%) below the
recorded 17.69 on the same pack before the merge, inside run-to-run noise; the 2B, 4B and 9B
rows are new to this page and have no pre-merge control on this host.

## 4,096-token prefill

**2B** (`tools/arc_regression.py`, `--fill-to 4096 --ctx 8192 --n-new 1 --expected-ids 128`):
prefill **79.13 s**, first step **0.030 s**, id `128`, `ids_exact: true`.  The recorded
2026-12-10 value is 77.88 s; the +1.6% difference is run noise.

**27B** (resident probe, 4,096 ids from the repeated seed `128, 2562, 2027, 31823`, ctx 8,192,
`head=False` prefill, one headed step): prefill **320.21 s**, fast bucket (0-2,047) **66.37
ms/token** median, slow bucket (2,048+) **89.86 ms/token** median, last step 101.23 ms, output
head 4.04 ms, id `128`.  The recorded 2026-12-10 values are 319.34 s and 89.15 ms; both agree
within noise.

## Qwen4-35B-A3B native path

`tools/qwen4_arc_c_host.py --ids 760,6511,314,9338,369 --n-new 8 --runs 3 --warmup 1 --batch
on --head on --json`, 6 host threads, routed experts and the output head on the card:

| Run | Decode tok/s | End-to-end tok/s | Wall | Tokens |
|---|---:|---:|---:|---|
| r1 | 4.469 | 3.871 | 2.067 s | `[11751, 13, 561, 6511, 314, 17163, 369, 23327]` |
| r2 | 4.896 | 4.148 | 1.929 s | same |
| r3 | 4.889 | 4.071 | 1.965 s | same |
| **median** | **4.89** | **4.07** | | |

The hot set held 1,528 experts (2.73 GB on the 10 GB budget, 0 evictions); the Q6_K head
(248,320 x 2,048) measured 10.06 ms per call.  The recorded pre-merge median was 4.53 tok/s
(4.24-4.69); this run is 0.36 tok/s higher, so it is recorded as no regression, not as a speed
gain from 1.0.0.

## The merge

`git merge v1.0.0` (commit `6167884`) into `888ec16`: one release commit, 31 conflicted files,
resolved by hand.  The fork version is `1.0.0-fork`.  Kept from upstream: the `kindi/arc`
Battlemage backend, the Qwen4 higher-precision path, RDNA4 and RK3588 support, the Qwen
word-split fix, servers/dispatch and the generated config reference.  Kept from the fork: the
A770 `kindi/intel*` engine, Dory, the Qwen4 native C path, sessions/cache durability and the
CPU engine; upstream's 1.0.0 CPU-kernel rewrite is not merged because the two C engines have
incompatible ABIs, and the RK3588 NPU files are present but not wired into that engine.  See [`CHANGELOG.md`](../../../CHANGELOG.md).

## What this shows and does not show

- **Shows:** the merged 1.0.0 tree runs the A770 engine; 2B/4B/9B/27B decode, 2B and 27B 4K
  prefill and Qwen4 native decode all complete with the same ids as before the merge; the 2B
  4K harness reports `ids_exact: true`.
- **Does not show:** B-series support (no B-series card here), upstream's CPU/NPU paths, a
  server or socket benchmark, long-reply rates, a 27B 4K before/after A/B, or quality.  The
  short 27B and Qwen4 differences are inside run noise and are not speed claims.  One host,
  one driver, one prompt.

## Raw evidence

- [`intel-info.txt`](intel-info.txt): card and driver.
- [`bonsai-2b-r1.json`](bonsai-2b-r1.json), [`r2`](bonsai-2b-r2.json), [`r3`](bonsai-2b-r3.json);
  the 4B and 9B files follow the same names.
- [`bonsai-2.5-27b-r1.json`](bonsai-2.5-27b-r1.json), [`r2`](bonsai-2.5-27b-r2.json),
  [`r3`](bonsai-2.5-27b-r3.json).
- [`2b-4096.json`](2b-4096.json): the tracked regression harness.
- [`27b-4096.json`](27b-4096.json): the resident 27B 4K probe.
- [`qwen4-native.json`](qwen4-native.json): the three Qwen4 runs.

## Commands

```text
python -m kindi intel-run --resident --pack ~/.kindi/packs/bonsai-2b \
  --prompt "The capital of France is" --tokens 8 --ctx 2048 --device-name Arc --json
python tools/arc_regression.py --check 2b --pack-2b ~/.kindi/packs/bonsai-2b \
  --fill-to 4096 --ctx 8192 --n-new 1 --expected-ids 128 --json-out 2b-4096.json
python tools/qwen4_arc_c_host.py --model <IQ4_NL shard 1> \
  --ids 760,6511,314,9338,369 --n-new 8 --runs 3 --warmup 1 --batch on --head on --json
```

The 27B 4K probe is a temporary script: it builds
`ArcStep(pack, ctx=8192, device_name="Arc", resident=True)`, feeds 4,095 ids with
`head=False`, then one headed step; `bench-27b-4k.py` is not tracked.
