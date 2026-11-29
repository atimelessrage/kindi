# Arc A770: the decode step takes the GEMV's phase split — 27B 579.90 -> 233.70 ms/step

Host: i7-8086K, Windows 10, 12 cores, Python 3.13. Card: Intel(R) Arc(TM) A770 Graphics, 15932 MiB,
driver 32.0.101.9175, OpenCL C 1.2 (`kindi intel-info`). Date: 2026-11-29. Branch
`merge/upstream-0.8.0`.

Commands (run from the repository root, packs converted earlier):

```sh
python -m kindi intel-ternary --device-name Arc --rows 4096 --cols 5120 --parts 1  --repeats 5
python -m kindi intel-ternary --device-name Arc --rows 4096 --cols 5120 --parts 40 --repeats 5
python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2-2b          --device-name Arc \
    --prompt "The capital of France is" --tokens 8
python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b      --device-name Arc \
    --prompt "The capital of France is" --tokens 8
python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2.5-27b     --device-name Arc --steps 3
```

## What was wrong

`ArcStep` launched every ternary GEMV through `pack_gemv4` with **`parts = 1`**: one work-item per
four rows, each item walking all 40 phases of a 32-slot stride itself. That is the 2026-11-26 shape,
chosen when the phase split needed a second reduce launch. On the A770 the phase split is worth
4.9x on the same kernel and shape, so the step was streaming the pack at a fifth of its own
benchmark rate, and the whole 27B token (6.8 GB of codes) took 579.90 ms.

| `intel-ternary` 4096 x 5120 | launches | ms | mismatches |
|---|---:|---:|---:|
| `--parts 1` | 5 | 2.307 | 0 |
| `--parts 40` | 5 | 0.475 | 0 |

Both logged: `ternary-parts1.txt`, `ternary-parts40.txt` (0 mismatches, 90.884 vs 441.413 GFLOP/s).

## What changed

`kindi/intel_step.py` now queues every GEMV through one helper, `ArcStep._gemv_queue`:

- `parts = max(1, min(64, cols // 128))` — one work-group per 128-weight phase, the shape every
  other probe already used (`intel-pack`, `intel-ternary`);
- the GEMV writes `rows * parts` partials into one device buffer sized for the pack's largest
  `rows * parts` pair (the 27B head: 248320 x 40 = 39.7 MB), and `pack_gemv_reduce` sums the parts
  in part order into the caller's buffer — one extra launch per matrix, no host read;
- at `parts == 1` (a 128-column tensor) the GEMV writes the output row directly and the reduce is
  skipped, exactly as before.

The row sum order changes from phase-major to part-major, which is why the token-exact comparison
is the gate below rather than a bit-for-bit claim.

## Results

| pack | before | after | speedup | gate |
|---|---:|---:|---:|---|
| Bonsai 2.5 27B `intel-run`, 8 tokens greedy | 579.90 ms/step | 233.70 ms/step | **2.48x** | same tokens, ` Paris.<|im_end|>` |
| Bonsai 2.5 27B `intel-step`, teacher-forced vs `cpu.Engine` | 869.65 ms/step (2026-11-27 page) | **239.86 ms/step** | 3.6x | **3/3 tokens exact** |
| Bonsai 2 2B `intel-run`, 8 tokens greedy | 118.04 ms/step | 62.97 ms/step | 1.87x | same tokens |
| Bonsai 2 2B `intel-step`, teacher-forced vs `cpu.Engine` | 118.79 ms/step | **68.22 ms/step** | 1.74x | **4/4 tokens exact** |

The teacher-forced runs print `max|dlogit| nan` because the default argmax path never returns the
logits row (documented in `kindi/intel_step.py:1833`); token identity is the gate there.

Enqueues per step went **588 -> 739** on the 2B and **1558 -> 1959** on the 27B (the extra reduce per
matrix) and the step still got faster, because each GEMV now streams its rows instead of walking
them one work-item at a time.

## Where the 27B step stands now

Phase profile of one 27B token after the change (host-side timers around each phase, 3 steps):

| phase | before | after |
|---|---:|---:|
| `_gemv_multi` + `_gemv_launch` (the ternary stream) | 113.0 ms | 41.6 ms |
| `_gdn` (48 layers) | 224.1 ms | 134.4 ms |
| `_ffn` (64 layers) | 274.3 ms | 74.4 ms |
| `_attn` (16 layers) | 84.7 ms | 46.4 ms |
| `_norm_fold` (129 calls) | 59.1 ms | 58.5 ms |
| blocking reads (192) | 444.4 ms | 102.8 ms |

The ternary stream is now **41.6 ms against the 49.88 ms weight-streaming floor** this card measured
on the same bytes ([pack page](../2026-11-25-i7-8086k-arc-a770-pack/README.md)), so the GEMV is no
longer the wall. What is left is launch count: 1959 enqueues/step at ~0.1 ms of host cost each is
~200 ms, and the small per-layer kernels (`_norm_fold` is 129 calls at 0.45 ms, `_gdn_delta` 61.5 ms
across 48 layers, `_attn` 46.4 ms across 16) are the next lever. Cutting the launch count needs the
persistent work-list GEMV (`pack_gemv_persist`) plus one reduce across a group, or the Phase B move
of conv/delta/attention's host half onto the device; neither is in this change.

## What this is not

- **Not a support claim.** Windows and OpenCL C only, no `libksycl.so`, no `KINDI_DEVICE=intel`, no
  `kindi serve` or `kindi verify` on the card; M2 stays partial and M3 unstarted.
- **Not MTP.** These runs are plain greedy decode; the MTP arms are unchanged (q40 45/45, i8 16/45).
- **Not Inkling.** No Inkling 2 Mini path runs on this card at all (CUDA-only kernels, 16.6 GB
  Q4_K_M against 16 GB VRAM).
