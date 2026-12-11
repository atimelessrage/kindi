# Qwen4 hot set on the Arc A770: device-sized 13 GiB, 4.45x fewer expert misses

**Result (2026-12-11):** the Qwen4 routed-expert hot set now sizes itself from the device.  On
the 16 GiB Arc A770 it keeps **13 GiB** of experts instead of 10 GiB.  On the same 2,048-token
prompt it records **10,435 misses and 31,305 uploads** instead of **46,476 and 139,428**
(4.45x fewer), and it returns the same eight ids
`[561, 6511, 314, 9338, 369, 11751, 13, 271]`.

In one session the paired prompt times are **510.89 s at 10 GiB and 288.97 s at 13 GiB
(1.77x)**, with decode 1.85 -> 2.15 tok/s.  A repeat auto run is 489.60 s: the host time
varies, while the cache counters are identical in every 13 GiB run.  The stable change is the
expert traffic, not one clock reading.

## Change

`ArcExperts(hot_gb=None)` now reads the device's total memory from the kernel's device report
and sets the expert budget to two GiB below it, capped at 13 GiB.  Before, a missing value
meant a fixed 10 GiB.  An explicit `--hot-gb` or `KINDI_QWEN4_HOT_GB` still wins.  On the A770,
whose device report says 15,932 MiB, the budget is 13 GiB.  `Q5KMatVec` keeps the device report
as `info`, and both Qwen4 tools pass `None` so the class makes the choice.

The 13 GiB set leaves 2 GiB for the context, kernels and display; the run fits.  The cache
still evicts the least-recently-used whole expert and keeps the same math and output.

## Hardware and model

| Part | Value |
|---|---|
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175` |
| Runtime | Windows 10 build 19045, CPython 3.13.6, clang 22 |
| Model | `T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2 |
| Prompt | 2,048 ids from the 2026-12-11 native 2K page |
| Settings | head off, expert batch on, 6 host threads, ctx 2,064 |

## Command

Auto (the default after this change):

```bash
IDS=$(cat docs/benchmarks/2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/prompt-2k.ids)
python tools/qwen4_arc_c_host.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --ids "$IDS" --n-new 8 --runs 1 --warmup 0 --json
```

The 10 GiB control adds `--hot-gb 10`.  The earlier 13 GiB run adds `--hot-gb 13`.

## Results

| Run | Prompt s | Prompt tok/s | Decode tok/s | Misses |
|---|---:|---:|---:|---:|
| 10 GiB control, this session | 510.89 | 4.01 | 1.85 | 46,476 |
| auto 13 GiB, run 1 | **288.97** | **7.09** | **2.15** | **10,435** |
| auto 13 GiB, run 2 | 489.60 | 4.18 | 2.22 | 10,435 |
| 13 GiB explicit, earlier session | 200.88 | 10.20 | 2.64 | 10,435 |
| 10 GiB, prior page, earlier session | 415.42 | 4.93 | 1.06 | 46,476 |

Every run is one fresh process, one measured pass, no separate warm-up.  The 13 GiB runs share
the same counters (`experts 7,830`, `hits 42,906`, `misses 10,435`, `evictions 2,605`,
`uploads 31,305`), so their arithmetic is identical.  The table keeps all points instead of
dropping the slow repeat: the prompt time depends on the host and GPU state in that session.

## What this shows and does not show

- **Shows:** on the A770, the device-sized default selects 13 GiB and cuts the 2K prompt's
  expert misses and uploads by 4.45x; the paired same-session prompt is 1.77x faster, and the
  reply ids do not change.  The explicit 13 GiB run shows the same cache counters.
- **Does not show:** a stable multi-run median (the repeat spread is 289-490 s), a 4K or 8K
  prompt, a 5-id prompt, a server or serving rate, or the exact time on a different Windows
  session.  The automatic size is arithmetic from the device report; only the A770 was run.
  A smaller card is expected to take a smaller set, but it was not measured here.
- The native Qwen4 path is a reference, not a serving engine.

## Raw evidence

- [`auto-2k.json`](auto-2k.json), [`auto-2k.txt`](auto-2k.txt): auto run 1.
- [`auto-2k-run2.json`](auto-2k-run2.json), [`auto-2k-run2.txt`](auto-2k-run2.txt): auto run 2.
- [`auto-10gib-control.json`](auto-10gib-control.json),
  [`auto-10gib-control.txt`](auto-10gib-control.txt): the 10 GiB control.
- [`explicit-13gib.json`](explicit-13gib.json), [`explicit-13gib.txt`](explicit-13gib.txt):
  the earlier `--hot-gb 13` run.
- [`summary.json`](summary.json): the rounded values above and the reply ids.
- The prompt files are in
  [`../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/`](../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/).
