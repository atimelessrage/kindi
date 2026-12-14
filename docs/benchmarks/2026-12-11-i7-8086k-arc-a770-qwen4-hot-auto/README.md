# Qwen4 hot set on the Arc A770: 13 GiB explicit budget, 4.45x fewer expert misses

**Result (2026-12-11):** the Qwen4 routed-expert hot set sizes itself from the device.  The
recorded point uses **13 GiB** of experts instead of 10 GiB.  On the same 2,048-token prompt it
records **10,435 misses and 31,305 uploads** instead of **46,476 and 139,428** (4.45x fewer),
and it returns the same eight ids `[561, 6511, 314, 9338, 369, 11751, 13, 271]`.

**S2 update (same day):** the automatic budget now keeps a quarter of the device free, clamped
to 2-4 GiB, so the A770 auto value is **11.7 GiB**, not 13 GiB.  The 13 GiB rows below are the
measured cache point (the old auto rule or an explicit `--hot-gb 13`).  A failed upload now
halves the budget and retries before it streams.

In one session the paired prompt times are **510.89 s at 10 GiB and 288.97 s at 13 GiB
(1.77x)**, with decode 1.85 -> 2.15 tok/s.  A repeat auto run is 489.60 s: the host time
varies, while the cache counters are identical in every 13 GiB run.  The stable change is the
expert traffic, not one clock reading.

## Change

`ArcExperts(hot_gb=None)` reads the device's total memory from the kernel's device report and
sets the expert budget below it.  The original rule kept two GiB (13 GiB on the A770); after
the S2 fix it keeps a quarter of the device, clamped to 2-4 GiB, capped at 13 GiB.  On the A770,
whose device report says 15,932 MiB, that is **11.7 GiB**.  Before device sizing, a missing
value meant a fixed 10 GiB.  An explicit `--hot-gb` or `KINDI_QWEN4_HOT_GB` still wins.  The
13 GiB cap is the measured A770 limit, so a larger card still selects 13 GiB until it has its
own measurement; the total and the cap are separate limits.  `Q5KMatVec` keeps the device
report as `info`, and both Qwen4 tools pass `None` so the class makes the choice.

A backend that reports free memory can pass `free_mem_mib`; `auto_hot_gb` then uses it (Intel's
OpenCL driver reports only total memory, so the reserve is the estimate there).  If another
allocation fills the reserve, `forward` drops the hot set, halves the budget and retries; a
second failure streams one expert at a time instead of failing every request.

The 13 GiB measurement leaves 2 GiB for the context, kernels and display; the new 11.7 GiB auto
leaves 3.9 GiB.  The cache still evicts the least-recently-used whole expert and keeps the same
math and output.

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

Auto today (11.7 GiB after the S2 reserve fix):

```bash
IDS=$(cat docs/benchmarks/2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/prompt-2k.ids)
python tools/qwen4_arc_c_host.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --ids "$IDS" --n-new 8 --runs 1 --warmup 0 --json
```

The 13 GiB rows use the old auto rule (runs 1-2) or `--hot-gb 13` (the earlier run).  The 10 GiB
control adds `--hot-gb 10`.

## Results

| Run | Prompt s | Prompt tok/s | Decode tok/s | Misses |
|---|---:|---:|---:|---:|
| 10 GiB control, this session | 510.89 | 4.01 | 1.85 | 46,476 |
| 13 GiB (old auto), run 1 | **288.97** | **7.09** | **2.15** | **10,435** |
| 13 GiB (old auto), run 2 | 489.60 | 4.18 | 2.22 | 10,435 |
| 13 GiB explicit, earlier session | 200.88 | 10.20 | 2.64 | 10,435 |
| 10 GiB, prior page, earlier session | 415.42 | 4.93 | 1.06 | 46,476 |

Every run is one fresh process, one measured pass, no separate warm-up.  The 13 GiB runs share
the same counters (`experts 7,830`, `hits 42,906`, `misses 10,435`, `evictions 2,605`,
`uploads 31,305`), so their arithmetic is identical.  The table keeps all points instead of
dropping the slow repeat: the prompt time depends on the host and GPU state in that session.

## Auto 11.7 GiB check (5 ids)

After the S2 reserve fix, the same short prompt with the default budget logs `hot set 11.7 GiB
(auto, device 15.6 GiB)`.  It loads in 6.4 s, prompts in 34.3 s, generates `[11751, 13]` =
` Paris.`, and reports 1,093 experts / 1,953,234,944 bytes (1.82 GiB) resident, 0 evictions and
0 OOM fallbacks
([`auto-11.7-5id.json`](auto-11.7-5id.json), [`auto-11.7-5id.txt`](auto-11.7-5id.txt)).  This
is a short-path check of the new default, not a 2K rate and not a comparison with the 91.2 s
5-id row on the 2026-12-05 page (the host state differs).  Command:

```bash
KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_reference.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --prompt "The capital of France is" --n-new 2 --json
```

## What this shows and does not show

- **Shows:** on the A770, a 13 GiB device budget cuts the 2K prompt's expert misses and
  uploads by 4.45x; the paired same-session prompt is 1.77x faster, and the reply ids do not
  change.  The explicit 13 GiB run shows the same cache counters.
- **Does not show:** a 2K run at the new 11.7 GiB auto value (it was not re-measured), a stable
  multi-run median (the repeat spread is 289-490 s), a 4K or 8K prompt, a 5-id prompt, a server
  or serving rate, or the exact time on a different Windows session.  The automatic size is
  arithmetic from the device report; only the A770 was run.  A smaller card is expected to
  take a smaller set, but it was not measured here.  The allocation fallback is covered by
  unit tests only; no run forced another process onto the card.
- The native Qwen4 path is a reference, not a serving engine.

## Raw evidence

- [`auto-2k.json`](auto-2k.json), [`auto-2k.txt`](auto-2k.txt): auto run 1.
- [`auto-2k-run2.json`](auto-2k-run2.json), [`auto-2k-run2.txt`](auto-2k-run2.txt): auto run 2.
- [`auto-10gib-control.json`](auto-10gib-control.json),
  [`auto-10gib-control.txt`](auto-10gib-control.txt): the 10 GiB control.
- [`explicit-13gib.json`](explicit-13gib.json), [`explicit-13gib.txt`](explicit-13gib.txt):
  the earlier `--hot-gb 13` run.
- [`summary.json`](summary.json): the rounded values above and the reply ids.
- [`auto-11.7-5id.json`](auto-11.7-5id.json), [`auto-11.7-5id.txt`](auto-11.7-5id.txt): the
  default-budget check after the S2 fix.
- The prompt files are in
  [`../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/`](../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/).
