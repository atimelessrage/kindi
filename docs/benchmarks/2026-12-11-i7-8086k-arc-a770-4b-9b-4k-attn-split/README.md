# 4B and 9B 4K prefill: split-K auto against 0 (K=2 then, K=4 now) (2026-12-11)

The Arc regression now runs the 4B and 9B packs, and this is the first **4K
regression** A/B of split-K on a 16-head pack. When this block ran, `auto` gave
these packs K=2; the sweep after it made K=4 the rule, and the K=4 row is below.
The 2B page measured K=4 (8 heads) at the time; the 2B now takes K=8. The 27B auto run
stays at K=0 (24 heads).
The 2K server A/B already had the same rule: 4B **41.39 -> 34.23 s** and 9B
**60.41 -> 53.24 s** at 2,295 tokens
([`../2026-12-11-i7-8086k-arc-a770-server-ttft/`](../2026-12-11-i7-8086k-arc-a770-server-ttft/README.md)).
One A770, one Windows host.

## Method

`tools/arc_regression.py --check 4b|9b --ctx 8192 --fill-to 4096 --n-new 3`.
The fixed prefix `128, 2562, 2027, 31823` repeats to a 4,096-token prompt; the
harness times 4,095 prefill feeds and uses the last id as the first step. Both
engines receive the same token at every position. The control runs `--attn-split 0` with
the CPU engine as the oracle and saves the golden; the auto arm runs
`--attn-split auto` against that golden, so it does not repeat the CPU prefill.

`--attn-split 0` now writes `KINDI_INTEL_ATTN_SPLIT=0`. The first harness run
showed why: the old code left the value unset, the server default then selected
`auto`, and that "0" control reported `attn_split: 2` (the overwritten report is
not tracked; the summary printed it). The fixed harness shows `attn_split: 0`,
`split calls 0` in every control below.

## 4K prefill

| pack | arm | split K | prefill s (4,095 feeds) | prefill tok/s | first step s | decode, 2 steps s | ids | max dlogit vs CPU | split calls |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 4B | `0` | 0 | 93.54 | 43.8 | 0.393 | 0.0442, 0.0445 | 128, 2562, 2027 | 5.41e-4 | 0 |
| 4B | `auto` | 2 | **69.89** | **58.6** | 0.0247 | 0.0247, 0.0248 | 128, 2562, 2027 | ids only | 32,776 |
| 9B | `0` | 0 | 127.33 | 32.2 | 0.773 | 0.0523, 0.0522 | 128, 222, 529 | 3.73e-4 | 0 |
| 9B | `auto` | 2 | **104.20** | **39.3** | 0.0338 | 0.0337, 0.0335 | 128, 222, 529 | ids only | 32,776 |

K=2 cut 4K prefill **93.54 -> 69.89 s (1.34x, -25.3%)** on the 4B and
**127.33 -> 104.20 s (1.22x, -18.2%)** on the 9B. The CPU oracle took 555.22 s
(4B) and 965.04 s (9B) to read the same prefix; the auto arm reuses its ids
instead of a second CPU run. The control's first step is 0.39/0.77 s against
0.025/0.034 s for auto; the cause is not isolated, so it is not a decode number.
The decode column is two steps after a long prefill, also diagnostic.

### K sweep: K=4 is now the rule

One run per K on the same prefix and golden (4,095 feeds, ctx 8,192, 3 ids) gave
**93.54 / 69.89 / 62.26 / 58.08 / 58.46 s** on the 4B and **127.33 / 104.20 /
96.37 / 92.10 / 92.34 s** on the 9B for K=0/2/3/4/8; every row returned the same
ids. K=4 cuts 4K prefill **1.61x** on the 4B and **1.38x** on the 9B (1.20x and
1.13x better than K=2), and K=8 is within run drift. `_attn_split_auto` now
returns 4 for 16 heads. The full table, the k3/k4/k8 JSONs and the K=4 server
rows are in
[`../2026-12-11-i7-8086k-arc-a770-speed-matrix/`](../2026-12-11-i7-8086k-arc-a770-speed-matrix/README.md).

## Pack checks (CPU oracle)

| pack | prefix | Arc prefill s | CPU prefill s | ids | max dlogit vs CPU |
|---|---:|---:|---:|---|---:|
| 4B | 511 | 6.44 | 49.77 | 128, 2562, 2027 | 5.19e-4 |
| 9B | 511 | 10.69 | 92.89 | 128, 222, 529 | 3.60e-4 |

Both `ids_exact` and `logits_within_tolerance` pass at the 2e-3 gate. This pins
the new `4b`/`9b` profiles before the 4K run.

## Files

- `4b-4k-split0.json`, `4b-4k-auto.json`, `9b-4k-split0.json`, `9b-4k-auto.json`:
  the four 4K reports with timings, ids and split counters.
- `4b-4k-golden.json`, `9b-4k-golden.json`: the CPU-verified ids and ctx that the
  auto arm replays.
- `4b-512-split0.json`, `9b-512-split0.json`: the pack checks.
- `4b-4k-split0.log`, `4b-4k-auto.log`, `9b-4k-split0.log`, `9b-4k-auto.log`.
- `4b-4k-k3/k4/k8.json`, `9b-4k-k3/k4/k8.json` are on the matrix page, not here.
- `run.sh`: reproduces all four 4K runs into `$KINDI_BENCH`.

## Limits

- One run per arm on one A770. The timings are diagnostic; this is not a
  repeated-median speed claim and not a server or TTFT measurement.
- The auto arm checks ids against the control's CPU-verified sequence, not its
  own logits: logit exactness for K=2 at 4K is not measured here (the 2B page has
  the K=4 logit comparison). At 512 the split-0 case is logit-exact; the auto arm
  there was not re-run after the control fix.
- K=2 measured the 16-head 4B/9B; the rule is now K=4. The 27B remains K=0
  under `auto`.
- The harness does not run `packcheck`; the pack identity is the model marker,
  layers and source SHA in each JSON. Both packs are 4-trit.
