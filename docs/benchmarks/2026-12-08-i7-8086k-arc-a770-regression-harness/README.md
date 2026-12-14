# Deterministic Arc A770 regression harness (2026-12-08)

`tools/arc_regression.py` is one command for the fixed Arc checks that must not drift while the
prefill and long-context work lands. It is a regression gate, not a speed or support claim.

The host is the i7-8086K, 32 GB RAM, Windows, Arc A770 16 GB (driver 32.0.101.9175). Both
Bonsai packs are the measured 4-trit layouts: the 2B is the PTQ1_0 24-layer pack, source SHA-256
`36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`; the 27B is the PTQ1_0
64-layer pack, source SHA-256
`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.

## Cases

| case | prompt | oracle | gate |
|---|---|---|---|
| `2b` | fixed ids `128, 2562, 2027, 31823` | CPU 2B engine, 2 threads | 3 greedy ids equal; full logits within `atol=rtol=2e-3` |
| `27b` | the same fixed ids | CPU 27B engine, 2 threads | 3 greedy ids equal; full logits within `atol=rtol=2e-3` |
| `qwen4` | raw text `The capital of France is` | recorded ids | 2 greedy ids equal to `[11751, 13]` (`" Paris."`) |

For the Bonsai cases both engines receive the same input token at each position, so a mismatch
is pinned to its position instead of cascading through the rest of the reply. The labels are
enforced before the engine opens: `2b` needs the measured 24-layer 2B pack and `27b` the measured
64-layer 27B pack, including each source SHA-256 and the measured 4-trit layout. A swapped or
unmeasured same-shape pack is a setup error (exit 2) instead of a self-consistent wrong-model
pass; a 5-trit 27B is refused even when its source matches. The Qwen4 case is an ids check, not a
token-exact comparison: the native Qwen4 reference has no llama.cpp golden.

## Result (2026-12-08)

One run per Bonsai case:

| case | ids | max absolute logit delta | prefill | first step | decode steps |
|---|---|---:|---:|---:|---:|
| `2b` | `9624, 198, 760` | 4.54e-4 | 0.049 s | 0.015 s | 0.014 / 0.014 s |
| `27b` | `9624, 271, 2` | 1.10e-4 | 0.212 s | 0.066 s | 0.064 / 0.064 s |

The CPU oracle produced the same ids in the same run. `report-2b.json` and `report-27b.json`
hold the full ids, timings, pack identity and device fields. The device reports 15,932 MiB of
global memory, 512 compute units and driver 32.0.101.9175.

The Qwen4 case was **not run on this host**: the 30.8 GiB Unsloth two-part shard is not present.
The fixed prompt and expected ids come from the 2026-12-05 run
([`qwen4`](../2026-12-05-i7-8086k-arc-a770-qwen4/README.md)); the harness's comparison and JSON
parser are covered by a fake-output unit test. The real Qwen4 acceptance in
[`REQ-0035`](../../development/requirements/REQ-0035.md) stays open until the shard is present.

## Prefill and long-context mode

`--prefix-ids` and `--fill-to` build a deterministic prompt of a chosen length by repeating the
seed prefix. `--ctx` selects the context. Without an oracle override, the CPU engine is the
oracle. For a long case, record it once with `--save-golden`, then check the Arc path with
`--golden` and no CPU run.

The 16-token 2B prefill check used the four-id prefix repeated four times. It generated `128`,
with max absolute logit delta 5.46e-4. `report-2b-prefill16.json` is the CPU-oracle run;
`golden-2b-prefill16.json` is the recorded golden; `report-2b-golden16-run.json` is the Arc-only
check. The same flags validate a prefill change at a new length without a new harness.

The 2,048-token 2B case uses ctx 4,096 and the same seed repeated to length. It generated `128`
with max absolute logit delta **6.87e-5**; the CPU-oracle run was 119.65 s and the Arc-only
golden check was 32.38 s. `report-2b-prefill2048.json`, `golden-2b-prefill2048.json` and
`report-2b-golden2048-run.json` record the case. The golden pins the 2B source SHA-256, ctx,
prefix and ids, so a different pack or context cannot load it.

The 8,192-token 2B case uses ctx 16,384 and the same seed repeated to length. It generated `128`
with max absolute logit delta **2.45e-4**. The CPU-oracle run took **7,666.11 s**: the Arc
prefill **7,052.51 s**, the CPU prefill **611.23 s**, and the first Arc decode step 2.24 s.
`report-2b-prefill8192.json` and `golden-2b-prefill8192.json` record the case.

| prompt | Arc prefill | CPU prefill | Arc ms/token | id | max abs dlogit |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 32.64 s | 86.92 s | 15.9 | `128` | 6.87e-5 |
| 4,096 | **3,189.34 s** | 221.78 s | **778.6** | `128` | 1.27e-4 |
| 8,192 | **7,052.51 s** | 611.23 s | **861.0** | `128` | 2.45e-4 |

A 4,096-token point at ctx 8,192 was added to place the curve. It generated `128` with max
absolute logit delta **1.27e-4**, Arc prefill **3,189.34 s**, CPU prefill **221.78 s** and a first
step of 2.01 s; `report-2b-prefill4096.json` records it, with no golden (only the CPU-oracle run
was needed for this point).

**Update (2026-12-10): the cliff was the device-attention cap and 4K is fixed.**  `attn_decode_wg`
was capped at 2,048 keys by its local score/weight rows; past that, attention fell back to one
work-item per head.  Raising the cap to 4,096 takes the 4,096-token prefill from **3,189.34 s to
77.88 s (40.95x)** at the same ctx 8,192 and keeps the id `128`; the harness reports `2b PASS`.
The post-2,048 bucket is **467.0 -> 19.0 ms/token**.  8,192 tokens now keep their first 4,096
positions on the fast kernel and take the fallback only above that; the 8K case was not re-run,
so its recorded 7,052.51 s predates this cap.  Evidence and the paired A/B:
[`2026-12-10-i7-8086k-arc-a770-4k-attention-wg`](../2026-12-10-i7-8086k-arc-a770-4k-attention-wg/README.md).

**The Arc prefill had a cliff between 2K and 4K, not a smooth curve.** Doubling 2,048 -> 4,096
tokens took Arc prefill from 32.64 s to **3,189.34 s (97.7x for 2x tokens)**; doubling again
4,096 -> 8,192 added **2.21x** (to 7,052.51 s). The CPU oracle grew smoothly (**2.55x** then
**2.76x**; 86.92 -> 221.78 -> 611.23 s), so the cost is in the Arc path and it appears when the
prompt/context crosses 2K. The path is not usable at 4K or 8K as it stands; a profile of
`ArcEngine.feed` at 4K is the next step, not another run. The Arc-only golden check was not
repeated at 4K or 8K because it would repeat that prefill; the 8K golden pins the source SHA-256,
ctx, prefix and id.

## Commands

```bash
python tools/arc_regression.py --check 2b \
  --pack-2b "$HOME/.kindi/packs/bonsai-2b" --json-out 2b.json

python tools/arc_regression.py --check 4b \
  --pack-4b "$HOME/.kindi/packs/bonsai-4b" --json-out 4b.json

python tools/arc_regression.py --check 27b \
  --pack-27b "$HOME/.kindi/packs/bonsai-2.5-27b" --json-out 27b.json

python tools/arc_regression.py --check qwen4 \
  --qwen4-model /path/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf

python tools/arc_regression.py --check all \
  --pack-2b "$HOME/.kindi/packs/bonsai-2b" \
  --pack-4b "$HOME/.kindi/packs/bonsai-4b" \
  --pack-9b "$HOME/.kindi/packs/bonsai-9b" \
  --pack-27b "$HOME/.kindi/packs/bonsai-2.5-27b" \
  --qwen4-model /path/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --json-out all.json
```

`all` runs each case in its own process, so the 27B CPU oracle and the 30.8 GiB Qwen4 model do
not share a heap. A missing pack or model is a setup error, not a skipped pass.

## Report and exit codes

The JSON report records `schema`, `measured`, `platform`, the case, `ok`, the oracle, the pack
identity (name, model, source format/SHA, trit layout, size), `ctx`, the prompt and expected/got
ids, the first diff, an ids SHA-256, the max absolute logit delta, timings, the device and the
individual checks. It does not record an absolute model path.

- `0`: every requested case passed.
- `1`: a token mismatch or a failed logits tolerance.
- `2`: a setup error (missing model, missing card, refused pack, failed subprocess or a child that
  writes no report).

## Checks run

- `python -m pytest -q tests/test_arc_regression.py`: **18 passed, 1 skipped** (the hardware test
  skips without a pack).
- `KINDI_ARC_2B_PACK=... python -m pytest -q tests/test_arc_regression.py -k a770`: **1 passed**,
  and the test asserts the 24-layer 2B pack identity.
- The 2B and 27B cases above (the set at this run); the 16-token and 2,048-token prefill and
  golden round-trips. The 4B and 9B cases were added on 2026-12-11.

## Limits

- One host, one driver, one A770, the measured 2B and 4-trit 27B packs. The guard refuses the
  5-trit 27B. The `-mtp` source, other cards and a listening server are not covered.
- The Qwen4 case is an ids check and was not run here. It is not a token-exact or support claim.
- The timings are diagnostic; one run per case is not a speed measurement and no tok/s claim is
  made. The in-process `2b`/`27b` cases have no wall-clock timeout; `--check all` bounds each child
  with `--timeout` (default 1800 s).
- The golden mode compares the Arc path's own greedy sequence with a recorded sequence. The CPU
  mode is teacher-forced along the CPU ids; the report names which oracle ran. The golden pins the
  pack source SHA-256, ctx, prefix and `n_new`.
- The long case is 8,192 tokens at ctx 16,384. It shows the current Arc prefill does not scale
  (216x time for 4x tokens); it is not a 32K or 64K window and not a speed claim.

## 2026-12-11: 4B and 9B cases, and 4K split-K A/B

`tools/arc_regression.py` now has `4b` and `9b` cases next to `2b`/`27b`, each guarded by its
32-layer pack, model marker and source SHA-256. `--check all` runs all five cases. `--attn-split 0`
now writes `KINDI_INTEL_ATTN_SPLIT=0` instead of leaving it unset: since the server default, unset
means `auto`, so the old control silently ran K=2. The 512-token CPU-oracle checks pass on both
packs, and the 4K auto-vs-0 A/B is recorded in
[`../2026-12-11-i7-8086k-arc-a770-4b-9b-4k-attn-split/`](../2026-12-11-i7-8086k-arc-a770-4b-9b-4k-attn-split/README.md).
