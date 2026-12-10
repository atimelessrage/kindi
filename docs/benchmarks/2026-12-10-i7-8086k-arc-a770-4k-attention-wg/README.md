# Bonsai 2 2B on the Arc A770: 4K prefill 3,189 -> 77.88 s

**Result (2026-12-10):** the 4,096-token prefill on the Arc A770 falls from the recorded
**3,189.34 s** to **77.88 s (40.95x)** at ctx 8,192, and the first decode step from **2.01 s**
to **0.030 s**.  The generated id is `128`, the same as the recorded run, and the tracked
regression harness reports **`2b PASS ids=[128]`**
([`regression-2b-4096.json`](regression-2b-4096.json)).

The cause was the device-attention cap, not the model.  `attn_decode_wg` keeps its score and
weight rows in local memory and was capped at 2,048 keys; past that the resident path fell
back to `attn_decode`, which launches **one work-item per head** and scans the whole cache
three times.  On this 8-head 2B pack only 8 lanes worked.  The cap is now **4,096** (two
4-byte rows x 4,096 keys = 32 KiB, half a 64 KiB Xe core), and the arithmetic is unchanged.

## Hardware and model

| Part | Value |
|---|---|
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175` |
| CPU / RAM | Intel Core i7-8086K / 32 GB |
| Pack | `~/.kindi/packs/bonsai-2b` (Bonsai 2 2B, 24 layers, 8 heads, 2 K/V heads, head_dim 256) |
| Context | 8,192; prompt 4,096 tokens from the repeated 4-id seed `128, 2562, 2027, 31823` |
| Path | `ArcStep` resident device attention, full logits (argmax off for the A/B) |

## Results

Paired A/B in one process, 2,100 tokens, argmax off so both arms return the row:

| Arm (`ATTN_WG_MAX`) | 0-2,047 ms/token | 2,048+ ms/token | Prefill | Max abs logit diff | Token |
|---|---:|---:|---:|---:|---:|
| 2,048 (old) | 14.560 | **467.002** | 53.822 s | - | 128 |
| **4,096 (new)** | 14.705 | **18.988** | **30.927 s** | **0.0** | 128 |

The 1.0% fast-bucket difference in that table is order drift, not a cost of the larger local
rows: a reverse-order run (new arm first) gives **14.560** ms/token for the 4,096 cap against
**14.537** for the 2,048 cap, with the same 0.0 logit difference
([`ab-2100-reversed.log`](ab-2100-reversed.log)).

The full 4,096-token case, tracked harness (`tools/arc_regression.py`, `--fill-to 4096`,
`--ctx 8192`, `--n-new 1`, `--expected-ids 128`, no CPU oracle):

| Run | Prefill | ms/token | First step | Id |
|---|---:|---:|---:|---:|
| Recorded 2026-12-08 | **3,189.34 s** | 778.6 | 2.01 s | 128 |
| **2026-12-10** | **77.88 s** | **19.0** | **0.030 s** | 128 |

A direct step probe repeats the point at ctx 4,096: 77.70 s, buckets 14.709 /
23.172 ms per token, last id 128 ([`prefill-4096-ctx4096.json`](prefill-4096-ctx4096.json)).
The post-2,048 bucket rises 19.0 -> 23.2 ms between 2,100 and 4,096 keys because each layer
scans 2,048 more keys, as expected.  The 8,192-token case was not re-run: its first 4,096
positions now take the fast kernel and only the positions above 4,096 take the fallback, so
the recorded 7,052.51 s predates this cap and is not a current 8K number.

## The change

- `kindi/intel_step.py`: `ATTN_WG_MAX` 2,048 -> 4,096.  The cap is still a `-D` build option;
  the kernel source keeps no second literal.
- `tests/test_intel_step.py`:
  `test_the_workgroup_attention_covers_a_4096_token_context` pins the cap, the 32 KiB local
  budget and the build option; the boundary test now launches the work-group kernel at
  `ATTN_WG_MAX - 1` and the fallback at `ATTN_WG_MAX`.  **82 passed / 9 skipped**.
- Contract `docs/development/requirements/REQ-0037.md`.

## What this does and does not show

- **Does:** the 2B resident Arc path prefills 4,096 tokens in 77.88 s at ctx 8,192 with the
  recorded id; the work-group kernel is bit-identical to the fallback at 2,100 keys (0.0
  max logit difference, same argmax); the paired 2,100-token prefill is 53.82 -> 30.93 s.
- **Does not:** measure the 27B pack or a 2B 8K run; an 8K context still falls back above 4,096
  keys (tiled kernel next).
  It is one repeated-seed prompt, not a quality or server claim.  The prefill figure comes
  from the harness on this host; no socket or HTTP timing was taken.

## Raw evidence

- [`ab-2100.log`](ab-2100.log), [`ab-2100-reversed.log`](ab-2100-reversed.log): the paired
  A/B in both orders, with the logits comparison.
- [`cap2048-2100.json`](cap2048-2100.json), [`cap4096-2100.json`](cap4096-2100.json): the
  separate 2,100-token runs with argmax on.
- [`prefill-4096-ctx4096.json`](prefill-4096-ctx4096.json),
  [`prefill-4096-ctx8192.json`](prefill-4096-ctx8192.json): direct-step 4,096-token probes.
- [`regression-2b-4096.json`](regression-2b-4096.json), [`regression-2b-4096.log`](regression-2b-4096.log):
  the tracked harness run (`2b PASS ids=[128]`, prefill 77.882 s).

## Command

```bash
python tools/arc_regression.py --check 2b \
  --pack-2b "$HOME/.kindi/packs/bonsai-2b" \
  --fill-to 4096 --ctx 8192 --n-new 1 --expected-ids 128
# 2b PASS ids=[128]
```
