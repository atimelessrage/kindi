# Qwen4-35B-A3B on the Arc A770: native Kindi reference at 1.21 tok/s warm decode

**Result (2026-12-10):** Kindi's native Qwen4 path measured **1.21 tok/s median warm
decode** on the Intel Arc A770 (0.824 s/token; five runs; range **1.20-1.31 tok/s**). The
same path measured **0.502 tok/s cold decode** after a **41.16 s** first-token wait in a
fresh process. End-to-end over 8 tokens was **1.06 tok/s** warm and **0.145 tok/s** cold.

All runs produced the same 8 greedy ids: `[11751, 13, 561, 6511, 314, 9564, 369, 19241]`
= `" Paris. The capital of Germany is Berlin"`. This is one prompt and a plausibility check,
not a quality gate.

This is the **native Kindi Arc reference**, not a serving engine. The routed experts run on
the A770; dense matrices, attention, the shared expert and the PLE table stay on the host.
There is no Qwen4 server, prompt cache, batched prefill or support claim. The separate
llama.cpp Vulkan path reaches **50.34 tok/s**, but it is external and is not measured here.

## Hardware and model

| Part | Value |
|---|---|
| CPU | Intel Core i7-8086K (6 cores / 12 threads) |
| Host RAM | 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`; 15,932 MiB reported |
| Runtime | Windows, Python 3.13.6, NumPy 2.5.1, `torch 2.15.0+cpu` |
| Model | `~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2 |
| Model size | 30.83 GiB; 40 main layers plus the unused `blk.40` MTP block |
| Expert hot set | 10.00 GiB budget; 2.53 GiB resident after the cold run |
| Context | 8 generated tokens from a 5-id prompt; no server context |

The support check reports 17.00 GiB of routed experts and 10.73 GiB of PLE weights. The
card holds only the expert hot set. See [`intel-support.json`](intel-support.json).

## Commands

Cold reference run, fresh process:

```bash
KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_reference.py \
  --model "~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --hot-gb 10 \
  --ids 760,6511,314,9338,369 --n-new 8 --json
```

Warm runs, one model load, an 8-token warm-up, then five current-path rows and five
same-tree `clFinish` control rows:

```bash
KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_finish_ab.py \
  --model "~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --ids 760,6511,314,9338,369 --n-new 8 --hot-gb 10 \
  --warmup 8 --runs 5
```

The A/B harness alternates the current arm and a legacy arm that adds an extra
`clFinish`. Only the **current** rows are used for the headline; the legacy rows are in
[`warm-stable.jsonl`](warm-stable.jsonl). The first warm session was run the same way with
three runs and is kept in [`warm-initial.jsonl`](warm-initial.jsonl) because it was slower.

## Results

`decode tok/s` counts the **seven post-first-token intervals** and excludes the prompt.
`end-to-end tok/s` includes the prompt and all eight tokens.

| Run | Prompt | Decode time | Decode tok/s | End-to-end tok/s |
|---|---:|---:|---:|---:|
| Cold, fresh process | 41.156 s | 13.958 s | **0.502** | **0.145** |
| Warm, stable median (5 runs) | 1.764 s | 5.789 s | **1.209** | **1.058** |
| Warm, initial session (3 runs) | 1.956 s | 6.927 s | 1.011 | 0.887 |

The prompt and decode columns are separate medians. The end-to-end column is the median
of each run's `8 / (prompt + decode)` value, so the columns do not always divide exactly.

- The cold run loaded the model in 7.01 s and selected 1,519 experts, 2.71 GB (2.53 GiB), with
  4,557 uploads and 0 evictions.
- The stable warm rows used 0.761-0.830 s median per token. The five decode rates were
  1.196, 1.220, 1.209, 1.209 and 1.309 tok/s; the median was **1.209**.
- The first session's three decode rates were 0.959, 1.011 and 1.175 tok/s. The cause of
  the difference from the later session was not isolated.
- The 2026-12-07 page recorded 0.732 s/token (**1.37 tok/s**) warm. Today's stable median
  is 0.824 s/token, about 13% slower. No thermal or clock trace was recorded, so this page
  does not claim a regression or merge the two results.

The prompt time is not a clean prefill claim: it includes the first generated token and,
when cold, uploading experts. The host dense/attention/shared/PLE work is the dominant
cost. This is why the native path is far below the external Vulkan result.

## Tests

Focused native Qwen4 and Arc tests:

```bash
KINDI_QWEN4_TEST_FILE="~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
KINDI_QWEN4_ARC_DEVICE=Arc \
python -m pytest tests/test_qwen4exp_arc.py tests/test_qwen4exp_layers.py \
  tests/test_qwen4exp_cli.py tests/test_intel_q4k.py tests/test_intel_iq4xs.py \
  tests/test_intel_q5k.py tests/test_intel_q6k.py -rs -q
```

Result: **64 passed in 20.04 s**. The support row is separate:
`python -m pytest tests/test_intel_support.py -k qwen4 -rs -q` gave **4 passed, 21
deselected in 0.95 s**.

Gate nodes named in this run:

- `tests/test_qwen4exp_arc.py::test_routed_experts_match_the_decoded_reference`
- `tests/test_qwen4exp_layers.py::test_the_real_unsloth_header_has_40_main_layers`
- `tests/test_qwen4exp_layers.py::test_the_real_unsloth_reference_sets_L_to_40`
- `tests/test_intel_q5k.py::test_device_gemv_waits_with_the_blocking_read_not_an_extra_finish`
- `tests/test_qwen4exp_cli.py::test_json_mode_writes_only_json_to_stdout_and_the_log_to_stderr`

These nodes pin the decoded expert reference, the real shard's layer count, the
5-trit blocking-read path and CLI JSON shape. The **1.21 tok/s** value is the
benchmark command's result; it is not a pytest assertion or a hardware CI job.


The first combined run gave **63 passed / 1 failed**: the CLI JSON test ran after the
real-file reference test and resolved the real `kindi.qwen4exp_ref` package attribute.
This was a test isolation defect, not an Arc failure. The test now replaces both
`sys.modules["kindi.qwen4exp_ref"]` and `kindi.qwen4exp_ref`; the order-dependent
reproduction and the full suite both pass. The before-fix exit status is in
[`tests-before-fix.exit.txt`](tests-before-fix.exit.txt); the raw before-fix log was local
and is not tracked.

## What this does and does not show

- **Does:** the device kernels pass their decoded-reference checks; the real shard reports
  40 main layers; the 10 GiB Arc expert hot set runs this Qwen4 file; the native path
  produces stable greedy ids at the measured rate.
- **Does not:** prove CPU token equality, a server rate, prompt-cache behavior, long-context
  behavior, quality, or support for Qwen4 on Arc. There is no `kindi serve` route for this
  model.
- **Not the 50 tok/s result.** The IQ1_S Vulkan result is a different engine and a different
  quantization. Do not quote it as this Kindi path.

## Raw evidence

- [`cold.json`](cold.json): full cold reference result and hot-set counters.
- [`warm-stable.jsonl`](warm-stable.jsonl): five current and five legacy warm rows.
- [`warm-initial.jsonl`](warm-initial.jsonl): the earlier three-run session.
- [`summary.json`](summary.json): derived cold/warm medians and ranges.
- [`tests.txt`](tests.txt): 64-pass focused log.
- [`support-tests.txt`](support-tests.txt): 4-pass support log.
- [`tests-before-fix.exit.txt`](tests-before-fix.exit.txt): exit status of the one order-dependent failure.
- [`intel-support.json`](intel-support.json): metadata-only device and fit report.

No source or model file changed on the card. This page and the test-isolation fix are
uncommitted.
