# F3: MTP acceptance-vs-position sweep — gated plan (2026-11-26)

The head drafts (8.3% raw, 13.9% K/V-seeded at k=4; the 2B drafter does 30.6% on the same
108 offers — claims `mtp-cpu-20261125`, `mtp-cpu-variants-20261125`) but spec decode runs
0.51x, so nothing is wired until a sweep says which k, if any, pays, and where. This doc
fixes the sweep before any kernel work. Ancestor gate: ROADMAP row 5 (engine-liveness),
which asks for 512/8K/24K and two prompt families with a tok/s prediction inside 10%.

## What the sweep decides, and what it does not

- Decides: the k-policy (k = 1..4) per context and per prompt family, from measured
  acceptance by draft position, plus the per-card k/min-p presets as *predictions*.
- Does not decide: any kernel. Acceptance is scored with the existing exact path
  (`kindi.mtp_cpu.score_drafts`, row-for-row against plain decode), and the tok/s
  prediction is validated against the existing slow `speculative_decode` run.
  A kernel is needed to *pass* the speedup bar, never to *run* this sweep.

## Inputs (all fixed here, nothing invented at run time)

- Pack: the converted `bonsai25-27b` (same conversion the 2026-11-25 runs used).
- Drafter: the blk.64 MTP head, K/V seeded with the verified rows (the 13.9% configuration).
- Tool: `tools/mtp_cpu_probe.py` (`--pack PACK --gguf MMTP.gguf --commands cmds.jsonl --out out.jsonl`),
  extended with per-position tallies (schema below). One loaded engine per context; all
  families and k values run inside it (a 27B load costs ~340-370 s, paid once per ctx).
- Family A (short factual; the tracked verify prompts, so exact inputs are reproducible
  from `kindi/reference-2.5-27b.json`): `The sky is blue because`,
  `The capital of France is`,
  `Water boils at a lower temperature on mountains because`,
  `def add_two_numbers(`.
- Family B (code/echo shapes, where drafting should be strongest):
  `Complete this Python function:\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return`,
  `Complete this Python loop:\nfor i in range(3):\n    print(i)\nprint("done")\nresult =`,
  `Translate to French: The sky is blue.`,
  `Repeat after me: The quick brown fox jumps over the`.
- 16 new tokens per prompt, 6 threads (matches the 7/108 and 33/108 baselines).

## Matrix (mandatory cells)

Contexts 512 and 8192; 24576 attempted, and if the plain CPU engine does not fit it on
this 32 GiB host the run records the largest fitting ctx and why instead of failing.
Families A and B; k in {1, 2, 3, 4}. That is 3 x 2 x 4 = 24 scored settings (fewer if
24K does not fit), each: offered/accepted overall, offered/accepted per draft offset
0..k-1, plain row seconds, verify row seconds.

## Record schema (extends the probe JSONL)

Each `out.jsonl` line keeps the probe's keys (`run`, `model`, `pack`, `drafter`, `tokens`,
`k`, `window`, `ctx`, `threads`, `load_s`, `accepted`, `offered`, `rate`, per-prompt
`runs` with `prompt`/`ids`/`plain_ids`/`scored_ids`) and adds `pos`: an array of k
`{offered, accepted}` pairs by draft offset, plus `plain_row_s` and `verify_row_s`
(medians of the setting's own run). No new tool is needed to write this; the probe
already sees every acceptance event.

## Prediction model and gates

For each (ctx, family, k): expected tokens per verify round E[T] = 1 + a0 + a0*a1 + ...
from the measured per-position rates; predicted tok/s = E[T] / verify_row_s, with the
draft cost inside verify_row_s as measured. Two gates, in order:

1. **Fidelity gate (this sweep passes it):** the prediction lands within 10% of the
   measured `speculative_decode` tok/s at every mandatory cell. A miss means the model
   is wrong, not the kernel.
2. **Speedup bar (a kernel passes it, later):** k=2 acceptance >= 25% with predicted
   spec decode >= 1.1x plain. Below that, F4 wiring stays parked. **Measured 2026-11-26: 6.9% /
   8.6%, so the bar is missed and F4 stays parked.**

## Artifact and future claim

`docs/benchmarks/<date>-i7-8086k-mtp-acceptance-sweep/` with `cmds.jsonl`, `out.jsonl`
(schema above) and a README naming the max ctx actually run. The claim follows the run
(`docs/claims/mtp-acceptance-sweep-<date>.json`, per-setting acceptance + the k=2 bar);
no claim is recorded from this plan alone.

**The run exists (2026-11-26):** `docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep/` holds
the four `cmds*.jsonl` setting files, `out-512/8192/24576.jsonl`, the logs and `assemble.py`, which
rebuilds `record.json` (per-setting acceptance, `pos` by draft offset, row seconds). The claim is
`mtp-acceptance-sweep-20261126`. Gate 2 is **missed**: k=2 acceptance is 6.9% (family A) and 8.6%
(B) against the 25% bar, and the whole rate sits at depth 1 - see the page's Result section for the
per-offset table. F4 wiring stays parked.

## Open on purpose

- min-p stays at the head default; it becomes a sweep dimension only if k alone shows
  a win (the borrowed NVIDIA/M4 presets stay borrowed until then).
- The 2B drafter is not re-run here; its 33/108 stands as the control from the
  2026-11-25 page.
