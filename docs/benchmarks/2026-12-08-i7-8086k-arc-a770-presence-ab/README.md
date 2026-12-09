# Publisher presence path on the Arc A770: served A/B (2026-12-08)

This page measures the **served** publisher-profile presence path on the Arc A770 with the
same prompt and seed at `presence_penalty=1.5` (the publisher value) and `0.0`. It also
runs the pre-fix full-row presence path as an `old` arm, because the useful question is
not only "does 1.5 differ from 0" but whether the synthetic candidate-band sampler gain
reaches the served path.

The measured model is the installed base **Bonsai 2.5 27B** pack: `Ternary-Bonsai-2.5-27B`,
`PTQ1_0`, width 5120, 64 layers, source SHA-256
`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`. It is the 4-trit
layout (`trit_pack` absent), not the 5-trit pack.

## Result

Five requests per arm, 128 completion tokens each, prompt cache off, one warm-up request,
balanced arm order, context 2048. TTFT is seconds to first token; decode is the server's
`timing.gen_tok_s`; `sample` is the median time inside `Kindi.sample` per sampled token.

| arm | presence | decode tok/s (range) | TTFT s (range) | sample ms/token | presence path calls |
|---|---:|---:|---:|---:|---:|
| `zero` | 0.0 | **15.51** (15.39-15.61) | 3.239 (3.197-3.253) | **1.374** | 0 |
| `new` | 1.5 | **14.91** (14.55-14.96) | 3.311 (3.220-3.335) | **2.904** | 128/128 |
| `old` | 1.5 | **14.57** (14.38-14.59) | 3.265 (3.212-3.343) | **5.055** | 128/128 |

The `zero` arm passes `presence=None` and takes the plain `_host_topk` path. The two 1.5
arms pass a live `(1.5, seen_mask)` and take 128 presence-path calls; `new` uses the
shipped `_presence_candidates` band, `old` is a local monkeypatch to the pre-`784bf3f`
full-vocabulary `_logits` path. There were 128 `_host_topk` calls in `zero` and zero in
either 1.5 arm.

`new` versus `old` has a median **+0.34 tok/s (+2.33%)**. The five paired differences are
**+0.53, +0.43, +0.07, -0.02, +0.34 tok/s**; the mean is +0.27 and an approximate 95%
t interval is **-0.02 to +0.56**, which includes zero. The +2.33% is therefore a point
estimate, not a resolved decode-rate gain. The paired sampler saving is robust: each
cycle's old-minus-new per-call median is 1.92-2.38 ms.

`new` is still **0.60 tok/s (3.87%) below `zero`** (point estimate), so the presence
penalty is not free: the penalty itself lowers decode from 15.51 to 14.91 tok/s. The
relevant improvement is versus the old implementation at the same penalty, not versus
no penalty.

## Token ids

The generated ids are deterministic for this prompt/seed: all five `zero` runs produced
one sequence, all five `new` runs one sequence, and all five `old` runs one sequence.
`new` and `old` were identical in every run. The first divergence between `zero` and
either 1.5 arm is **index 3, the fourth token**:

```text
zero:    760, 1752, 11690, 430, 264, 14590, 43089, 314, ...
new/old: 760, 1752, 11690, 524, 440,  264,  2708, 8582, ...
```

Both 1.5 arms generated 128 tokens with `finish_reason=length`; the prompt was 42 tokens.
The full 128-id sequences for every run are in `three-arm-5rep.json`.

## Does the synthetic sampler gain reach the served path?

The synthetic measurement (`tools/presence_sampler_bench.py`, 248,320 logits, top-k 20,
presence 1.5, temperature 0.7, 50 runs) is:

| synthetic stage | ms |
|---|---:|
| pre-fix full row (`_logits` + presence + band) | **3.730** |
| candidate band (`_presence_candidates` + presence + band) | **1.423** |

That is **2.62x**, a **2.307 ms/token** saving. Subtract the zero-arm sampler median
(1.374 ms) from each presence arm to get the served path's overhead over no penalty:
`old` 5.055 - 1.374 = **3.681 ms**, `new` 2.904 - 1.374 = **1.530 ms**. The served
path saving is **2.151 ms/token (93.2% of the synthetic 2.307 ms)**; the path-only
overhead ratio is **2.41x**. These are per-call medians; the sum-based totals differ
because of a few outliers.

So the synthetic **absolute sampler-stage saving does reach the served sampler**: most
of the 2.3 ms/token is visible in `Kindi.sample`, and the new ids equal the old ids.
It does **not** become a 2.6x end-to-end or decode gain. The engine still dominates; the
served decode point estimate over the old presence path is **+2.33%**, but its paired
interval includes zero, and the new path remains **3.87% below** the no-penalty arm
(point estimate). This is a sampler improvement, not a resolved model-throughput claim.

## TTFT

The five-repetition medians are 3.239 s (`zero`), 3.311 s (`new`), and 3.265 s (`old`);
the `new - zero` median is +0.072 s, but the per-run ranges overlap and the first-sample
path difference is only milliseconds. **No TTFT effect is resolved by this run.** Do not
read the 72 ms as a regression or as an improvement.

## Prompt dependence

This result is prompt-dependent and should not be generalized to "presence changes the
reply." In the same engine/profile probes, a repeat-the-sentence prompt and a
count-to-100 prompt each generated the **same 96-token ids in both arms** even though
the 1.5 arm made 96 presence-path calls; the word-list prompt diverged first at index
44, and the forest prompt here diverged at index 3. The forest prompt was chosen because
it diverges and runs to the token cap, not because every prompt does.

A 2026-12-09 sweep on ten prompts and three seeds puts the rate at **14/30 pairs
(46.7%)**, with **5/10 prompts** changing at least once. All 21 cap-length pairs changed
14 times, and all 9 early-stop pairs were identical. See [the sweep page](../2026-12-09-i7-8086k-arc-a770-presence-prompts/).

## Method and limits

- `KINDI_DEVICE=intel`, `KINDI_INTEL_SERVER_RESIDENT=1`, `KINDI_PROMPT_CACHE=0`,
  exact head, context 2048, no speculative/MTP/draft path.
- The request sets `model`, `messages`, `max_tokens=128`, `seed=20261208`,
  `presence_penalty`, and `chat_template_kwargs.enable_thinking=false`; it does not set
  the sampling knobs. The publisher profile supplies `temperature=0.7`, `top_p=0.8`,
  `top_k=20`, `min_p=0.0`, `repeat_penalty=1.0`. The actual sampler arguments recorded
  in the JSON are those values. The explicit `max_tokens=128` replaces the profile's
  1024-token budget so the decode window is bounded.
- The route is the real `kindi.server` FastAPI app over `TestClient` (ASGI), not a stub.
  It is **not** a listening uvicorn socket; transport/socket behavior is outside this
  page. The engine is `kindi.intel_engine.ArcEngine` on
  `Intel(R) Arc(TM) A770 Graphics`, 15,932 MiB, driver `32.0.101.9175`, vocabulary
  248,320; `Sampler.gpu == False`, which is why the host presence path is the one being
  measured. The local (untracked) `identity.log` probe came from a 2-token request with `max_tokens=4`; its
  `sampling_defaults.max_tokens` field is that probe's value, not the A/B value. Its
  0.7/0.8/20/0.0 sampler parameters and presence values are the relevant ones.
- The `old` arm is a temporary method swap in the harness. It returns
  `self._logits()`, the behavior of the parent of `784bf3f`; it changes no repository
  code and produces the same 128 ids as `new`.
- One host, one driver, one pack, one prompt, five requests per arm. No long-context,
  multi-user, Linux, 5-trit, or model-support claim. The 30 tok/s usable floor and the
  150 tok/s target are not addressed.

## Reproduce

```text
python tools/presence_arc_ab.py --pack "$HOME/.kindi/packs/bonsai-2.5-27b" \
  --modes zero,new,old --reps 5 \
  --out docs/benchmarks/2026-12-08-i7-8086k-arc-a770-presence-ab/three-arm-5rep.json

python tools/presence_sampler_bench.py --n 248320 --top-k 20 --presence 1.5 \
  --temperature 0.7 --runs 50 \
  --out docs/benchmarks/2026-12-08-i7-8086k-arc-a770-presence-ab/synthetic-sampler.json
```

The harness clears speculative/draft/MTP environment flags, disables prompt caching, and
fails if the id count, path-call count, or `new == old` check does not hold.

## Raw evidence

- `three-arm-5rep.json` - all 15 requests, full ids, presence masks/calls, sampler times,
  sampler arguments, summaries, and the sanity checks.
- `synthetic-sampler.json` - the 50-run synthetic stage result.
- `identity.log` (local probe log, not tracked because it contains machine-specific paths) -
  engine class/device/vocabulary, `Sampler.gpu`, profile values, and the
  actual per-arm sampler arguments.
- `prompt-dependence.json` - the full 96-token ids for the repeat/count/word-list probe;
  repeat and count are identical in both arms, word-list first diverges at index 44, and
  the 1.5 arm made 96 presence-path calls in every prompt.
