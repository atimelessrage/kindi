# Arc A770 dense 27B: 5.59 tok/s server, 16.25 tok/s resident, 5.75 s cold TTFT (2026-12-07)

> **Server default changed on 2026-12-07.** This page's 5.59 tok/s row is the old **host-attention**
> server path, kept here as the control. The server now defaults to the resident layer loop with a
> host K/V mirror and measures **15.68 tok/s** on the same pack/request (5.59 -> 15.68, 2.81x); see
> [the server-resident page](../2026-12-07-i7-8086k-arc-a770-server-resident/README.md).

This page measures the two paths that matter for the external performance review: the **server** path
(default host attention, full logits for sampling) and the **resident** greedy path
(`intel-run --resident`). Both are on the installed Arc A770 and the Bonsai 2.5 27B pack. Ratings are
decode **tokens/s** and **seconds to first token**. No rating on this page is milliseconds per step.

**Model class:** Bonsai 2.5 27B is a **dense** model, not an MoE model. No Arc MoE pack or Arc MoE
path was available on this host, so these numbers do **not** establish the requested MoE threshold.
The 30/150 columns below are context for the stated policy, not an MoE result.

| path | decode tokens/s | TTFT seconds | vs 30 floor (dense context) | vs 150 target (dense context) |
|---|---:|---:|---:|---:|
| server, sampled, cold cache | 6.06 | **5.754** | 4.9x below | 24.8x below |
| server, sampled, warm cache (median of 3) | **5.59** | **1.54** | 5.4x below | 26.8x below |
| resident, greedy | **16.25** | **0.359** | 1.85x below | 9.23x below |

The server is **not usable** by the stated 30 tokens/s floor on this dense model, and neither is the
resident path. The 150 tokens/s target is further away still. This is a measurement of the current
tree, not a projection from a component microbenchmark, and it is not an MoE measurement.

## What was measured

- Host: i7-8086K, 32 GiB RAM, Windows; device: Intel Arc A770 16 GiB; OpenCL 1.2.
- Pack/config: `bonsai-2.5-27b`, 4-trit layout, **dense**. The server uses f16 K/V, host attention
  and full logits for sampling; the resident run uses device attention and the argmax path.
- Server cold run: 30 prompt tokens, 16 completion tokens, empty prompt cache; `timing.ttft_s` was
  **5.754 s**, `gen_tok_s` **6.06**.
- Server warm runs: the same 30-token prompt, 24 completion tokens, 23 prompt tokens reused; streamed
  first content arrived at **1.543–1.593 s** (median **1.54 s**) and decode was **5.565–5.605 tok/s**
  (median **5.59**). The server reports the same quantity as `timing.ttft_s`; the client measured
  first content independently for the stream runs.
- Resident run: three greedy steps after the prompt, **16.25 tok/s** aggregate and **0.359 s**
  TTFT (`ttft_s` from the request start through the first token). The command asked for eight tokens
  but stopped at EOS after three, as expected.

Raw evidence: `server-cold.json`, `server-warm-runs.json`, `resident.json`. The sampler component
record is `sampler-throughput.json`; `sampler_bench.py` reproduces it from the repository root.

## The sampler change

The host sampler now selects the top-k candidates before building the full `arange`, float64 copy and
identity-index vector. At the real 248,320-token vocabulary with `top_k=20`, `top_p=0.8` and
temperature 0.7, two runs of `sampler_bench.py` move the sampler from **365 to 520** and **371 to 579
logits rows/s (1.42–1.56x)**. The draw is unchanged: `tests/test_sampling.py` compares the new path
against the old full-vocabulary path with the same fixed-seed RNG and the same offered distribution,
and keeps the full-row NaN/Inf refusal.

This is a **sampler** rate, not a model rate. At the server's 5.59 tok/s the sampler is a small part of
each token; the component result must not be presented as a model speedup. The fast path applies to
the plain host path (no repeat penalty, presence mask or allowed set); a profile that sets a presence
penalty goes through `_penalized` and does not take it. It is included because it is a real, low-risk
reduction where it applies.

## Why the review's other findings do not close the gap

| finding | measured assessment | disposition |
|---|---|---|
| full-vocabulary host sampler | real full-row copies, but the shipped `top_k=20` already limited the argsort to 20; fixed | implemented |
| forced full-logits readback | 993 KiB/token is required by sampled server requests (top-p/penalties); argmax only helps greedy, and the resident greedy path already uses it | not changed |
| host attention recasts K/V | grows with context, but the 30-token run spends its time in the host-attached layer path; a float32 mirror would trade memory and needs a separate exactness gate | deferred |
| blocking per-layer reads | `_ffn` already groups gate+up and does one read; the resident path removes the host residual entirely and is still 16.25 tok/s | not the remaining wall |
| checkpoint copies | every 256 tokens and at boundaries, not every token; one 150 MB state copy is not 26x | not the wall |
| turn capture | background save; off the decode loop for this run | not the wall |
| relay hops | not used by a direct `/v1/chat/completions` request | out of scope |
| Python FWHT in `_embed` | once per token against the 5.9 GB ternary weight read | negligible here |
| `_sync_recurrent` reads | only when a checkpoint/state view is requested | not per token |
| scalar attention in `kcpu.c` | CPU engine, not the Arc path | out of scope |

The recorded resident profile is the strongest evidence against a host-only fix: its GPU work alone
is **24.0 tok/s** even if the whole host/launch gap vanished (a 5-trit bound, not this 4-trit run),
which is still below 30. At 150 tok/s a
token has only 1/150 s in total, so the GPU work itself would need roughly a **6.2x** reduction before
any host work is counted. That profile is from the **5-trit** capture while this run used the 4-trit
pack; the 4-trit pack moves more weight bytes, so using the faster 5-trit profile as the bound does
not weaken the below-30 conclusion. The review's sampler, readback, attention and read findings are
mostly host-side; even a perfect sum of them cannot supply that.

## Correctness and checks

- `tests/test_sampling.py`: **32 passed**; the new exactness test compares output, candidate ids and
  probabilities with the pre-change full-row path, and the non-finite-tail test still raises
  `EngineFault`.
- Live server request after the change returned normal content; its response and `/metrics` report
  `ttft_s` in seconds (`kindi_last_generation_ttft_seconds`), with decode in tok/s.
- The resident command returned the same three greedy tokens as the earlier recorded run
  (`[11751, 13, 248046]` = ` Paris.<|im_end|>`).

## Commands

```text
python -m kindi intel-run --resident --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --ctx 2048 --device-name Arc --json

KINDI_DEVICE=intel python -m kindi --pack <PACK> --ctx 2048 serve --host 127.0.0.1 --port 8099
```

The server request used `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=0` and streaming
for the TTFT runs. The cold run was one non-streaming request; the warm runs were three streaming
requests.

## What is not claimed

- One A770, one Windows host, one **dense** pack, one short prompt; no long-context server
  measurement and **no Arc MoE measurement**.
- The sampler throughput is a host component measurement, not a model speedup.
- One resident run of three decode steps is reported; the TTFT is one measured value, not a median.
- No support claim and no change to the existing 30/150 target: both remain unmet.
