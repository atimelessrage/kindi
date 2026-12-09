# QW-4 repeat-window benchmark (2026-12-09)

`tools/repeat_window_bench.py` measures the repeat-penalty window that QW-4 replaced. The old
server path rebuilt it on every decoded token:

```python
recent = set((prompt + gen)[-rlast:] if rlast > 0 else prompt + gen)
```

`kindi.server._RepeatWindow` keeps a deque, a Counter and the token set, and each call handles only
the tokens appended since the last call. The tool runs both arms on the same prompt and reply, and
asserts that they return the same set at every token before it times anything.

This is a microbenchmark on the CPU. It loads no model, opens no server and makes no tok/s claim.
The host was the i7-8086K / Windows 10 test rig, Python 3.13.6. The recorded run was made on an
otherwise idle CPU (the long Arc job had finished); the tool reports medians of seven runs.

## Result

Prompt and reply are token ids. The reply is 256 tokens. `old` is the per-token slice rebuild;
`new` is `_RepeatWindow`.

| prompt | `repeat_last_n` | old ms/token | new ms/token | window speedup | sampler ms/token | estimated total change |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 64 | 0.0064 | 0.0008 | **7.66x** | 5.80 | +0.10% |
| 2,048 | -1 | 0.0698 | 0.0005 | **138.74x** | 5.94 | +1.17% |
| 8,192 | 64 | 0.0236 | 0.0008 | **28.34x** | 5.89 | +0.39% |
| 8,192 | -1 | 0.2081 | 0.0010 | **217.04x** | 5.95 | +3.48% |

The sampler figure is a real `Sampler` call over a synthetic 248,320-entry logits row, with
`repeat_penalty=1.5`, `temperature=0.7`, `top_p=0.9` and `top_k=20`, measured on its own with a
fixed penalty set. The last column adds that measured sampler time to each measured window time.
It is arithmetic on two measurements, not an A/B of a served request, and it is labelled an
estimate in `bench.json`.

## What this shows

- The window stage is genuinely faster at the tested prompt sizes, from **7.66x** on a
  2,048-token prompt with a 64-token window to **217x** on 8,192 tokens with
  `repeat_last_n=-1`. The gain grows with the prompt because the old arm copied the whole prompt
  and reply on every token.
- At a 16-token prompt with a 4-token window the two arms are within 0.1 us: the old slice is
  0.0007 ms/token and the new window 0.0008 (**0.89x**, new marginally slower). Per-update
  overhead dominates when the window is tiny. `bench-small.json` records that case; the fix is
  for real prompt lengths, not for toy prompts.
- The sampler call itself is **5.80-5.95 ms/token** and dominates the synthetic path, so the
  estimated combined change is only **0.10-3.48%**. That is the honest scale of QW-4: it removes a
  real quadratic term, but it does not make the sampler fast.
- A real 2B decode step is far larger than either stage, so this page makes **no server or model
  speedup claim**. It closes the evidence gap in the QW-4 row ("no focused QW-4 benchmark was run")
  and nothing more.

## How to run

```sh
python tools/repeat_window_bench.py \
  --json-out docs/benchmarks/2026-12-09-i7-8086k-cpu-qw4-repeat-window/bench.json
```

`--prompt-len`, `--rlast`, `--reply-len`, `--repeats` and `--inner` change the cases; `--no-sampler`
times the window stage only; `--vocab` changes the synthetic sampler row. The small-size check is
`bench-small.json`: `--prompt-len 16 --rlast 4 --reply-len 256 --repeats 7 --inner 30`.

## Limits

- One host, one Python build, synthetic token ids and a synthetic flat logits row. The sampler row
  is not a model distribution; only its size and the penalty path are realistic.
- The combined percentage is an estimate from two measured stages, not a measured end-to-end A/B.
  It does not include any model step, tokenizer, HTTP or cache work.
- The window timings are batched (30 replies per block, recorded as `inner` in `bench.json`) and
  both arms are median-of-seven, so the ratios are stable across runs; the absolute milliseconds
  are for this host only.
