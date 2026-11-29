# Dory reference vs the four tracked k=1 goldens (2026-11-29)

Status: **measured, gate open.** The reference forward's first token differs from the pinned
binary on every tracked prompt at k=1, so it is not exact - and the divergence is not a decode
artifact or a loop-count effect.

## Run

```bash
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1
```

`--goldens` (new) reads each run's `prompt_ids` and `generated_ids` from the tracked goldens,
re-runs the prompt ids through the same streaming forward, and stops each prompt at its first
differing token. Greedy is `argmax` of the last position; the tokenizer (`gpt2` from the file's
own vocabulary) only renders the ids. Model load 14.4 s (page cache warm); one forward per
prompt.

## Result: 0/4 prompts, mismatch at token 0

| prompt | reference token | ours | ours' top-5 |
|---|---|---|---|
| The capital of France is | 6993 `' Paris'` | 1395 `' is'` | 1395, 1278, 8689, 5498, 1317 |
| Once upon a time, there was a | 3709 `' small'` | 1261 `' a'` | 1261, 1486, 1285, 2142, 1395 |
| def fibonacci(n): | 1693 `' if'` | 4244 `'):'` | 4244, 1041, 2798, 108847, 1040 |
| The sky appears blue because | 1307 `' of'` | 3147 `' because'` | 3147, 10991, 10249, 2880, 1046 |

`matched` is 0 reference tokens for every prompt; the goldens are 32 tokens each, but the
comparison stops at the first miss. Forward times 181.9 s (first, cold), 145.7 s, 151.4 s,
151.5 s; peak RSS was measured previously at 4,543 MiB for the same loader.

At k=1 the recurrent blocks are applied once, so the loop schedule and its boundary norms are
not the differentiator here. The first-position logits are already wrong in the same way for
four unrelated prompts, which points at the forward's weight layout or math (L2 eps placement,
RoPE mode, per-channel scales) rather than at the loop count. This does not close D1; it
replaces "finite logits" with a reproducible exactness failure that the next change must move.

Artifact: [`run.txt`](run.txt) (the run's stdout, exit 1 because a mismatch exists).
