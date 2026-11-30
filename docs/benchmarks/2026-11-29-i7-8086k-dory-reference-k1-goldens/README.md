# Dory reference vs the four tracked k=1 goldens (2026-11-29)

Status: **measured, gate open.** The 2026-11-29 run below matched 0 tokens per prompt at token 0. The
2026-11-30 correction of the two provisional math points moves that to **1/4 prompts exact**:
`def fibonacci(n):` matches all 32 reference tokens, and the other three match 5, 4 and 5 tokens before
their first miss. The four-prompt table is the Arc device path; the host path reproduced all four
rows token for token. The gate is not closed.

## 2026-11-30: NeoX RoPE and the reference's L2 composition

The pinned tree resolves both points this page left provisional:

- **RoPE.** `src/llama-model.cpp` maps `LLM_ARCH_DORY` to `LLAMA_ROPE_TYPE_NEOX` ("the pairs of head
  values are offset by n_rot/2"), and `src/models/dory.cpp` calls
  `ggml_rope_ext(..., hd, rope_type, ...)`. Element `i` rotates with `i + head_dim/2` at
  `pos * base**(-2i/head_dim)`; the old code rotated adjacent pairs at `-i/head_dim`.
- **L2 eps.** `dory.cpp` normalizes with `build_gdn_l2_norm(x, 1e-6f)`; `src/models/models.h` builds
  that as `ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))`. Algebraically it is
  `x / sqrt(sum(x^2) + eps)`, but the reference sums in double, applies eps to the mean and
  post-scales, so `l2_norm` now mirrors that order instead of only the algebra.

`tests/test_dory_reference.py` pins the NeoX pairing and frequency at both file bases (1e7/1e4),
ggml's running-theta angle sequence at 8- and 256-wide heads, and a bit-exact scalar
`build_gdn_l2_norm` composition at widths 256/2560/4096/7168.

### Result (k=1, `--goldens`, Arc A770 path)

| prompt | matched | first miss | ours | golden | golden rank | gap to top |
|---|---:|---:|---|---|---:|---:|
| The capital of France is | 5/32 | token 5 | 1278 `' the'` | 9591 `' Canada'` | 4 | 0.1419 |
| Once upon a time, there was a | 4/32 | token 4 | 11525 `' village'` | 8256 `' town'` | 2 | 0.0719 |
| def fibonacci(n): | **32/32** | - | - | - | - | - |
| The sky appears blue because | 5/32 | token 5 | 2813 `' As'` | 1531 `' The'` | 2 | **0.0107** |

**First remaining mismatch: `k1-p1`, token 5.** The first five tokens are the golden's
`6993, 1046, 1531, 8961, 1307` (`' Paris. The capital of'`). The next golden token, `9591 '
Canada'`, is rank 4 at logit 13.3495 against 13.4914 for our `1278 ' the'`. The closest miss is
p4, where the golden's `' The'` is 0.0107 nats behind our `' As'`; p2's `' town'` is 0.0719 behind
`' village'`.

Run:

```bash
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1 --device Arc
```

Step times 66.5, 53.4, 364.3 and 65.0 s. The host path reproduced all four rows token for token,
including p3's 32/32 and p4's rank-2 miss at token 5 (439.7, 332.5, 2398.0 and 437.5 s); the
four-prompt table above is the Arc run, whose Q5_K GEMV was previously measured against the host
logits at max |delta| 3.48e-05 (`../2026-11-29-i7-8086k-arc-a770-dory-q5k/`).

### What is still different

Three quantization/cache differences remain between this host reference and the pinned CPU binary;
none is implemented here. They are also the next experiments, in order:

| difference | next experiment | acceptance |
|---|---|---|
| **BF16 head activation.** `GGML_TYPE_BF16` declares `vec_dot_type = GGML_TYPE_BF16`, so the untied `output.weight` matmul rounds the final hidden state to BF16 before the dot (the token embedding is a `get_rows` lookup and stays exact). | Round the final `h` to BF16 (round-to-nearest-even at bit 16, ggml's `GGML_FP32_TO_BF16`) in `forward` before the head matmul; one line, no other call site. Copy the p4 run object into a one-run `{"runs": [ ... ]}` goldens file; that row is 65 s on the Arc (the full file is about 9 min). | p4's rank-2 0.0107-nat gap shrinks or flips; then the four-golden run. |
| **Q8_K activations.** `GGML_TYPE_Q5_K` and `GGML_TYPE_Q6_K` declare `vec_dot_type = GGML_TYPE_Q8_K`; `ggml_compute_forward_mul_mat` (and the tiled K-quant path) quantize every 256-value activation block to int8 before the dot. | Per token row, per 256 values: `max` is the signed value of largest magnitude, `iscale = -127/max`, `qs = nearest_int(iscale*x)` (round-half-even; clamp at 127), `d = 1/iscale`, and the kernel sees `d*qs`. Thread one boolean through `forward` -> `_mlp`/`_attn` -> `_mm`; all 288 per-block projections (five in an attention block, three in an MLP block) are Q5_K/Q6_K. | p1/p2/p4 gaps shrink; expected to be the largest cumulative difference. |
| **F16 K/V.** `llama_context_default_params()` sets `type_k = type_v = GGML_TYPE_F16`, and the goldens never override them. | Round K (after RoPE/L2) and V before attention through `float16` in `_attn`; the cache stores and returns those values, so a re-prefill must do the same. | unchanged rows; 4/4. |

### Next steps

1. **All three.** If one alone does not close the gate, run them together; they are independent.
2. **Node dump.** Only if all three do not reach 4/4: rebuild the pinned PR with
   `llama-eval-callback` and diff node outputs against a traced `forward` to name the first
   differing node. The 2026-11-30 result makes a gross weight-layout error unlikely: p3
   matches 32/32, and the other three match 4-5 tokens before a near-tie.
3. **Harness.** `greedy_match` already takes `limit`; wire `--limit N` through
   `compare_goldens`, add a flushed per-token progress line, and print the golden-token gap in
   the mismatch line, so a matching prompt cannot silently spend an hour, a long run is
   observable, and an emulation that shrinks a gap without flipping the argmax still shows it.
   None of this changes the reference math.
4. **Then the gate.** Re-run k=1 and k=2 on the released file; both are required exactness rows
   in `docs/DORY.md`'s support contract. k=3/k=4 follow the same path.

Artifacts: [`run-20261130-arc.txt`](run-20261130-arc.txt) and
[`run-20261130-host.txt`](run-20261130-host.txt) are the Arc and host four-prompt runs' stdout.
The `gap to top` column is `logit(top) - logit(golden)` from the 2026-11-30 last-position
probes; [`logits/gaps.json`](logits/gaps.json) records the top and golden ids, full-precision
logits, gap and rank, and the full 131072-value vectors are regenerated with `--logits-out`.

## History (2026-11-29; superseded by the 2026-11-30 result)

### Run (2026-11-29)

```bash
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1
```

`--goldens` (new) reads each run's `prompt_ids` and `generated_ids` from the tracked goldens,
re-runs the prompt ids through the same streaming forward, and stops each prompt at its first
differing token. Greedy is `argmax` of the last position; the tokenizer (`gpt2` from the file's
own vocabulary) only renders the ids. Model load 14.4 s (page cache warm); one forward per
prompt.

### Result: 0/4 prompts, mismatch at token 0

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
