# Dory reference vs the four tracked k=1/k=2 goldens (2026-11-29)

Status: **measured, gate partially closed.** The 2026-11-29 run below matched 0 tokens per prompt at
token 0. The 2026-11-30 NeoX/L2 correction moved that to 1/4 exact, and the same day's CPU
flash-attention emulation plus its reciprocal-scale order moved it to **3/4 prompts exact**
(re-measured in one four-prompt gate after the score dot was corrected to F32 accumulation): p1
(`The capital of France is`), p3 (`def fibonacci(n):`) and p4 (`The sky appears blue because`)
each match all 32 reference tokens on the Arc path. p2 stops at token 4. At k=2 the same three
prompts match and p2 stops at its first token, so both loop counts are **3/4**. The host path is
not exact on p4 and is reported separately; the gate is not closed.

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

<details>
<summary>Pre-flash 2026-11-30 result (1/4 exact)</summary>

| prompt | matched | first miss | ours | golden | golden rank | gap to top |
|---|---:|---:|---|---|---:|---:|
| The capital of France is | 5/32 | token 5 | 1278 `' the'` | 9591 `' Canada'` | 4 | 0.1419 |
| Once upon a time, there was a | 4/32 | token 4 | 11525 `' village'` | 8256 `' town'` | 2 | 0.0719 |
| def fibonacci(n): | **32/32** | - | - | - | - | - |
| The sky appears blue because | 5/32 | token 5 | 2813 `' As'` | 1531 `' The'` | 2 | **0.0107** |

</details>

The current result (3/4 exact) is in the flash-attention section below.

### Current result: 3/4 exact (k=1, Arc A770)

| prompt | matched | first miss | ours | golden | golden rank | gap to top |
|---|---:|---:|---|---|---:|---:|
| The capital of France is | **32/32** | - | - | - | - | - |
| Once upon a time, there was a | 4/32 | token 4 | 11525 `' village'` | 8256 `' town'` | 2 | 0.0247 |
| def fibonacci(n): | **32/32** | - | - | - | - | - |
| The sky appears blue because | **32/32** | - | - | - | - | - |

The final one-process gate takes 343.8, 363.7 and 371.6 s for the three exact prompts; p2 stops
after 48.9 s. p2's golden token is rank 2 with a 0.0247 gap, down from rank 2 and 0.0894 before the
reciprocal-scale fix. The earlier per-prompt runs (before the score dot moved from F16 to F32
accumulation) measured the same four rows, so that correction did not move the gate. The host
path is **not** exact on p4 either, but it is far past the old token-5 prediction: a full host run
at the same `--emulate all` matches **15/32**, first missing at token 15 (`1319 ' ('` against the
golden `1307 ' of'`, rank 2, 0.0760 behind) in 983.8 s. That run predates the score-dot
correction (which moved no Arc row). The CPU p4 row is therefore **15/32**, not 5/32; it is still
not claimed exact, and p1/p2/p3 were not re-run on the host.
The Arc row is the only host/device row measured end-to-end on all four prompts.

```bash
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1 --device Arc --emulate all
```

### k=2 (2026-11-30): 3/4 exact

The same four prompts at `--k 2` (112 physical-layer applications) in one gate:

| prompt | matched | first miss | ours | golden | golden rank | gap to top |
|---|---:|---:|---|---|---:|---:|
| The capital of France is | **32/32** | - | - | - | - | - |
| Once upon a time, there was a | 0/32 | token 0 | 1894 `' man'` | 3709 `' small'` | 2 | 0.0839 |
| def fibonacci(n): | **32/32** | - | - | - | - | - |
| The sky appears blue because | **32/32** | - | - | - | - | - |

The three exact prompts take 520.4, 511.8 and 496.1 s; p2 stops after 13.5 s. Its first token is
rank 2 at a 0.0839 gap, so the k=2 forward is as close as k=1 on three prompts and the gate stays
open on the same last-bit difference; p2 fails earlier at k=2 than at k=1 (token 0 against
token 4).

```bash
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 2 --device Arc --emulate all
```

### 2026-11-30: CPU flash attention (the stage that moved the gate)

`Emulation` gained a fourth stage, `flash`, now part of `all`. The pinned CPU
`ggml_compute_forward_flash_attn_ext_f16` is not a plain F32 softmax followed by a matmul:

- Q is converted to F16 before the score dot (K's `vec_dot_type` is F16), while K and V come
  from the F16 cache.
- The softmax is online, and because V is F16 the weighted-V accumulator `VKQ16` is F16: every
  rescale and every `ggml_vec_mad_f16` rounds back to F16.
- The final output is the F16 accumulator cast to F32 and multiplied by `1/S` (F32; `S_inv = 1.0f/S`).
- The score dot's *inputs* are F16, but `ggml_vec_dot_f16` widens them and accumulates in F32, so
  `flash_attention` casts the F16-rounded operands to float32 before the dot. NumPy's float16
  matmul would sum in F16 and overflow past 65,504, which the kernel does not.
- The 1,024-token sliding-window mask is `llama-hparams.h`'s `is_masked_swa` rule (`key - query >=
  n_swa` masked, so the key at `query - window + 1` stays visible). `attention_mask` mirrors it and
  a unit test pins the boundary. It cannot change the 32-token gate below, and no long-context run
  has exercised it yet.

`tools/dory_reference.py::flash_attention` reproduces that order, including the kernel's
`1.0f/sqrtf(hd)` score scale and final `1/S` reciprocal rather than a division. Adding flash
alone moved p4's first ten tokens from **5/10 to 10/10**, then the full continuation to
**32/32**. Matching the reciprocal order then moved p1 from 5/10 to **10/10** and full **32/32**,
and shrank p2's golden-token gap from 0.0894 to 0.0247 without flipping its token. Without
flash, Q8_K + BF16-head + F16-K/V still stop p4 at token 5 (`2813` vs `1531`, gap 0.0090).

**Node trace.** A patched `dory-golden` wrote every layer-0 tensor and every `l_out` for p4's
10-token prefix. Against the traced Python forward, taken before the `1/S` reciprocal correction
(so the `kqv_out` and `l_out` rows compare the pre-reciprocal forward; the raw projections and
`qnorm` do not depend on it):

| node | max | result |
|---|---:|---|
| `Qcur-0`, `Kcur-0`, `Vcur-0` | 8.9e-08 | raw projections match |
| `qnorm-0` | 1.22e-04 | at values ~572, i.e. 2 F32 ulp; 63/40,960 F16 Q values still differ by one F16 step |
| `kqv_out-0` | 7.8e-05 | flash output; plain F32 softmax is 1.1e-04 |
| `l_out-0`, `l_out-1` | 3.6e-06, 3.8e-06 | attention and first MLP |
| `l_out-2` | 4.1e-04 | first amplified divergence: an input change of ~1 ulp crosses a Q8_K rounding boundary |

The remaining 2 ulp in `qnorm` comes from RoPE (`sinf`/`cosf` and FMA contraction) and the L2
sum order; converting Q to F16 then magnifies it to a full F16 step on 63 values. That is enough
to move a near-tie through 72 layers. Reaching bit-exactness would require reproducing the
pinned trig, RoPE FMA order and the Q5_K/Q6_K integer dot, not another algebra fix.

### What is still different

The four candidate differences from the earlier version of this page are now implemented in
`Emulation`, and `--emulate all` is the default:

| difference | implementation | measured effect |
|---|---|---|
| **BF16 head activation** | final hidden state rounded to BF16 before the head matmul | part of `all`; no isolated p4 run recorded |
| **Q8_K activations** | every 256-value block quantized with `iscale = -127/max`, rounded half-even, reconstructed `d*q` | part of `all`; no isolated p4 run recorded |
| **F16 K/V** | K after RoPE/L2 and V rounded through float16 | part of `all`; no isolated p4 run recorded |
| **CPU flash attention** | Q to F16, online softmax, F16 V accumulator, reciprocal score/final scale | p4 5/10 -> 10/10 and 32/32; p1 5/10 -> 10/10 and 32/32; p2 gap 0.0894 -> 0.0247 |

Still different: the pinned binary's exact Q5_K/Q6_K integer dot and bit-exact RoPE/trig. The
Arc kernel's reduction order tracks the binary closely enough to reproduce p1, p3 and p4; the
host BLAS path does not, which is why the CPU p4 row stops at 15/32.

### Next steps

1. **CPU host exactness.** Implement the Q5_K/Q6_K `x Q8_K` integer dot (the AVX2 layout is in
   `ggml/src/ggml-cpu/arch/x86/quants.c`) or state plainly that the exact row is Arc-only. A
   per-row Python integer dot is too slow for the 288 projections per token without a compiled
   kernel.
2. **k=3/k=4 gates.** k=1 and k=2 are both measured at 3/4; the contract still wants 4/4 at both,
   then k=3 and k=4. Start with p2, whose first miss is the remaining near-tie at both loop
   counts (token 4 at k=1, token 0 at k=2).
3. **Harness wiring.** `--limit` and the golden-gap line are already wired through
   `compare_goldens`; keep them for the longer k=3 and k=4 runs so a first miss is observable.

Artifacts: [`run-20261130-final-gate.txt`](run-20261130-final-gate.txt) is the final one-process
four-prompt k=1 Arc gate's stdout (3/4);
[`run-20261130-k2-gate.txt`](run-20261130-k2-gate.txt) is the same gate at k=2 (3/4). [`run-20261130-final-p1.txt`](run-20261130-final-p1.txt)
through [`run-20261130-final-p4.txt`](run-20261130-final-p4.txt) are the four per-prompt runs from
before the score-dot correction (same four rows), and
[`run-20261130-host-p4-final.txt`](run-20261130-host-p4-final.txt) is the full host p4 run (15/32).
[`run-20261130-flash-arc.txt`](run-20261130-flash-arc.txt) is the intermediate 2/4 four-prompt run;
[`run-20261130-arc.txt`](run-20261130-arc.txt) and
[`run-20261130-host.txt`](run-20261130-host.txt) are the pre-flash Arc and host runs.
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
