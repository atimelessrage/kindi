# Arc token-axis prefill: findings 4 and 8

Status: implemented, token-exact on the A770, not enabled by default.
Scope: the 4-trit and 5-trit packs on the Arc A770 path. The f16 server cache only;
quantized K/V stays on the existing per-token host-attention path.

## Findings

- Finding 4, "no token-axis GEMM / batched prefill": the Arc path had only one
  work-item per four rows for one input vector. A prompt token therefore read the
  whole pack again.
- Finding 8, "no `ArcEngine.feed_batch`": `cache.Runner` already had a batch hook, but
  the Arc engine did not expose it, so every prompt token went through `feed`.

Finding 8 was blocked on finding 4 because a loop over `step` is not a batched prefill.

## Design

### Kernel family

`kindi/intel_pack.py` now has:

| kernel | purpose |
|---|---|
| `pack_gemv4_T`, `pack_gemv5_T` | one work-item owns four rows and walks T input rows; phase-major sum, parts=1 |
| `pack_gemv4_T_split`, `pack_gemv5_T_split` | the same row/token work split over phase parts, so the pack bytes are read once per part |
| `pack_gemv_T_reduce` | sums the phase parts for every token row into `[T][rows]` |

The per-row arithmetic and phase order match `pack_gemv4` at parts=1. A synthetic
A770 check compares the T kernel with one single-token GEMV per row and reports zero
difference for all four rows.

### Host-state chunk

`ArcStep.prefill_batch` is the layer-wise chunk:

1. fold the embedding rows, one host row per prompt token;
2. for each layer, batch the projections over T rows with the token-axis kernels;
3. advance the GDN conv/delta state and the attention K/V append in token order;
4. fold the FFN hidden rows and batch the down projection;
5. keep `M`, `conv`, `Kc` and `Vc` in the host arrays.

The recurrence and the causal K/V append are the reason those two stages cannot be
permuted. The projections, which are most of the bytes, are the token-axis part.

The path supports f16 K/V only. `ArcEngine` already refuses a non-f16 server cache.

### Checkpoint boundary

`ArcEngine.feed_batch`:

- syncs the host `M`/conv and K/V mirror from the device when a previous decode is
  still dirty;
- splits the call at `pf_T` rows; `cache.Runner` splits again at its checkpoint
  boundary and at `batch_max`;
- uploads the advanced host state once with the existing `state_restored` path.

A checkpoint is therefore always taken between chunks, never inside the layer-wise
pass. The runner test restores a checkpoint at token 4 of a 10-token prompt and
continues with a branch; the CPU token at the boundary must match.

### Why it is opt-in

The measured 27B rate is **slower** than the resident decode loop:

| path | 8-token prompt prefill |
|---|---|
| token-axis host-state chunk | 3.1 s |
| resident `feed` loop | 0.5 s |

The host delta-rule and attention math, plus one blocking read per matrix, dominate.
The kernel itself is faster per launch: about 3.4 ms for an 8-token 27B FFN matrix
against 1.2 ms for one token, but that is not enough to pay for the host stages.

`ArcEngine.batch_max` stays 1, so `cache.Runner` keeps the fast loop. Set
`KINDI_INTEL_PREFILL=1` to let the cache use the token-axis path; direct
`ArcEngine.feed_batch` calls always use it and split at `pf_T`.

## Off-card gate

These tests run without OpenCL and pin the wiring the hardware tests would otherwise be the only
check for:

- `tests/test_intel_engine.py::test_feed_batch_splits_at_the_step_width_and_advances_each_token`
  checks the `pf_T` chunk sequence, token order, one state upload after the last chunk, and the
  final device `M`/conv values plus the host K/V row that the chunk wrote.
- `tests/test_intel_engine.py::test_a_mid_batch_failure_refuses_decode_until_reset` fails the
  second chunk and pins the refusal until reset; `feed_batch` now calls `restore_failed()` on a
  chunk exception so a partial host advance cannot be decoded.
- `tests/test_intel_engine.py::test_feed_batch_falls_back_to_single_token_feed_when_unsupported`
  keeps the old per-token contract for a quantized or older step.
- `tests/test_intel_engine.py::test_feed_batch_refuses_a_chunk_outside_the_context` checks the
  position guard before any chunk is run.
- `tests/test_intel_step.py::test_the_token_axis_prefill_refuses_unsupported_modes_and_bad_chunks`
  pins the q8_0, missing-GDN-path, oversized-chunk and past-context refusals.
- `tests/test_intel_step.py::test_fold_rows_matches_the_single_row_reference` compares the batched
  fold with `intel_layer.ref_fold` for every row.

These are guards and ordering checks, not a token-exactness claim; the CPU comparison below stays
the exactness gate.

## Gate

Hardware tests in `tests/test_intel_server.py`:

- `test_the_arc_token_axis_prefill_is_token_exact`: a 17-token prompt through
  `feed_batch`, then `step`; the token and full logits must match a fresh CPU engine
  (`atol=rtol=2e-3`). Run on the 4-trit 27B pack and the 2B pack.
- `test_the_arc_feed_batch_restores_a_checkpoint_between_chunks`: `cache.Runner` with
  `batch_max = pf_T`, checkpoint every 4 tokens, branch after the checkpoint; the
  branch's next token and logits must match CPU. Both tests spy on `prefill_batch` and
  fail if the engine silently took the per-token fallback.
- `test_the_arc_5_trit_token_axis_prefill_is_token_exact`: the 5-trit split/reduce path
  against the Arc loop (skipped on a 4-trit pack).

Commands:

```
KINDI_DEVICE=intel KINDI_INTEL_DEVICE_NAME=Arc \
KINDI_ARC_PACK=~/.kindi/packs/bonsai-2.5-27b \
KINDI_ARC_CTX=2048 KINDI_ARC_EXPECT_TRIT_PACK=4 \
python -m pytest -q tests/test_intel_server.py -k "token_axis or feed_batch_restores"
```

## Follow-up

The performance result reopens the next phase: batch the GDN/attention projections
and keep the state on the device, so the host delta-rule and the per-matrix readback
leave the chunk. That needs a device-side delta row kernel and a T-row norm/fold
kernel; this change is the exactness and checkpoint foundation for it.

Evidence: `docs/benchmarks/2026-12-09-i7-8086k-arc-a770-prefill/README.md`.
