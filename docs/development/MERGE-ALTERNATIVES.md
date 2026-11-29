# Merge alternatives: what stays selectable, and what each side measured

Date: 2026-11-29. Branch `merge/upstream-0.8.0`. The 0.8.0 merge kept both lines wherever they
solved the same problem differently (`docs/development/MERGE-PLAN-v0.8.0.md`, decisions D1-D3). A
"best of both" is only real if the other side can still be run, so every alternative names its
selector, its default and the measurement behind it. Defaults are the fork's implementation; choosing
the other side is what a bench window is for.

`kindi/alternatives.py` is the registry (validated like the CLI: an unknown value names the variable
and its options instead of falling back). `python tools/alternatives_ab.py` runs every comparison this
host can run and exits 1 on a disagreement, so a Turing card can gate the remaining row.

## The rows

| decision | ours | upstream 0.8.0 | selector | default | measured here |
|---|---|---|---|---|---|
| MTP head home (D1) | `mtp_blk64.npz` sidecar, Q4_0, `intel_mtp.Head` on the Arc | `bonsai25-mtp.npz` in the pack, int8+scale, `mtp.MTPDraft` | none needed at runtime: the CUDA head is selected by `KINDI_MTP_HEAD` + `_bonsai25_mtp`, the Arc by the sidecar; resident format by `KINDI_MTP_MODE` | sidecar / `q40` | q40 45/45 identical at 2.098e-05, 13/162 at k=4; i8 16/45 at 3.020, 11/162 (`docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/`) |
| admission (D2) | `Gate` + `RateLimiter` + body cap inside the endpoints | `admission.Admission` ASGI middleware (PR #63) | `KINDI_ADMISSION=gate\|upstream` (measurement; production stays `gate`, see below) | `gate` | same matrix: both admit 3 of 5 at `queue_max=2`; both allow 2 and refuse 2 of 4 at `per_min=2` |
| Turing TC (D3) | `tc_turing.cu` / `tca_turing.cu` sibling kernels | `tc.cu` / `tca.cu` recompiled with `KINDI_TURING` (PR #75) | `KINDI_TURING_BACKEND=ours\|upstream` | `ours` | **not runnable here** (no sm_75 card); kernel files and declarations checked |
| resident MTP format | f32 rows over the Q4_0 sidecar | int8 codes + one scale per row | `KINDI_MTP_MODE=q40\|i8` | `q40` | as the MTP row |
| fused attention | fork split norm/rope path | `k_gdn_pro`/`k_gdn_epi`/`k_att_pro` | `KINDI_DENSE_FUSE=0\|1` | upstream's (on where supported) | not run on a GPU here; CUDA-only kernels |
| Turing gate | off by default | off by default | `KINDI_TC_TURING=0\|1\|force` | off | not runnable here |

## MTP head home

Both formats stay, because they serve different runtimes (D1 in the merge plan): the in-pack head is
int8 + per-row scale read by the CUDA drafter, the sidecar is the full Q4_0 block read by the Arc (and
by the host numpy head). They are not interchangeable per engine — there is no OpenCL reader for the
in-pack file, and the CUDA drafter does not read the sidecar — so the *selector* that exists is the
resident format (`KINDI_MTP_MODE`) plus `KINDI_MTP_HEAD` for the CUDA home. What the merge unified is
the part that must agree: one checkpoint guard (`mtp_heads.check_base`) and one registry exemption for
a locally generated head (`docs/development/MERGE-PLAN-v0.8.0.md`, Phase 4).

The in-pack reader (`intel_mtp.I8Head.from_upstream`) uses the same int8 arithmetic as the `i8` arm,
so its draft quality is that arm's measured 16/45 at 3.020 / 11/162 — derived from the sidecar's
requant, not re-measured from an in-pack file. The file itself is exercised by
`tests/test_intel_mtp.py` (layout, shape, dtype, foreign-checkpoint refusal).

## Admission

Measured on the same synthetic matrix (`python tools/alternatives_ab.py`):

```
queue_max=2, 5 concurrent generations
  Gate      admits 3, refuses 2
  Admission admits 3, refuses 2
rate_limit_per_min=2, 4 requests from one client (retry seconds ours/theirs)
  0:0/0  1:0/0  2:58/60  3:58/60
```

The decisions agree; the retry hint does not, because the fork's limiter is a fixed wall-clock window
(it can ask for as little as one second when the minute is nearly over) and upstream's is a sliding
window (always the full window). That is a behavioural difference worth knowing, not a bug: both are
overload guards, not quotas.

Production keeps `gate`. The two layers cannot both enforce the same caps without counting one
request twice (the fork's Gate also owns the decode-slot lifetime and the SSE relay's release), so
`KINDI_ADMISSION=upstream` is a measurement/adapter path, not a shipped switch. `kindi/admission.py`
says so at the top, and `tests/test_alternatives.py` pins that it stays the reference implementation.

## Turing

`KINDI_TURING_BACKEND=upstream` makes `spec._tc_backend` return `kindi.tc_turing_upstream`, whose
declarations point the same builder at `tc.cu`/`tca.cu` with `#define KINDI_TURING 1` and the compute_75
loader (`spec.py` now reads `TC_SOURCE`, `TCA_SOURCE`, `TC_PREFIX`, `TCA_PREFIX`, `TURING`, `B2` from
the chosen module instead of comparing module identity). Both paths are off by default; neither was
compiled or run on this host — there is no sm_75 device — so the selection is verified by contract
tests (files exist, flags, `_tc_backend` identity), not by execution. Upstream's own numbers stay
scoped to their RTX 2070 SUPER (2B 179.1 -> 333.7 tok/s at 2000 tokens, 9B 76.3 -> 117.6, 2B verify
1/4 prompts differ, 4B `KeyError` open); none of it was re-measured.

## Rules for the next decision

1. A new alternative gets a registry row *before* its code: selector, default, where it is consumed,
   and what has been measured.
2. Defaults do not move on this host's evidence alone: the Turing and fused-attention rows need a
   card, and the MTP rows need the Arc lease (`docs/MTP.md`).
3. `tools/alternatives_ab.py` is the gate: exit 0 means the CPU-measurable comparisons agree. A row
   that cannot run prints `runnable_here=False` rather than being silently skipped.
