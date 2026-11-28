# Bonsai 2.5 27B on Arc at ~4k context: plain baseline (2026-11-28)

Greedy `intel-run` equivalent, the short-context prompt repeated 270 times
(4050 prompt tokens), 16 tokens decoded at positions 4049-4064, `--ctx 8192`,
defaults (K7 host attention). This is the plain arm of the ~4k with/without-MTP
comparison; the MTP arm (k=2 drafts scored, never substituted) runs the same
16 rounds in the background and is recorded separately when it finishes.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b-mtp` trunk (same trunk weights as `bonsai-2.5-27b`) |
| code | `kindi/intel_step.py`, defaults (K7, `KINDI_INTEL_ARGMAX` on) |

## Numbers

| | file | number |
|---|---|---|
| prefill 4050 tokens | `run-4k-plain.json` | 5866.2 s = **0.69 tok/s** |
| decode 16 steps | `run-4k-plain.json` | **2379.972 ms/step = 0.420 tok/s** (steps 2372.8-2419.8) |

## Exactness

The 16 tokens are
(`561, 1118, 56091, 9944, 4947, 513, 220, 17, 11, 220, 18, 11, 220, 20, 11, 561`)
— the same primes-pattern sequence as the n ~= 1050 runs, so context length
changes no greedy decision here. The MTP arm asserts token identity against
this file round by round.

## Command

The prompt is the short-context sentence joined 270 times (4050 tokens):

    PROMPT=$(python -c "print(' '.join(['The first sixteen prime numbers are 2, 3, 5,']*270))")
    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b-mtp --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 8192 --json > run-4k-plain.json

## What this is not

- **Not a speedup claim.** One run; the tok/s number is the plain arm the
  MTP comparison is measured against.
- **Not the MTP result.** The with-draft arm is still running; its
  acceptance (k=2, `score_drafts` rule) lands in this directory when done.
