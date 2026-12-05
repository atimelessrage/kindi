# Dory PR pack — 2026-12-04

Prepared first on the upstream 0.8.1 line (`2e23132`), then rebased onto the
current `main` (`c71b77a`, Kindi 0.9.0) because GitHub requires PRs against a
branch, and `main` is now 0.9.0. The 0.8.1-local branches remain available for
comparison.

Both branches were pushed to `myfork`, and the PRs are open:

- **#98** — <https://github.com/ahtx/kindi/pull/98> (intake)
- **#99** — <https://github.com/ahtx/kindi/pull/99> (draft reference)

The first 0.8.1-targeted PRs, #96/#97, were closed and replaced by these after
the rebase; they remain as history. No credentials, model files or local
absolute paths are included.

## Dory intake

**Branch:** `dory-intake-090` (`prep/dory-intake-090` locally)
**Title:** Add Dory GGUF intake and virtual layer map
**Base:** `main` (`c71b77a`, 0.9.0)

### Body

````markdown
Adds metadata-only intake for Dory1.0-4B (`general.architecture = dory`), a
looped normalized-GPT whose depth is selected at inference.

Prepared on the 0.8.1 line (`2e23132`) and rebased to current `main` (0.9.0)
because GitHub PRs target `main`; no 0.9.0 behavior is required by this change.

What this does:

- validates the recurrence metadata against the pinned llama.cpp PR 30306
  contract: input/recurrent/output counts, block count, loop count, layer
  pattern, RoPE profile and KV mode;
- maps one file to `32 + 40k` virtual layer applications (72/112/152/192 for
  k=1..4), with the per-layer attention kind and RoPE base;
- reports the per-token KV envelope for the exact `per_loop` default and the
  lossy `last_loop` mode;
- adds `kindi loop-info <model.gguf> [--loops K] [--json]`;
- makes `kindi convert` refuse a recognized Dory file with the real reason,
  before the destination or generic-architecture check.

There is no Dory converter, nGPT engine, pack, catalog entry or inference
claim here. The command reads the GGUF header, never tensor data.

The `docs/DORY.md` page records the contract and the open next phases; it is
not a support claim.

Validation:

```text
python -m pytest -q tests/test_dory.py
# 39 passed, 1 skipped (the skipped test needs KINDI_DORY_GGUF)
```
````

## Dory reference (draft)

**Branch:** `dory-reference-090` (`prep/dory-reference-090` locally)
**Title:** Add a diagnostic streaming NumPy Dory reference
**Base:** `main` (`c71b77a`, 0.9.0)
**Draft:** yes

### Body

````markdown
Draft diagnostic tooling for Dory1.0-4B. This is not an engine and not a
support claim.

Prepared on the 0.8.1 line (`2e23132`) and rebased to current `main` (0.9.0),
where #59's BF16 codecs are already present. The branch includes the Dory
intake change; no separate #59 dependency remains after the rebase.

What it adds:

- `tools/dory_reference.py`, a NumPy-only transcription of the pinned
  llama.cpp PR 30306 graph: Q5_K/Q6_K dequantization, nGPT L2 and residual
  rules, the loop schedule, NeoX split-half RoPE, F16 K/V and CPU
  flash-attention emulation. The fork's Arc/OpenCL path and Intel kernels are
  not included; this tree is CPU-only;
- an exactness harness against the four tracked greedy goldens; the tool
  re-runs the prefix per token and is deliberately slow;
- a sanitized golden file and the reference harness/evidence page.

Gate status: **open**. The fork's Arc run reached 3/4 prompts token-exact at
k=1 and 3/4 at k=2; the host path reached 15/32 on p4. p2 still diverges. The
gate requires 4/4 at the same loop count. Please treat this as a reviewable
diagnostic, not a merge candidate.

Validation:

```text
python -m pytest -q tests/test_dory.py tests/test_dory_reference.py
# 89 passed, 1 skipped
```

No model weights, local model paths, API keys or other secrets are included.
````
