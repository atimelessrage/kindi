---
name: test-architecture
description: Add tests that verify requirements and invariants as external behaviour, never implementation details.
license: AGPL-3.0-only
metadata:
  category: development
---

# Requirement-driven, black-box test additions

Use this skill whenever you add or rewrite a test in this repo. The goal is a harness that would
still pass after any internal refactor that keeps the contract, and would fail when the contract
breaks. A test that asserts a private helper was called is not evidence of anything a user can see.

## Rules

- **The unit under test is a public interface.** CLI commands, `Engine`/`TPEngine`/server methods,
  file formats, exit codes, HTTP responses, the environment the process leaves behind.
- **Never mock internal functions, private methods, helper modules or internal data structures.**
  Allowed fakes are boundaries: the GPU/CUDA/OpenCL driver, a pack on disk, the clock, randomness,
  the network, a subprocess. Say in the test docstring which boundary is faked and why.
- **No tautologies.** Do not re-implement the production formula in the test, do not assert call
  counts or call order, and do not pin internal error text unless a document specifies it.
- **Assert the property, not one sample.** Where the contract is an invariant (idempotence,
  round-trip, conservation, equivalence across input forms, monotonicity, state-machine law),
  write it that way and drive it from a table of cases.
- **Every test names its requirement.** One line in the docstring: the requirement, decision or
  documented behaviour it verifies (REQ-NNNN, DEC-NNNN, a `docs/` promise, or the audit finding
  that motivated it).

## Step 1 - extract requirements and invariants

Before writing code, list for the subject:

- explicit requirements (quote the doc or requirement file),
- pre-conditions and post-conditions,
- boundaries and degenerate inputs (empty, one element, max, NaN/Inf, zero, out of range,
  interleaved/concurrent sequences),
- domain invariants: idempotence, conservation/monotonicity, round-trip/inverse, equivalence
  across input forms, state-machine laws.

Anything not derivable from a requirement becomes an **ambiguity** in the final report, with the
assumption the test encodes.

## Step 2 - generators and shrinking

This repo does not pin `hypothesis` in `tests/requirements-test.txt`, so a new dependency is not an
option. Use deterministic table-driven generators instead:

- explicit `pytest.mark.parametrize` rows for boundaries, and
- seeded generators (`numpy.random.RandomState(seed)` or `random.Random(seed)`) whose **seed is the
  pytest id**, so a failure names its own counterexample: `pytest.param(seed, id="seed-%d" % seed)`.
- Keep generated values domain-valid; when you need an invalid one, say which rule it violates.
- "Shrinking" here is manual and deliberate: a failing seed should be reducible by lowering the
  list/number in the `parametrize` row, so keep cases small (a handful of tokens, 2-3 rows).

## Step 3 - harness shape

- One file per subject; module docstring states the requirement set.
- Local fixtures only (`tmp_path`, `monkeypatch`); no ordering dependence between tests; any
  process-global state (env, cwd, the C arena) is restored by an autouse fixture.
- A fake boundary lives in the test file as a small class (e.g. `_Drv`, `_StubEng`) and is
  documented as the boundary, not as a spy. It records *observable state* (the current context, the
  bytes written), never "was this helper called".
- Prefer computing the expected value with the same public API on a fresh instance (equivalence)
  over hardcoding a number; hardcode only for documented constants.

## Step 4 - determinism and reproducibility

- Seed everything; no wall-clock thresholds except a loose regression net that says so.
- Assert on values, not on timings, unless the requirement is a timing bound.
- `pytest -q <file>::<test> -k <id>` must reproduce a failure alone and in the full module.
- Never make a passing test depend on a previous test having run.

## Boundaries in this repo that may be faked

| boundary | fake it how | why it is not internal |
|---|---|---|
| CUDA/OpenCL/HIP driver | a class with `cuCtxGetCurrent`/`cuCtxSetCurrent`/`cuLaunchKernel` (+ `hip*`) | hardware interface; the CPU gate has no device |
| the model trunk / engine build | a stub with the documented engine attributes (`spec_begin`, `step`, `gemv_rows`) | the pack and the device are the boundary |
| a pack on disk | `tmp_path` with the real file layout (`tests/test_cpu_batch_synth.py`) | the filesystem is the boundary |
| subprocess/CLI | `cli.main([...])` in-process, with the GPU serve build faked | the process entry point is public |

Not allowed: patching `kindi.<module>._helper`, asserting `mock.call_count`, reading `_private`
attributes to decide the expected value, or asserting the order of internal calls.

## Checklist before committing a test

1. Would this test pass if the module were rewritten with the same public behaviour? (If no, it is
   coupled to the implementation - rewrite it.)
2. Does the docstring name the requirement or invariant?
3. Is every failure message a statement about the contract, not about a call?
4. Are all seeds and paths deterministic, and does the test leave the process as it found it?
5. Is at least one case a boundary (empty/one/max/failure), not just the happy path?
