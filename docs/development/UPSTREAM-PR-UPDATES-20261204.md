# Upstream PR update pack — #59, #57, #54, #61

> **Historical (superseded 2026-12-05).** This pack targets v0.8.1. #59, #57, #54 and #61
> shipped in Kindi 0.9.0 and were closed. Do not use these bodies for a new update; see
> [`UPSTREAM-CONTRIBUTION-PLAN-20261205.md`](UPSTREAM-CONTRIBUTION-PLAN-20261205.md).

- **Date:** 2026-12-04
- **Requested target:** official Kindi **0.8.1** (`888ef75`, tag `v0.8.1`, 2026-11-28)
- **Pack baseline:** `fb900b6` (the commit that adds this pack); official 0.9.0 (`c71b77a`) is newer and is the live comparison in
  `UPSTREAM-COMPARISON.md`
- **Purpose:** the four copy/paste PR bodies below, plus the exact rebase/test work each update needs

> **Do not paste credentials, tokens, private endpoints, local absolute paths, model files or
> weights into a PR.** The descriptions below use public commit ids, file names, test names and
> `KINDI_*` variable names only.

## 1. What needs updating

| PR | Prepared local branch | Update needed | Rebase/test state on 0.8.1 |
|---:|---|---|---|
| **#59** | `prep/13-dtypes-081` (`8cddee9`) | None; already rebased onto `v0.8.1` | Clean; **7 passed** (`tests/test_dtypes.py`) |
| **#57** | `prep/11-config-reference-081` (`8ada932`) | Scanner now covers C/CUDA `getenv`, the generic `env()` helper and profile-dictionary keys; reference regenerated; 22 prose rows kept and one stale `KINDI_STREAM_LOAD` row removed | Clean; **9 passed** (`tests/test_config_reference.py`) |
| **#54** | `prep/08-gbnf-081` (`27f5b6c`) | One `NOTICE` conflict resolved (0.8.1 adds IQ2_XXS/IQ2_XS/Inkling table credits; both sides retained) | **58 passed** (`test_gbnf`, `test_gbnf_recursion`, `test_token_classes`) |
| **#61** | `prep/15-grammar-server-081` (`9db7702`) | Rebased **after #54**; three `server.py` conflicts resolved while keeping 0.8.1's `apierr` envelope and the grammar checks | **71 passed** (`test_server_grammar`, `test_gbnf`, `test_gbnf_recursion`, `test_token_classes`) |

These are prepared **local** branches. The original `pr/13-dtypes`, `pr/11-config-reference`, `pr/08-gbnf`
and `pr/15-grammar-server` refs still point at their pre-0.8.1 heads; none of these four prepared
rebases has been pushed. That keeps the maintainer's 0.9 queue untouched until the user or maintainer
asks for the push.

## 2. Branch update steps

```sh
git switch prep/13-dtypes-081
git push --force-with-lease myfork HEAD:pr/13-dtypes
```

Use the same pattern for `prep/11-config-reference-081` -> `pr/11-config-reference` and
`prep/08-gbnf-081` -> `pr/08-gbnf`; #61 maps `prep/15-grammar-server-081` -> `pr/15-grammar-server`
after #54 is pushed. Do not use a bare `--force`. Check the remote with
`git ls-remote myfork refs/heads/pr/...` first, and do not push a branch the maintainer has queued
for 0.9 without confirmation.

### #54 `NOTICE` resolution

0.8.1 adds `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS` and Inkling codebook credits; #54 adds the GBNF fixture
credit. Keep 0.8.1's codebook paragraph and append:

```text
The GBNF test fixture, `tests/gbnf_fixtures.py`, copies `grammars/json.gbnf` from llama.cpp, MIT
License, Copyright (c) 2023-2026 The ggml authors. These are covered by the MIT text below:
```

### #57 scanner fix

Do **not** delete the prose rows. The original guard only saw direct `os.environ` reads, so it missed
C/CUDA `getenv("KINDI_...")`, the generic `env("KINDI_...")` helper and keys read through a dynamic
`env(key)` call from `PROFILE_*` dictionaries. Teach `config_reference.env_vars()` those three
sources, keep the 22 correct rows in `docs/CONFIGURATION.md`, and regenerate the reference. This raises
the scan from 330 to 432 environment reads on 0.8.1. The one row removed from the prose guide is
`KINDI_STREAM_LOAD`, which 0.8.1 no longer reads; the other 22 are correct documentation, not stale
debt.

### #61 `server.py` resolution

Keep the 0.8.1 `apierr.body` envelope and add `param=None` to `_err`; call
`oai.check_messages(req)` before `_validate_response_format(req)`; keep the backend
`supports_json_grammar` 400; restore the branch's `_oai_check` helper for the generation paths so
`response_format` is validated by the grammar code, not rejected by `oai.check`; keep structured
Gemma replies out of the thinking channel.

## 3. Copy/paste PR descriptions

### #59

````markdown
## Add host-side BF16 and FP8 codecs

**Base:** `v0.8.1` (`888ef75`)

### Summary

Adds exact, vectorised NumPy codecs for the unquantized host formats Kindi encounters in GGUF:
BF16, FP8 E4M3FN and FP8 E5M2.

### Why

This is the host reference the Dory reference forward needs, and the same conversion pair used by
the CUDA Gemma 4 codec and the FP8 K/V-cache work. It is a prerequisite, not a runtime support claim.

### Changes

- `kindi/dtypes.py`: BF16 is the top 16 bits of float32; E4M3FN decodes finite values and maps
  `0x7f`/`0xff` to NaN; E5M2 keeps IEEE infinities and NaNs; encoding rounds to nearest, ties to
  even, and saturates E4M3FN at 448.
- `tests/test_dtypes.py`: exhaustive 256-pattern decode checks, named values, encode/decode
  round-trips, saturation, ties-to-even, subnormals, BF16 bit layout and unknown-kind refusal.

### Validation

```sh
python -m pytest -q tests/test_dtypes.py
# 7 passed
```

### Compatibility

No existing runtime path changes. The module is imported only by the reference/consumer that asks
for these codecs.
````

### #57

````markdown
## Regenerate the configuration reference for 0.8.1

**Base:** `v0.8.1` (`888ef75`)

### Summary

Replaces the stale 0.7.1-era configuration page with a reference generated from the 0.8.1 code. The
read scanner now covers Python `os.environ`/`env()` reads, C/CUDA `getenv` calls and profile-dictionary
keys, so the prose guide can keep documenting switches that it previously could not see.

### Changes

- `kindi/config_reference.py`: scans `config.DEFAULTS` and every `KINDI_*` read under `kindi/`,
  including Python helpers, C/CUDA `getenv` and profile-dictionary keys; supports `--check` so CI
  fails on a stale generated file.
- `docs/CONFIGURATION-REFERENCE.md`: regenerated for 0.8.1 with 432 environment reads.
- `docs/CONFIGURATION.md`: keeps the 22 rows the old scanner could not see, and removes one stale
  `KINDI_STREAM_LOAD` row.
- `tests/test_config_reference.py`: pins the generated file, config keys, environment reads,
  subpackages, C/helper/profile keys, `os.getenv`/`environ.get`/`setdefault` forms, and the prose
  surplus rule.

### Validation

```sh
python -m kindi.config_reference
python -m kindi.config_reference --check
python -m pytest -q tests/test_config_reference.py
# 9 passed
```

### Compatibility

Documentation/tooling only; no engine or server behavior changes.
````

### #54

````markdown
## Add a GBNF and JSON-schema grammar engine

**Base:** `v0.8.1` (`888ef75`)

### Summary

Adds the constrained-decoding engine: llama.cpp-style GBNF, JSON Schema, and a token-class table
that keeps the allowed-token scan practical. This is the base of the server wiring in #61.

### Changes

- `kindi/gbnf.py`: parser and character automaton for rules, alternation, sequences, groups,
  literals, classes, `.`, repetition, references and comments. Recursive rules are refused by default;
  `KINDI_GBNF_MAX_DEPTH` opts into bounded unrolling. State/repeat limits fail at compile time.
- `kindi/jsongrammar.py`: JSON Schema and JSON-object grammars with the same `start`/`done`/`advance`/
  `vocab_allowed` contract.
- `kindi/token_classes.py`: token-class table with a per-token fallback.
- `tests/`: GBNF, recursion, token-class and llama.cpp `json.gbnf` fixture coverage.
- `NOTICE`: credit for the fixture; the 0.8.1 codebook credits are retained.

### Validation

```sh
python -m pytest -q tests/test_gbnf.py tests/test_gbnf_recursion.py tests/test_token_classes.py
# 58 passed
```

### Compatibility

New modules only. The server starts consuming them in #61; merge that after this PR.
````

### #61

````markdown
## Wire response_format grammars into the server

**Base:** #54 (the rebased grammar engine); merge #54 first.

### Summary

Wires the grammar engine into `response_format` for text, `json_object`, `json_schema` and `grammar`
requests. A structured reply is constrained from the first token, and the finished reply parses by
construction.

### Changes

- Validates `response_format` before the engine runs and compiles the grammar once, parking it on the
  request so the prompt cache never sees it.
- Applies the grammar to dense, Gemma 4 and streaming paths; structured replies do not enter the
  thinking channel.
- Rejects `tools` combined with structured output, unknown types, empty GBNF and malformed schemas
  with an HTTP 400 naming `response_format`.
- Keeps the 0.8.1 `apierr` envelope; error helpers accept the field name.
- Leaves the existing `oai` checks in place for tools and messages, skipping only its obsolete
  `response_format` refusal.

### Validation

```sh
python -m pytest -q tests/test_server_grammar.py tests/test_gbnf.py \
  tests/test_gbnf_recursion.py tests/test_token_classes.py
# 71 passed
```

### Compatibility

Stacked on #54; the diff includes #54's engine files. Merge #54 before this PR. No model or pack
change; the existing backends must advertise `supports_json_grammar` or the request gets a clear 400.
````

## 4. Pre-push check

```sh
git diff --check
python -m pytest -q tests/test_dtypes.py tests/test_config_reference.py \
  tests/test_gbnf.py tests/test_gbnf_recursion.py tests/test_token_classes.py \
  tests/test_server_grammar.py
git status --short
```

Then inspect the changed files for local paths, keys or model artifacts. The focused suites are green
on the detached rebases described above, but the local PR branches still need the actual rebase and a
`--force-with-lease` push before the GitHub descriptions can be posted.
