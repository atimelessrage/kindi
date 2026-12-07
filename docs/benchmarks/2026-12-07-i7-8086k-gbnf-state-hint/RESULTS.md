# GBNF state-character hint: 2.0x faster prewarmed masks

Host: i7-8086K, Windows 10. Pack: `bonsai-2b` (248,320 vocabulary entries). The 200-token ordered
record from `tools/grammar_cost.py`, with `prewarm` first, exactly as a serving process builds the
shared vocabulary index, plus a short end-to-end CPU server check. No GPU was run; no GPU decode or
cross-machine claim is made.

Machine-readable artifact: [grammar-mask-long.json](grammar-mask-long.json), written by
`tools/grammar_mask_record.py`; the table below is the median of five fresh processes.

## What changed

`Grammar` now passes `_accepted_chars` to `TokenClassTable`. For a state whose character edges are
only literals, or small positive ranges, it returns a superset of the first characters the state can
accept. The token trie then follows only the matching children at each node instead of testing every
distinct first character in the vocabulary (about 8K). Negated ranges, `any`, and hints larger than
256 characters return `None`, so those states keep the exact walk. The hint is cached once per
immutable state in a bounded (4,096-state) dictionary, because expanding a range at every trie node
was itself a cost. It is only a pruning aid; the automaton still decides every token.

Before this change GBNF states had no such hint (`JsonGrammar` already had one), which is why the
GBNF rows were much slower than the equivalent `json_schema` rows. Wide positive ranges were the
reason for the size cap: a 560-character `[ -ɏ]+` start state expanded at every node was slower than
the exact walk, so it now falls back to that walk.

## Results

Command:

```sh
python tools/grammar_mask_record.py --pack ~/.kindi/packs/bonsai-2b --doc long --prewarm \
  --out docs/benchmarks/2026-12-07-i7-8086k-gbnf-state-hint/grammar-mask-long.json
```

| row | before | after | change |
|---|---:|---:|---:|
| ordered-record GBNF, 200 tokens, 55 mask misses | 465.8 ms | 234.4 ms | **-49.7%, 1.99x** |
| `json_schema`, 200 tokens, 43 mask misses (control) | 44.6 ms | 43.8 ms | within noise |

The five GBNF filter totals were 463.7 / 465.0 / 469.6 / 465.8 / 469.5 ms before and
232.3 / 237.1 / 411.0 / 232.0 / 234.4 ms after; the 411 ms run was a host outlier, and the table
uses the median. The five schema controls were 43.8 / 44.1 / 44.6 / 44.8 / 44.9 ms before and
43.3 / 43.4 / 43.8 / 44.6 / 56.8 ms after; that grammar already supplied a hint, so it is unchanged
within noise. The machine-readable row above is one fresh run (240.8 ms, schema 49.8 ms), not the
median.

## Short server generation

One CPU server (`KINDI_DEVICE=cpu`, 2B pack, prewarm complete), same prompt, `max_tokens=20`, greedy,
via `tools/grammar_cost_serve.py`. Three runs each, same 49-character reply:

```sh
KINDI_DEVICE=cpu KINDI_GBNF_MAX_DEPTH=1 python -m kindi --pack ~/.kindi/packs/bonsai-2b \
  serve --host 127.0.0.1 --port 8102
python tools/grammar_cost_serve.py http://127.0.0.1:8102 --doc short
```

| case | before `gen_s` | after `gen_s` | before tok/s | after tok/s |
|---|---:|---:|---:|---:|
| unconstrained | 0.76 s | 0.76 s | 26.4 | 26.3 |
| `json_schema` | 0.81 s | 0.82 s | 24.8 | 24.5 |
| GBNF | **1.07 s** | **0.92 s** | **18.6** | **21.6** |

The GBNF reply generation is **14.0% faster** and the prompt's three cases still produce the same
reply. This is a short CPU check, not a throughput benchmark.

## Checks

- `python -m pytest tests/test_gbnf.py tests/test_token_classes.py tests/test_property_gbnf.py -q`
  -> **69 passed** (one opt-in real-pack oracle runs here because the 2B pack is installed).
- The wider grammar/server run (grammar cost, prewarm, JSON schema, tokenizers, server,
  boundaries, handoff and docs) -> **235 passed**.
- The new tests walk every reachable state of a mixed literal/range grammar and assert the hint
  contains every accepted character, then compare the hinted table against a plain table for exact
  mask equality. Negated, `any`, broad positive ranges, the 256/257 boundary, cache eviction and the
  real 2B vocabulary oracle (skipped when no pack is installed) are covered.

## Scope and limits

- No decoding or schema change: the masks are identical; only the GBNF walk cost changed.
- The filter benchmark and the short server check are CPU-only. No GPU decode, long-generation
  throughput, exactness suite or cross-machine result is claimed.
- The first-mask vocabulary build (about 2.3 s here) is unchanged and still runs in the server's
  background prewarm.
- The hint cap and cache are regression guards for positive ranges; their exact cost is not a
  benchmark claim beyond the tests that keep the masks exact.
- The real-vocabulary exactness check is opt-in through `KINDI_CPU_PACK` or the default
  `~/.kindi/packs/bonsai-2b`; it is skipped when no converted pack is installed.
