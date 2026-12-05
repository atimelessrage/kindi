# Stable-prefix agent gate

Status: **report checker shipped 2026-12-05; live 2B/9B measurement open.**

This page makes the roadmap's stable-prefix gate executable. It does **not** change the cache or
claim that the gate passes: the four live turns still have to be recorded on a 2B or 9B server.
The checker checks whether a report's arithmetic and internal evidence are consistent with the
contract. A report is self-attested: the checker does not replay the model, recompute the prefix
hash, or tie the rows back to server logs.

Requirement: [REQ-0006](requirements/REQ-0006.md). Roadmap row:
[Agent speed experiments](../ROADMAP.md#agent-speed-experiments-2026-11-20).

## What the checker verifies

An agent client resends a long fixed system/tool prefix and appends one assistant message and one
tool result per turn. The gate requires, for the same greedy prompt in cache-on and
`KINDI_PROMPT_CACHE=0`:

- a stable prefix of at least **2,048 tokens**, present in the cold turn's prompt;
- exactly four turns, with turn 0 cold and suffix-free and every later turn appending a
  **positive** suffix;
- each warm prompt grows by at least its declared new suffix since the previous prompt;
- on every warm turn, `cached_tokens >= stable_prefix_tokens - 256` (one checkpoint quantum) and
  `prompt_tokens - cached_tokens <= new_suffix_tokens + 256`;
- the first turn after one server restart still meets those two counts;
- cache-on and cache-off replies are token-identical on every turn;
- warm p50 `prompt_s` is at least **1.10x** the cache-off read;
- the restart loader line and the stable-prefix hash are recorded.

The 256-token quantum is the cache checkpoint spacing; a larger re-read is a cache miss for this
gate, not a rounding error. A miss is a no-go for a new stable-prefix lane.

## Report format

The checker reads one JSON object. Values below are placeholders, not measurements; the example is
abridged to one on/off pair, while a real report has exactly four turns.

```json
{
  "schema": 1,
  "model": "<served model id>",
  "stable_prefix_tokens": 2200,
  "stable_prefix_sha256": "<64 lowercase hex characters>",
  "restart_after_turn": 2,
  "restart_loader": "<the server's post-restart loader line>",
  "turns": [
    {
      "turn": 0,
      "mode": "on",
      "prompt_tokens": 2200,
      "cached_tokens": 0,
      "new_suffix_tokens": 0,
      "prompt_s": 1.0,
      "reply_tokens": [11, 12]
    },
    {
      "turn": 0,
      "mode": "off",
      "prompt_tokens": 2200,
      "cached_tokens": 0,
      "new_suffix_tokens": 0,
      "prompt_s": 1.0,
      "reply_tokens": [11, 12]
    }
  ]
}
```

Every logical turn has exactly one `on` and one `off` row. `turn` is zero-based and contiguous.
`new_suffix_tokens` is the number of prompt tokens appended since the previous turn; it is the
same in both modes and must be positive on turns 1-3. The next prompt must be at least the previous
prompt plus that suffix. `prompt_s` is the server's prompt-read time for that request.
`reply_tokens` is the greedy token ids; the checker compares the two modes element for element.

`stable_prefix_sha256` is SHA-256 over the stable token ids encoded as little-endian signed 32-bit
integers (`int32.to_bytes(4, "little", signed=True)`), in order. Hash the tokens, not the rendered
text, so a whitespace-only template change is visible.

`restart_after_turn` is the last turn served before the restart. The first turn after it
(`restart_after_turn + 1`) must still show the same cached and re-read counts. `restart_loader` is
the server's own line from `kindi/cache.py` after the restart (for example a `saved opening`
load); the checker does not invent or infer it.

The checker validates the hash and loader-line **shape**, not their provenance. `model` is only
required to be non-empty, so the reviewer must confirm that the served id is the intended 2B or 9B
run. Keep the server log and response JSON with the report so those claims can be spot-checked.

## Running it

```sh
python -m tools.prefix_gate report.json
python -m tools.prefix_gate report.json --json
```

Exit status is `0` for a passing gate, `1` for a report that fails a threshold, and `2` when the
report cannot be read. `--min-speedup` can only tighten the 1.10 threshold: values below 1.10 or
non-finite values are refused. It does not change the 2,048-token or 256-token constants.

The live collection recipe is deliberately small:

1. Start a 2B (or 9B) server on CPU or the available card with an 8,192-token context.
2. Use a fixed system/tool prefix of at least 2K tokens and one appended assistant message plus a
   tool result per turn. Set `temperature=0` and a fixed seed; do not use speculation.
3. Run the four turns with the prompt cache on. Record each response's `prompt_tokens`,
   `prompt_tokens_details.cached_tokens`, `usage` timing, and greedy ids.
4. Restart the same server and repeat the fourth turn. Record the loader line.
5. Repeat all four turns with `KINDI_PROMPT_CACHE=0`, then assemble the report and run the checker.

The 2B/9B rows are **not** measured in this repository yet. A report from another host is evidence
only for that host, pack and build; it is not a support claim.

## Tests

`tests/test_prefix_gate.py` covers the passing report, short prefixes, a cold prompt below the
prefix, a cold suffix, missing warm suffixes, prompt growth, duplicate rows, warm-turn misses,
suffix re-reads, post-restart misses, cache-off rows, reply differences, p50 speed, ratio
overflow, an enormous integer timing, a weakening `--min-speedup`, boolean schema values, missing
loader evidence, nested malformed rows, strict JSON output, the exit-2 unreadable-report path, and
a Hypothesis property for the per-turn reuse budget. The property is deliberately external: it asserts the same two
inequalities the gate states, not the validator's internals.
