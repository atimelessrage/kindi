# Failure modes

Status: **living catalog, last verified 2026-12-04.**

These are engine and API failure modes observed in this repository's own runs and reproducing tests,
not claims about a model's quality. Each row names the reproduction, what a caller sees, the cause,
and the check that keeps it fixed. If a check is a test, the test is the contract: a future refactor
that keeps the public behaviour must still pass it, and a regression must fail it.

The catalog starts with the five entries accepted in the roadmap's
[agent-loop review](ROADMAP.md#evaluation-ideas-review-2026-11-17). The first entry is also a
server bug found while writing this page; its generator check was added red before the fix, and
its HTTP checks followed.

| id | run / reproduction | symptom | cause | check |
|---|---|---|---|---|
| `think-budget` | [Bonsai 2.5 27B thinking sampling, 2026-11-25](benchmarks/2026-11-25-i7-8086k-bonsai25-27b-sampling/README.md); reproduced in the 2026-12-04 server loop | On the dense server, a reply that reaches `max_tokens` or EOS inside the thinking block returns the unfinished thought in `content`, with empty `reasoning_content`; an agent treats the hidden thought as the answer. The stream already labelled those pieces as reasoning, so stream and final object disagreed. | The final response normalized thinking only when `</think>` was present. When the budget or EOS ended the thought first, the text stayed in `content`. | [`test_max_tokens_inside_thinking_reports_a_truncated_thought`](../tests/test_server.py) and [`test_eos_inside_thinking_also_keeps_the_thought_out_of_content`](../tests/test_server.py) assert the split at the loop; [`test_http_max_tokens_inside_thinking_is_reasoning`](../tests/test_server.py) and [`test_http_eos_inside_thinking_is_still_reasoning`](../tests/test_server.py) pin `content`, `reasoning_content` and `finish_reason` at the HTTP boundary. |
| `stop-inside-think` | 2026-11-15 stop-cursor regression run ([`tests/test_server.py`](../tests/test_server.py)) | Stop scanning is off while thinking, so a stop that occurs inside the thought is not checked until the close. If the scan cursor advances during that gap, the match that becomes visible after the close is skipped and generation runs past the caller's stop. | Stop scanning is intentionally off while thinking, so the stop cursor must stay frozen until `</think>` closes. Advancing it early hides a match that becomes visible after the close. | [`test_stop_seen_while_thinking_still_stops_after_think_closes`](../tests/test_server.py) keeps a stop inside `thinking`, closes the block, and requires `finish: stop`. |
| `grammar-recursion` | 2026-11-17 audit against llama.cpp's canonical `grammars/json.gbnf` ([REQ-0018](development/requirements/REQ-0018.md)) | A valid recursive grammar is refused with a parser error or a cycle message; a reused non-recursive rule can instead accept strings that skip the symbols between its uses. | The parser did not accept the canonical multiline layout, and reused rules shared one built sub-automaton. Recursion is not representable by the default regular automaton, so it is refused by name unless the bounded unroll is explicitly enabled. | [`tests/test_gbnf.py`](../tests/test_gbnf.py) and [`tests/test_gbnf_recursion.py`](../tests/test_gbnf_recursion.py) pin the layout, the reused-rule language, the default refusal, and the depth-bounded language. |
| `context-reduced` | [27B 8K tandem run, 2026-11-12](benchmarks/2026-11-12-i7-8086k-rtx4060ti-tandem/27B-8K.md) | A caller asks for 65,536 tokens, the loader allocates 37,120, and the run is later quoted as a 65,536-token result. | The loader clamps the context to device memory. Early benchmark rows recorded the requested number without the actual one. | `bench --json` records both `ctx_requested` and `ctx_reduced` ([`tests/test_bench_json.py`](../tests/test_bench_json.py)); `kindi plan` reports the fit and the refusal reason. The run page records the actual 37,120. |
| `truncated-tool` | 2026-11-15 DeepSeek DSML cut-off conformance run ([`tests/test_tool_call_conformance.py`](../tests/test_tool_call_conformance.py)) | A stream cut inside a tool-call block leaks raw markup into `content`, or a partial call parses as a valid call with missing arguments. | The parser could accept an incomplete invoke or read a cut inside a value as a complete one. | The conformance suite requires truncated calls to stay out of `tool_calls`, never leak markup into content, and return an unclosed partial where the backend documents one. |

## How to use this page

- For a reply, `finish: length` means truncated. If `content` is empty and `reasoning` is non-empty,
  report an unfinished thought (budget exhaustion or EOS) rather than retrying with it as the prompt.
- For a stop request, do not assume a stop inside a thinking block was honoured; the check is the
  first stop scan after the close.
- For a grammar, use `json_schema` when recursion is needed; a GBNF cycle is refused rather than
  silently truncated.
- For capacity, compare the actual context with the requested one (`ctx_reduced`); a reduced run is
  not evidence for the requested context.
- For tools, treat an unclosed block as a truncated call, never as a successful call with guessed
  arguments.
