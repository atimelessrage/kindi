"""The Arc attention evidence contract: schema + cross-path token identity.

Requirement basis (not implementation): DEC-0001 keeps the exact greedy path
as the default contract, and every attention benchmark page gates on one
property -- the device paths must reproduce the K7 host path's tokens. These
tests pin that property over the committed evidence, plus the schema that
makes the evidence checkable at all (consecutive positions, positive timings,
an unbroken greedy chain). They read only committed ``run-*.json`` files:
CPU-only, no device, no model runs. A truncated or mixed-up evidence file
fails here instead of silently entering a default-flip argument.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-half8",
    "2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-short",
    "2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-4k",
    "2026-11-27-i7-8086k-arc-a770-bonsai25-27b-attn-longctx",
    "2026-11-27-i7-8086k-arc-a770-bonsai25-27b-attn-fused",
    "2026-11-27-i7-8086k-arc-a770-bonsai25-27b-attn-online",
]


def _runs(page):
    files = sorted((ROOT / "docs" / "benchmarks" / page).glob("run-*.json"))
    assert files, "no evidence runs in %s" % page
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in files]


def test_every_run_has_a_checkable_schema():
    """Tokens are non-empty ints, steps carry pos/tok/got_tok/ms, positions
    run consecutively, every step took positive time."""
    for page in PAGES:
        for path, run in _runs(page):
            toks = run["tokens"]
            assert isinstance(toks, list) and len(toks) > 0, path
            assert all(isinstance(t, int) for t in toks), path
            steps = run["steps"]
            assert isinstance(steps, list) and len(steps) == len(toks), path
            for i, s in enumerate(steps):
                assert isinstance(s["ms"], (int, float)) and s["ms"] > 0, (path, i)
                for key in ("pos", "tok", "got_tok"):
                    assert isinstance(s[key], int), (path, i, key)
            poss = [s["pos"] for s in steps]
            assert poss == list(range(poss[0], poss[0] + len(poss))), (path, poss)


def test_every_greedy_chain_is_unbroken():
    """Each step's output token is the next step's input token; the recorded
    token list matches what the steps produced."""
    for page in PAGES:
        for path, run in _runs(page):
            steps = run["steps"]
            for prev, nxt in zip(steps, steps[1:], strict=False):
                assert prev["got_tok"] == nxt["tok"], path
            assert [s["got_tok"] for s in steps] == run["tokens"], path


def test_same_page_runs_share_one_prompt_and_one_token_sequence():
    """Same prompt in, same tokens out, on every path: this is the gate the
    default-flip argument rests on, pinned as a property of the evidence."""
    for page in PAGES:
        runs = _runs(page)
        prompts = set()
        for _path, run in runs:
            if isinstance(run.get("prefix"), list):
                prompts.add(tuple(run["prefix"]))
            elif isinstance(run.get("prompt"), str):
                prompts.add(run["prompt"])
        # At most one prompt per page; empty means the page's schema carries no
        # prompt text (the custom 4k schema records only the token count).
        assert len(prompts) <= 1, (page, len(prompts))
        seqs = {tuple(run["tokens"]) for _, run in runs}
        assert len(seqs) == 1, (page, [list(s)[:4] for s in seqs])


def test_short_page_has_three_clean_rounds():
    """The post-half8 short-context A/B claims 3 runs with tight ranges; pin
    the round count and re-derive that every round is outlier-free (max step
    within 1.5x of the page median)."""
    page = "2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-short"
    runs = _runs(page)
    assert len(runs) == 9, len(runs)
    medians = [statistics.median(s["ms"] for s in run["steps"]) for _, run in runs]
    page_median = statistics.median(medians)
    for path, run in runs:
        worst = max(s["ms"] for s in run["steps"])
        assert worst < 1.5 * page_median, (path, worst, page_median)
