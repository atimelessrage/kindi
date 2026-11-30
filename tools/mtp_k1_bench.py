# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the Bonsai 2.5 27B MTP head for one guessed next token (k=1).

The existing MTP acceptance runs use k=4 and report an *implied* k=1 rate from the depth
histogram.  This tool measures k=1 directly, with the real ``-mtp`` head, and times the
2-row batched verify that CP1's ``kc_step_batch`` provides.  Plain greedy decode and one
drafted token per round run on the same engine; every token is compared with plain decode.
No speedup is claimed without the recorded ratio.

    python tools/mtp_k1_bench.py --pack ~/.kindi/packs/bonsai-2.5-27b \\
        --gguf ../Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --tokens 16 --out k1.json

The 27B load is minutes on the measured host (docs/CPU-SUPPORT.md); the run itself is short.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kindi import cpu, mtp_cpu, tokenizer  # noqa: E402

PROMPTS = ("In one sentence: what is a ternary weight?",
           "2 + 2 = ? Answer with the number only.",
           "Name three colours and stop.")


def _tok(pack):
    with open(os.path.join(pack, "vocab.json"), encoding="utf-8") as f:
        return tokenizer.Tok(json.load(f), os.path.join(pack, "merges.txt"))


def _feed(eng, ids):
    eng.reset()
    for pos, tok in enumerate(ids[:-1]):
        eng.feed(int(tok), pos)


def _calibrate(eng, ids, reps=3):
    """Plain step vs a 2-row pass at the same position (CP1 at T=2), on distinct rows.

    The loop's pair is `[pending, draft]`; two copies of one token measure the same GEMV
    shape but not the embedding/row paths, so use the previous prompt token as the second
    row and take the mean of ``reps`` resets.  This is a shape calibration, not a verify.
    """
    q = len(ids) - 1
    tok = int(ids[-1])
    tok2 = int(ids[-2]) if len(ids) > 1 else (tok + 1) % 1000
    if tok2 == tok:
        tok2 = (tok + 1) % 1000
    one, two = [], []
    for _ in range(max(1, int(reps))):
        _feed(eng, ids)
        t0 = time.perf_counter()
        eng.step(tok, q)
        one.append((time.perf_counter() - t0) * 1000.0)
        _feed(eng, ids)
        t0 = time.perf_counter()
        eng.step_batch([tok, tok2], q)
        two.append((time.perf_counter() - t0) * 1000.0)
    eng.reset()
    one_ms, two_ms = sum(one) / len(one), sum(two) / len(two)
    return {"one_step_ms": one_ms, "two_row_ms": two_ms,
            "two_row_cost_in_plain_rows": (two_ms / one_ms) if one_ms else None,
            "rows": 2, "reps": len(one), "one_step_samples_ms": one,
            "two_row_samples_ms": two}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--gguf", required=True, help="the -mtp GGUF the head is read from")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.tokens < 1:
        ap.error("--tokens must be positive")

    def log(*m):
        print(*m, flush=True)

    t0 = time.time()
    eng = cpu.Engine(a.pack, ctx=a.ctx, threads=a.threads, log=log)
    load_s = time.time() - t0
    head = mtp_cpu.Head(a.gguf, eng, k=1, window=a.window, log=log)
    tk = _tok(a.pack)
    runs = []
    for text in (a.prompt or PROMPTS):
        ids = tk.encode(text)
        plain_rows = _calibrate(eng, ids)
        t0 = time.time()
        plain = eng.generate(ids, a.tokens)
        plain_s = time.time() - t0
        t0 = time.time()
        spec, stats = mtp_cpu.speculative_decode(eng, ids, a.tokens, head, k=1)
        spec_s = time.time() - t0
        exact = spec == plain
        rounds = stats["rounds"]
        plain_tok_s = len(plain) / plain_s if plain_s else 0.0
        spec_tok_s = len(spec) / spec_s if spec_s else 0.0
        per_round_tok = (len(spec) / rounds) if rounds else 0.0
        verify_ms = stats["batch_ms"] / rounds if rounds else None
        draft_ms = ((spec_s * 1000.0) - stats["batch_ms"] - stats["rollback_ms"]) / rounds \
            if rounds else None
        run = {
            "prompt": text, "ids": ids, "tokens": len(spec),
            "plain_ids": plain, "spec_ids": spec, "exact": exact,
            "plain_s": plain_s, "spec_s": spec_s,
            "plain_tok_s": plain_tok_s, "spec_tok_s": spec_tok_s,
            "speedup": (plain_s / spec_s) if spec_s else 0.0,
            "rounds": rounds, "offered": stats["offered"], "matched": stats["matched"],
            "rate": stats["rate"], "depth": stats["depth"],
            "tokens_per_round": per_round_tok,
            "batch_ms": stats["batch_ms"], "rollback_ms": stats["rollback_ms"],
            "verify_ms_per_round": verify_ms, "draft_ms_per_round": draft_ms,
            "rows": stats["rows"], "kept": stats["kept"],
            "calibration": plain_rows,
        }
        runs.append(run)
        log("%-44s exact=%s  plain %.2f tok/s  k=1 %.2f tok/s (%.3fx)  accept %d/%d  %.2f tok/round"
            % (text[:44], exact, plain_tok_s, spec_tok_s, run["speedup"],
               stats["matched"], stats["offered"], per_round_tok))
        log("  reply: %r" % (tk.decode(spec)[:120],))

    offered = sum(r["offered"] for r in runs)
    matched = sum(r["matched"] for r in runs)
    exact = sum(1 for r in runs if r["exact"])
    doc = {
        "tool": "mtp_k1_bench", "pack": os.path.abspath(a.pack),
        "gguf": os.path.abspath(a.gguf), "tokens": a.tokens, "k": 1,
        "ctx": a.ctx, "threads": eng.threads, "window": a.window, "load_s": load_s,
        "prompts": len(runs), "exact": exact,
        "offered": offered, "matched": matched,
        "rate": (matched / float(offered)) if offered else 0.0,
        "depth": [sum(r["depth"][0] for r in runs if r["depth"])] if offered else [],
        "runs": runs,
        "mean_speedup": sum(r["speedup"] for r in runs) / len(runs) if runs else 0.0,
        "mean_plain_tok_s": sum(r["plain_tok_s"] for r in runs) / len(runs) if runs else 0.0,
        "mean_spec_tok_s": sum(r["spec_tok_s"] for r in runs) / len(runs) if runs else 0.0,
        "two_row_cost_mean": (sum(r["calibration"]["two_row_cost_in_plain_rows"] for r in runs)
                              / len(runs)) if runs else 0.0,
        "note": ("one plain step vs one distinct-row 2-row pass, 3 reps per prompt, at the "
                 "first prompt position; the loop's verifier is kindi/kcpu.c kc_step_batch"),
    }
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        log("wrote %s" % a.out)
    log("k=1: %d/%d exact, accepted %d/%d (%.1f%%), %.2fx mean, %.2f -> %.2f tok/s"
        % (exact, len(runs), matched, offered, 100.0 * doc["rate"], doc["mean_speedup"],
           doc["mean_plain_tok_s"], doc["mean_spec_tok_s"]))
    if exact != len(runs):
        log("FAIL: the speculative run's tokens differ from generate()")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
