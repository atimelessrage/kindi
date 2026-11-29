"""Gate 1 of docs/MTP-ACCEPTANCE-SWEEP.md: does the acceptance model predict the measured loop?

The sweep measures acceptance with the head seeded (its 13.9% configuration). The batched loop
`kindi.mtp_cpu.speculative_decode` does not seed - it drafts from the main model's residual each
round - so the two numbers cannot be compared directly. This script therefore runs both halves on
the *same* configuration: `score_drafts` gives the per-offset acceptance the model needs,
E[T] = 1 + a0 + a0*a1 + ..., predicted tok/s = E[T] / verify_row_s (the scored run's own row
time, drafting included), and `speculative_decode` gives the measured tok/s of the loop that
would actually run, prefill excluded from both sides.

    python docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep/fidelity.py

Scored on family A, k = 1 and k = 4, ctx 512 - the cells the plan's decision turns on. One load.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from kindi import cpu, mtp_cpu, tokenizer  # noqa: E402

PACK = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b")
GGUF = os.path.expanduser("~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
CTX, TOKENS, KS = 512, 16, (1, 4)
FAM = json.load(open(os.path.join(HERE, "families.json"), encoding="utf-8"))


def expected_tokens(pos):
    """E[T] = 1 + a0 + a0*a1 + ... from the per-offset (accepted, offered) tallies."""
    e, prod = 1.0, 1.0
    for cell in pos:
        if not cell["offered"]:
            break
        a = cell["accepted"] / float(cell["offered"])
        prod *= a
        e += prod
    return e


def main():
    tk = tokenizer.Tok(json.load(open(os.path.join(PACK, "vocab.json"), encoding="utf-8")),
                       os.path.join(PACK, "merges.txt"))
    print("loading %s at ctx %d ..." % (os.path.basename(PACK), CTX), flush=True)
    eng = cpu.Engine(PACK, ctx=CTX, threads=6, log=print)
    head = mtp_cpu.Head(GGUF, eng, k=4, window=64, log=print)
    head.order, head.hidden, head.seed_enabled = "eh", "normed", False
    rows = []
    for k in KS:
        for text in FAM["A"]:
            ids = tk.encode(text)
            head.k = k
            n_rows = len(ids) - 1 + TOKENS
            t = time.time()
            scored, stats = mtp_cpu.score_drafts(eng, ids, TOKENS, head, k=k)
            scored_s = time.time() - t
            pos, depth = [], []
            for i in range(k):
                off = sum(c["offered"][i] for c in stats["pos"].values())
                acc = sum(c["matched"][i] for c in stats["pos"].values())
                pos.append({"offered": off, "accepted": acc})
                depth.append(acc)
            verify_row_s = scored_s / n_rows
            e_t = expected_tokens(pos)
            predicted = e_t / verify_row_s
            t = time.time()
            for i, tok in enumerate(ids[:-1]):
                eng.feed(tok, i)
            prefill_s = time.time() - t
            t = time.time()
            out, spec = mtp_cpu.speculative_decode(eng, ids, TOKENS, head, k=k)
            total_s = time.time() - t
            measured = len(out) / max(total_s - prefill_s, 1e-9)
            rows.append({"ctx": CTX, "family": "A", "k": k, "prompt": text,
                         "pos": pos, "depth": depth, "expected_tokens": round(e_t, 3),
                         "verify_row_s": round(verify_row_s, 3),
                         "predicted_tok_s": round(predicted, 4),
                         "measured_tok_s": round(measured, 4),
                         "delta_pct": round(100.0 * (measured - predicted) / predicted, 1),
                         "spec_rate": round(spec["rate"], 4),
                         "spec_rounds": spec["rounds"], "spec_rows": spec["rows"],
                         "prefill_s": round(prefill_s, 3), "scored_s": round(scored_s, 3),
                         "total_s": round(total_s, 3)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    with open(os.path.join(HERE, "fidelity.json"), "w", encoding="utf-8") as f:
        json.dump({"ctx": CTX, "threads": 6, "tokens": TOKENS, "seeded": False,
                   "note": "gate 1: predicted = E[T]/verify_row_s from score_drafts, measured = "
                           "speculative_decode tok/s with prefill excluded from both",
                   "runs": rows}, f, indent=1)
    worst = max(abs(r["delta_pct"]) for r in rows)
    print("gate 1: worst |delta| %.1f%% -> %s" % (worst, "PASS" if worst <= 10 else "MISS"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
