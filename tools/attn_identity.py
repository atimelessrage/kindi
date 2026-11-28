# SPDX-License-Identifier: AGPL-3.0-only
"""K7-vs-fused token-identity probe on a natural (non-repetitive) prompt slice.

Takes the first --ntok tokens of a repo doc, decodes 16 tokens, records tokens
plus timings. The path comes from KINDI_INTEL_ATTN_FUSED=1 (vs K7 default) env
only; no default changes in code:

    python tools/attn_identity.py --doc docs/MTP.md --ntok 1050 --out /tmp/p1-k7.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python tools/attn_identity.py --doc docs/MTP.md --ntok 1050 --out /tmp/p1-fused.json

Exit 0 always; the identity verdict is left to the scorer (this script never
compares arms, and drafts nothing -- both arms run the plain greedy path).
Run probes sequentially, never against another device job.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kindi import intel_step  # noqa: E402

PACK = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b")


def log(*m):
    print(*m, flush=True)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0] if (__doc__ or "").strip() else "")
    ap.add_argument("--doc", required=True, help="prompt source (repo-relative ok)")
    ap.add_argument("--ntok", type=int, default=1050)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()
    doc = args.doc if os.path.isabs(args.doc) else os.path.join(ROOT, args.doc)
    tok = intel_step.load_tokenizer(args.pack)
    with open(doc, encoding="utf-8", errors="replace") as f:
        ids = [int(t) for t in tok.encode(f.read())][:args.ntok]
    assert len(ids) == args.ntok, (len(ids), args.ntok)
    ttr = len(set(ids)) / len(ids)
    stop = intel_step._stop_ids(tok)
    log("identity probe: %s toks=%d ttr=%.3f attn=%s fused=%s -> %s"
        % (args.doc, len(ids), ttr, os.environ.get("KINDI_INTEL_ATTN", "0"),
           os.environ.get("KINDI_INTEL_ATTN_FUSED", "0"), args.out))
    r = intel_step.ArcStep(args.pack, device_name="Arc", ctx=args.ctx)
    t0 = time.perf_counter()
    pos = 0
    for t in ids[:-1]:
        r.step(int(t), pos, head=False)
        pos += 1
    prefill_s = time.perf_counter() - t0
    cur, out, steps = int(ids[-1]), [], []
    for _ in range(args.tokens):
        t0 = time.perf_counter()
        h = r.step(cur, pos, head=False)
        r._norm_fold(h, "output_norm.weight")
        if r.use_argmax:
            bufs, _ = r._gemv_launch([r.head])
            got, _ = r._argmax_device(bufs[0], r.vocab)
        else:
            got = int(np.argmax(r._gemv(r.head)))
        ms = (time.perf_counter() - t0) * 1e3
        steps.append({"pos": pos, "tok": cur, "got_tok": int(got),
                      "ms": round(ms, 3)})
        out.append(int(got))
        pos += 1
        cur = int(got)
        if got in stop:
            break
    ms_all = [s["ms"] for s in steps]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"doc": args.doc, "prefix": len(ids), "ttr": round(ttr, 4),
                   "tokens": out, "steps": steps,
                   "prefill_s": round(prefill_s, 1),
                   "ms_per_step": round(sum(ms_all) / len(ms_all), 3),
                   "attn_env": os.environ.get("KINDI_INTEL_ATTN", "0"),
                   "fused_env": os.environ.get("KINDI_INTEL_ATTN_FUSED", "0")}, f)
    log("done %s toks=%s prefill=%.0fs ms/step=%.1f"
        % (args.out, out, prefill_s, sum(ms_all) / len(ms_all)))
    r.finish()


if __name__ == "__main__":
    main()
