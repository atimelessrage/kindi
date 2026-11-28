# SPDX-License-Identifier: AGPL-3.0-only
"""4k attention-path A/B arm: full timed prefill + headed decode steps.

Reproduces one arm of the ~4k with/without-MTP comparison (the K7 plain arm
lives at docs/benchmarks/2026-11-28-*-attn-4k/run-4k-plain.json). The path
comes from KINDI_INTEL_ATTN[/_FUSED] env only; no default changes in code:

    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python tools/attn_4k_ab.py --out bench-logs/attn4/run-fused-4k.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=0 python tools/attn_4k_ab.py --out bench-logs/attn4/run-split-4k.json

Same x270 primes prompt (4050 tokens), --ctx 8192, 16 headed decode steps.
Asserts token identity vs the plain baseline; the schema matches
run-4k-plain.json plus trunk/head split timings. Prefill dominates (~100 min
at 4k); run arms sequentially, never against another device job.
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

PACK = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b-mtp")
PROMPT = " ".join(["The first sixteen prime numbers are 2, 3, 5,"] * 270)


def log(*m):
    print(*m, flush=True)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0] if (__doc__ or "").strip() else "")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()
    plain_path = os.path.join(
        ROOT, "docs", "benchmarks",
        "2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-4k", "run-4k-plain.json")
    want = [int(t) for t in json.load(open(plain_path, encoding="utf-8"))["tokens"]]
    tok = intel_step.load_tokenizer(args.pack)
    ids = [int(t) for t in tok.encode(PROMPT)]
    assert len(ids) == 4050, len(ids)
    stop = intel_step._stop_ids(tok)
    log("4k A/B arm: prompt=%d ctx=%d decode=%d attn=%s fused=%s -> %s"
        % (len(ids), args.ctx, args.tokens, os.environ.get("KINDI_INTEL_ATTN", "0"),
           os.environ.get("KINDI_INTEL_ATTN_FUSED", "0"), args.out))
    r = intel_step.ArcStep(args.pack, device_name="Arc", ctx=args.ctx)
    t0 = time.perf_counter()
    pos = 0
    for t in ids[:-1]:
        r.step(int(t), pos, head=False)
        pos += 1
    prefill_s = time.perf_counter() - t0
    log("prefill %.0fs (%.2f tok/s)" % (prefill_s, len(ids) / prefill_s))
    cur, out, steps, t_trunk, t_head = int(ids[-1]), [], [], [], []
    for _ in range(args.tokens):
        t0 = time.perf_counter()
        h = r.step(cur, pos, head=False)
        t_trunk.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        r._norm_fold(h, "output_norm.weight")
        if r.use_argmax:
            bufs, _ = r._gemv_launch([r.head])
            got, _ = r._argmax_device(bufs[0], r.vocab)
        else:
            got = int(np.argmax(r._gemv(r.head)))
        t_head.append((time.perf_counter() - t0) * 1e3)
        ms = t_trunk[-1] + t_head[-1]
        steps.append({"pos": pos, "tok": cur, "got_tok": int(got),
                      "ms": round(ms, 3), "enqueues": r.dev.enqueues})
        out.append(int(got))
        pos += 1
        cur = int(got)
        log("step pos=%d tok=%d ms=%.0f (trunk %.0f + head %.0f)"
            % (pos - 1, cur, ms, t_trunk[-1], t_head[-1]))
        if got in stop:
            break
    assert out == want, "token identity broken: %s vs %s" % (out, want)
    log("token identity vs 4k-plain: exact (%d/%d)" % (len(out), len(want)))
    ms_all = [s["ms"] for s in steps]
    res = {"prefix": len(ids), "tokens": out, "steps": steps,
           "prefill_s": round(prefill_s, 1),
           "prefill_tok_s": round(len(ids) / prefill_s, 2),
           "ms_per_step": round(sum(ms_all) / len(ms_all), 3),
           "tok_s": round(1000.0 / (sum(ms_all) / len(ms_all)), 3),
           "trunk_ms_per_step": round(sum(t_trunk) / len(t_trunk), 3),
           "head_ms_per_step": round(sum(t_head) / len(t_head), 3),
           "attn_env": os.environ.get("KINDI_INTEL_ATTN", "0"),
           "fused_env": os.environ.get("KINDI_INTEL_ATTN_FUSED", "0")}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    log("decode %.1f ms/step (trunk %.1f + head %.1f) -> %.3f tok/s"
        % (res["ms_per_step"], res["trunk_ms_per_step"],
           res["head_ms_per_step"], res["tok_s"]))
    r.finish()
    log("done %s" % args.out)


if __name__ == "__main__":
    main()
