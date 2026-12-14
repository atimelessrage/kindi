#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run a short Qwen4-35B-A3B reference forward with its routed experts on an Intel Arc card.

This is the Qwen4 member of the Arc reference tools (``tools/dory_reference.py`` is the
Dory one).  The dense path, attention, the shared expert and sampling stay in
``kindi.qwen4exp_ref``; the routed gate/up/down experts of every layer run on the A770
through :class:`kindi.qwen4exp_arc.ArcExperts`, which keeps a bounded hot set in the
card's memory and evicts the least recently used expert.  It is a reference path: there
is no server, prompt cache or speculative decode, and a speed number from it is not a
serving claim.

    python tools/qwen4_arc_reference.py --model /path/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
        --device Arc --prompt "The capital of France is" --n-new 4 --hot-gb 10

Both the official 3-shard Q4_K_M file and Unsloth's 2-part IQ4_NL file are accepted; the
latter carries its MTP block as blk.40 and ``nextn_predict_layers=1``, which the reference
subtracts from the main-layer count.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from kindi.gguf import GGUF  # noqa: E402
from kindi.lightning_tokenizer import LightningTokenizer  # noqa: E402


def _ids(text, model_path):
    kv = GGUF(model_path).kv
    tok = LightningTokenizer(kv, user_defined=True)
    ids = tok.encode(text)
    return tok, ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model", required=True, help="any shard of the Qwen4 GGUF")
    ap.add_argument("--device", default="Arc", help="Intel OpenCL device name (default: Arc)")
    ap.add_argument("--hot-gb", type=float, default=None,
                    help="expert hot-set budget in GiB (default: a quarter of device memory "
                         "kept free, 2-4 GiB, max 13; "
                         "KINDI_QWEN4_HOT_GB overrides)")
    ap.add_argument("--prompt", default=None, help="raw prompt text (no chat template)")
    ap.add_argument("--ids", default=None, help="comma-separated token ids; overrides --prompt")
    ap.add_argument("--n-new", type=int, default=4, help="greedy tokens to generate (default: 4)")
    ap.add_argument("--json", action="store_true", help="print a machine-readable result")
    a = ap.parse_args(argv)
    if a.n_new < 1:
        ap.error("--n-new must be at least 1")
    ids = None
    tok = None
    if a.ids:
        ids = [int(x) for x in a.ids.replace(" ", "").split(",") if x]
        if a.prompt:
            ap.error("--ids and --prompt are alternatives")
    elif a.prompt:
        tok, ids = _ids(a.prompt, a.model)
    else:
        ap.error("one of --prompt or --ids is required")
    if not ids:
        ap.error("the prompt encoded to no tokens")

    from kindi import qwen4exp_ref

    t0 = time.time()
    model = qwen4exp_ref.Model(a.model)
    t_load = time.time() - t0
    from kindi.qwen4exp_arc import ArcExperts
    experts = ArcExperts(model, device_name=a.device, hot_gb=a.hot_gb,
                         log=lambda *line: print(*line, file=sys.stderr))
    object.__setattr__(model, "cpu_experts", experts)
    try:
        tokens, t_prompt, times = model.generate(ids, a.n_new)
        stats = experts.stats()
    finally:
        experts.close()
    text = tok.decode(tokens) if tok is not None else None
    result = {
        "model": os.path.abspath(a.model),
        "layers": model.L,
        "prompt_ids": list(ids),
        "tokens": list(tokens),
        "text": text,
        "load_s": round(t_load, 3),
        "prompt_s": round(t_prompt, 3),
        "token_s": [round(t, 3) for t in times],
        "hot": stats,
        "device": a.device,
        "reference": True,
    }
    if a.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("model: %s" % result["model"])
        print("layers: %d (MTP block excluded)" % result["layers"])
        print("prompt tokens: %s" % result["prompt_ids"])
        print("new tokens: %s%s" % (result["tokens"], "" if text is None else "  %r" % text))
        print("load %.2f s, prompt %.2f s, decode %s s"
              % (t_load, t_prompt, ", ".join("%.3f" % t for t in times) or "-"))
        print("expert hot set: %s" % json.dumps(stats, sort_keys=True))
        print("reference path: dense/attention/shared expert on the host; routed experts on %s" % a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
