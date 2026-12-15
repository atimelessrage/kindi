#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run one real Qwen4 5-id forward with two injected device allocation failures.

The failure is raised at ``Q4KMatVec.add`` -- the first gate/up expert upload --
with the same OpenCL status text a full card returns.  The real 35B GGUF and the
real A770 do the work; this checks ``ArcExperts``' first halve-and-retry and second
disable-and-stream branches on hardware.  It does not exhaust the card for real;
that limit is stated in the page README.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kindi import qwen4exp_ref  # noqa: E402
from kindi.gguf import GGUF  # noqa: E402
from kindi.lightning_tokenizer import LightningTokenizer  # noqa: E402
from kindi.qwen4exp_arc import ArcExperts  # noqa: E402

DEFAULT_MODEL = os.path.expanduser("~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf")
PROMPT = "The capital of France is"
IDS = [760, 6511, 314, 9338, 369]
N_NEW = 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="Arc")
    ap.add_argument("--hot-gb", type=float, default=1.0)
    ap.add_argument("--fails", type=int, default=2,
                    help="how many consecutive Q4KMatVec.add calls raise the OOM text")
    a = ap.parse_args(argv)
    if not os.path.isfile(a.model):
        raise SystemExit("model not found: %s" % a.model)
    if a.fails < 1:
        raise SystemExit("--fails must be at least 1")

    tok = LightningTokenizer(GGUF(a.model).kv, user_defined=True)
    ids = tok.encode(PROMPT)
    if ids != IDS:
        raise SystemExit("prompt ids changed: %r" % (ids,))

    t0 = time.time()
    model = qwen4exp_ref.Model(a.model)
    load_s = time.time() - t0
    experts = ArcExperts(model, device_name=a.device, hot_gb=a.hot_gb,
                         log=lambda *line: print(*line, file=sys.stderr))
    pending = [int(a.fails)]
    cls = type(experts.q4)
    original = cls.add

    def fail_then_original(self, *args, **kwargs):
        if pending[0] > 0:
            pending[0] -= 1
            raise ValueError("clCreateBuffer gate returned 0xfffffffc")
        return original(self, *args, **kwargs)

    cls.add = fail_then_original
    object.__setattr__(model, "cpu_experts", experts)
    try:
        tokens, prompt_s, times = model.generate(IDS, N_NEW)
        stats = experts.stats()
    finally:
        cls.add = original
        experts.close()

    injected = int(a.fails - pending[0])
    ok = (injected == a.fails and tokens == [11751, 13]
          and stats["oom_fallbacks"] == a.fails
          and stats["hot_gb"] == 0.0 and stats["experts"] == 0
          and stats["bytes"] == 0)
    result = {
        "model": os.path.abspath(a.model),
        "device": a.device,
        "prompt_ids": list(IDS),
        "tokens": list(tokens),
        "text": tok.decode(tokens),
        "load_s": round(load_s, 3),
        "prompt_s": round(prompt_s, 3),
        "token_s": [round(t, 3) for t in times],
        "injected_failures": injected,
        "hot": stats,
        "ok": bool(ok),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
