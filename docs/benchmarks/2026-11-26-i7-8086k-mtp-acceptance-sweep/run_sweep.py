"""Run docs/MTP-ACCEPTANCE-SWEEP.md's matrix: one 27B load per context, 8 commands each.

    python docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep/run_sweep.py

Contexts run in order 512, 8192, 24576. A context the engine refuses or cannot fit is
recorded in `status.json` with its error and the run carries on with the next one, so the
page can name the largest ctx that actually ran.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PACK = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b")
GGUF = os.path.expanduser("~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
PLAN = ((512, "cmds.jsonl"), (8192, "cmds-spot.jsonl"), (24576, "cmds-spot.jsonl"))

status = {}
for ctx, cmds in PLAN:
    out = os.path.join(HERE, "out-%d.jsonl" % ctx)
    log = open(os.path.join(HERE, "run-%d.log" % ctx), "w", encoding="utf-8")
    t0 = time.time()
    rc = subprocess.call([sys.executable, os.path.join(ROOT, "tools", "mtp_cpu_probe.py"),
                          "--pack", PACK, "--gguf", GGUF, "--commands", os.path.join(HERE, cmds),
                          "--out", out, "--ctx", str(ctx), "--threads", "6"],
                         stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    log.close()
    rows = 0
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            rows = sum(1 for line in f if line.strip())
    status[str(ctx)] = {"rc": rc, "rows": rows, "seconds": round(time.time() - t0, 1),
                        "commands": cmds, "log": "run-%d.log" % ctx}
    print(ctx, status[str(ctx)], flush=True)
    with open(os.path.join(HERE, "status.json"), "w", encoding="utf-8") as f:
        json.dump(status, f, indent=1)
