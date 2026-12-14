#!/usr/bin/env python3
"""4K saved-opening check for one Arc pack: save at 4,095 tokens, restore, decode.

The 2K server gate saves a four-token opening, so it does not exercise a long K/V
restore.  This script feeds 4,095 deterministic tokens, saves that opening to
disk, resets the engine, **scribbles a few device K/V rows to zero**, loads the opening, reads one K row back and compares it with the host row byte for
byte, and requires the next two greedy ids and the full logits to match the
uninterrupted run.  The scribble makes a skipped device upload fail: without it
the device rows still hold the first branch's values.

It is a state-restore check, not a CPU oracle: CPU exactness at 2K is
`tests/test_intel_server.py`.  The prompt is pseudo-random over the vocabulary,
so it can contain special tokens; the comparison is against the same engine.

    KINDI_ARC_PACK=~/.kindi/packs/bonsai-4b python check-opening-4k.py

Exit 0 means the restore reproduced the uninterrupted run.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

PACK = os.environ.get("KINDI_ARC_PACK")
CTX = 8192
PREFIX = 4095
SCRIBBLE_ROWS = (0, 2048, PREFIX - 1)


def _scribble_kv(step):
    """Write zeros over a few visible K/V rows of every attention layer."""
    head = step.NKV * step.HD
    stride = step.ctx * head * 2
    zeros = np.zeros(head, dtype=np.uint16)
    written = 0
    for ai in range(len(step.attn_layers)):
        for row in SCRIBBLE_ROWS:
            for buf in (step.Kdev, step.Vdev):
                step.dev.write_bytes(buf, zeros, "clEnqueueWriteKVScribble",
                                     blocking=True, offset=ai * stride + row * head * 2)
                written += 1
    return written


def _device_row_matches(step, row):
    """Read one K/V row back from the device and compare it to the host mirror."""
    head = step.NKV * step.HD
    stride = step.ctx * head * 2
    il = step.attn_layers[0]
    raw = step.dev.read_bytes(step.Kdev, head * 2, "clEnqueueReadKVCheck",
                              offset=row * head * 2)
    got = np.frombuffer(raw, dtype=np.uint16)
    want = np.ascontiguousarray(step.Kc[il][row]).reshape(-1).view(np.uint16)
    return bool(np.array_equal(got, want)), int(got.size)


def main():
    if not PACK:
        print("set KINDI_ARC_PACK to a measured Bonsai pack")
        return 2
    os.environ.setdefault("KINDI_DEVICE", "intel")
    from kindi import cache, intel_engine

    with open(os.path.join(PACK, "vocab.json"), encoding="utf-8") as handle:
        vocab = len(json.load(handle))
    ids = np.random.RandomState(20261211).randint(0, vocab, PREFIX + 1).tolist()

    started = time.perf_counter()
    eng = intel_engine.ArcEngine(PACK, ctx=CTX, log=lambda *a, **k: None)
    load_s = time.perf_counter() - started
    step = eng.step_impl
    print("pack %s, ctx %d, vocab %d, load %.2f s"
          % (Path(PACK).name, CTX, vocab, load_s))
    print("NH %d, k %d" % (step.NH, step.attn_split))

    try:
        with tempfile.TemporaryDirectory(prefix="kindi-opening-4k-") as root:
            openings = cache.Openings(eng, root, 1, lambda *a, **k: None)
            t0 = time.perf_counter()
            for pos, tok in enumerate(ids[:PREFIX]):
                eng.feed(tok, pos)
            feed_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            openings.save(list(ids[:PREFIX]),
                          [m.copy() for m in eng.M], [c.copy() for c in eng.conv])
            save_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            first = eng.step(ids[PREFIX], PREFIX)
            logits = np.asarray(eng.ylog, dtype=np.float32).copy()
            step_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            second = eng.step(first, PREFIX + 1)
            second_s = time.perf_counter() - t0

            eng.reset()
            scribbled = _scribble_kv(step)
            t0 = time.perf_counter()
            p, _Ms, _Cs = openings.load(openings.key_of(list(ids[:PREFIX])))
            restore_s = time.perf_counter() - t0
            row_ok, row_len = _device_row_matches(step, SCRIBBLE_ROWS[0])
            t0 = time.perf_counter()
            back = eng.step(ids[PREFIX], PREFIX)
            back_logits = np.asarray(eng.ylog, dtype=np.float32)
            back_s = time.perf_counter() - t0
            back_second = eng.step(back, PREFIX + 1)

        dlogit = float(np.max(np.abs(logits.astype(np.float64)
                                     - back_logits.astype(np.float64))))
        calls = int(step.report.get("attn_split_calls", 0))
        checks = {
            "saved_prefix": p == PREFIX,
            "device_row": row_ok,
            "split_k": step.attn_split == 2 if step.NH == 16 else True,
            "split_ran": calls > 0,
            "same_id": back == first,
            "same_next_id": back_second == second,
            "logits_equal": dlogit <= 2e-3,
        }
        print("feed %.2f s, save %.2f s, step %.3f s (+%.3f s), "
              "scribbled %d K/V rows, restore %.2f s, step %.3f s"
              % (feed_s, save_s, step_s, second_s, scribbled, restore_s, back_s))
        print("device K row 0 read back: %s (%d f16 values), max |dlogit| %.3e"
              % ("match" if row_ok else "MISMATCH", row_len, dlogit))
        print("ids %d/%d, next %d/%d, split calls %d"
              % (first, back, second, back_second, calls))
        print("checks %s" % ("ok" if all(checks.values()) else checks))
        return 0 if all(checks.values()) else 1
    finally:
        eng.close()


if __name__ == "__main__":
    sys.exit(main())
