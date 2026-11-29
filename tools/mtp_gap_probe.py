#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Diagnose a same-rows replay's row gap: are the inputs the same, or is the head's state?

Two sections, both CPU-only (numpy heads; no OpenCL device, no GPU, no model engine):

1. **inputs** - on the artifact's first round, the embedding row, the `hin` it is paired with and
   every norm and matrix as each head sees them: `mtp_cpu.Head` (reads the GGUF's `blk.64`) against
   `intel_mtp.Head` (reads the sidecar the Arc path uses). Their row outputs are then compared with
   the recorded row vector, so a gap can be attributed to the head, the input or the harness.
2. **ring** - the same stored rows driven through one replayed head twice: reset per prompt (what
   `score_drafts` does, and what `tools/mtp_same_rows.py replay` now does) and carried across prompts
   (what a replay without a per-prompt reset does). A discontinuity at the *start* of prompts 2/3 in
   the second column is the head's K/V ring, not the arithmetic.

Usage:

    python tools/mtp_gap_probe.py --pack ~/.kindi/packs/bonsai-2.5-27b-mtp \\
        --sidecar ~/.kindi/packs/bonsai-2.5-27b-mtp/mtp_blk64.npz \\
        --gguf ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \\
        --artifact docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/gate-q40.npz

It prints numbers and no verdict: the record of what was concluded is in
`docs/development/MTP-Q40-GAP-DIAGNOSIS-20261129.md`.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kindi import intel_layer, intel_mtp, mtp_cpu  # noqa: E402


class _Eng(object):
    """The minimum a head's `row()` needs: a fold input for the token and the pack's HB."""

    head_name = "output.weight"
    ylog_n = 1
    head_off = 0

    def __init__(self, pack, hb):
        self.pack, self.HB = pack, hb

    def gemv_rows(self, name, rows, x):
        return np.zeros(int(rows[1]), np.float32)


def _pack_bits(pack):
    bc = json.load(open(os.path.join(pack, "bcodes_index.json"), encoding="utf-8"))["tensors"]
    bcodes = np.memmap(os.path.join(pack, "bcodes.bin"), dtype=np.uint8, mode="r")
    dpm16 = np.fromfile(os.path.join(pack, "dpm.bin"), dtype=np.uint8).view("<f2")
    man = json.load(open(os.path.join(pack, "kindi_pack.json"), encoding="utf-8"))
    signs = {int(k): np.fromfile(os.path.join(pack, "signs_%d.f32" % int(k)), dtype=np.float32)
             for k in (5120, 6144, 17408)}
    return bc, bcodes, dpm16, man, signs


def _load_artifact(path):
    with np.load(path) as z:
        meta = json.loads(str(z["meta_json"]))
        prompts = []
        i = 0
        while "ids_%d" % i in z.files:
            prompts.append({
                "ids": [int(t) for t in np.asarray(z["ids_%d" % i])],
                "tokens": [int(t) for t in np.asarray(z["tokens_%d" % i])],
                "resid": np.array(z["resid_%d" % i], dtype=np.float64),
                "rowvec": np.array(z["rowvec_%d" % i], dtype=np.float64),
            })
            i += 1
    return meta, prompts


def _draft_gaps(head, prompts, k, reset):
    """Per prompt: (first-round gap, worst gap, worst round) against the recorded vectors."""
    out = []
    for p in prompts:
        if reset:
            head.reset()
        gaps = []
        for r in range(len(p["tokens"]) - 1):
            seen = []
            orig = head.row

            def spy(emb, hin, pos, _o=orig, _s=seen):
                tok, vec = _o(emb, hin, pos)
                _s.append(np.array(vec, np.float64))
                return tok, vec
            head.row = spy
            try:
                head.draft(p["ids"] + p["tokens"][:r + 1], p["resid"][r], k=k)
            finally:
                head.row = orig
            gaps.append(float(np.abs(seen[0] - p["rowvec"][r]).max()))
        out.append((gaps[0], max(gaps), int(np.argmax(gaps))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--gguf", default=None, help="the -mtp GGUF the pack was converted from")
    ap.add_argument("--artifact", required=True, help="a gate .npz (tools/mtp_same_rows.py replay)")
    ap.add_argument("--mode", default="q40", choices=("q40", "i8"))
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args(argv)

    bc, bcodes, dpm16, man, signs = _pack_bits(a.pack)
    hb = int(man.get("hadamard_block") or 512)
    D = 5120  # the 27B blk.64 head; the artifact's row width is checked against it below
    meta, prompts = _load_artifact(a.artifact)
    if prompts[0]["rowvec"].shape[1] != D:
        raise SystemExit("kindi: this probe is the 27B head (D=%d), the artifact is %d"
                         % (D, prompts[0]["rowvec"].shape[1]))

    def embed(tok):
        return intel_layer._row(bcodes, dpm16, bc["token_embd.weight"], int(tok)).astype(np.float32)

    eng = _Eng(a.pack, hb)
    arc = intel_mtp.open_head(a.sidecar, eng, embed, signs[D], hb, k=a.k, mode_name=a.mode,
                              log=lambda *x: None)

    p0 = prompts[0]
    q = len(p0["ids"]) - 1
    tok = p0["tokens"][0]
    hin = p0["resid"][0]
    ref = p0["rowvec"][0]

    print("artifact: %s (mode %s, %d prompts)" % (os.path.basename(a.artifact),
                                                 meta.get("replay_mode"), len(prompts)))
    print("round 0: q=%d tok=%d  max|hin|=%.3f  max|rowvec|=%.3f" % (q, tok, np.abs(hin).max(),
                                                                      np.abs(ref).max()))

    emb_arc = embed(tok)
    print("\n[inputs]")
    print("  embedding row        max|e|=%.6f  (the pack row the Arc path reads)" % np.abs(emb_arc).max())
    print("  hin                  shape %s  max|hin|=%.3f" % (np.asarray(hin).shape, np.abs(hin).max()))
    print("  artemis hidden mode  arc=%s" % arc.hidden)

    _, out_arc = arc.row(emb_arc, hin, q)
    print("  arc row vs recorded  %.3e  (relative %.3e)"
          % (np.abs(out_arc - ref).max(), np.abs(out_arc - ref).max() / np.abs(ref).max()))

    if a.gguf:
        cpu = mtp_cpu.Head(a.gguf, _Eng(a.pack, hb), k=a.k)
        emb_cpu = cpu._embed(tok)
        print("  artifact hidden mode cpu=%s" % cpu.hidden)
        print("  embedding row         cpu vs arc maxdiff %.3e  (equal %s)"
              % (np.abs(emb_cpu - emb_arc).max(), np.array_equal(emb_cpu, emb_arc)))
        print("  hin -> _hin           cpu vs arc maxdiff %.3e"
              % np.abs(cpu._hin(hin) - arc._hin(hin)).max())
        hc = cpu._rms(hin, cpu.n["h_norm"])
        ha = arc._rms(hin, arc.n["h_norm"])
        print("  hin -> h_norm         cpu vs arc maxdiff %.3e  (max|h|=%.3f)"
              % (np.abs(hc - ha).max(), np.abs(hc).max()))
        bad = [(key, float(np.abs(np.asarray(cpu.n[key], np.float32)
                                 - np.asarray(arc.n[key], np.float32)).max()))
               for key, _ in mtp_cpu.NORMS
               if cpu.n[key].shape != arc.n[key].shape
               or not np.array_equal(np.asarray(cpu.n[key], np.float32),
                                     np.asarray(arc.n[key], np.float32))]
        print("  norms                 %d/%d identical%s" % (len(mtp_cpu.NORMS) - len(bad), len(mtp_cpu.NORMS),
                                                              ("; " + str(bad)) if bad else ""))
        bad = []
        for key, _ in mtp_cpu.MATS:
            raw, rows, cols = cpu.w[key]
            if not np.array_equal(mtp_cpu.q4_dequant(raw, rows, cols), arc.f32[key]):
                bad.append(key)
        print("  matrices              %d/%d identical%s" % (len(mtp_cpu.MATS) - len(bad), len(mtp_cpu.MATS),
                                                              ("; " + str(bad)) if bad else ""))
        _, out_cpu = cpu.row(emb_cpu, hin, q)
        print("  cpu row vs recorded  %.3e   cpu vs arc %.3e"
              % (np.abs(out_cpu - ref).max(), np.abs(out_cpu - out_arc).max()))

    print("\n[ring] the same rows through one replayed head, %d prompts x %d rounds"
          % (len(prompts), len(prompts[0]["tokens"]) - 1))
    for label, reset in (("reset per prompt (score_drafts)", True),
                         ("no reset (pre-fix replay)", False)):
        head = intel_mtp.open_head(a.sidecar, eng, embed, signs[D], hb, k=a.k, mode_name=a.mode,
                                   log=lambda *x: None)
        gaps = _draft_gaps(head, prompts, a.k, reset)
        worst = max(gaps, key=lambda g: g[1])
        print("  %-32s first round per prompt: %s | worst %.3e (prompt %d round %d)"
              % (label, ", ".join("%.3e" % g[0] for g in gaps), worst[1],
                 gaps.index(worst), worst[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
