# SPDX-License-Identifier: AGPL-3.0-only
"""MTP same-rows replay with a re-scorable artifact (the 2026-11-27 lesson).

The 11-27 throwaway harness scored drafts live and kept only totals, so when the
stored draft lists later failed to reproduce the headline number there was no way
to re-derive anything. This script records everything one artifact per run:

- ``record``  (needs the CPU engine, the -mtp pack and the -mtp GGUF): greedy
  decode each prompt with ``mtp_cpu.score_drafts`` wrapped in a recording drafter,
  so the stored rows ARE the scored rows by construction. Stores per round the
  base position, the residual row, the head's row-output vector and the k=4 draft
  list, plus ids, model tokens and the run meta. Nothing is substituted, so the
  trajectory is plain greedy decode.
- ``replay``  (needs the Arc, the 27B pack and the sidecar): re-runs every stored
  row through ``intel_mtp.Head`` / ``I8Head`` and checks draft identity plus the
  row-vector band. Appends the Arc drafts and the identity count to the artifact.
- ``rescore`` (needs nothing but numpy): scores the stored k=4 draft lists at
  k=1, k=2 and k=4 under the exact ``score_drafts`` rule and prints offered /
  matched / depth / E[1+a] / verify-cost-model speedup. k=1 and k=2 are prefixes
  of the stored lists (``Head.draft`` extends sequentially and deterministically),
  so no re-run is needed for smaller k.

Artifact layout (one .npz): ``meta_json`` plus, per prompt i, ``ids_i``,
``tokens_i``, ``base0_i`` (first drafted position), ``resid_i`` (R x D float32),
``rowvec_i`` (R x D float32) and ``drafts_i`` (R x K int64); ``replay`` adds
``arc_drafts_i`` and records the identity count in the meta.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

F32 = np.float32
K_STORED = 4
VERSION = 1


# ------------------------------------------------------------------ artifact io
def _prompt_keys(z, i):
    return ("ids_%d" % i, "tokens_%d" % i, "base0_%d" % i, "rowpos_%d" % i,
            "resid_%d" % i, "rowvec_%d" % i, "drafts_%d" % i)


def save_artifact(path, prompts, meta):
    """prompts: list of dicts with ids/tokens/base0/resid/rowvec/drafts (+arc_drafts)."""
    out = {"meta_json": np.array(json.dumps(meta))}
    for i, p in enumerate(prompts):
        ik, tk, bk, qk, rk, vk, dk = _prompt_keys(None, i)
        out[ik] = np.asarray(p["ids"], dtype=np.int64)
        out[tk] = np.asarray(p["tokens"], dtype=np.int64)
        out[bk] = np.array(int(p["base0"]), dtype=np.int64)
        out[qk] = np.ascontiguousarray(p["rowpos"], dtype=np.int64)
        out[rk] = np.ascontiguousarray(p["resid"], dtype=F32)
        out[vk] = np.ascontiguousarray(p["rowvec"], dtype=F32)
        out[dk] = np.ascontiguousarray(p["drafts"], dtype=np.int64)
        if "arc_drafts" in p:
            out["arc_drafts_%d" % i] = np.ascontiguousarray(p["arc_drafts"], dtype=np.int64)
        if "arc_row0" in p:
            # each replayed round's first-row vector (what the gap is measured on): the claim checker
            # recomputes the gap from these instead of trusting meta["rowvec_gap"]
            out["arc_row0_%d" % i] = np.ascontiguousarray(p["arc_row0"], dtype=F32)
    np.savez(path, allow_pickle=False, **out)
    return path


def load_artifact(path):
    """Read and structurally validate the artifact; raises ValueError on any defect."""
    with np.load(str(path)) as z:
        names = set(z.files)
        if "meta_json" not in names:
            raise ValueError("not a same-rows artifact (no meta_json): %s" % path)
        meta = json.loads(str(z["meta_json"]))
        prompts = []
        i = 0
        while "ids_%d" % i in names:
            ik, tk, bk, qk, rk, vk, dk = _prompt_keys(None, i)
            for k in (ik, tk, bk, qk, rk, vk, dk):
                if k not in names:
                    raise ValueError("prompt %d is missing %s" % (i, k))
            ids = [int(t) for t in z[ik]]
            toks = [int(t) for t in z[tk]]
            base0 = int(z[bk])
            rowpos = [int(p) for p in z[qk]]
            resid = np.array(z[rk], dtype=np.float64)
            rowvec = np.array(z[vk], dtype=np.float64)
            drafts = [[int(t) for t in row] for row in z[dk]]
            row0 = (np.array(z["arc_row0_%d" % i], dtype=np.float64)
                    if ("arc_row0_%d" % i) in names else None)
            if rowpos != [len(ids) - 1 + r for r in range(len(toks) - 1)]:
                raise ValueError("prompt %d: row positions %s are not consecutive from len(ids)-1"
                                 % (i, rowpos))
            n_rounds = len(toks) - 1
            if n_rounds < 1:
                raise ValueError("prompt %d has %d tokens, need at least 2" % (i, len(toks)))
            if not (len(drafts) == resid.shape[0] == rowvec.shape[0] == n_rounds):
                raise ValueError("prompt %d: %d rounds but %d draft rows / resid %s / rowvec %s" % (
                    i, n_rounds, len(drafts), resid.shape, rowvec.shape))
            if resid.shape[1] == 0 or resid.shape[1] != rowvec.shape[1]:
                raise ValueError("prompt %d: residual dim %s vs rowvec dim %s" % (
                    i, resid.shape, rowvec.shape))
            if any(len(d) != meta.get("k_stored", K_STORED) for d in drafts):
                raise ValueError("prompt %d: draft rows are not all k=%s" % (i, meta.get("k_stored")))
            if base0 != len(ids) + 1:
                raise ValueError("prompt %d: base0 %d != len(ids)+1 (%d)" % (i, base0, len(ids) + 1))
            p = {"ids": ids, "tokens": toks, "base0": base0, "rowpos": rowpos,
                 "resid": resid, "rowvec": rowvec, "drafts": drafts}
            if "arc_drafts_%d" % i in names:
                rows = np.asarray(z["arc_drafts_%d" % i])
                p["arc_drafts"] = [[int(t) for t in row] for row in rows]
            if row0 is not None:
                if row0.shape != rowvec.shape:
                    raise ValueError("prompt %d: arc_row0 %s does not match rowvec %s"
                                     % (i, row0.shape, rowvec.shape))
                p["arc_row0"] = row0
            prompts.append(p)
            i += 1
    if not prompts:
        raise ValueError("artifact holds no prompts: %s" % path)
    return meta, prompts


# ------------------------------------------------------------------ rescore
def rescore_prompt(ids, toks, drafts, k):
    """The score_drafts rule at width k over stored draft lists.

    Round r drafts from base = len(ids)+1+r; a draft past the last decoded token
    is not offered. extra is the leading run of in-range matches (what a verify
    pass would keep); E[1+a] = 1 + extra/rounds; the model reports E/(k+1).
    """
    n_rounds = len(toks) - 1
    at = {len(ids) + i: t for i, t in enumerate(toks)}
    off = mat = extra = 0
    depth = [0] * k
    for r in range(n_rounds):
        base = len(ids) + 1 + r
        dl = [int(x) for x in drafts[r][:k]]
        for j, cand in enumerate(dl):
            p = base + j
            if p not in at:
                continue
            off += 1
            if at[p] == cand:
                mat += 1
                depth[j] += 1
        for j, cand in enumerate(dl):
            p = base + j
            if p not in at or at[p] != cand:
                break
            extra += 1
    epa = 1.0 + extra / n_rounds
    return {"rounds": n_rounds, "offered": off, "matched": mat,
            "rate": (mat / off) if off else 0.0, "depth": depth, "extra": extra,
            "E[1+a]": round(epa, 4), "model_speedup": round(epa / (k + 1), 3)}


def rescore(meta, prompts, k, arm="auto"):
    """Sum rescore_prompt over prompts (depths add, E pools extra/rounds).

    ``arm`` picks whose drafts are scored: ``arc`` (the replayed head's, stored by ``replay``),
    ``recorded`` (the CPU head's, stored by ``record``) or ``auto`` = arc when a replay exists.
    Only ``arc`` distinguishes two replay modes; scoring ``recorded`` twice reports the CPU head
    on both sides of an A/B.
    """
    if arm == "auto":
        arm = "arc" if prompts and "arc_drafts" in prompts[0] else "recorded"
    if arm == "arc" and not (prompts and "arc_drafts" in prompts[0]):
        raise SystemExit("kindi: --arm arc needs an artifact replay wrote (no arc_drafts here)")
    dk = "arc_drafts" if arm == "arc" else "drafts"
    tot = {"rounds": 0, "offered": 0, "matched": 0, "extra": 0, "depth": [0] * k, "arm": arm}
    for p in prompts:
        s = rescore_prompt(p["ids"], p["tokens"], p[dk], k)
        for key in ("rounds", "offered", "matched", "extra"):
            tot[key] += s[key]
        for j in range(k):
            tot["depth"][j] += s["depth"][j]
    epa = 1.0 + tot["extra"] / tot["rounds"]
    tot["rate"] = round(tot["matched"] / tot["offered"], 4) if tot["offered"] else 0.0
    tot["E[1+a]"] = round(epa, 4)
    tot["model_speedup"] = round(epa / (k + 1), 3)
    tot["k"] = k
    return tot


def rescore_results(path, ks=(1, 2, 4)):
    """Rescore a tracked ``results.json`` (a benchmark page) at k=1/2/4 without the .npz rows.

    Such a page stores the depth histogram plus the k=4 offered count, not per-round drafts, so
    the smaller k are re-derived from the rule it was scored under: ``score_drafts`` runs
    ``len(tokens) - 1`` rounds, round r offers ``min(k, n - 1 - r)`` drafts (a draft past the last
    generated position is not offered), and ``depth[i]`` counts the rounds where draft i + 1 was
    accepted. k=4 must reproduce the page's own offered/accepted - that is the check on the rule.
    """
    with open(str(path), encoding="utf-8") as f:
        doc = json.load(f)
    out = {}
    for k in ks:
        rounds = offered = matched = 0
        depth = [0] * k
        for row in doc["rows"]:
            n = len(row["tokens"])
            nrounds = max(0, n - 1)
            rounds += nrounds
            offered += sum(min(k, n - 1 - r) for r in range(nrounds))
            matched += sum(row["depth"][:k])
            for j in range(min(k, len(row["depth"]))):
                depth[j] += row["depth"][j]
        epa = 1.0 + matched / float(rounds) if rounds else 1.0
        out[k] = {"k": k, "rounds": rounds, "offered": offered, "matched": matched,
                  "depth": depth, "rate": round(matched / float(offered), 4) if offered else 0.0,
                  "E[1+a]": round(epa, 4), "model_speedup": round(epa / (k + 1), 3)}
    return out


def gate(artifact_path, log=print):
    """The token-identity gate on a replayed artifact: is every Arc draft row the CPU head's row?

    Returns the identity string (``"N/N"``). A row is identical when the whole draft list for it
    matches; the row-vector band is not part of the gate, only reported.
    """
    meta, prompts = load_artifact(artifact_path)
    same = total = 0
    for i, p in enumerate(prompts):
        if "arc_drafts" not in p:
            raise SystemExit("prompt %d has no arc_drafts: run replay first" % i)
        for cpu_row, arc_row in zip(p["drafts"], p["arc_drafts"], strict=False):
            total += 1
            if [int(t) for t in arc_row] == [int(t) for t in cpu_row]:
                same += 1
    verdict = "PASS" if same == total and total else "FAIL"
    (log or (lambda *a: None))("gate %s: %d/%d rounds identical, rowvec gap %.3e"
                               % (verdict, same, total, float(meta.get("rowvec_gap", 0.0))))
    print("gate %s: %d/%d rounds identical, rowvec gap %.3e"
          % (verdict, same, total, float(meta.get("rowvec_gap", 0.0))))
    return "%d/%d" % (same, total)


def report(artifact_path, log=print):
    """What the artifact holds, one line per fact: rounds, identity, and every recorded timing.

    The artifact carries timings only when the arm that wrote it measured them; ``record`` times
    nothing (it is the CPU reference trajectory) and ``replay`` does not time the Arc, so a
    missing ``*_ms`` key is printed as not recorded rather than as zero.
    """
    meta, prompts = load_artifact(artifact_path)
    rounds = sum(len(p["drafts"]) for p in prompts)
    lines = ["artifact: %s" % artifact_path,
             "prompts: %d, rounds: %d, k stored: %s"
             % (len(prompts), rounds, meta.get("k_stored")),
             "identity: %s (rowvec gap %.3e)"
             % (meta.get("identity", "not replayed"), float(meta.get("rowvec_gap", 0.0)))]
    timings = sorted(k for k in meta if str(k).endswith("_ms"))
    for k in timings:
        lines.append("%s: %s" % (k, meta[k]))
    if not timings:
        lines.append("ms/step: none recorded in this artifact")
    for line in lines:
        print(line)
    return meta


# ------------------------------------------------------------------ record
class _Recorder(object):
    """A drafter wrapper that stores (residual row, first-row vector, drafts) per round.

    The row vector is spied out of ``head.row`` during the draft loop itself: calling
    ``row`` again afterwards would advance the K/V ring to different positions and
    return a different vector, so a recompute is not the recorded row.
    """

    def __init__(self, head):
        self.head, self.rounds, self.calls = head, [], []
        orig = head.row

        def spy(emb, hin, pos):
            tok, out = orig(emb, hin, pos)
            self.calls.append((int(pos), np.array(out, dtype=F32).copy()))
            return tok, out
        head.row = spy
        self._orig = orig

    def reset(self):
        self.rounds, self.calls = [], []
        self.head.reset()

    def unspy(self):
        self.head.row = self._orig

    def draft(self, prefix, hin, k=None):
        before = len(self.calls)
        drafts = self.head.draft(prefix, hin, k)
        new = self.calls[before:]
        if not new:
            raise ValueError("head.draft made no row calls")
        pos0, vec0 = new[0]
        self.rounds.append({"hidden": np.array(hin, dtype=F32).copy(),
                            "pos": pos0, "rowvec": vec0,
                            "drafts": [int(t) for t in drafts]})
        return drafts


def record(pack, gguf, prompt_texts, n_tokens, k=K_STORED, log=print):
    """Greedy-decode each prompt on the CPU engine, recording every scored row."""
    from kindi import cpu as _cpu
    from kindi import intel_step, mtp_cpu
    # the CPU engine carries no tokenizer: the pack's own vocabulary does the text->ids step
    # (cpu.Engine has no .tokenize, which the first version of this tool assumed)
    tok = intel_step.load_tokenizer(pack)
    eng = _cpu.Engine(pack, ctx=max(1024, max(len(t) for t in prompt_texts) + n_tokens + 8))
    head = mtp_cpu.Head(gguf, _CpuHeadEng(eng), k=k)
    prompts, meta_prompts = [], []
    for text in prompt_texts:
        ids = [int(t) for t in tok.encode(text)]
        rec = _Recorder(head)
        try:
            toks, _stats = mtp_cpu.score_drafts(eng, ids, n_tokens, rec, k=k)
        finally:
            rec.unspy()
        toks = [int(t) for t in toks]
        if len(rec.rounds) != len(toks) - 1:
            raise ValueError("recorded %d rows for %d tokens" % (len(rec.rounds), len(toks)))
        want_pos = [len(ids) - 1 + r for r in range(len(toks) - 1)]
        got_pos = [r["pos"] for r in rec.rounds]
        if got_pos != want_pos:
            raise ValueError("row positions %s != expected %s" % (got_pos, want_pos))
        prompts.append({"ids": ids, "tokens": toks, "base0": len(ids) + 1,
                        "resid": np.array([r["hidden"] for r in rec.rounds], dtype=F32),
                        "rowpos": np.array(got_pos, dtype=np.int64),
                        "rowvec": np.array([r["rowvec"] for r in rec.rounds], dtype=F32),
                        "drafts": [r["drafts"] for r in rec.rounds]})
        meta_prompts.append(text)
        (log or (lambda *a: None))("recorded %d rounds for %r" % (len(rec.rounds), text[:48]))
    meta = {"tool": "mtp_same_rows", "version": VERSION, "k_stored": int(k),
            "tokens": int(n_tokens), "pack": str(pack), "gguf": os.path.basename(str(gguf)),
            "order": head.order, "hidden": head.hidden, "emb_mode": head.emb_mode,
            "prompts": meta_prompts}
    return meta, prompts


class _CpuHeadEng(object):
    """mtp_cpu.Head only needs the output projection plus pack/HB/signs at init."""

    def __init__(self, eng):
        self._eng = eng
        # mtp_cpu.Head reads signs_<D>.f32 from engine.pack and folds the output projection with
        # engine.HB; without them the head either fails at init or folds with the wrong block
        self.pack, self.HB = eng.pack, eng.HB
        self.head_name = eng.head_name
        self.ylog_n, self.head_off = eng.ylog_n, eng.head_off

    def gemv_rows(self, name, rows, x):
        return self._eng.gemv_rows(name, rows, x)


# ------------------------------------------------------------------ replay
def replay(artifact_path, pack, sidecar, out_path=None, rtol=None, atol=None, log=print, mode=None):
    """Re-run every stored row on the Arc head; append arc drafts + identity count.

    ``mode`` picks the head (`q40` = the f32 ``Head``, `i8` = the int8 ``I8Head``); None follows
    ``KINDI_MTP_MODE``. The mode is recorded in the artifact so an A/B names its own arm.

    The first-row vectors are checked against the recorded ones within the mode's band,
    ``atol + rtol * max|row|``, taken from ``intel_mtp.row_band(mode)`` unless given: the f32 head
    is held to floating-point noise while the int8 arm is held to its own measured requant error
    (0.20 of the row's max), so neither arm is judged by the other's band.

    Draft identity is recorded for both arms but only the f32 arm is held to it; a vector breach
    fails the replay either way, because it means the rows differ by more than the arm allows.
    """
    from kindi import intel_mtp, intel_step
    meta, prompts = load_artifact(artifact_path)
    mode = str(mode or intel_mtp.mtp_mode())
    band_atol, band_rtol = intel_mtp.row_band(mode)
    atol = band_atol if atol is None else float(atol)
    rtol = band_rtol if rtol is None else float(rtol)
    (log or (lambda *a: None))("band: atol=%.3e rtol=%.3e (%s)" % (atol, rtol, mode))
    run = intel_step.ArcStep(pack, device_name="Arc")
    try:
        eng = run._mtp_eng()
        head = intel_mtp.open_head(sidecar, eng, run._mtp_embed, run.signs[run.D], run.HB,
                                   k=int(meta.get("k_stored", K_STORED)), mode_name=mode)
        identical = total = 0
        worst, worst_at = 0.0, 0
        for pi, p in enumerate(prompts):
            head.reset()          # each prompt is its own trajectory (score_drafts resets per call)
            arc, rows0 = [], []
            for r in range(len(p["drafts"])):
                prefix = p["ids"] + p["tokens"][:r + 1]
                seen = []
                orig = head.row

                def spy(emb, hin, pos, _o=orig, _s=seen):
                    tok, out = _o(emb, hin, pos)
                    _s.append(np.array(out, dtype=np.float64).copy())
                    return tok, out
                head.row = spy
                try:
                    got = head.draft(prefix, p["resid"][r], k=len(p["drafts"][r]))
                finally:
                    head.row = orig
                if not seen:
                    raise ValueError("Arc head made no row calls at round %d" % r)
                gap = float(np.abs(seen[0] - p["rowvec"][r]).max())
                if gap > worst:
                    worst, worst_at = gap, r
                tol = atol + rtol * float(np.abs(p["rowvec"][r]).max())
                if gap > tol:
                    raise ValueError("prompt %d round %d rowvec gap %.3e exceeds %.3e"
                                     % (pi, r, gap, tol))
                arc.append([int(t) for t in got])
                rows0.append(np.array(seen[0], dtype=F32))
                total += 1
                if got == p["drafts"][r]:
                    identical += 1
            p["arc_drafts"] = arc
            p["arc_row0"] = np.vstack(rows0)
        meta["replay_mode"] = mode
        meta["band_atol"], meta["band_rtol"] = atol, rtol
        meta["identity"] = "%d/%d" % (identical, total)
        meta["rowvec_gap"] = worst
        meta["rowvec_gap_round"] = int(worst_at)
        (log or (lambda *a: None))("replay identity: %s, rowvec gap %.3e"
                                   % (meta["identity"], worst))
    finally:
        run.close()
    save_artifact(out_path or artifact_path, prompts, meta)
    return meta["identity"]


# ------------------------------------------------------------------ main
PROMPTS = ["In one sentence: what is a ternary weight?",
           "2 + 2 = ? Answer with the number only.",
           "List the first five prime numbers."]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="CPU greedy decode + row recording (needs packs)")
    r.add_argument("--pack", required=True)
    r.add_argument("--gguf", required=True)
    r.add_argument("--tokens", type=int, default=16)
    r.add_argument("--out", required=True)
    r.add_argument("--prompt", action="append", default=[],
                   help="repeatable; defaults to the three 11-27 prompts")
    p = sub.add_parser("replay", help="Arc replay of a recorded artifact (needs the device)")
    p.add_argument("--artifact", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--sidecar", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--rtol", type=float, default=None,
                   help="default: the mode's band (intel_mtp.row_band)")
    p.add_argument("--atol", type=float, default=None,
                   help="default: the mode's band (intel_mtp.row_band)")
    p.add_argument("--mode", default=None, choices=("q40", "i8"),
                   help="head to replay with (default: KINDI_MTP_MODE, then q40)")
    s = sub.add_parser("rescore", help="offline k=1/k=2/k=4 scoring (needs nothing but numpy)")
    s.add_argument("--artifact", default=None, help="the .npz row artifact")
    s.add_argument("--results", default=None,
                   help="a tracked results.json instead (k=1/2 re-derived from its depth histograms)")
    s.add_argument("--k", type=int, default=None, help="one of 1, 2, 4 (default: all)")
    s.add_argument("--arm", default="auto", choices=("auto", "recorded", "arc"),
                   help="whose drafts to score (default: arc when the artifact was replayed)")
    g = sub.add_parser("gate", help="token identity of a replayed artifact (needs nothing)")
    g.add_argument("--artifact", required=True)
    rp = sub.add_parser("report", help="what an artifact holds, including any recorded ms (needs nothing)")
    rp.add_argument("--artifact", required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("rescore", "gate", "report") and not (getattr(args, "artifact", None)
                                                          or getattr(args, "results", None)):
        ap.error("%s needs --artifact (or --results for rescore)" % args.cmd)
    if args.cmd == "record":
        prompts = args.prompt or PROMPTS
        meta, ps = record(args.pack, args.gguf, prompts, args.tokens)
        save_artifact(args.out, ps, meta)
        print("wrote %s (%d prompts)" % (args.out, len(ps)))
    elif args.cmd == "replay":
        print("identity: %s" % replay(args.artifact, args.pack, args.sidecar, args.out,
                                       rtol=args.rtol, atol=args.atol, mode=args.mode))
    elif args.cmd == "gate":
        gate(args.artifact)
    elif args.cmd == "report":
        report(args.artifact)
    elif args.cmd == "rescore" and args.results:
        want = [args.k] if args.k else [1, 2, 4]
        for k, t in sorted(rescore_results(args.results, want).items()):
            print("k=%d: %d/%d (%.1f%%) rounds=%d depth=%s E[1+a]=%.4f model=%.3fx" % (
                k, t["matched"], t["offered"], 100.0 * t["rate"], t["rounds"], t["depth"],
                t["E[1+a]"], t["model_speedup"]))
    elif args.cmd == "rescore":
        meta, ps = load_artifact(args.artifact)
        print("artifact: %s (identity %s)" % (args.artifact, meta.get("identity", "not replayed")))
        for k in ([args.k] if args.k else [1, 2, 4]):
            if k > int(meta.get("k_stored", K_STORED)):
                raise SystemExit("artifact stores k=%s drafts; k=%d needs a re-record"
                                 % (meta.get("k_stored"), k))
            t = rescore(meta, ps, k, arm=args.arm)
            print("k=%d [%s]: %d/%d (%.1f%%) depth=%s E[1+a]=%.4f model=%.3fx" % (
                k, t["arm"], t["matched"], t["offered"], 100.0 * t["rate"], t["depth"],
                t["E[1+a]"], t["model_speedup"]))


if __name__ == "__main__":
    main()
