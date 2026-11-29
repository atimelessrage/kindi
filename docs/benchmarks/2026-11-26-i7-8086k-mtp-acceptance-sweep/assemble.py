"""Assemble the plan's record from the probe's JSONL, and score gate 1 (the prediction).

    python docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep/assemble.py

Writes `record.json` (per setting: offered/accepted, `pos` by draft offset, `plain_row_s`,
`verify_row_s`) and prints the markdown tables the page keeps. Row seconds are row passes over
the pack: a run of L prompt tokens and N generated tokens covers L - 1 + N of them, prefill
included, so a "row second" costs the same thing in the plain and the scored run.
"""
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
FAM = json.load(open(os.path.join(HERE, "families.json"), encoding="utf-8"))
PROMPT_FAM = {p: f for f, ps in FAM.items() for p in ps}


def _rows():
    """(ctx, row): the probe writes one out-<ctx>.jsonl per context and the row carries no ctx."""
    for path in sorted(glob.glob(os.path.join(HERE, "out-*.jsonl")), key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0])):
        ctx = int(os.path.basename(path)[len("out-"):].split(".")[0])
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield ctx, json.loads(line)


def _median(xs):
    return round(statistics.median(xs), 4) if xs else None


def main():
    settings = {}
    for ctx, r in _rows():
        key = (ctx, PROMPT_FAM[r["prompt"]], int(r["k"]))
        s = settings.setdefault(key, {"ctx": ctx, "family": key[1], "k": key[2], "prompts": [],
                                      "offered": 0, "accepted": 0, "exact": True,
                                      "pos_off": [0] * int(r["k"]), "pos_acc": [0] * int(r["k"]),
                                      "plain_row_s": [], "verify_row_s": []})
        s["prompts"].append(r["prompt"])
        s["offered"] += r["offered"]
        s["accepted"] += r["accepted"]
        s["exact"] = s["exact"] and bool(r.get("exact"))
        for cell in (r.get("pos") or {}).values():
            for i, (o, m) in enumerate(zip(cell["offered"], cell["matched"], strict=True)):
                if i < len(s["pos_off"]):
                    s["pos_off"][i] += o
                    s["pos_acc"][i] += m
        n_rows = len(r["model_tokens"]) + 1          # prompt rows fed + generated rows
        s["plain_row_s"].append(r["plain_s"] / n_rows)
        s["verify_row_s"].append(r["scored_s"] / n_rows)
    out = []
    for key in sorted(settings):
        s = settings[key]
        s["plain_row_s"] = _median(s["plain_row_s"])
        s["verify_row_s"] = _median(s["verify_row_s"])
        s["rate"] = round(s["accepted"] / s["offered"], 4) if s["offered"] else None
        s["pos"] = [{"offered": o, "accepted": a}
                    for o, a in zip(s["pos_off"], s["pos_acc"], strict=True)]
        del s["pos_off"], s["pos_acc"]
        out.append(s)
    record = {"date": "2026-11-26", "host": "i7-8086K (6 threads), CPU engine (avx2-fma-f16c)",
              "tool": "tools/mtp_cpu_probe.py", "tokens": 16, "variant": "eh-normed-seeded",
              "settings": out, "exact_settings": sum(1 for s in out if s["exact"])}
    with open(os.path.join(HERE, "record.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)

    print("| ctx | family | k | accepted/offered | rate | pos 0..k-1 (accepted/offered) | plain row s | verify row s |")
    print("| --: | :-: | --: | --: | --: | :-- | --: | --: |")
    for s in out:
        pos = " ".join("%d/%d" % (p["accepted"], p["offered"]) for p in s["pos"])
        print("| %d | %s | %d | %d/%d | %.1f%% | %s | %.3f | %.3f |" % (
            s["ctx"], s["family"], s["k"], s["accepted"], s["offered"], 100.0 * s["rate"],
            pos, s["plain_row_s"], s["verify_row_s"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
