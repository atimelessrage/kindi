#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Native Qwen4-35B-A3B on the Arc A770 with the host PLE and dense path in C.

The host part runs in ``kindi.qwen4moe_c`` (``fnmodel.c``, FM_Q4: the n-gram embeddings, the mixers, Gated DeltaNet,
Qwen Sparse Attention, the router, the shared expert, the output mixer and the head).  One hook call per layer gives
the routed experts to :class:`kindi.qwen4exp_arc.ArcExperts`, which keeps a bounded hot set on the card.  The same
five-id prompt and eight greedy tokens as the Torch-reference benchmark are the default, so the two numbers compare.

    python tools/qwen4_arc_c_host.py --model /path/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \\
        --device Arc --ids 760,6511,314,9338,369 --n-new 8 --runs 3

The routed experts stay off the host: this engine loads 2.5 GB of dense weights, not the file's 17.00 GiB of experts.

``--dense on`` also puts the Q8_0 attention projections, the attention output and the shared expert on the card
(`kindi/qwen4arc_dense.py`). It is off by default: the paired A/B on the A770 is **slower** (2.35 against 2.44
tok/s decode), because one blocking readback per product costs ~0.25 ms and a token needs 120 of them.
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_IDS = "760,6511,314,9338,369"
REFERENCE_IDS = [11751, 13, 561, 6511, 314, 9564, 369, 19241]     # the Torch reference's 8 tokens for DEFAULT_IDS


def generate_python(model, ids, n):
    """The step loop as it ran before 2026-12-10: one forward() and one argmax per token, from Python.
    Kept as the A/B control for ``--loop ab``; the engine's own ``generate`` runs the loop in C."""
    model.reset()
    t0 = time.time()
    logits = model.forward(ids)
    t_prompt = time.time() - t0
    out, times = [int(logits.argmax())], []
    while len(out) < n:
        t1 = time.time()
        logits = model.forward([out[-1]])
        times.append(time.time() - t1)
        out.append(int(logits.argmax()))
    return out, t_prompt, times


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
    ap.add_argument("--n-new", type=int, default=8, help="greedy tokens to generate (default: 8)")
    ap.add_argument("--runs", type=int, default=1, help="measured runs after a warm-up (default: 1)")
    ap.add_argument("--warmup", type=int, default=0, help="warm-up runs before the measured ones (default: 0)")
    ap.add_argument("--threads", type=int, default=0,
                    help="host threads (default: KINDI_QWEN4_THREADS or the physical cores)")
    ap.add_argument("--dense", choices=("on", "off", "ab"), default="off",
                    help="Q8_0 attention + shared expert on the card: on, off, or ab (alternating pairs); "
                         "default off (measured slower, see the 2026-12-10 benchmark page)")
    ap.add_argument("--loop", choices=("c", "python", "ab"), default="c",
                    help="token step loop: c (fm_generate, the engine's own), python (one forward per token, "
                         "the old control), or ab (alternating pairs; not with --dense ab)")
    ap.add_argument("--spec", choices=("off", "1", "2", "3", "ab"), default="off",
                    help="MTP speculative decode: k drafts per checked window (1, 2, 3), or ab (plain vs k = 2, "
                         "alternating pairs); the tokens must equal the plain loop's")
    ap.add_argument("--mtp", default=None, help="the MTP head GGUF (default: beside the model, see KINDI_MTP_FILE)")
    ap.add_argument("--spec-k", type=int, choices=(1, 2, 3), default=2,
                    help="drafts per checked window for --spec ab (default 2; one pass holds k + 1 rows)")
    ap.add_argument("--batch", choices=("on", "off", "ab"), default="on",
                    help="routed experts: one device read per phase (on, default), one per matrix "
                         "(off, the old control), or ab (alternating pairs)")
    ap.add_argument("--head", choices=("on", "off", "ab"), default="off",
                    help="the output head (248,320 x 2,048) on the card instead of the host int8 head: "
                         "on, off default, or ab (alternating pairs; the two agree to rounding)")
    ap.add_argument("--json", action="store_true", help="print a machine-readable result")
    a = ap.parse_args(argv)
    if a.n_new < 1:
        ap.error("--n-new must be at least 1")
    if a.dense == "ab" and a.loop == "ab":
        ap.error("--dense ab and --loop ab are alternatives: measure one axis at a time")
    if a.spec != "off" and (a.dense == "ab" or a.loop == "ab"):
        ap.error("--spec is measured against the plain loop: do not combine it with --dense ab or --loop ab")
    if a.batch == "ab" and (a.dense == "ab" or a.loop == "ab" or a.spec == "ab"):
        ap.error("--batch ab is its own axis: do not combine it with --dense ab, --loop ab or --spec ab")
    if a.head == "ab" and (a.dense == "ab" or a.loop == "ab" or a.spec == "ab" or a.batch == "ab"):
        ap.error("--head ab is its own axis: do not combine it with another ab mode")
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    if a.threads:
        os.environ["KINDI_QWEN4_THREADS"] = str(a.threads)
    ids, tok = None, None
    if a.ids:
        ids = [int(x) for x in a.ids.replace(" ", "").split(",") if x]
        if a.prompt:
            ap.error("--ids and --prompt are alternatives")
    elif a.prompt:
        from kindi.gguf import GGUF
        from kindi.lightning_tokenizer import LightningTokenizer
        tok = LightningTokenizer(GGUF(a.model).kv, user_defined=True)
        ids = tok.encode(a.prompt)
    else:
        ap.error("one of --prompt or --ids is required")
    if not ids:
        ap.error("the prompt encoded to no tokens")

    from kindi import qwen4arc_dense, qwen4arc_head, qwen4moe_c
    from kindi.qwen4exp_arc import ArcExperts

    log = lambda *line: print(*line, file=sys.stderr, flush=True)   # noqa: E731
    t0 = time.time()
    spec_k = a.spec_k if a.spec == "ab" else int(a.spec) if a.spec != "off" else 0
    model = qwen4moe_c.Model(a.model, ctx=max(64, len(ids) + a.n_new + spec_k + 8), log=log, mtp=a.mtp)
    experts = dense = head = None
    try:
        if spec_k and not model.has_mtp:
            ap.error("--spec needs the MTP head file (git/hf download: MTP/mtp-*.gguf beside the model, or --mtp)")
        t_load = time.time() - t0
        # None lets ArcExperts size the hot set from the device memory (11.7 GiB on a 16 GiB
        # A770 after the S2 reserve fix); an explicit flag or KINDI_QWEN4_HOT_GB still wins.
        experts = ArcExperts(model, device_name=a.device, hot_gb=a.hot_gb, log=log)
        experts.batch = a.batch != "off" if a.batch != "ab" else True
        model.set_experts_hook(experts.forward, name="Arc: " + experts.q5.device_name)
        result = {"model": os.path.abspath(a.model), "layers": model.nl, "prompt_ids": list(ids),
                  "host_load_s": round(t_load, 3), "device": experts.q5.device_name,
                  "threads": model.stats()["threads"], "n_new": a.n_new, "runs": []}
        if a.dense != "off":
            dense = qwen4arc_dense.ArcDense(model, device_name=a.device, log=log)

        if a.head != "off":
            head = qwen4arc_head.ArcHead(model, device_name=a.device, log=log)
        head_on = a.head != "off"

        def set_head(on):
            if head is None:
                model.set_head_hook(None, name=None)
            else:
                model.set_head_hook(head if on else None, name="Arc head" if on else None)

        def select(d):
            if d is None:
                model.set_dense_hook(None, name=None)
            else:
                model.set_dense_hook(d, name="Arc dense")

        spec_stats = {}

        def spec_gen(_ids, _n):
            tokens, t_prompt, times, st = model.generate_spec(_ids, _n, k=spec_k)
            spec_stats.clear()
            spec_stats.update(st)
            return tokens, t_prompt, times

        def once(gen):
            t1 = time.time()
            spec_stats.clear()
            tokens, t_prompt, times = gen(ids, a.n_new)
            wall = time.time() - t1
            row = {"prompt_s": t_prompt, "token_s": times, "wall_s": wall,
                   "decode_tok_s": (len(times) / sum(times)) if times else None,
                   "e2e_tok_s": len(tokens) / wall, "tokens": tokens}
            if spec_stats:
                row["spec"] = dict(spec_stats)
            return row, model.prof()

        def summary(arms):
            out = {}
            for name, pairs in arms.items():
                decode = [r["decode_tok_s"] for r, _ in pairs if r["decode_tok_s"]]
                out[name] = {"runs": [r for r, _ in pairs],
                             "decode_tok_s": statistics.median(decode) if decode else None,
                             "e2e_tok_s": statistics.median(r["e2e_tok_s"] for r, _ in pairs),
                             "prompt_s": statistics.median(r["prompt_s"] for r, _ in pairs),
                             "tokens": pairs[-1][0]["tokens"],
                             "prof": {k: round(v, 3) for k, v in pairs[-1][1].items()}}
            return out

        only = "arc" if dense else "host"
        gen_py = lambda ids, n: generate_python(model, ids, n)     # noqa: E731 - one bound control path
        single = model.generate if a.loop == "c" else gen_py      # the loop a single run uses
        if a.dense == "ab":
            specs = [("arc", dense, single, None, head_on), ("host", None, single, None, head_on)]
        elif a.loop == "ab":
            specs = [("c", dense, model.generate, None, head_on), ("python", dense, gen_py, None, head_on)]
        elif a.spec == "ab":
            specs = [("plain", dense, model.generate, None, head_on),
                     ("spec", dense, spec_gen, None, head_on)]
        elif a.batch == "ab":
            specs = [("read", dense, single, True, head_on), ("each", dense, single, False, head_on)]
        elif a.head == "ab":
            specs = [("head", dense, single, None, True), ("hosthead", dense, single, None, False)]
        elif spec_k:
            specs = [("spec", dense, spec_gen, None, head_on)]
        else:
            specs = [(only, dense, single, None, head_on)]
        arms = {name: [] for name, *_ in specs}
        for i in range(a.warmup + a.runs):
            order = specs if len(specs) == 1 or i % 2 == 0 else specs[::-1]
            for name, d, gen, b, h in order:
                select(d)
                set_head(h)
                if b is not None:
                    experts.batch = b
                row, prof = once(gen)
                if i >= a.warmup:
                    arms[name].append((row, prof))
                if not a.json:
                    log("run %d%s %s: prompt %.3f s, %d tokens in %s s, decode %s tok/s, end-to-end %.2f tok/s"
                        % (i + 1, " (warm-up)" if i < a.warmup else "", name, row["prompt_s"], len(row["tokens"]),
                           ", ".join("%.3f" % t for t in row["token_s"]) or "-",
                           "-" if not row["decode_tok_s"] else "%.2f" % row["decode_tok_s"], row["e2e_tok_s"]))
        per_arm = summary(arms)
        primary = per_arm[specs[0][0]]
        rows = primary["runs"]
        result["runs"] = rows
        result["tokens"] = primary["tokens"]
        if tok is not None:
            result["text"] = tok.decode(result["tokens"])
        result["decode_tok_s"] = primary["decode_tok_s"]
        result["e2e_tok_s"] = primary["e2e_tok_s"]
        result["prompt_s"] = primary["prompt_s"]
        result["prof"] = primary["prof"]
        result["loop"] = a.loop
        result["batch"] = a.batch
        result["head"] = a.head
        if head is not None:
            result["server_head"] = head.stats()
        if spec_k:
            last = [r["spec"] for arm in arms.values() for r, _ in arm if "spec" in r]
            result["spec"] = {"k": spec_k, "stats": last[-1] if last else None}
        result["hot"] = experts.stats()
        if dense is not None:
            result["dense"] = dense.stats()
        if len(per_arm) > 1:
            first = specs[0][0]
            result["ab"] = per_arm
            result["ab_same_tokens"] = all(arm["tokens"] == per_arm[first]["tokens"] for arm in per_arm.values())
            if not a.json:
                log("A/B (median): %s, same tokens: %s"
                    % (", ".join("%s %s tok/s" % (name, "-" if arm["decode_tok_s"] is None
                                                   else "%.3f" % arm["decode_tok_s"])
                                for name, arm in per_arm.items()),
                       result["ab_same_tokens"]))
        if result["tokens"] == REFERENCE_IDS[:a.n_new]:
            result["reference_tokens"] = "match"
        elif a.ids in (None, DEFAULT_IDS):
            result["reference_tokens"] = "differ"
    finally:
        model.set_experts_hook(None)                  # detach every C callback before its owner closes
        model.set_head_hook(None, name=None)
        if dense is not None:
            model.set_dense_hook(None, name=None)
            dense.close()
        if head is not None:
            head.close()
        if experts is not None:
            experts.close()
        model.close()
    if a.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print("model: %s" % result["model"])
    print("layers: %d; host path in C, %.1f GB repacked, %d threads; routed experts on %s (hot set %.1f GiB)"
          % (model.nl, model.bytes / 1e9, result["threads"], result["device"], result["hot"]["hot_gb"]))
    print("new tokens: %s%s" % (result["tokens"], "" if "text" not in result else "  %r" % result["text"]))
    print("prompt %.2f s; decode %s (median of %d runs); end-to-end %.2f tok/s"
          % (result["prompt_s"], "-" if result["decode_tok_s"] is None
             else "%.2f tok/s" % result["decode_tok_s"], len(rows), result["e2e_tok_s"]))
    print("phases: %s" % json.dumps(result["prof"], sort_keys=True))
    if result.get("spec", {}).get("stats"):
        st = result["spec"]["stats"]
        acc = st["accepted"] / st["drafted"] if st["drafted"] else 0.0
        print("spec k=%d: %d passes, %d/%d drafts accepted (%.1f%%), draft %.2f s, verify %.2f s, rollback %.3f s"
              % (result["spec"]["k"], st["passes"], st["accepted"], st["drafted"], 100 * acc, st["draft_s"],
                 st["verify_s"], st["rollback_s"]))
    if result.get("dense"):
        print("dense on the card: %s" % json.dumps(result["dense"], sort_keys=True))
    if "ab" in result:
        for name, arm in result["ab"].items():
            print("  %-6s decode %s tok/s, e2e %.3f tok/s, attention %.2f s, router+shared %.2f s"
                  % (name, "-" if arm["decode_tok_s"] is None else "%.3f" % arm["decode_tok_s"],
                     arm["e2e_tok_s"], arm["prof"]["attention"], arm["prof"]["router+shared"]))
        print("  same tokens: %s" % result["ab_same_tokens"])
    print("expert hot set: %s" % json.dumps(result["hot"], sort_keys=True))
    if "reference_tokens" in result:
        print("reference ids: %s" % result["reference_tokens"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
