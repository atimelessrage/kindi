"""One greedy CPU run of the 27B pack with a chosen K/V layout, for the q8_0 identity check.

    KINDI_DEVICE=cpu python run_kv.py --pack <pack> --kv f16 --out f16.json
    KINDI_DEVICE=cpu python run_kv.py --pack <pack> --kv q8_0 --out q8.json

Run the two commands as separate processes: a 27B engine holds the whole converted pack, so two
live engines at once would double the resident set for no benefit.  The script records the prompt,
the generated ids and text, the load/generate times and the exact K/V allocation the engine made.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

os.environ.setdefault("KINDI_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))

PROMPT = "In one sentence: what is a ternary weight?"


def fingerprint(ids):
    return hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--kv", required=True, choices=("f16", "q8_0"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    from kindi import cpu, tokenizer

    man = json.load(open(os.path.join(args.pack, "kindi_pack.json"), encoding="utf-8"))
    said = []
    t0 = time.perf_counter()
    eng = cpu.Engine(args.pack, ctx=args.ctx, threads=args.threads, log=said.append, kv=args.kv)
    load_s = time.perf_counter() - t0
    tok = tokenizer.Tok(eng.vocab, os.path.join(args.pack, "merges.txt"))
    body = "<|im_start|>user\n{0}<|im_end|>\n".format
    gen = "<|im_start|>assistant\n thinking\n\n</think>\n\n"
    ids = tok.encode(body(PROMPT)) + tok.encode(gen)

    t1 = time.perf_counter()
    got = eng.generate(ids, args.tokens)
    generate_s = time.perf_counter() - t1
    kv_bytes = sum(int(a.nbytes) for a in list(eng.Kc) + list(eng.Vc))
    rows = {
        "kv": eng.kv,
        "model": man.get("model"),
        "pack": os.path.basename(os.path.normpath(args.pack)),
        "host": "i7-8086K",
        "python": platform.python_version(),
        "threads": eng.threads,
        "isa": eng.isa,
        "ctx": args.ctx,
        "prompt": PROMPT,
        "prompt_tokens": len(ids),
        "reply_ids": got,
        "reply_text": tok.decode(got),
        "fingerprint": fingerprint(got),
        "load_seconds": round(load_s, 3),
        "generate_seconds": round(generate_s, 3),
        "kv_bytes": kv_bytes,
        "kv_bytes_per_token": kv_bytes // args.ctx,
        "kv_layers": len(eng.Kc),
        "kv_row_shape": list(eng.Kc[0].shape),
        "kv_dtype": str(eng.Kc[0].dtype),
        "load_log": said,
        "measured": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    eng.close()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    print("%-5s %3d tokens  %.2f s load  %.2f s generate  %s" % (
        args.kv, args.tokens, load_s, generate_s, fingerprint(got)))
    print("ids", got)
    print("text", repr(rows["reply_text"]))


if __name__ == "__main__":
    main()
