"""The 27B K/V cache at a few contexts, in the CPU engine's row layouts.

    python sizes.py                 # the 27B geometry recorded in this directory
    python sizes.py --pack <pack>   # read the geometry from a built pack's manifest
    python sizes.py --out sizes.json

Every row is `[head_dim]` fp16 values for f16, or `[head_dim]` int8 values followed by
`[head_dim/32]` fp16 scales for q8_0; K and V each get one row per position and K/V head, on every
full-attention layer.  The arithmetic is the engine's allocation:
`2 * n_attn * kv_heads * row_bytes * ctx`.
"""
import argparse
import json
import os

DIMS = {"layers": 64, "width": 5120, "ffn": 17408, "heads": 24, "kv_heads": 4,
        "head_dim": 256, "rope_dim": 64, "state_size": 128, "gdn_inner": 6144,
        "full_attention_interval": 4}
CONTEXTS = (2048, 8192, 32768, 65536)


def table(dims, contexts):
    nl = int(dims["layers"])
    interval = int(dims["full_attention_interval"])
    natt = (nl + interval - 1) // interval
    kv_heads = int(dims["kv_heads"])
    hd = int(dims["head_dim"])
    f16_row = hd * 2
    q8_row = hd + 2 * (hd // 32)
    f16_token = 2 * natt * kv_heads * f16_row
    q8_token = 2 * natt * kv_heads * q8_row
    rows = []
    for ctx in contexts:
        f16 = f16_token * ctx
        q8 = q8_token * ctx
        rows.append({"ctx": ctx, "f16_bytes": f16, "q8_bytes": q8,
                     "f16_mib": round(f16 / 2 ** 20, 2), "q8_mib": round(q8 / 2 ** 20, 2),
                     "q8_fraction": round(q8 / f16, 4)})
    return {"dims": dims, "attention_layers": natt, "kv_heads": kv_heads, "head_dim": hd,
            "f16_row_bytes": f16_row, "q8_row_bytes": q8_row,
            "f16_bytes_per_token": f16_token, "q8_bytes_per_token": q8_token, "contexts": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack")
    ap.add_argument("--out")
    args = ap.parse_args()
    dims = DIMS
    if args.pack:
        with open(os.path.join(args.pack, "kindi_pack.json"), encoding="utf-8") as f:
            dims = json.load(f)["dimensions"]
    out = table(dims, CONTEXTS)
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
