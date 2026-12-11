#!/usr/bin/env python
"""Build the 2,048-token Qwen4 prompt for the native Arc measurement.

Usage: python prompt-2k.py MODEL OUT.json

Takes the first context tokens from docs/BENCHMARKS.md and ends the prompt with
a short question, so the reply is a real answer and the prompt is exactly 2,048
token ids.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from kindi.gguf import GGUF  # noqa: E402
from kindi.lightning_tokenizer import LightningTokenizer  # noqa: E402

MODEL = sys.argv[1]
OUT = sys.argv[2]
N = 2048
QUESTION = "\n\nUser: What is the capital of France?\nAssistant:"

tok = LightningTokenizer(GGUF(MODEL).kv, user_defined=True)
assert not tok.add_bos, "the model adds BOS; adjust the composition"
context = open(os.path.join(ROOT, "docs", "BENCHMARKS.md"), encoding="utf-8").read()
cids = tok.encode(context)
qids = tok.encode(QUESTION)
if len(cids) + len(qids) < N:
    raise SystemExit("context is too short: %d + %d tokens" % (len(cids), len(qids)))
ids = cids[:N - len(qids)] + qids
assert len(ids) == N
text = tok.decode(ids)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"prompt_tokens": len(ids), "question": QUESTION,
               "context_source": "docs/BENCHMARKS.md",
               "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
               "ids": ids, "tail_text": text[-300:]}, f)
print(",".join(str(i) for i in ids))
print("tokens=%d question_tokens=%d" % (len(ids), len(qids)), file=sys.stderr)
