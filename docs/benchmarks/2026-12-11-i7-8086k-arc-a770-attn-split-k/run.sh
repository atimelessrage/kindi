#!/usr/bin/env bash
# A/B the B1 split-K prototype against attn_decode_wg on the 2B pack.
# Writes the four regression reports, final logits and command logs beside this file.
set -u
cd "$(dirname "$0")/../../.." || exit 1
OUT="$(cd "$(dirname "$0")" && pwd)"
PACK="${KINDI_2B_PACK:-C:/Users/ICH/.kindi/packs/bonsai-2b}"

run() {
    label=$1 fill=$2 split=$3
    echo "== $label =="
    python tools/arc_regression.py --check 2b --pack-2b "$PACK" \
        --fill-to "$fill" --ctx 12288 --n-new 1 --expected-ids 128 \
        --attn-split "$split" --save-logits "$OUT/logits-$label.npy" \
        --json-out "$OUT/regression-$label.json" 2>&1 | tee "$OUT/run-$label.txt"
    echo "exit=${PIPESTATUS[0]}"
}

run 4k-ref 4096 0
run 4k-split4 4096 4
run 8k-ref 8192 0
run 8k-split4 8192 4
