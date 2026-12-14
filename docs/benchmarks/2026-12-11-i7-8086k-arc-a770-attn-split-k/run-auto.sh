#!/usr/bin/env bash
# Auto-K check: 2B picks K=4; the 24-head 27B stays at K=0.  The 4K reference
# is the no-split control; the 27B auto-off rule is covered by the unit test.
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../.." || exit 1
PACK2="${KINDI_2B_PACK:-C:/Users/ICH/.kindi/packs/bonsai-2b}"
PACK27="${KINDI_27B_PACK:-C:/Users/ICH/.kindi/packs/bonsai-2.5-27b}"
rc=0

run() {
    label=$1 pack=$2 ctx=$3 split=$4 name=$5 fill=$6 expected=$7
    args=(--check "$label" --pack-"${label}" "$pack" --fill-to "$fill" --ctx "$ctx"
          --n-new 1 --attn-split "$split" --save-logits "$OUT/logits-$name.npy"
          --json-out "$OUT/$name.json")
    if [ -n "$expected" ]; then args+=(--expected-ids "$expected"); fi
    python tools/arc_regression.py "${args[@]}" 2>&1 | tee "$OUT/$name.txt"
    st=${PIPESTATUS[0]}; echo "exit=$st"; [ "$st" -eq 0 ] || rc=1
}

run 2b "$PACK2" 12288 auto 2b-4k-auto 4096 128
run 27b "$PACK27" 8192 0 27b-4k-ref 4096 128
python "$OUT/auto-gate.py" || rc=1
exit "$rc"
