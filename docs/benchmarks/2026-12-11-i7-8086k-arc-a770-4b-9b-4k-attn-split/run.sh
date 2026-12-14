#!/usr/bin/env bash
# 4K prefill A/B on the A770: attn-split auto (K=2 at the time; the rule is now K=4) against explicit 0.
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="${KINDI_BENCH:-T:/kindi-bench}/4k-ab"
mkdir -p "$OUT"
for spec in "4b|bonsai-4b" "9b|bonsai-9b"; do
  IFS='|' read -r name pack <<< "$spec"
  timeout 2400 python tools/arc_regression.py --check "$name" --pack-${name} \
    "C:/Users/ICH/.kindi/packs/$pack" --ctx 8192 --fill-to 4096 --n-new 3 \
    --attn-split 0 --save-golden "$OUT/${name}-4k-golden.json" \
    --json-out "$OUT/${name}-4k-split0.json" 2>&1 | tee "$OUT/${name}-4k-split0.log"
  timeout 2400 python tools/arc_regression.py --check "$name" --pack-${name} \
    "C:/Users/ICH/.kindi/packs/$pack" --ctx 8192 --fill-to 4096 --n-new 3 \
    --attn-split auto --golden "$OUT/${name}-4k-golden.json" \
    --json-out "$OUT/${name}-4k-auto.json" 2>&1 | tee "$OUT/${name}-4k-auto.log"
  echo "=== $name split0 and auto written to $OUT"
done
