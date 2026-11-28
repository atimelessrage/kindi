#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Short-context three-way A/B post-half8: K7 vs split vs fused, 3 runs each
# in round-robin order on the same ~15-token prompt. Env overrides per process
# only; no default changes. Run from anywhere; results land under
# bench-logs/attn4/short-posthalf8/ (gitignored scratch). Run arms
# sequentially, never against another device job (~10 min total).
set -u
cd "$(dirname "$0")/.."
PROMPT='The first sixteen prime numbers are 2, 3, 5,'
OUT="bench-logs/attn4/short-posthalf8"
mkdir -p "$OUT"
for r in 1 2 3; do
  KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > "$OUT/run-k7-r$r.json" 2>"$OUT/run-k7-r$r.err"
  echo "round $r k7 exit=$?"
  KINDI_INTEL_ATTN=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > "$OUT/run-split-r$r.json" 2>"$OUT/run-split-r$r.err"
  echo "round $r split exit=$?"
  KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > "$OUT/run-fused-r$r.json" 2>"$OUT/run-fused-r$r.err"
  echo "round $r fused exit=$?"
  sleep 10
done
echo "ALL-DONE"
