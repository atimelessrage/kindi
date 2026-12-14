#!/usr/bin/env bash
# Re-run the 4B/9B server gate, 4K opening, verify and 2K decode/TTFT checks.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p docs/benchmarks/2026-12-11-i7-8086k-arc-a770-4b-9b-server
# The later checks write to $BENCH, so a re-run cannot overwrite the logs
# tracked with this page. Copy a log here only when it becomes evidence.
BENCH="${KINDI_BENCH:-T:/kindi-bench}"
mkdir -p "$BENCH"
for spec in "4b|T:/kindi-pytest-4b|bonsai-4b" "9b|T:/kindi-pytest-9b|bonsai-9b"; do
  IFS='|' read -r name base pack <<< "$spec"
  KINDI_ARC_PACK="C:/Users/ICH/.kindi/packs/$pack" KINDI_ARC_CTX=2048 \
    KINDI_INTEL_ATTN_SPLIT=0 KINDI_ARC_EXPECT_TRIT_PACK=4 \
    python -m pytest -q tests/test_intel_server.py \
    --basetemp="$base" 2>&1 | tee "docs/benchmarks/2026-12-11-i7-8086k-arc-a770-4b-9b-server/${name}-server-tests.log"
done

# 4K saved opening: 4,095 tokens saved, device K/V rows scribbled, restored.
for spec in "4b|bonsai-4b" "9b|bonsai-9b"; do
  IFS='|' read -r name pack <<< "$spec"
  KINDI_ARC_PACK="C:/Users/ICH/.kindi/packs/$pack" timeout 1800 \
    python "docs/benchmarks/2026-12-11-i7-8086k-arc-a770-4b-9b-server/check-opening-4k.py" \
    > "$BENCH/${name}-4k-opening.log" 2>&1
  echo "=== $name opening exit $?"
  cat "$BENCH/${name}-4k-opening.log"
done

# kindi verify: the bundled llama.cpp references (4 prompts + one 3,014-token row).
for spec in "4b|bonsai-4b" "9b|bonsai-9b"; do
  IFS='|' read -r name pack <<< "$spec"
  KINDI_DEVICE=intel timeout 1800 python -m kindi --pack "C:/Users/ICH/.kindi/packs/$pack" verify \
    > "$BENCH/${name}-verify-40.log" 2>&1
  echo "=== $name verify exit $?"
  cat "$BENCH/${name}-verify-40.log"
done

# 2K server decode and TTFT: three requests per pack, auto (K=2 at the time; now K=4).
# The fixed 2K prompt is the same text the server TTFT page uses (11,000 chars);
# keep this block byte-identical with that page's run.sh or the pages diverge.
python - "$BENCH" <<'PY'
import pathlib
import sys
out = pathlib.Path(sys.argv[1])
para = ("The machine reads one token at a time. It keeps the state of every layer in memory. "
        "A steady stream of small steps moves the answer forward. We measure the time for each step "
        "and the time before the first token appears. The numbers are written to a report so another "
        "run can compare them. ")
(out / "prompt-2k.txt").write_text((para * 200)[:11000], encoding="utf-8")
PY
for spec in "4b|bonsai-4b" "9b|bonsai-9b"; do
  IFS='|' read -r name pack <<< "$spec"
  KINDI_INTEL_ATTN_SPLIT=auto timeout 1800 python tools/arc_server_ab.py \
    --pack "C:/Users/ICH/.kindi/packs/$pack" --out "$BENCH/${name}-2k-server.json" \
    --ctx 4096 --max-tokens 32 --runs 3 --transport uvicorn \
    --prompt-file "$BENCH/prompt-2k.txt" > "$BENCH/${name}-2k-server.log" 2>&1
  echo "=== $name 2K exit $?"
  cat "$BENCH/${name}-2k-server.log"
done
