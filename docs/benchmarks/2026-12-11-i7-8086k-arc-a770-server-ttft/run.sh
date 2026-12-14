#!/usr/bin/env bash
# Re-run the 2026-12-11 Arc server TTFT / tokens-per-second matrix.
# One process per case, two requests per process (cold prompt, then cached prompt).
set -euo pipefail
cd "$(dirname "$0")/../../.."
BENCH="${KINDI_BENCH:-T:/kindi-bench}"
PACKS="${KINDI_PACKS:-$HOME/.kindi/packs}"
mkdir -p "$BENCH"

# The prompt is fixed text, not sampled: the same paragraph repeated to a target length.
python - "$BENCH" <<'PY'
import pathlib
import sys
out = pathlib.Path(sys.argv[1])
para = ("The machine reads one token at a time. It keeps the state of every layer in memory. "
        "A steady stream of small steps moves the answer forward. We measure the time for each step "
        "and the time before the first token appears. The numbers are written to a report so another "
        "run can compare them. ")
body = para * 200
for name, chars in (("prompt-2k.txt", 11000), ("prompt-4k.txt", 22000), ("prompt-7k.txt", 30000)):
    (out / name).write_text(body[:chars], encoding="utf-8")
PY

run() {
  local name="$1" pack="$2" ctx="$3" prompt="$4" split="$5"
  echo "=== $name start $(date +%H:%M:%S)"
  KINDI_INTEL_ATTN_SPLIT="$split" python tools/arc_server_ab.py \
    --pack "$PACKS/$pack" --out "$BENCH/$name.json" --ctx "$ctx" \
    --max-tokens 32 --runs 2 --transport uvicorn \
    --prompt-file "$BENCH/$prompt" > "$BENCH/$name.log" 2>&1
  echo "=== $name exit $? $(date +%H:%M:%S)"
}

run 2b-2k-split0 bonsai-2b 4096 prompt-2k.txt 0
run 2b-2k-auto   bonsai-2b 4096 prompt-2k.txt auto
run 2b-4k-split0 bonsai-2b 8192 prompt-4k.txt 0
run 2b-4k-auto   bonsai-2b 8192 prompt-4k.txt auto
run 2b-7k-auto   bonsai-2b 8192 prompt-7k.txt auto
run 4b-2k-auto   bonsai-4b 4096 prompt-2k.txt auto
run 4b-2k-split0 bonsai-4b 4096 prompt-2k.txt 0
run 4b-4k-auto   bonsai-4b 8192 prompt-4k.txt auto
run 9b-2k-auto   bonsai-9b 4096 prompt-2k.txt auto
run 9b-2k-split0 bonsai-9b 4096 prompt-2k.txt 0
run 9b-4k-auto   bonsai-9b 8192 prompt-4k.txt auto
run 27b-2k-auto  bonsai-2.5-27b 4096 prompt-2k.txt auto
run 27b-4k-auto  bonsai-2.5-27b 8192 prompt-4k.txt auto

# Correctness gate with the auto default (split enabled), ctx 2048, CPU oracle.
for spec in "2b|bonsai-2b|T:/kindi-pytest-2b-default" "4b|bonsai-4b|T:/kindi-pytest-4b-default" "9b|bonsai-9b|T:/kindi-pytest-9b-default"; do
  IFS='|' read -r name pack base <<< "$spec"
  KINDI_ARC_PACK="$PACKS/$pack" KINDI_ARC_CTX=2048 KINDI_ARC_EXPECT_TRIT_PACK=4 \
    python -m pytest -q tests/test_intel_server.py --basetemp="$base" \
    > "$(dirname "$0")/${name}-server-tests-default.log" 2>&1
  echo "=== $name gate exit $?"
done

# Bounded 27B auto check on an idle card: K=0 and zero split calls (exits 1 on a miss).
# It writes to $BENCH so a re-run cannot overwrite the log tracked with this page.
python "$(dirname "$0")/check-27b-auto.py" > "$BENCH/27b-auto-check.log" 2>&1
cat "$BENCH/27b-auto-check.log"
