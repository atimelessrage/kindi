#!/usr/bin/env bash
# Arc server matrix: 2B/4B/9B/27B at 2K/4K, 4B/9B at 8K and the 5-trit 27B, auto split-K.
set -uo pipefail
cd "$(dirname "$0")/../../.."
BENCH="${KINDI_BENCH:-T:/kindi-bench}"
OUT="$BENCH/matrix"
PACKS="${KINDI_PACKS:-C:/Users/ICH/.kindi/packs}"
PACK_27B_5TRIT="${KINDI_27B_5TRIT_PACK:-T:/kindi-packs/bonsai-2.5-27b-trit5}"
mkdir -p "$OUT"
python - "$BENCH" <<'PY'
import pathlib
import sys
out = pathlib.Path(sys.argv[1])
para = ("The machine reads one token at a time. It keeps the state of every layer in memory. "
        "A steady stream of small steps moves the answer forward. We measure the time for each step "
        "and the time before the first token appears. The numbers are written to a report so another "
        "run can compare them. ")
body = para * 200
for name, chars in (("prompt-2k.txt", 11000), ("prompt-4k.txt", 22000), ("prompt-8k.txt", 38000)):
    (out / name).write_text(body[:chars], encoding="utf-8")
PY
for model in 2b 4b 9b 27b; do
  case "$model" in
    2b) pack=bonsai-2b ;;
    4b) pack=bonsai-4b ;;
    9b) pack=bonsai-9b ;;
    27b) pack=bonsai-2.5-27b ;;
  esac
  for cell in "2k|4096|prompt-2k.txt" "4k|8192|prompt-4k.txt"; do
    IFS='|' read -r tag ctx prompt <<< "$cell"
    echo "=== $model $tag start $(date +%H:%M:%S)" >> "$OUT/run.log"
    KINDI_INTEL_ATTN_SPLIT=auto timeout 1800 python tools/arc_server_ab.py \
      --pack "$PACKS/$pack" --out "$OUT/$model-$tag.json" --ctx "$ctx" \
      --max-tokens 32 --runs 3 --transport uvicorn \
      --prompt-file "$BENCH/$prompt" > "$OUT/$model-$tag.log" 2>&1
    echo "=== $model $tag exit $? $(date +%H:%M:%S)" >> "$OUT/run.log"
  done
done
for cell in "2k|4096|prompt-2k.txt" "4k|8192|prompt-4k.txt"; do
  IFS='|' read -r tag ctx prompt <<< "$cell"
  echo "=== 27b-5trit $tag start $(date +%H:%M:%S)" >> "$OUT/run.log"
  KINDI_INTEL_ATTN_SPLIT=auto timeout 1800 python tools/arc_server_ab.py \
    --pack "$PACK_27B_5TRIT" --out "$OUT/27b-5trit-$tag.json" --ctx "$ctx" \
    --max-tokens 32 --runs 3 --transport uvicorn \
    --prompt-file "$BENCH/$prompt" > "$OUT/27b-5trit-$tag.log" 2>&1
  echo "=== 27b-5trit $tag exit $? $(date +%H:%M:%S)" >> "$OUT/run.log"
done
for model in 2b 4b 9b; do
  echo "=== $model 8k start $(date +%H:%M:%S)" >> "$OUT/run.log"
  KINDI_INTEL_ATTN_SPLIT=auto timeout 1800 python tools/arc_server_ab.py \
    --pack "$PACKS/bonsai-$model" --out "$OUT/$model-8k.json" --ctx 12288 \
    --max-tokens 32 --runs 3 --transport uvicorn \
    --prompt-file "$BENCH/prompt-8k.txt" > "$OUT/$model-8k.log" 2>&1
  echo "=== $model 8k exit $? $(date +%H:%M:%S)" >> "$OUT/run.log"
done
