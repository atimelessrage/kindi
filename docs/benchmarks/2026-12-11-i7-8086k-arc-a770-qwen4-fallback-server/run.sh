#!/usr/bin/env bash
# Run the two hardware checks in this page.  The Qwen4 failure is injected at the
# real Q4KMatVec.add boundary; see README.md.  The Intel pack defaults to the 2B pack.
set -u
OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../.." || exit 1
PACK="${KINDI_ARC_PACK:-C:/Users/ICH/.kindi/packs/bonsai-2b}"
rc=0

echo "== Intel server (2B pack) =="
KINDI_ARC_PACK="$PACK" KINDI_ARC_CTX=2048 KINDI_INTEL_ATTN_SPLIT=0 \
    python -m pytest -q tests/test_intel_server.py 2>&1 | tee "$OUT/intel-server.txt"
st=${PIPESTATUS[0]}; echo "exit=$st"; [ "$st" -eq 0 ] || rc=1

echo "== Intel opening test =="
KINDI_ARC_PACK="$PACK" KINDI_ARC_CTX=2048 KINDI_INTEL_ATTN_SPLIT=0 \
    python -m pytest -q tests/test_intel_server.py::test_the_arc_server_path_is_token_exact_and_resumes_a_saved_opening \
    2>&1 | tee "$OUT/intel-opening.txt"
st=${PIPESTATUS[0]}; echo "exit=$st"; [ "$st" -eq 0 ] || rc=1

echo "== Qwen4 allocation fallback =="
python "$OUT/qwen4-fallback.py" > "$OUT/qwen4-fallback.json" 2> "$OUT/qwen4-fallback.txt"
st=$?; echo "exit=$st"; [ "$st" -eq 0 ] || rc=1
exit "$rc"
