#!/bin/bash
# Wait for the sweep's driver to exit, then run gate 1 on the mandatory contexts.
cd "$(dirname "$0")/../../.." || exit 1
D=docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep
while tasklist /FI "PID eq 9612" 2>/dev/null | grep -q 9612; do sleep 30; done
PYTHONIOENCODING=utf-8 python "$D/fidelity.py" > "$D/fidelity.log" 2>&1
echo "fidelity exit=$?"
