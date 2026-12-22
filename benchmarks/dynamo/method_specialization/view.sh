#!/bin/bash
# Trace the call stack of each bytecode case with method specialization on,
# then open it in a terminal viewer. Needs `pip install textual`.
#   benchmarks/dynamo/method_specialization/view.sh
set -e
here="$(cd "$(dirname "$0")" && pwd)"
out="$(mktemp --suffix=.json)"
trap 'rm -f "$out"' EXIT
TORCH_DYNAMO_ENABLE_METHOD_SPECIALIZATION=1 python "$here/coverage_trace.py" "$out" > /dev/null
python "$here/coverage_view.py" "$out"
