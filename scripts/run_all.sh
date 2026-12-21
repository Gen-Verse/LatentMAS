#!/bin/bash
# One machine: smoke test (results/_smoke/), then the full run. Usage: scripts/run_all.sh Qwen/Qwen3-8B [none|4bit] [run-id]
set -e
MODEL=${1:?model id, e.g. Qwen/Qwen3-8B}; QUANT=${2:-none}; RUN_ID=${3:-$(date +%Y%m%d-%H%M)}
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --suite asym_public --smoke --index 0 --run   # a few minutes; fails early if model/env is wrong
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --run-id "$RUN_ID" --suite all --run --continue-on-error
