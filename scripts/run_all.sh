#!/bin/bash
# One machine: smoke test (results/_smoke/), full run (core profile), then the LLM judge.
# Usage: scripts/run_all.sh Qwen/Qwen3-8B [none|4bit] [run-id] [judge-model]
set -e
MODEL=${1:?model id, e.g. Qwen/Qwen3-8B}; QUANT=${2:-none}; RUN_ID=${3:-$(date +%Y%m%d-%H%M)}; JUDGE=${4:-$MODEL}
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
TAG="$(echo "$MODEL" | sed 's#/#--#')_$([ "$QUANT" = none ] && echo bf16 || echo nf4)"
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --suite asym_public --smoke --index 0 --run   # a few minutes; fails early if model/env is wrong
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --run-id "$RUN_ID" --run --continue-on-error
python scripts/analyse_run.py "results/$TAG/$RUN_ID"
python scripts/judge_run.py "results/$TAG/$RUN_ID" --judge-model "$JUDGE" --quant "$QUANT"
