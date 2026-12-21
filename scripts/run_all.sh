#!/bin/bash
# One machine, whole pipeline: smoke test -> asym benchmarks (SQuAD, HotpotQA, synthetic; 512 items each) -> LLM judge -> REPORT.md + zip.
# Usage: scripts/run_all.sh Qwen/Qwen3-8B [none|4bit] [run-id] [judge-model]     (judge default Qwen/Qwen3-4B)
set -e
MODEL=${1:?model id, e.g. Qwen/Qwen3-8B}; QUANT=${2:-none}; RUN_ID=${3:-$(date +%Y%m%d-%H%M)}; JUDGE=${4:-Qwen/Qwen3-4B}
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
TAG="$(echo "$MODEL" | sed 's#/#--#')_$([ "$QUANT" = none ] && echo bf16 || echo nf4)"
RUN="results/$TAG/$RUN_ID"
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --suite asym_public --smoke --index 0 --run   # minutes; fails early if model/env is wrong
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --run-id "$RUN_ID" --run --continue-on-error
python scripts/analyse_run.py "$RUN"
python scripts/judge_run.py "$RUN" --judge-model "$JUDGE"
python scripts/make_report.py "$RUN"            # REPORT.md + results/${TAG}_${RUN_ID}.zip
