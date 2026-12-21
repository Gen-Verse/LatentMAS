#!/bin/bash
# After a SLURM array (or any sharded run) has finished: merge parts, LLM-judge, report + zip.
# Usage: scripts/finish_run.sh results/<model>/<run-id> [judge-model]      (judge default Qwen/Qwen3-4B)
set -e
RUN=${1:?run folder}; JUDGE=${2:-Qwen/Qwen3-4B}
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
python scripts/analyse_run.py "$RUN"
python scripts/judge_run.py "$RUN" --judge-model "$JUDGE"
python scripts/make_report.py "$RUN"
