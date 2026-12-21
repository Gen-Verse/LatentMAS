#!/bin/bash
# One command of the suite per array task. Edit the #SBATCH lines and the variables below for your cluster.
#   sbatch --array=0-27 scripts/slurm_array.sbatch      # all 28 commands (see --list); all tasks of one array share the run-id slurm-<jobid>
#   MODEL=Qwen/Qwen3-14B sbatch --array=0-2 scripts/slurm_array.sbatch   # only the first three commands (asym_public x2, asym_synth)
#   MODEL=Qwen/Qwen3-8B SUITE=asym_public SHARDS=8 sbatch --array=0-15 scripts/slurm_array.sbatch   # 2 datasets x 8 shards = 16 tasks
#   (print the list first: python scripts/run_suite.py --model ... --suite asym_public --shards 8 --list)
#SBATCH --job-name=kvrelay
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm-%A_%a.log
set -e
MODEL=${MODEL:-Qwen/Qwen3-8B}          # 8B bf16 ~ 20 GB VRAM, 14B bf16 ~ 36 GB; use QUANT=4bit for less
QUANT=${QUANT:-none}
SUITE=${SUITE:-all}
SIZE=${SIZE:-512}; SHARDS=${SHARDS:-1}; PROFILE=${PROFILE:-core}   # all tasks of one array must use the same values
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"   # repository root (submit from it)
python scripts/run_suite.py --model "$MODEL" --quant "$QUANT" --suite "$SUITE" --size "$SIZE" --shards "$SHARDS" --profile "$PROFILE" --run-id "${RUN_ID:-slurm-${SLURM_ARRAY_JOB_ID:-local}}" --index "${SLURM_ARRAY_TASK_ID:-0}" --run
