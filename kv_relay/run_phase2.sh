#!/bin/bash
# Phase 2 chain (one GPU job after the other): A = gsm8k end-to-end/prune/transfer on Qwen3-4B nf4 ; B = asymmetric tasks with more items on Qwen3-4B nf4
cd "$(dirname "$0")"
PY=../.latentmas_test/venv/Scripts/python.exe
export PYTHONUTF8=1
$PY -X utf8 kv_phase2.py --n 30 --max_new 384 --out runs/phase2/gsm8k_4b > runs/phase2/gsm8k_4b.log 2>&1
$PY -X utf8 run_asym.py --model Qwen/Qwen3-4B --quant 4bit --thinking 0 --terse 1 --max_new_tokens 160 \
    --datasets eq_linear_n20,eq_compose_n20,reg_lookup_n20 --n 16 --settings A,C,D,B0,B10,B40,B80,E40,Lps40 \
    --out runs/phase2/asym_4b > runs/phase2/asym_4b.log 2>&1
echo CHAIN_DONE > runs/phase2/chain_done.txt
