#!/bin/bash
# waits for run_phase2.sh to finish, then sweeps m for the relay (gsm8k, Qwen3-4B nf4)
cd "$(dirname "$0")"
while [ ! -f runs/phase2/chain_done.txt ]; do sleep 30; done
PYTHONUTF8=1 ../.latentmas_test/venv/Scripts/python.exe -X utf8 kv_phase2_msweep.py --n 30 --ms 10,20,80 > runs/phase2/msweep_4b.log 2>&1
echo MSWEEP_DONE > runs/phase2/msweep_done.txt
