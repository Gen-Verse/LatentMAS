#!/bin/bash
# wait for the first launcher, then: always-guess prompt + T0 identity control
cd /d/Projects/a2i2/kv_relay
until grep -q ALL_DONE runs/progress.txt; do sleep 5; done
PY=/d/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
echo "=== guess $(date +%T)" >> runs/progress2.txt
$PY run_asym.py --datasets reg_lookup,reg_2hop,squad,hotpot --n 8 --allow_unknown 0 --settings A,C,T0,B0,B10,B40,D,X10 --out runs/guess > runs/guess.log 2>&1
echo "    guess rc=$? $(date +%T)" >> runs/progress2.txt
echo ALL_DONE2 >> runs/progress2.txt
