#!/bin/bash
# Primary observational run (non-thinking, near-greedy), then a longer-database run.
cd /d/Projects/a2i2/kv_relay
PY=/d/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
echo "=== main $(date +%T)" >> runs/progress.txt
$PY run_asym.py --datasets reg_lookup,reg_2hop,squad,hotpot --n 8 --out runs/main > runs/main.log 2>&1
echo "    main rc=$? $(date +%T)" >> runs/progress.txt
echo "=== long $(date +%T)" >> runs/progress.txt
$PY run_asym.py --datasets reg_lookup_n100 --n 6 --settings A,C,D,B0,B10,B40,X10 --out runs/long > runs/long.log 2>&1
echo "    long rc=$? $(date +%T)" >> runs/progress.txt
echo ALL_DONE >> runs/progress.txt
