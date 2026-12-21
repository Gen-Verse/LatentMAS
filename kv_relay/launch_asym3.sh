#!/bin/bash
cd /d/Projects/a2i2/kv_relay
PY=/d/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
echo "=== long2 $(date +%T)" >> runs/progress3.txt
$PY run_asym.py --datasets reg_lookup_n100 --n 6 --allow_unknown 0 --settings A,T0,B0,B10,D --out runs/long2 > runs/long2.log 2>&1
echo "    long2 rc=$? $(date +%T)" >> runs/progress3.txt
echo ALL_DONE3 >> runs/progress3.txt
