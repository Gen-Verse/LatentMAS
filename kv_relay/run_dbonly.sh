#!/bin/bash
cd /d/Projects/a2i2/kv_relay
export HF_HOME=D:/Projects/a2i2/.latentmas_test/hf HF_HUB_OFFLINE=1 PYTHONUTF8=1
PY=/d/Projects/a2i2/.latentmas_test/venv/Scripts/python.exe
O=runs/phase2/dbonly_20261221
$PY run_asym.py --model Qwen/Qwen3-4B --quant 4bit --device cuda --temperature 0.001 --allow_unknown 1 --terse 1 --thinking 0 --max_new_tokens 160 \
  --datasets squad_n100,hotpot_n100 --n 100 --settings Kdb0,Kdb10,Kqi0 --out $O/main > $O/main.log 2>&1
echo "rc=$? $(date +%H:%M:%S)" > $O/main.done
