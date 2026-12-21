#!/bin/bash
# Follow-up queue (serial, GPU). Each job writes <name>.done when finished; failures do not stop the queue.
cd "$(dirname "$0")"
export HF_HOME=D:/Projects/a2i2/.latentmas_test/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
R=runs/phase2/followup_20261221
COMMON="--model Qwen/Qwen3-4B --quant 4bit --device cuda --temperature 0.001 --allow_unknown 1 --terse 1"
job() { name=$1; shift
  if [ -f $R/$name.done ]; then echo "skip $name"; return; fi
  echo "[$(date +%H:%M:%S)] start $name"
  python -B -X utf8 run_asym.py "$@" --out $R/$name > $R/$name.log 2>&1
  echo "rc=$? $(date +%H:%M:%S)" > $R/$name.done
  echo "[$(date +%H:%M:%S)] end $name $(cat $R/$name.done)"
}
# 0. thinking pilot (2 q) to measure speed/parse
job think_pilot --datasets squad_n100 --n 2 --settings B0,D --thinking 1 --max_new_tokens 1536 $COMMON
# 1. non-thinking, items 48..99 (items 0..47 already done in asym_public_4b_nf4_n48)
for ds in squad hotpot; do
  job nt_ext_${ds} --datasets ${ds}_n100 --offset 48 --n 52 --settings B0,B2,B5,B10,B20,C,Lps40,D --thinking 0 --max_new_tokens 160 $COMMON
done
# 1b. controls on items 10..47 (items 0..9 already done)
for ds in squad hotpot; do
  job nt_ctrl_${ds} --datasets ${ds}_n100 --offset 10 --n 38 --settings C,Lps40 --thinking 0 --max_new_tokens 160 $COMMON
done
echo "[$(date +%H:%M:%S)] queue1 finished"
