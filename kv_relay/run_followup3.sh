#!/bin/bash
# Queue 2: waits for queue 1, then H6 sender-tag ablation (0.6B thinking, GSM8K) and thinking-mode SQuAD/HotpotQA (4B nf4).
cd "$(dirname "$0")"
export HF_HOME=D:/Projects/a2i2/.latentmas_test/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
R=runs/phase2/followup_20261221
while kill -0 628 2>/dev/null; do sleep 30; done
CL=runs/phase2/paper_like_local/Qwen--Qwen3-0.6B_n30_prompt_kv_sender_closed/seed-1/DONE
while [ ! -f $CL ]; do sleep 30; done
COMMON="--model Qwen/Qwen3-4B --quant 4bit --device cuda --temperature 0.001 --allow_unknown 1 --terse 1"
job() { name=$1; shift
  if [ -f $R/$name.done ]; then echo "skip $name"; return; fi
  echo "[$(date +%H:%M:%S)] start $name"
  python -B -X utf8 run_asym.py "$@" --out $R/$name > $R/$name.log 2>&1
  echo "rc=$? $(date +%H:%M:%S)" > $R/$name.done
  echo "[$(date +%H:%M:%S)] end $name $(cat $R/$name.done)"
}
# 2. H6: does the sender's think-tag structure explain the Judger closing thinking at once?
if false; then
  echo "[$(date +%H:%M:%S)] start h6_sender"
  python -B -X utf8 run_paperlike.py --profile local --samples 30 --seeds 1 --cases prompt_kv_sender_omit prompt_kv_sender_closed --release-cuda-cache --continue-on-error --run > $R/h6_sender.log 2>&1
  echo "rc=$? $(date +%H:%M:%S)" > $R/h6_sender.done
  echo "[$(date +%H:%M:%S)] end h6_sender $(cat $R/h6_sender.done)"
fi
# 3. thinking mode on SQuAD / HotpotQA (first 30 questions, same ids as the non-thinking runs)
for ds in squad hotpot; do
  job think_${ds} --datasets ${ds}_n100 --n 30 --settings B0,B10,C,D --thinking 1 --max_new_tokens 1536 $COMMON
done
echo "[$(date +%H:%M:%S)] queue2 finished"
