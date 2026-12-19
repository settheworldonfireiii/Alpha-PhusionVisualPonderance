# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/20_tasks_base.sh on 2026-12-18
#!/bin/bash
# New datasets for OPD ClinFusion -> Qwen3-VL-30B-A3B base (user order 01/12: lambda 0.5 sampled, >= 3 datasets where
# ClinFusion leads): VQA-RAD, PathVQA, PMC-VQA. Step 1: ClinFusion image features (test + train images), then the
# MediX-protocol baseline of ClinFusion and of the base on each test set. A dataset is trained on only if ClinFusion's
# score is above the base's (data/tasks_lead.txt). Then queues step 2 (training).
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; S=$R/scripts; W=/scratch.global/radke149/slake_compare
CPY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
: > $R/data/tasks_lead.txt
echo "=== $(date '+%F %T') data preparation (prep_tasks.py, CPU work on this node)"
cd $R/data/pmc_src && { [ -s images_2.zip ] || curl -sL -o images_2.zip https://huggingface.co/datasets/RadGenome/PMC-VQA/resolve/main/images_2.zip; }
/scratch.global/radke149/envs/slake-vllm/bin/python -u $S/prep_tasks.py > $R/logs/prep_tasks.log 2>&1; echo "prep exit $?"
grep "train prompts written\|test items\|dropped\|kept" $R/logs/prep_tasks.log
for T in rad_vqa pmc_vqa path_vqa; do
  [ -s $W/medix_$T/medix_items.jsonl ] && [ -s $R/data/train_prompts_$T.jsonl ] || { echo "$T: data not prepared, skipped"; continue; }
  ln -sfn $W/slake_results/clinfusion_vllm $W/medix_$T/clinfusion_vllm
  echo "=== $(date '+%F %T') $T: ClinFusion features (test on GPU ${G[0]}, train on GPU ${G[1]})"
  ( cd $W && MEDIX_TASK=$T CUDA_VISIBLE_DEVICES=${G[0]} $CPY $S/medix_task.py embed --clin-root $W/ClinFusion --medix-root $W/MediX-R1 --out $W/medix_$T > $R/logs/task_embed_test_$T.log 2>&1 ) &
  P1=$!
  [ -s $R/data/teacher_embeds_$T.pt ] || CUDA_VISIBLE_DEVICES=${G[1]} $CPY $S/embed_train.py --prompts $R/data/train_prompts_$T.jsonl --out $R/data/teacher_embeds_$T.pt > $R/logs/task_embed_train_$T.log 2>&1 &
  P2=$!
  wait $P1; E1=$?; wait $P2; E2=$?
  tail -n 1 $R/logs/task_embed_train_$T.log
  [ $E1 = 0 ] && [ -s $W/medix_$T/clinfusion_embeds.pt ] && [ -s $R/data/teacher_embeds_$T.pt ] || { echo "$T: embed FAILED ($E1/$E2)"; tail -5 $R/logs/task_embed_test_$T.log $R/logs/task_embed_train_$T.log; continue; }
  bash $S/eval_task.sh clinfusion $T | grep "RESULT\|FAILED"
  OPD_NAME=qwen_base bash $S/eval_task.sh $(cat $R/data/qwen_base_path) $T | grep "RESULT\|FAILED"
  /scratch.global/radke149/envs/slake-vllm/bin/python -I - $W/medix_$T $T >> $R/data/tasks_lead.txt <<'PY'
import json,sys
d,t=sys.argv[1:]
acc=lambda m:sum(float(json.loads(l)["score"] or 0) for l in open(f"{d}/{m}_medix_eval.jsonl"))/sum(1 for _ in open(f"{d}/{m}_medix_eval.jsonl"))
c,b=acc("clinfusion"),acc("qwen_base")
print(t, "LEAD" if c>b else "NOLEAD", f"clinfusion {100*c:.1f} base {100*b:.1f}")
PY
done
cat $R/data/tasks_lead.txt
if grep -q " LEAD " $R/data/tasks_lead.txt; then mv $R/queue_x/next_tasks/30_tasks_train.sh $R/queue_x/; echo "training queued"; fi
