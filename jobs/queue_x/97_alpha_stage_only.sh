# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/97_alpha_stage_only.sh on 2026-12-18
#!/bin/bash
# User 06/12: the 59a2/59a3 AlphaCLIP grid, but trained like test 6 = ONLY the stage (ClinFusion frozen, no LoRA; AlphaCLIP frozen).
# Same data/masks as 59a2: Medical-SAM3 fine-tuned box-only masks (predbox_ft), train-src {gt,pred,mix} x regions {all,named},
# 3,496 SLAKE train CT/MRI questions, 2 epochs, stage lr 1e-4, eff. batch 16; test 700 CT/MRI questions x test masks {pred,gt,mix},
# MediX protocol, Qwen3-14B judge. Runs stage_{src}_{regions}. base and nodam (59a2) copied in for the table.
# Queue position: user 06/12 "avant 98b et 99b".
set -uo pipefail
M=/scratch.global/radke149/mask_protocol
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUNS=$M/runs; RES=$M/results/slake_stageonly; LOG=$M/logs
PD=$M/data/slake_proc/predbox_ft
mkdir -p $RUNS $RES $LOG
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
cd $M
for f in base nodam; do cp -n $M/results/slake/${f}_medix_gen.jsonl $M/results/slake/${f}_medix_eval.jsonl $RES/; done
OPT="--encoder alpha --alpha-feat vector --pred-dir $PD --no-lora --freeze-alpha"
echo "=== $(date '+%F %T') smoke: stage-only, 3 optimizer steps + 16 test questions"
BS="--bs 2 --accum 8"
smoke() {
  rm -rf $RUNS/_smoke_stage
  CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/train_dam_lora.py --out $RUNS/_smoke_stage $OPT --train-src mix --regions all \
    --max-steps 3 --limit 200 $BS > $LOG/smoke_stage_train.log 2>&1 \
  && grep "trainable params" $LOG/smoke_stage_train.log \
  && CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/eval_dam.py gen --run $RUNS/_smoke_stage --test-src mix --limit 16 \
    --out $RUNS/_smoke_stage/eval > $LOG/smoke_stage_eval.log 2>&1
}
if ! smoke; then
  tail -5 $LOG/smoke_stage_train.log $LOG/smoke_stage_eval.log
  if grep -q "OutOfMemory\|CUDA out of memory" $LOG/smoke_stage_train.log; then
    echo "OOM at bs 2: retry bs 1 x accum 16 (same effective batch 16)"; BS="--bs 1 --accum 16"
    smoke || { tail -5 $LOG/smoke_stage_train.log $LOG/smoke_stage_eval.log; echo "SMOKE FAILED at bs 1 too"; exit 1; }
  else
    echo "SMOKE FAILED"; exit 1
  fi
fi
# trainable must be the stage only (808.6M as in test 6): no lora, no encoder group
grep "trainable params" $LOG/smoke_stage_train.log | grep -q "'lora': '0.0M'.*'dam': '0.0M'" \
  || { echo "UNEXPECTED trainable groups: $(grep 'trainable params' $LOG/smoke_stage_train.log)"; exit 1; }
echo "batch setting: $BS"
JOBS=()
for src in gt pred mix; do for reg in all named; do
  JOBS+=("stage_${src}_${reg}|$OPT --train-src $src --regions $reg")
done; done
pool() {
  local fn=$1; declare -A busy=()
  for j in "${JOBS[@]}"; do
    while :; do
      for g in "${G[@]}"; do
        p=${busy[$g]:-}; if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then
          $fn "$g" "${j%%|*}" "${j#*|}" & busy[$g]=$!; continue 3; fi
      done
      sleep 20
    done
  done
  wait
}
train_one() {
  local g=$1 n=$2 opts=$3
  [ -s $RUNS/$n/trainable.pt ] && { echo "$n already trained"; return; }
  echo "=== $(date '+%F %T') train $n on GPU $g"
  CUDA_VISIBLE_DEVICES=$g $PY scripts/train_dam_lora.py --out $RUNS/$n $opts $BS > $LOG/train_$n.log 2>&1 \
    && echo "=== $(date '+%F %T') trained $n: last $(tail -1 $RUNS/$n/train_log.jsonl)" \
    || { echo "TRAIN FAILED $n"; tail -3 $LOG/train_$n.log; }
}
eval_one() {
  local g=$1 n=$2
  [ -s $RUNS/$n/trainable.pt ] || { echo "skip eval $n (no checkpoint)"; return; }
  echo "=== $(date '+%F %T') gen $n on GPU $g"
  CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_dam.py gen --run $RUNS/$n --test-src pred gt mix --out $RES > $LOG/gen_$n.log 2>&1 \
    || { echo "GEN FAILED $n"; tail -3 $LOG/gen_$n.log; }
}
pool train_one
echo "=== $(date '+%F %T') generation"
pool eval_one
echo "=== $(date '+%F %T') judge (Qwen3-14B)"
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $RES --tp 4 > $LOG/judge_stageonly.log 2>&1 \
  || { tail -20 $LOG/judge_stageonly.log; echo "JUDGE FAILED"; exit 1; }
$VPY -I scripts/eval_dam.py report --out $RES | tee $RES/report.txt
echo "=== $(date '+%F %T') done"
