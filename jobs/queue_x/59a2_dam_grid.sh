# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/59a2_dam_grid.sh on 2026-12-18
#!/bin/bash
# User order 01/12: mask protocol on SLAKE CT/MRI (X-ray ignored), ClinFusion-8B, LoRA stage.
# Grid: train mask source {gt,pred,mix} x regions {all,named} x DAM mode {full,focal} = 12 runs + no-DAM LoRA control.
# Each DAM run eval'd with test masks {pred,gt,mix}; plus plain ClinFusion through the same HF path ("base").
# MediX protocol, Qwen3-14B judge. Code + PLAN: /scratch.global/radke149/mask_protocol. Needs 60_medsam3_slake.
# User 03/12: predicted masks = Medical-SAM3 box-only, all structures (data/slake_proc/predbox_ft); and the same grid with
# AlphaCLIP (vector, encoder TRAINED like DAM) in place of DAM: alpha_{src}_{regions} (6 runs, no focal mode).
set -uo pipefail
M=/scratch.global/radke149/mask_protocol
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
RUNS=$M/runs; RES=$M/results/slake; LOG=$M/logs
PD=$M/data/slake_proc/predbox_ft
mkdir -p $RUNS $RES $LOG
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
cd $M
for s in train test; do ls $PD/$s/*.png > /dev/null 2>&1 || { echo "no predicted masks for $s: 59a1_medsam3_slake (ex-60) not done"; exit 1; }; done

echo "=== $(date '+%F %T') smoke: LoRA no-DAM and AlphaCLIP all/mix, 3 optimizer steps + 16 test questions each"
BS="--bs 2 --accum 8"
smoke() {
  rm -rf $RUNS/_smoke $RUNS/_smoke_alpha
  ( CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/train_dam_lora.py --out $RUNS/_smoke --no-dam \
    --pred-dir $PD --max-steps 3 --limit 200 $BS > $LOG/smoke_train.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/eval_dam.py gen --run $RUNS/_smoke --test-src mix --limit 16 \
    --out $RUNS/_smoke/eval > $LOG/smoke_eval.log 2>&1 ) &
  local p1=$!
  ( CUDA_VISIBLE_DEVICES=${G[1]} $PY scripts/train_dam_lora.py --out $RUNS/_smoke_alpha --encoder alpha --train-src mix \
    --regions all --pred-dir $PD --max-steps 3 --limit 200 $BS > $LOG/smoke_alpha_train.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=${G[1]} $PY scripts/eval_dam.py gen --run $RUNS/_smoke_alpha --test-src mix --limit 16 \
    --out $RUNS/_smoke_alpha/eval > $LOG/smoke_alpha_eval.log 2>&1 ) &
  local p2=$!
  wait $p1; local r1=$?; wait $p2; local r2=$?
  [ $r1 = 0 ] && [ $r2 = 0 ]
}
if ! smoke; then
  tail -5 $LOG/smoke_train.log $LOG/smoke_eval.log $LOG/smoke_alpha_train.log $LOG/smoke_alpha_eval.log
  if grep -q "OutOfMemory\|CUDA out of memory" $LOG/smoke_train.log $LOG/smoke_alpha_train.log; then
    echo "OOM at bs 2: retry bs 1 x accum 16 (same effective batch 16)"; BS="--bs 1 --accum 16"
    smoke || { tail -5 $LOG/smoke_train.log $LOG/smoke_eval.log; echo "SMOKE FAILED at bs 1 too: stopping (no method change made)"; exit 1; }
  else
    echo "SMOKE FAILED"; exit 1
  fi
fi
grep peak_gib $LOG/smoke_train.log $LOG/smoke_alpha_train.log | tail -2; head -3 $RUNS/_smoke/eval/*_medix_gen.jsonl $RUNS/_smoke_alpha/eval/*_medix_gen.jsonl
echo "batch setting: $BS"

# ---- job pool: one run per GPU
JOBS=()
# user 04/12 evening: the 12 DAM runs removed; only the 6 AlphaCLIP runs + the LoRA-only control (nodam) remain.
for src in gt pred mix; do for reg in all named; do
  JOBS+=("alpha_${src}_${reg}|--encoder alpha --alpha-feat vector --train-src $src --regions $reg --pred-dir $PD")
done; done
JOBS+=("nodam|--no-dam")
pool() {  # $1 = function name; runs it for every JOBS entry, 4 at a time, one GPU each
  local fn=$1 i=0; declare -A busy=()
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
    && echo "=== $(date '+%F %T') trained $n: $(grep -c . $RUNS/$n/train_log.jsonl) log lines, last $(tail -1 $RUNS/$n/train_log.jsonl)" \
    || { echo "TRAIN FAILED $n"; tail -3 $LOG/train_$n.log; }
}
eval_one() {
  local g=$1 n=$2
  local run=$RUNS/$n; [ $n = base ] && run=base
  [ $n = base ] || [ -s $run/trainable.pt ] || { echo "skip eval $n (no checkpoint)"; return; }
  echo "=== $(date '+%F %T') gen $n on GPU $g"
  CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_dam.py gen --run $run --test-src pred gt mix --out $RES > $LOG/gen_$n.log 2>&1 \
    || { echo "GEN FAILED $n"; tail -3 $LOG/gen_$n.log; }
}

pool train_one
echo "=== $(date '+%F %T') generation"
JOBS+=("base|")
pool eval_one
echo "=== $(date '+%F %T') judge (Qwen3-14B)"
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $RES --tp 4 > $LOG/judge.log 2>&1 \
  || { tail -20 $LOG/judge.log; echo "JUDGE FAILED"; exit 1; }
$VPY -I scripts/eval_dam.py report --out $RES | tee $RES/report.txt
echo "=== $(date '+%F %T') done"
