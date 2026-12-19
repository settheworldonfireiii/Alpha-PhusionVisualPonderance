# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_s_lora_control.sh on 2026-12-18
#!/bin/bash
# User order 13/12: LoRA control after the cascade (zzzx_q) and the transfer (zzzx_r): ClinFusion + LoRA, NO region,
# matched to the best cascade stage and to the best transfer configuration of VQA-RAD and of PathVQA. Train a) the winner's
# routed questions, b) all training questions; LoRA r64/a128 and r296/a592; the winner's seed; eval routed + all.
# Details: mask_protocol/scripts/lora_control.py docstring. Idempotent; re-queues itself when time runs short.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_s_lora_control
M=/scratch.global/radke149/mask_protocol; S=$M/scripts
D=$M/data/lora_control; RES=$M/results/lora_control; RUNS=$M/runs/lora_control; LOG=$M/logs/lora_control
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
left() { echo $(( $(date -d "$JOB_END" +%s) - $(date +%s) )); }
requeue() { cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
            echo "lora_control: $1: re-queued"; exit 0; }
fail() { echo "=== $(date '+%F %T') lora_control FAILED: $1"; exit 1; }
# 15/12 OOM precaution: training computes the logits at answer positions only (CF_ANSWER_LOGITS=1, same loss); a generation
# that runs out of memory is re-run with batches of 1 instead of 8.
mkdir -p $D $RES $RUNS $LOG; cd $M
/usr/bin/grep -aq "transfer done" $R/logs/zzzx_r_transfer.log 2>/dev/null || fail "transfer not finished"
[ -s $D/targets.json ] || $VPY -I $S/lora_control.py pick || fail pick

# one line per (target, train set, size): target seed qdir(train, '-' = SLAKE CT/MRI) test(slake|ds)
JOBS=()
while read tname seed qa qb test; do
  for tr in a b; do q=$qa; [ $tr = b ] && q=$qb
    for sz in r64 r296; do JOBS+=("$tname $tr $sz $seed $q $test"); done
  done
done < <(python3 -c "
import json
for t in json.load(open('$D/targets.json')):
    print(t['name'], t['seed'], t['train_a'], t['train_b'] or '-', t['test'])")

train_one() {  # gpu target tr size seed qdir test
  local g=$1 t=$2 tr=$3 sz=$4 k=$5 q=$6 run=$RUNS/$2/lora_$3_$4 r a
  [ $sz = r64 ] && { r=64; a=128; } || { r=296; a=592; }
  [ -s $run/trainable.pt ] && return 0
  rm -rf $run; mkdir -p $(dirname $run)
  local env=""; [ $q != - ] && env="SLAKE_QDIR=$q"
  env $env CF_ANSWER_LOGITS=1 CUDA_VISIBLE_DEVICES=$g $PY scripts/train_dam_lora.py --out $run --no-dam --lora-r $r --lora-alpha $a \
    --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $k > $LOG/train_${t}_$3_$4.log 2>&1 \
    || { tail -5 $LOG/train_${t}_$3_$4.log; echo "TRAIN FAILED $t $3 $4"; return 1; }
  grep -h "trainable params\|questions,\|saved" $LOG/train_${t}_$3_$4.log
}
gen_one() {  # gpu target tr size seed qdir test
  local g=$1 t=$2 tr=$3 sz=$4 test=$7 run=$RUNS/$2/lora_$3_$4 n=lora_$3_$4
  [ -s $RES/$t/${n}_medix_gen.jsonl ] && return 0
  local env=""; [ $test != slake ] && env="EVALDAM_ROWS=$M/data/transfer/$test/full/questions_test.jsonl"
  env $env CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_dam.py gen --run $run --name $n --out $RES/$t > $LOG/gen_${t}_$n.log 2>&1 \
    || { grep -q OutOfMemory $LOG/gen_${t}_$n.log && echo "out of memory, batch 1: $t $n" && env $env CUDA_VISIBLE_DEVICES=$g \
         $PY scripts/eval_dam.py gen --bs 1 --run $run --name $n --out $RES/$t > $LOG/gen_${t}_$n.log 2>&1; } \
    || { tail -5 $LOG/gen_${t}_$n.log; echo "GEN FAILED $t $n"; return 1; }
}
waves() {
  local fn=$1; shift; local jobs=("$@") i=0
  while [ $i -lt ${#jobs[@]} ]; do
    [ $(left) -lt 3600 ] && requeue "less than 1 h left for a $fn wave"
    local pids=() j
    for j in 0 1 2 3; do
      [ $((i + j)) -lt ${#jobs[@]} ] || break
      $fn ${G[$j]} ${jobs[$((i + j))]} & pids+=($!)
    done
    local bad=0 p; for p in "${pids[@]}"; do wait $p || bad=1; done
    [ $bad = 0 ] || fail "$fn wave starting at job $i"
    i=$((i + 4))
  done
}
echo "=== $(date '+%F %T') ${#JOBS[@]} LoRA controls"
waves train_one "${JOBS[@]}"
waves gen_one "${JOBS[@]}"
for t in $(python3 -c "import json;print(*[t['name'] for t in json.load(open('$D/targets.json'))])"); do
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left for the judge"
  echo "=== $(date '+%F %T') judge $t"
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $RES/$t --tp 4 >> $LOG/judge.log 2>&1 \
    || { tail -20 $LOG/judge.log; fail "judge $t"; }
done
$VPY -I $S/lora_control.py report || fail report
echo "=== $(date '+%F %T') lora_control done"
