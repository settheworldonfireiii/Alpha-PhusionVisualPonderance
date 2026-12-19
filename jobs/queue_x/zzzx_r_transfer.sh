# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_r_transfer.sh on 2026-12-18
#!/bin/bash
# User order 13/12: IMMEDIATELY after the DEIMv2 cascade (zzzx_q_cascade): the 6 best cascade stages (config x seed) tested
# on VQA-RAD and PathVQA, without and with fine-tuning on the dataset (init = the cascade stage, 130 steps, 3 seeds),
# region sources a) z98 box version (maskq_bestdet) and b) the cascade rule as is; question sets z98 and all test questions.
# Details: mask_protocol/scripts/transfer.py docstring. Idempotent; re-queues itself when time runs short.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_r_transfer
M=/scratch.global/radke149/mask_protocol; S=$M/scripts
D=$M/data/transfer; RES=$M/results/transfer; RUNS=$M/runs/transfer; LOG=$M/logs/transfer
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
left() { echo $(( $(date -d "$JOB_END" +%s) - $(date +%s) )); }
requeue() { cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
            echo "transfer: $1: re-queued"; exit 0; }
fail() { echo "=== $(date '+%F %T') transfer FAILED: $1"; exit 1; }
# 15/12 OOM fix (user: "repare les echecs et replace-les"). Memory handling only: same model, data, hyper-parameters.
#  training: CF_CHUNK_ATTN=1 (sliced cross-attention, stage recomputed in backward) + CF_ANSWER_LOGITS=1 (logits at answer
#  positions only), as region_test6 run 3 (11/12). Generation: unchanged, EVALBOX_OOM_RETRY=1 retries a batch that does not
#  fit one question at a time. Whatever still runs out of memory is re-run ALONE on 2 GPUs (CF_SHARD=1). No question is
#  dropped: an output holding an empty out-of-memory answer is deleted and counts as a failure.
TRENV="CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1"
export EVALBOX_OOM_RETRY=1
no_oom() {  # gen-file: fails (and deletes the file) if any answer is an out-of-memory placeholder
  grep -q '"oom": true' "$1" || return 0
  echo "out-of-memory answers in $1: deleted"; rm -f "$1"; return 1
}
mkdir -p $D $RES $RUNS $LOG; cd $M
/usr/bin/grep -aq "cascade done" $R/logs/zzzx_q_cascade.log 2>/dev/null || fail "cascade not finished"

# ---------------------------------------------------------------- 1. pick the 6 best stages, data, DEIMv2, LLM, SAM3
[ -s $D/top6.json ] || $VPY -I $S/transfer.py pick || fail pick
cat $D/top6.json

# ---------------------------------------------------------------- 0. user 13/12 ("SLAKE, 2 b"): the 6 best stages answer ALL
# 700 SLAKE CT/MRI test questions, no ClinFusion-alone fallback, no fine-tuning (no region -> null key only)
CD=$M/data/cascade; AQ=$M/results/cascade_allq; mkdir -p $AQ
if [ ! -s $AQ/report.txt ]; then
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left before the all-questions eval"
  $VPY -I $S/transfer.py allq_prep || fail allq_prep
  i=0; pids=()
  while read c s t; do
    n=allq_${c}_s$s
    if [ ! -s $AQ/${n}_pred_medix_gen.jsonl ]; then
      ( SLAKE_QDIR=$CD/allq_$c CUDA_VISIBLE_DEVICES=${G[$((i % 4))]} $PY scripts/eval_dam.py gen --run $M/runs/cascade/casc_${c}_s$s \
          --name $n --test-src pred --pred-dir $CD/maps_t$t --out $AQ > $LOG/gen_$n.log 2>&1 || touch $AQ/${n}_failed ) & pids+=($!)
      i=$((i + 1)); [ $((i % 4)) = 0 ] && { wait "${pids[@]}"; pids=(); }
    fi
  done < <(python3 -c "
import json
for r in json.load(open('$D/top6.json')):
    print(r['cfg'], r['seed'], '%02d' % round(r['thr'] * 100))")
  wait
  ls $AQ/*_failed >/dev/null 2>&1 && { tail -5 $LOG/gen_allq_*.log; fail "allq generation"; }
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $AQ --tp 4 >> $LOG/judge_allq.log 2>&1 \
    || { tail -20 $LOG/judge_allq.log; fail "allq judge"; }
  $VPY -I $S/transfer.py allq_report || fail allq_report
fi
if [ ! -e $D/assembled ]; then
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left before the preparation"
  $VPY -I $S/transfer.py prep || fail prep
  rm -f $D/*_failed
  ( for ds in rad_vqa path_vqa; do
      CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/bestdet.py raw --items $D/$ds/items_det.jsonl --out $D/$ds/det >> $LOG/det.log 2>&1 || exit 1
    done || touch $D/det_failed ) &
  ( CUDA_VISIBLE_DEVICES=${G[1]} $VPY -I $S/transfer.py llm > $LOG/llm.log 2>&1 || touch $D/llm_failed ) &
  ( for ds in rad_vqa path_vqa; do  # ClinFusion alone (HF path) on ALL test questions
      [ -s $RES/$ds/base_full_medix_gen.jsonl ] && continue
      CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/eval_box.py gen --variant base --dataset maskq --maskq-dir $D/$ds/full/x \
        --name base_full --out $RES/$ds >> $LOG/base.log 2>&1 || exit 1
    done || touch $D/base_failed ) &
  wait
  for x in det llm base; do [ -e $D/${x}_failed ] && { tail -15 $LOG/$x.log; fail $x; }; done
  CUDA_VISIBLE_DEVICES=${G[0]} $SPY -I $S/transfer.py sam3 > $LOG/sam3.log 2>&1 || { tail -15 $LOG/sam3.log; fail sam3; }
  $VPY -I $S/transfer.py assemble > $LOG/assemble.log 2>&1 || { tail -15 $LOG/assemble.log; fail assemble; }
  grep "questions get" $LOG/assemble.log
  touch $D/assembled
fi

# ---------------------------------------------------------------- helpers
srcdir() { [ $2 = a ] && echo $M/data/maskq_bestdet/$1/box || echo $D/$1/b_$3; }  # ds src cfg
routed() { python3 -c "import json;print(sum(1 for l in open('$1') if json.loads(l)['boxes']))"; }
train_one() {  # gpu ds src cfg seed_of_stage k
  local g=$1 ds=$2 src=$3 c=$4 s=$5 k=$6 n=ft_$3_$4_s$5_s$6 dir; dir=$(srcdir $ds $src $c)
  [ -s $RUNS/$ds/$n/trainable.pt ] && return 0
  rm -rf $RUNS/$ds/$n
  env $TRENV ${SHARD:+CF_SHARD=1} CUDA_VISIBLE_DEVICES=$g $PY scripts/train_alpha.py --out $RUNS/$ds/$n --encoder alpha --alpha-feat vector --dataset maskq \
    --maskq-dir $dir --init $M/runs/cascade/casc_${c}_s$s/trainable.pt --bs 1 --accum 16 --epochs 1000 --max-steps 130 \
    --seed $k > $LOG/train_${ds}_$n.log 2>&1 || { tail -5 $LOG/train_${ds}_$n.log; echo "TRAIN FAILED $ds $n"; return 1; }
  grep -h "questions,\|saved" $LOG/train_${ds}_$n.log
}
gen_one() {  # gpu ds src cfg seed_of_stage k|noft
  local g=$1 ds=$2 src=$3 c=$4 s=$5 k=$6 dir run n env=""; dir=$(srcdir $ds $src $c)
  if [ $k = noft ]; then n=noft_${src}_${c}_s$s; run=$M/runs/cascade/casc_${c}_s$s; env="EVALBOX_ANY_RUN=1 EVALBOX_BOXMASK_DIR=$dir/masks"
  else n=ft_${src}_${c}_s${s}_s$k; run=$RUNS/$ds/$n; fi
  [ -s $RES/$ds/${n}_medix_gen.jsonl ] && return 0
  env $env ${SHARD:+CF_SHARD=1 CF_CHUNK_ATTN=1} CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_box.py gen --variant alpha --dataset maskq --maskq-dir $dir --run $run \
    --name $n --out $RES/$ds > $LOG/gen_${ds}_$n.log 2>&1 || { tail -5 $LOG/gen_${ds}_$n.log; echo "GEN FAILED $ds $n"; return 1; }
  no_oom $RES/$ds/${n}_medix_gen.jsonl
}
waves() {
  local fn=$1; shift; local jobs=("$@") i=0
  while [ $i -lt ${#jobs[@]} ]; do
    [ $(left) -lt 5400 ] && requeue "less than 1.5 h left for a $fn wave"
    local pids=() j
    for j in 0 1 2 3; do
      [ $((i + j)) -lt ${#jobs[@]} ] || break
      $fn ${G[$j]} ${jobs[$((i + j))]} & pids+=($!)
    done
    local bad=() p; for p in "${!pids[@]}"; do wait ${pids[$p]} || bad+=("${jobs[$((i + p))]}"); done
    for j in "${bad[@]}"; do  # alone on 2 GPUs
      [ $(left) -lt 5400 ] && requeue "less than 1.5 h left for a 2-GPU retry"
      echo "retry on 2 GPUs: $fn $j"; SHARD=1 $fn ${G[0]},${G[1]} $j || fail "$fn $j (also on 2 GPUs)"
    done
    i=$((i + 4))
  done
}

# ---------------------------------------------------------------- 2. job lists (source b with no routed question: skipped)
TJ=(); GJ=()
while read c s; do
  for ds in rad_vqa path_vqa; do for src in a b; do
    dir=$(srcdir $ds $src $c)
    nt=$(routed $dir/questions_test.jsonl); ntr=$(routed $dir/questions_train.jsonl)
    [ $nt -gt 0 ] && GJ+=("$ds $src $c $s noft")
    if [ $ntr -gt 0 ]; then
      for k in 0 1 2; do TJ+=("$ds $src $c $s $k"); [ $nt -gt 0 ] && GJ+=("$ds $src $c $s $k"); done
    else echo "$ds src $src $c: no training question with a region: not fine-tuned"; fi
  done; done
done < <(python3 -c "import json;[print(r['cfg'], r['seed']) for r in json.load(open('$D/top6.json'))]")
TODO=(); for j in "${TJ[@]}"; do set -- $j; [ -s $RUNS/$1/ft_$2_$3_s$4_s$5/trainable.pt ] || TODO+=("$j"); done
echo "=== $(date '+%F %T') fine-tuning: ${#TODO[@]} of ${#TJ[@]} to do"
[ ${#TODO[@]} -gt 0 ] && waves train_one "${TODO[@]}"
echo "=== $(date '+%F %T') generation: ${#GJ[@]} runs"
[ ${#GJ[@]} -gt 0 ] && waves gen_one "${GJ[@]}"

# ---------------------------------------------------------------- 3. judge + report
for ds in rad_vqa path_vqa; do
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left for the judge"
  echo "=== $(date '+%F %T') judge $ds"
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_box.py judge --out $RES/$ds --tp 4 >> $LOG/judge.log 2>&1 \
    || { tail -20 $LOG/judge.log; fail "judge $ds"; }
done
$VPY -I $S/transfer.py report || fail report
echo "=== $(date '+%F %T') transfer done"
