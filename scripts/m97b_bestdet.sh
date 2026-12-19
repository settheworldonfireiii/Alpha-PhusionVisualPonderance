#!/bin/bash
# 10/12 COPY of zzzx_m97b.sh for the best-detector re-run (user: YOLO26x-ft was trained with horizontal flips): same
# protocol, YOLO26x-ft boxes replaced by the pilot's best flip-free detector (bestdet.py raw); separate data/runs/results.
# Called by queue_x/zzzx_oy_bestdet_rerun.sh (re-queue re-runs that whole job; every step is idempotent).
# User order 09/12 ("97 bis"): re-run of 97 (stage only: ClinFusion-8B + AlphaCLIP frozen, stage lr 1e-4) with test 6's
# batch (1 x accum 16) and steps (130), test 6's masked structures (diseases; + liver, user 09/12) and producer
# (Medical-SAM3 untuned, box prompt only), on 97's questions (3,496 SLAKE train CT/MRI, test 700 CT/MRI, no X-ray).
# Sources gt (GT box -> Medical-SAM3) / pred / mix x regions all / named x variants v1 / v2 x seeds 0,1,2 = 36 runs.
#   pred v1: lung cancer + brain edema -> BiomedParse (word, no box); liver -> UniBiomed (word, no box); other diseases ->
#            YOLO26x-ft box -> Medical-SAM3; disease named but not found by YOLO -> BiomedParse with its name.
#   pred v2: YOLO26x-ft box -> Medical-SAM3 for every structure.
#   Questions with NO pred region are EXCLUDED (train and test; user 09/12, points 2 and 3).
# Protocol: /scratch.global/radke149/mask_protocol/PROTOCOL_m97b.md. Placed after zzz_vindr_test6, before zzzy / zzzz.
# Idempotent: every step skips finished outputs; re-queues itself when the runner has too little time left.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_oy_bestdet_rerun
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; B=/scratch.global/radke149/seg_viz
D=$M/data/m97b_bestdet; RES=$M/results/m97b_bestdet; RUNS=$M/runs/bestdet; export M97B_OUT=$D M97B_RES=$RES; LOG=$M/logs
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
PYS=$B/envs/segviz/bin/python; PYU=$B/envs/unibiomed/bin/python; PYB=$B/envs/biomedparse/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
left() { echo $(( $(date -d "$JOB_END" +%s) - $(date +%s) )); }
requeue() { cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
            echo "m97b: $1: re-queued"; exit 0; }
fail() { echo "=== $(date '+%F %T') m97b FAILED: $1"; exit 1; }
mkdir -p $D $RES $LOG; cd $M

# ---------------------------------------------------------------- 1. masks (YOLO, Medical-SAM3, BiomedParse, UniBiomed)
if [ ! -s $D/counts.json ]; then
  [ $(left) -lt 7200 ] && requeue "less than 2 h left before the mask preparation"
  echo "=== $(date '+%F %T') masks"
  $VPY -I $S/m97b_prep.py items || fail items
  CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/bestdet.py raw --items $D/items_yolo.jsonl --out $D/yolo > $LOG/m97b_bestdet_yolo.log 2>&1 \
    || { tail -5 $LOG/m97b_yolo.log; fail yolo; }
  $VPY -I $S/m97b_prep.py textitems || fail textitems
  rm -f $D/*_failed
  ( CUDA_VISIBLE_DEVICES=${G[0]} $SPY -I $S/m97b_prep.py sam3 > $LOG/m97b_bestdet_sam3.log 2>&1 || touch $D/sam3_failed ) &
  ( [ -s $D/items_biomedparse.jsonl ] || exit 0
    CUDA_VISIBLE_DEVICES=${G[1]} $PYB $B/scripts/run_biomedparse.py --items $D/items_biomedparse.jsonl --out $D/biomedparse \
      > $LOG/m97b_bestdet_biomedparse.log 2>&1 || touch $D/biomedparse_failed ) &
  ( [ -s $D/items_unibiomed.jsonl ] || exit 0
    CUDA_VISIBLE_DEVICES=${G[2]} $PYU $B/scripts/run_unibiomed.py --items $D/items_unibiomed.jsonl --out $D/unibiomed \
      > $LOG/m97b_bestdet_unibiomed.log 2>&1 || touch $D/unibiomed_failed ) &
  wait
  for x in sam3 biomedparse unibiomed; do
    [ -e $D/${x}_failed ] && { tail -15 $LOG/m97b_bestdet_$x.log; fail $x; }
  done
  $VPY -I $S/m97b_prep.py assemble || fail assemble
fi
cat $D/counts.json

# ---------------------------------------------------------------- 2. training: 36 runs, 4 at a time (one per GPU)
RUNLIST=()
for k in 0 1 2; do for v in v1 v2; do for reg in all named; do for src in gt pred mix; do
  RUNLIST+=("$v $src $reg $k"); done; done; done; done
train_one() {  # gpu v src reg seed
  local g=$1 v=$2 src=$3 reg=$4 k=$5 n=m97b_$2_$3_$4_s$5
  [ -s $RUNS/$n/trainable.pt ] && return 0
  rm -rf $RUNS/$n
  SLAKE_QDIR=$D/q_${v}_${reg} SLAKE_GTDIR=$D/gt CUDA_VISIBLE_DEVICES=$g $PY scripts/train_dam_lora.py --out $RUNS/$n \
    --encoder alpha --alpha-feat vector --pred-dir $D/pred_$v --no-lora --freeze-alpha --train-src $src --regions $reg \
    --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $k > $LOG/train_bestdet_$n.log 2>&1 \
    || { tail -5 $LOG/train_bestdet_$n.log; echo "TRAIN FAILED $n"; return 1; }
  grep -h "questions,\|saved" $LOG/train_bestdet_$n.log
}
todo=(); for r in "${RUNLIST[@]}"; do set -- $r; [ -s $RUNS/m97b_$1_$2_$3_s$4/trainable.pt ] || todo+=("$r"); done
echo "=== $(date '+%F %T') training: ${#todo[@]} of ${#RUNLIST[@]} runs to do"
i=0
while [ $i -lt ${#todo[@]} ]; do
  [ $(left) -lt 3600 ] && requeue "less than 1 h left for a training wave"
  pids=()
  for j in 0 1 2 3; do
    [ $((i + j)) -lt ${#todo[@]} ] || break
    set -- ${todo[$((i + j))]}; train_one ${G[$j]} $1 $2 $3 $4 & pids+=($!)
  done
  bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
  [ $bad = 0 ] || fail "training wave starting at run $i"
  i=$((i + 4))
done

# ---------------------------------------------------------------- 3. generation: each run x test sources gt / pred / mix
gen_one() {  # gpu v src reg seed
  local g=$1 v=$2 src=$3 reg=$4 k=$5 n=m97b_$2_$3_$4_s$5
  [ -s $RES/${n}_mix_medix_gen.jsonl ] && [ -s $RES/${n}_pred_medix_gen.jsonl ] && [ -s $RES/${n}_gt_medix_gen.jsonl ] && return 0
  SLAKE_QDIR=$D/q_${v}_${reg} SLAKE_GTDIR=$D/gt CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_dam.py gen --run $RUNS/$n --name $n \
    --test-src gt pred mix --pred-dir $D/pred_$v --out $RES > $LOG/gen_bestdet_$n.log 2>&1 \
    || { tail -5 $LOG/gen_bestdet_$n.log; echo "GEN FAILED $n"; return 1; }
}
echo "=== $(date '+%F %T') generation"
i=0
while [ $i -lt ${#RUNLIST[@]} ]; do
  [ $(left) -lt 3600 ] && requeue "less than 1 h left for a generation wave"
  pids=()
  for j in 0 1 2 3; do
    [ $((i + j)) -lt ${#RUNLIST[@]} ] || break
    set -- ${RUNLIST[$((i + j))]}; gen_one ${G[$j]} $1 $2 $3 $4 & pids+=($!)
  done
  bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
  [ $bad = 0 ] || fail "generation wave starting at run $i"
  i=$((i + 4))
done

# ---------------------------------------------------------------- 4. judge (Qwen3-14B, MediX protocol) + report
[ $(left) -lt 5400 ] && requeue "less than 1.5 h left for the judge"
echo "=== $(date '+%F %T') judge"
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $RES --tp 4 > $LOG/judge_m97b_bestdet.log 2>&1 \
  || { tail -20 $LOG/judge_m97b.log; fail judge; }
$VPY -I $S/m97b_report.py | tee $RES/report.txt
echo "=== $(date '+%F %T') m97b_bestdet done"
