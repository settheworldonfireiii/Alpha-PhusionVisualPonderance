# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_t_xray_det.sh on 2026-12-18
#!/bin/bash
# User order 14/12: SLAKE X-ray disease detector fine-tuned on SLAKE TRAIN X-ray boxes, then test 6 on its 151 X-ray test
# questions with predicted boxes. Detectors: BOTH YOLO26x-VinDr (fine-tuned from its VinDr weights) and DEIMv2-X (pilot
# recipe). Stages: BOTH test-6 weights as is AND a stage retrained with predicted regions (6 seeds). Position (user 14/12):
# after the LoRA control (zzzx_s_lora_control), before zzzy_*. Details: mask_protocol/scripts/slake_xray_det.py docstring.
# Idempotent; re-queues itself when time runs short.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_t_xray_det
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; D=$M/data/slake_xray_det; RES=$M/results/slake_xray_det
RUNS=$M/runs/slake_xray_det; LOG=$M/logs/slake_xray_det
B=/scratch.global/radke149/seg_viz; SC=$B/scripts; E=$B/envs
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python; VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 TMPDIR=/scratch.global/radke149/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DETPILOT_W=$B/slake_xray_det DETPILOT_P=$B/detpilot_xray DETPILOT_ITEMS=$D/items.jsonl
CK=$HF_HOME/hub/models--ChongCong--Medical-SAM3/snapshots/6ea30a225c29e685f00d526cf064303041567181/checkpoint_2D.pt
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
left() { echo $(( $(date -d "$JOB_END" +%s) - $(date +%s) )); }
requeue() { cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
            echo "xray_det: $1: re-queued"; exit 0; }
fail() { echo "=== $(date '+%F %T') xray_det FAILED: $1"; exit 1; }
mkdir -p $D $RES $RUNS $LOG $TMPDIR $DETPILOT_P; cd $M
DETS="yolovindr_ft deimv2_ft"

# 1. detector data (built 14/12, idempotent) + the two detectors
[ -s $D/items.jsonl ] || python3 $S/slake_xray_det.py data || fail data
[ -e $DETPILOT_P/weights ] || ln -s $B/detpilot/weights $DETPILOT_P/weights
[ -s $DETPILOT_P/coco/val/_annotations.coco.json ] || (cd $SC && $E/segviz/bin/python detpilot_common.py coco) || fail coco
if [ ! -s $DETPILOT_P/det_yolovindr_ft.json ] || [ ! -s $DETPILOT_P/det_deimv2_ft.json ]; then
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left before detector training"
  ( [ -s $DETPILOT_P/det_yolovindr_ft.json ] || {
      CUDA_VISIBLE_DEVICES=${G[0]} $E/segviz/bin/python $S/slake_xray_det.py yolo_train > $LOG/train_yolovindr.log 2>&1 &&
      CUDA_VISIBLE_DEVICES=${G[0]} $E/segviz/bin/python $S/slake_xray_det.py yolo_detect > $LOG/detect_yolovindr.log 2>&1; } \
    || touch $D/yolo_failed ) &
  ( [ -s $DETPILOT_P/det_deimv2_ft.json ] || { cd $SC &&
      CUDA_VISIBLE_DEVICES=${G[1]} $E/detr/bin/python detpilot_detr.py train deimv2 > $LOG/train_deimv2.log 2>&1 &&
      CUDA_VISIBLE_DEVICES=${G[1]} $E/detr/bin/python detpilot_detr.py detect deimv2 > $LOG/detect_deimv2.log 2>&1; } \
    || touch $D/deimv2_failed ) &
  wait
  [ -e $D/yolo_failed ] && { rm -f $D/yolo_failed; tail -15 $LOG/train_yolovindr.log $LOG/detect_yolovindr.log; fail "YOLO-VinDr"; }
  [ -e $D/deimv2_failed ] && { rm -f $D/deimv2_failed; tail -15 $LOG/train_deimv2.log $LOG/detect_deimv2.log; fail "DEIMv2"; }
fi
echo "=== $(date '+%F %T') detectors done"

# 2. threshold on the held-out train images, box quality, SAM3 masks, maskq-format question files
python3 $S/slake_xray_det.py select || fail select
if [ ! -e $D/assembled ]; then
  CUDA_VISIBLE_DEVICES=${G[0]} $SPY -I $S/slake_xray_det.py sam3 --ckpt $CK > $LOG/sam3.log 2>&1 || { tail -15 $LOG/sam3.log; fail sam3; }
  $VPY $S/slake_xray_det.py assemble > $LOG/assemble.log 2>&1 || { tail -15 $LOG/assemble.log; fail assemble; }
  touch $D/assembled
fi
cat $LOG/assemble.log

# 3. stages: test-6 weights as is (1 per detector) + retrained 6 seeds per detector
train_one() {  # gpu det seed
  local g=$1 det=$2 k=$3 run=$RUNS/$2_s$3
  [ -s $run/trainable.pt ] && return 0
  rm -rf $run
  CUDA_VISIBLE_DEVICES=$g $PY $S/train_alpha.py --out $run --encoder alpha --alpha-feat vector --dataset maskq --maskq-dir $D/$det \
    --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $k > $LOG/train_${det}_s$k.log 2>&1 \
    || { tail -5 $LOG/train_${det}_s$k.log; echo "TRAIN FAILED $det s$k"; return 1; }
  grep -ah "questions,\|saved" $LOG/train_${det}_s$k.log
}
gen_one() {  # gpu det seed|t6w
  local g=$1 det=$2 k=$3 n run env=""
  if [ $k = t6w ]; then n=${det}_t6w; run=$M/runs/alpha_vector; env="EVALBOX_ANY_RUN=1 EVALBOX_BOXMASK_DIR=$D/$det/masks"
  else n=${det}_s$k; run=$RUNS/${det}_s$k; fi
  [ -s $RES/${n}_medix_gen.jsonl ] && return 0
  env $env CUDA_VISIBLE_DEVICES=$g $PY $S/eval_box.py gen --variant alpha --dataset maskq --maskq-dir $D/$det --run $run \
    --name $n --out $RES > $LOG/gen_$n.log 2>&1 || { tail -5 $LOG/gen_$n.log; echo "GEN FAILED $n"; return 1; }
}
waves() {
  local fn=$1; shift; local jobs=("$@") i=0
  while [ $i -lt ${#jobs[@]} ]; do
    [ $(left) -lt 3000 ] && requeue "less than 50 min left for a $fn wave"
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
TJ=(); GJ=()
for det in $DETS; do
  [ -s $D/$det/questions_test.jsonl ] || fail "$det not assembled"
  GJ+=("$det t6w")
  for k in 0 1 2 3 4 5; do TJ+=("$det $k"); GJ+=("$det $k"); done
done
echo "=== $(date '+%F %T') training ${#TJ[@]} stages"
waves train_one "${TJ[@]}"
echo "=== $(date '+%F %T') generation ${#GJ[@]} runs"
waves gen_one "${GJ[@]}"

# 4. judge + report
[ $(left) -lt 3600 ] && requeue "less than 1 h left for the judge"
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY $S/eval_box.py judge --dataset maskq --out $RES --tp 4 >> $LOG/judge.log 2>&1 \
  || { tail -20 $LOG/judge.log; fail judge; }
python3 $S/slake_xray_det.py report || fail report
echo "=== $(date '+%F %T') xray_det done"
