# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/59a1_medsam3_slake.sh on 2026-12-18
#!/bin/bash
# User order 01/12: mask protocol on SLAKE, step 1 = Medical-SAM3 fine-tuned ONCE on SLAKE train CT/MRI masks.
# User 03/12: BOX PROMPT ONLY, ALL structures (organs included): fine-tune with configs/medsam3_slake2d_box.yaml
# (every query = one GT box, text 'visual'), predict with scripts/predict_box_all.py (one detection.json box per prompt).
# (a) Dice of the original checkpoint_2D.pt on test (reference), (b) fine-tune 4 GPUs, (c) predicted masks train+test.
# Code: /scratch.global/radke149/mask_protocol (PLAN.md). Runs after the OPD queue (user: code now, GPU after).
set -uo pipefail
M=/scratch.global/radke149/mask_protocol
PY=/scratch.global/radke149/envs/medsam3/bin/python
REPO=/scratch.global/radke149/rad3d/repos/Medical-SAM3
CK0=/scratch.global/radke149/fastdllm/hf_cache/hub/models--ChongCong--Medical-SAM3/snapshots/6ea30a225c29e685f00d526cf064303041567181/checkpoint_2D.pt
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
echo "=== $(date '+%F %T') (a) original Medical-SAM3 on SLAKE test"
if ls $M/data/slake_proc/predbox_orig/test/*.png > /dev/null 2>&1; then echo "(a) already done: $M/data/slake_proc/predbox_orig"; else
CUDA_VISIBLE_DEVICES=${G[0]} $PY -I $M/scripts/predict_box_all.py --ckpt $CK0 --out $M/data/slake_proc/predbox_orig --splits test \
  || { echo "PREDICT ORIG FAILED"; exit 1; }; fi
echo "=== $(date '+%F %T') (b) fine-tune on SLAKE train"
# 04/12: first run OOM'd on one A40 at step 1 (2.7 GB reserved-unallocated): expandable segments; if it still OOMs,
# fall back to configs/medsam3_slake2d_box_q4 (at most 4 box queries per image per step, random each epoch).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUNDIR=$M/runs/medsam3_slake2d_box
# 05/12: the 04/12 23h run trained all 20 epochs and saved checkpoints/checkpoint.pt (02:19), then crashed in the trainer's
# final validation pass (KeyError in resize of an RLE segment) which we do not use (Dice = our own predict script):
# a checkpoint saved after the last epoch counts as a finished training, and it is not retrained.
DONE_FULL=0
if [ -s $RUNDIR/checkpoints/checkpoint.pt ] && grep -q "Train Epoch: \[19\]\[80/82\]" $M/logs/sam3_train_full.log 2>/dev/null; then
  DONE_FULL=1; echo "full-query training already finished (20 epochs): keep $RUNDIR/checkpoints/checkpoint.pt"
else
  cd $REPO && $PY sam3/train/train.py -c configs/medsam3_slake2d_box --use-cluster 0 --num-gpus 4 > $M/logs/sam3_train_full.log 2>&1 && DONE_FULL=1
  grep -q "Train Epoch: \[19\]\[80/82\]" $M/logs/sam3_train_full.log && [ -s $RUNDIR/checkpoints/checkpoint.pt ] && DONE_FULL=1
fi
cd $REPO
if [ $DONE_FULL -ne 1 ]; then
  tail -5 $M/logs/sam3_train_full.log; echo "=== full-query training failed: fallback q4 (max 4 box queries per image per step)"
  pkill -9 -u $USER -f "sam3/train/train.py" ; sleep 15
  RUNDIR=$M/runs/medsam3_slake2d_box_q4
  $PY sam3/train/train.py -c configs/medsam3_slake2d_box_q4 --use-cluster 0 --num-gpus 4 || { echo "TRAIN FAILED"; exit 1; }
fi
CK=$(ls -t $RUNDIR/checkpoints/*.pt | head -1); echo "checkpoint: $CK (run dir $RUNDIR)"
echo "=== $(date '+%F %T') (c) fine-tuned masks, train + test"
CUDA_VISIBLE_DEVICES=${G[0]} $PY -I $M/scripts/predict_box_all.py --ckpt $CK --out $M/data/slake_proc/predbox_ft --splits test train \
  || { echo "PREDICT FT FAILED"; exit 1; }
echo "=== $(date '+%F %T') done"
