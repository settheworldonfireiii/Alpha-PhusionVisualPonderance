# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/58_mask_tests.sh on 2026-12-18
#!/bin/bash
# User orders 02/12 (after 55/56/57, before 60_medsam3_slake):
#  A) SLAKE mask tests on ClinFusion-8B, test questions (all modalities) with >= 1 DISEASE box (disease named in the
#     question, or generic disease word -> all disease boxes of the image); other questions ignored.
#     Masks = Medical-SAM3 untuned checkpoint_2D, BOX PROMPT ONLY (detection.json box), no text.
#     5) overlay : 2 images = original + original with the mask laid over it, no training.
#     6) alpha   : AlphaCLIP ViT-L/14@336 (frozen, image+alpha, no text) region VECTOR plugged like DINOv2/DAM (CaSL
#                  stage); only the stage between AlphaCLIP and the ViT is trained (ClinFusion frozen, no LoRA).
#     base       : ClinFusion alone, same questions, same HF path = comparison point.
#  B) PathVQA learning curve of qwen_g05_path_vqa: rounds r9 and r29 re-merged (LoRA is cumulative on the Qwen base)
#     and evaluated (MediX protocol). r19 (=g05, 56.8) and r38 (=g05ext, 59.3) are already evaluated.
# 03/12 re-run of part A only (B, the PathVQA curve, finished on 02/12: r9 54.3, r29 57.6). Changes after the 02/12 failure:
#  - AlphaCLIP stage: bs 1 x accum 16 (was 2 x 8, same effective batch of 16) + expandable_segments: bs 2 ran out of GPU memory;
#  - base and test 5 (no training) no longer wait for the AlphaCLIP smoke.
#  - test 7 (user 03/12, before using DAM in 70): as test 6 with DAM's region encoder (DAM-3B vision tower, image + mask
#    channel, cut before DAM's LLM: no text), 'full' mode, frozen; only the stage is trained (GPU 0).
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; M=/scratch.global/radke149/mask_protocol
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
CK0=$HF_HOME/hub/models--ChongCong--Medical-SAM3/snapshots/6ea30a225c29e685f00d526cf064303041567181/checkpoint_2D.pt
QBASE=$(ls -d $HF_HOME/hub/models--Qwen--Qwen3-VL-30B-A3B-Instruct/snapshots/*)
RES=$M/results/slake_box; RUNS=$M/runs; LOG=$M/logs; mkdir -p $RES $RUNS $LOG

masks() {
  cd $M
  echo "=== $(date '+%F %T') box-only Medical-SAM3 masks (train + test disease boxes)"
  CUDA_VISIBLE_DEVICES=${G[2]} $SPY -I scripts/predict_box_sam3.py --ckpt $CK0 --out $M/data/slake_proc/boxmask_orig \
    > $LOG/box_sam3.log 2>&1 || { tail -20 $LOG/box_sam3.log; echo "BOX MASKS FAILED"; return 1; }
  tail -1 $LOG/box_sam3.log
  echo "=== $(date '+%F %T') base + test 5 (GPU ${G[3]}) | AlphaCLIP smoke then test 6 (GPU ${G[2]})"
  ( for v in base overlay; do
      CUDA_VISIBLE_DEVICES=${G[3]} $PY scripts/eval_box.py gen --variant $v --limit 8 --out $RUNS/_smoke_bo/eval \
        > $LOG/smoke_$v.log 2>&1 || { tail -20 $LOG/smoke_$v.log; echo "SMOKE $v FAILED"; exit 1; }
    done
    CUDA_VISIBLE_DEVICES=${G[3]} $PY scripts/eval_box.py gen --variant base --out $RES > $LOG/base_gen.log 2>&1 \
    || { tail -20 $LOG/base_gen.log; echo "BASE GEN FAILED"; }
    CUDA_VISIBLE_DEVICES=${G[3]} $PY scripts/eval_box.py gen --variant overlay --save-overlays --out $RES > $LOG/overlay_gen.log 2>&1 \
    || { tail -20 $LOG/overlay_gen.log; echo "TEST 5 FAILED"; } ) &
  ( rm -rf $RUNS/_smoke_alpha
    CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/train_alpha.py --out $RUNS/_smoke_alpha --alpha-feat vector --bs 1 --accum 16 --max-steps 3 --limit 64 \
      > $LOG/smoke_alpha_train.log 2>&1 || { tail -20 $LOG/smoke_alpha_train.log; echo "SMOKE TRAIN FAILED"; exit 1; }
    grep peak_gib $LOG/smoke_alpha_train.log | tail -1
    CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/eval_box.py gen --variant alpha --run $RUNS/_smoke_alpha --limit 8 \
      --out $RUNS/_smoke_alpha/eval > $LOG/smoke_alpha_gen.log 2>&1 || { tail -20 $LOG/smoke_alpha_gen.log; echo "SMOKE alpha FAILED"; exit 1; }
    head -1 $RUNS/_smoke_alpha/eval/*_medix_gen.jsonl | cut -c1-400
    echo "=== $(date '+%F %T') test 6 training"
    CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/train_alpha.py --out $RUNS/alpha_vector --alpha-feat vector --bs 1 --accum 16 > $LOG/alpha_train.log 2>&1 \
    && CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/eval_box.py gen --variant alpha --run $RUNS/alpha_vector --out $RES \
       > $LOG/alpha_gen.log 2>&1 || { tail -20 $LOG/alpha_train.log $LOG/alpha_gen.log; echo "TEST 6 FAILED"; } ) &
  ( rm -rf $RUNS/_smoke_dam
    CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/train_alpha.py --encoder dam --dam-mode full --out $RUNS/_smoke_dam --bs 1 --accum 16 --max-steps 3 --limit 64 \
      > $LOG/smoke_dam_train.log 2>&1 || { tail -20 $LOG/smoke_dam_train.log; echo "SMOKE DAM TRAIN FAILED"; exit 1; }
    grep peak_gib $LOG/smoke_dam_train.log | tail -1
    CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/eval_box.py gen --variant dam --run $RUNS/_smoke_dam --limit 8 \
      --out $RUNS/_smoke_dam/eval > $LOG/smoke_dam_gen.log 2>&1 || { tail -20 $LOG/smoke_dam_gen.log; echo "SMOKE DAM FAILED"; exit 1; }
    head -1 $RUNS/_smoke_dam/eval/*_medix_gen.jsonl | cut -c1-400
    echo "=== $(date '+%F %T') test 7 (DAM, no text) training"
    CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/train_alpha.py --encoder dam --dam-mode full --out $RUNS/dam_full --bs 1 --accum 16 > $LOG/dam_train.log 2>&1 \
    && CUDA_VISIBLE_DEVICES=${G[0]} $PY scripts/eval_box.py gen --variant dam --run $RUNS/dam_full --out $RES \
       > $LOG/dam_gen.log 2>&1 || { tail -20 $LOG/dam_train.log $LOG/dam_gen.log; echo "TEST 7 FAILED"; } ) &
  wait
}
masks > $LOG/58_masks.log 2>&1
cat $LOG/58_masks.log
if ls $RES/*_medix_gen.jsonl > /dev/null 2>&1; then
  cd $M
  echo "=== $(date '+%F %T') SLAKE judge (Qwen3-14B)"
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_box.py judge --out $RES --tp 4 > $LOG/box_judge.log 2>&1 \
    || { tail -20 $LOG/box_judge.log; echo "JUDGE FAILED"; }
  $VPY -I scripts/eval_box.py report --out $RES | tee $RES/report.txt
fi
echo "=== $(date '+%F %T') done"
