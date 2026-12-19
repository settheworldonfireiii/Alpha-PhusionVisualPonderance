# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzz_vindr_test6.sh on 2026-12-18
#!/bin/bash
# User order 07/12: "faire expériment similaire à celle sur SLAKE (+11.9, test 6) mais sur VinDr-CXR".
# Same as test 6 (58_mask_tests.sh): ClinFusion-8B frozen, AlphaCLIP frozen, ONLY the AlphaCLIP CaSL stage trained
# (lr 1e-4, bs 1 x accum 16), Medical-SAM3 untuned checkpoint_2D masks from the BOX ONLY (radiologist box of the
# question), base = ClinFusion alone on the same questions, Qwen3-14B judge (MediX protocol).
# VinDr-specific choices (scripts/vindr_data.py docstring): 300 test images (seed 0), rest train; PNG longest side 1024;
# reference = dataset answer without <loc> tokens; 1 epoch (~1,000 steps on ~16k questions vs 130 in test 6: 2 epochs
# would need ~15-20 h on one GPU, over the runner's 24 h with generation and judge).
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; D=/scratch.global/radke149/data/vindr_cxr
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
KPY=/scratch.global/radke149/envs/kaggle_cli/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
CK0=$HF_HOME/hub/models--ChongCong--Medical-SAM3/snapshots/6ea30a225c29e685f00d526cf064303041567181/checkpoint_2D.pt
RES=$M/results/vindr_box; RUNS=$M/runs; LOG=$M/logs; mkdir -p $RES $LOG
cd $M
# User 07/12: LAST in queue_x, so it never blocks other jobs while the download runs. If the DICOMs are not all
# there yet: wait 30 min, put itself back in queue_x (still last) and exit; the runner picks it again.
n=$(ls $D/train/*.dicom 2>/dev/null | wc -l)
if [ "$n" -lt 4394 ]; then
  echo "$(date '+%F %T') only $n / 4394 VinDr DICOMs: download not finished, re-queued in 30 min"
  sleep 1800; cp /scratch.global/radke149/opd_cf2medix/queue_x/done/zzz_vindr_test6.sh /scratch.global/radke149/opd_cf2medix/queue_x/; exit 0
fi

echo "=== $(date '+%F %T') DICOM -> PNG, questions, split"
$KPY scripts/vindr_data.py prep > $LOG/vindr_prep.log 2>&1 || { tail -20 $LOG/vindr_prep.log; echo "PREP FAILED"; exit 1; }
tail -2 $LOG/vindr_prep.log
echo "=== $(date '+%F %T') Medical-SAM3 box-only masks"
CUDA_VISIBLE_DEVICES=${G[0]} $SPY -I scripts/vindr_boxmask.py --ckpt $CK0 > $LOG/vindr_boxmask.log 2>&1 \
  || { tail -20 $LOG/vindr_boxmask.log; echo "MASKS FAILED"; exit 1; }
tail -1 $LOG/vindr_boxmask.log

echo "=== $(date '+%F %T') base (GPU ${G[1]}) | AlphaCLIP smoke then training then generation (GPU ${G[2]})"
( CUDA_VISIBLE_DEVICES=${G[1]} $PY scripts/eval_box.py gen --dataset vindr --variant base --out $RES > $LOG/vindr_base_gen.log 2>&1 \
  || { tail -20 $LOG/vindr_base_gen.log; echo "BASE GEN FAILED"; } ) &
( rm -rf $RUNS/_smoke_vindr
  CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/train_alpha.py --dataset vindr --out $RUNS/_smoke_vindr --alpha-feat vector --bs 1 --accum 16 \
    --max-steps 3 --limit 64 > $LOG/vindr_smoke_train.log 2>&1 || { tail -20 $LOG/vindr_smoke_train.log; echo "SMOKE TRAIN FAILED"; exit 1; }
  grep peak_gib $LOG/vindr_smoke_train.log | tail -1
  CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/eval_box.py gen --dataset vindr --variant alpha --run $RUNS/_smoke_vindr --limit 8 \
    --out $RUNS/_smoke_vindr/eval > $LOG/vindr_smoke_gen.log 2>&1 || { tail -20 $LOG/vindr_smoke_gen.log; echo "SMOKE GEN FAILED"; exit 1; }
  head -1 $RUNS/_smoke_vindr/eval/*_medix_gen.jsonl | cut -c1-400
  echo "=== $(date '+%F %T') training"
  CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/train_alpha.py --dataset vindr --out $RUNS/vindr_alpha_vector --alpha-feat vector \
    --bs 1 --accum 16 --epochs 1 > $LOG/vindr_alpha_train.log 2>&1 \
  && CUDA_VISIBLE_DEVICES=${G[2]} $PY scripts/eval_box.py gen --dataset vindr --variant alpha --run $RUNS/vindr_alpha_vector \
     --out $RES > $LOG/vindr_alpha_gen.log 2>&1 || { tail -20 $LOG/vindr_alpha_train.log $LOG/vindr_alpha_gen.log; echo "ALPHA FAILED"; } ) &
wait
if ls $RES/*_medix_gen.jsonl > /dev/null 2>&1; then
  echo "=== $(date '+%F %T') judge (Qwen3-14B)"
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_box.py judge --out $RES --tp 4 > $LOG/vindr_judge.log 2>&1 \
    || { tail -20 $LOG/vindr_judge.log; echo "JUDGE FAILED"; }
  $VPY -I scripts/eval_box.py report --dataset vindr --out $RES | tee $RES/report.txt
fi
echo "=== $(date '+%F %T') done"
