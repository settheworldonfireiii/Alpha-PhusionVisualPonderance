# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/99_slake_det.sh on 2026-12-18
#!/bin/bash
# User order 04/12 (last): SLAKE test CT/MRI (57 images, 164 (image, structure) pairs with GT mask and GT box).
# 1) boxes: YOLO26x fine-tuned on SLAKE train CT/MRI boxes, YOLO26x COCO as-is, MedROV -> IoU / Acc@0.5 vs GT boxes.
# 2) masks -> Dice vs GT masks: Medical-SAM3 and MedCLIP-SAMv2 (its SAM ViT-H stage) prompted with the detectors' boxes;
#    UniBiomed and BiomedParse prompted with the structure name. Report: seg_viz/results/slake_det_report.txt (+ in the zip).
set -uo pipefail
B=/scratch.global/radke149/seg_viz; S=$B/scripts; L=$B/logs; mkdir -p $L
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
PYS=$B/envs/segviz/bin/python; PYM=/scratch.global/radke149/envs/medsam3/bin/python
PYU=$B/envs/unibiomed/bin/python; PYB=$B/envs/biomedparse/bin/python
cd $B; rm -f $L/det_failed.txt; echo running > $B/results/slake_det_status.txt 2>/dev/null || { mkdir -p $B/results; echo running > $B/results/slake_det_status.txt; }
echo "=== $(date '+%F %T') prep + YOLO26 fine-tune on SLAKE train boxes (GPU ${G[0]}) | text models (GPUs ${G[2]}, ${G[3]})"
$PYS $S/slake_det.py prep
( CUDA_VISIBLE_DEVICES=${G[0]} $PYS $S/slake_det.py train > $L/det_train.log 2>&1 || { tail -5 $L/det_train.log; echo "YOLO TRAIN FAILED"; echo "YOLO TRAIN FAILED" >> $L/det_failed.txt; } ) &
( CUDA_VISIBLE_DEVICES=${G[2]} $PYU $S/run_unibiomed.py --items $B/data/slakedet_items.jsonl --out $B/data/out/unibiomed/slakedet > $L/det_unibiomed.log 2>&1 || { tail -5 $L/det_unibiomed.log; echo "UNIBIOMED FAILED"; echo "UNIBIOMED FAILED" >> $L/det_failed.txt; } ) &
( CUDA_VISIBLE_DEVICES=${G[3]} $PYB $S/run_biomedparse.py --items $B/data/slakedet_items.jsonl --out $B/data/out/biomedparse/slakedet > $L/det_biomedparse.log 2>&1 || { tail -5 $L/det_biomedparse.log; echo "BIOMEDPARSE FAILED"; echo "BIOMEDPARSE FAILED" >> $L/det_failed.txt; } ) &
wait
echo "=== $(date '+%F %T') detect (yolo_ft, yolo_coco, MedROV)"
CUDA_VISIBLE_DEVICES=${G[0]} $PYS $S/slake_det.py detect > $L/det_detect.log 2>&1 || { tail -5 $L/det_detect.log; echo "DETECT FAILED"; echo "DETECT FAILED" >> $L/det_failed.txt; }
echo "=== $(date '+%F %T') box-prompted masks"
( CUDA_VISIBLE_DEVICES=${G[0]} $PYM $S/slake_det.py sam --which medsam3 > $L/det_sam_medsam3.log 2>&1 || { tail -5 $L/det_sam_medsam3.log; echo "MEDSAM3 BOX FAILED"; echo "MEDSAM3 BOX FAILED" >> $L/det_failed.txt; } ) &
( CUDA_VISIBLE_DEVICES=${G[1]} $PYS $S/slake_det.py sam --which sam_vith > $L/det_sam_vith.log 2>&1 || { tail -5 $L/det_sam_vith.log; echo "SAM VIT-H BOX FAILED"; echo "SAM VIT-H BOX FAILED" >> $L/det_failed.txt; } ) &
wait
$PYS $S/slake_det.py report || echo "REPORT FAILED" >> $L/det_failed.txt
( cd $B && zip -q -r seg_viz_review.zip results/slake_det_report.txt ) && echo "added to $B/seg_viz_review.zip"
echo "=== $(date '+%F %T') done"
if [ -s $L/det_failed.txt ]; then { echo FAILED; cat $L/det_failed.txt; } > $B/results/slake_det_status.txt; exit 1; fi
echo OK > $B/results/slake_det_status.txt
