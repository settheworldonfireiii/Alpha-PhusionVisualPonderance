# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_ox_det_pilot.sh on 2026-12-18
#!/bin/bash
# User order 10/12: detector pilot, FINE-TUNED only, detectors released 2025+ only, NO horizontal flip (18 Left/Right
# SLAKE classes). Same SLAKE train boxes (296 CT/MRI images, 32 held out as val), 100 epochs, effective batch 16, seed 0.
# Detectors: YOLO26x (re-trained flip-free), YOLOE-26X, RF-DETR-L, DEIMv2-X (DINOv3 ViT-S+), DINOv3 ViT-L/16 + DEIMv2
# head, LLMDet (Swin-L); MedROV-ft comes from zzzx_ow_medrov_ft. Score: seg_viz/scripts/detpilot_common.py (job 99b rule).
# 12/12 04h20 requeued BEFORE the runner-9425712 time limit (08:54): LLMDet (~7 min/epoch, 9/100 epochs at 04:18) cannot
# finish in that runner. Detectors with a det_*.json are skipped (one()); LLMDet resumes from its last checkpoint
# (mmengine --resume: every 10 epochs, same optimizer/schedule state), i.e. the same training continued, not a new recipe.
# If the first pass finishes anyway, this pass only re-writes the report.
set -uo pipefail
B=/scratch.global/radke149/seg_viz; SC=$B/scripts; E=$B/envs; LOG=/scratch.global/radke149/mask_protocol/logs/detpilot
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 RF_HOME=$B/detpilot/weights TMPDIR=/scratch.global/radke149/tmp
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
mkdir -p $LOG $TMPDIR; cd $SC
fail() { echo "=== $(date '+%F %T') det_pilot FAILED: $*"; exit 1; }
one() {  # gpu name train-cmd... ; detect is the same command with train->detect
  local g=$1 n=$2; shift 2
  [ -s $B/detpilot/det_${n}.json ] && return 0
  CUDA_VISIBLE_DEVICES=$g "$@" > $LOG/train_$n.log 2>&1 || { tail -30 $LOG/train_$n.log; return 1; }
  local d=("$@"); for i in "${!d[@]}"; do [ "${d[$i]}" = train ] && d[$i]=detect; done
  CUDA_VISIBLE_DEVICES=$g "${d[@]}" > $LOG/detect_$n.log 2>&1 || { tail -30 $LOG/detect_$n.log; return 1; }
  echo "=== $(date '+%F %T') $n done"
}
echo "=== $(date '+%F %T') training (4 GPUs in parallel)"
( one ${G[0]} yolo26_ft $E/segviz/bin/python detpilot_ultra.py train yolo26 && one ${G[0]} yoloe_ft $E/segviz/bin/python detpilot_ultra.py train yoloe ) & p0=$!
( one ${G[1]} rfdetr_l_ft $E/rfdetr/bin/python detpilot_rfdetr.py train && one ${G[1]} deimv2_ft $E/detr/bin/python detpilot_detr.py train deimv2 ) & p1=$!
( one ${G[2]} llmdet_ft $E/detov_mm/bin/python detpilot_ov.py train llmdet --resume ) & p2=$!
( one ${G[3]} dinov3l_ft $E/detr/bin/python detpilot_detr.py train dinov3l ) & p3=$!
bad=""; wait $p0 || bad="$bad yolo26/yoloe"; wait $p1 || bad="$bad rfdetr/deimv2"; wait $p2 || bad="$bad llmdet"; wait $p3 || bad="$bad dinov3l"
$E/segviz/bin/python detpilot_common.py report || fail report
[ -z "$bad" ] || fail "$bad"
echo "=== $(date '+%F %T') det_pilot done"
