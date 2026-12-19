# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_ow_medrov_ft.sh on 2026-12-18
#!/bin/bash
# User 10/12: MedROV fine-tuned on SLAKE boxes vs YOLO26x fine-tuned on the same boxes (job 99b protocol).
# Details: seg_viz/scripts/medrov_ft.py. (prep was killed on the login node 10/12: runs here.)
set -uo pipefail
B=/scratch.global/radke149/seg_viz; P=$B/envs/segviz/bin/python; LOG=/scratch.global/radke149/mask_protocol/logs/medrov_ft.log
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
cd $B/scripts
fail() { echo "=== $(date '+%F %T') medrov_ft FAILED: $*"; exit 1; }
$P medrov_ft.py prep > $LOG 2>&1 || { tail -20 $LOG; fail prep; }
[ -s $B/slake_det/medrov_slake/weights/last.pt ] || CUDA_VISIBLE_DEVICES=${G[0]} $P medrov_ft.py train >> $LOG 2>&1 || { tail -30 $LOG; fail train; }
/usr/bin/grep -aq "Reading existed cache" $LOG || fail "BiomedCLIP class-embedding cache not used (stock CLIP would replace MedROV's text encoder)"
CUDA_VISIBLE_DEVICES=${G[0]} $P medrov_ft.py detect >> $LOG 2>&1 || { tail -20 $LOG; fail detect; }
$P medrov_ft.py report | tee $B/results/medrov_ft_report.txt || fail report
echo "=== $(date '+%F %T') medrov_ft done"
