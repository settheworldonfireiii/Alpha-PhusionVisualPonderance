#!/bin/bash
# User 11/12 (priority): test 6 on SLAKE with TRUE masks, TEST ONLY (stage of test 6 = runs/alpha_vector, trained on
# Medical-SAM3 box masks, reused as is), X-ray excluded -> 82 CT/MRI test questions. Control: same stage, same 82
# questions, test-6 SAM3 masks, regenerated now. Judge Qwen3-14B (MediX protocol), as test 6.
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; cd $M; S=$M/scripts; OUT=$M/results/slake_box_gtmask; mkdir -p $OUT
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python; VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 EVALBOX_MODALITIES=CT,MRI
CUDA_VISIBLE_DEVICES=$1 EVALBOX_BOXMASK_DIR=$M/data/slake_proc/boxmask_gt $PY $S/eval_box.py gen --variant alpha \
  --run $M/runs/alpha_vector --name alpha_vector_gtmask --out $OUT > $M/logs/gen_slake_gtmask.log 2>&1 || { tail -5 $M/logs/gen_slake_gtmask.log; echo GEN_GT FAILED; exit 1; }
CUDA_VISIBLE_DEVICES=$1 $PY $S/eval_box.py gen --variant alpha --run $M/runs/alpha_vector --name alpha_vector_sam3 \
  --out $OUT > $M/logs/gen_slake_sam3ctrl.log 2>&1 || { tail -5 $M/logs/gen_slake_sam3ctrl.log; echo GEN_SAM3 FAILED; exit 1; }
CUDA_VISIBLE_DEVICES=$1 $VPY $S/eval_box.py judge --out $OUT --tp 1 > $M/logs/judge_slake_gtmask.log 2>&1 || { tail -20 $M/logs/judge_slake_gtmask.log; echo JUDGE FAILED; exit 1; }
echo "slake_gtmask done"
