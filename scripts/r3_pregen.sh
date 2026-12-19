#!/bin/bash
# 11/12 priority: run-3 alpha generation on free GPUs of runner 9425712 (srun --overlap), same command as run 3's one(),
# with the run-3 trained stage (runs/region_<ds>_r3); output results/region_r3/<ds>, picked up by run 3 if complete.
ds=$1; g=$2
M=/scratch.global/radke149/mask_protocol; Q=$M/data/maskq
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 EVALBOX_OOM_RETRY=1
cd $M; mkdir -p $M/results/region_r3/$ds
CUDA_VISIBLE_DEVICES=$g /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/eval_box.py gen --dataset maskq \
  --maskq-dir $Q/$ds/gtbox --variant ${3:-alpha} $([ "${3:-alpha}" = alpha ] && echo --run $M/runs/region_${ds}_r3) --name ${3:-alpha} --out $M/results/region_r3/$ds \
  > $M/logs/gen_region_${ds}_${3:-alpha}.r3.log 2>&1
echo "r3 pregen $ds exit $?"
