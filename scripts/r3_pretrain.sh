#!/bin/bash
# 11/12 priority pre-training for region_test6 run 3 on free GPUs of runner 9425712 (srun --overlap). Same command as run 3's
# one(); output in runs/region_<ds>_r3, picked up by run 3 only if trainable.pt exists (written at the end of training).
ds=$1; g=$2
M=/scratch.global/radke149/mask_protocol; Q=$M/data/maskq
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1
cd $M
CUDA_VISIBLE_DEVICES=$g /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/train_alpha.py --dataset maskq \
  --maskq-dir $Q/$ds/gtbox --out $M/runs/region_${ds}_r3 --alpha-feat vector --bs 1 --accum 16 > $M/logs/train_region_$ds.r3.log 2>&1
echo "r3 pretrain $ds exit $?"
