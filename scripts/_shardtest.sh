#!/bin/bash
M=/scratch.global/radke149/mask_protocol
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1
cd $M
CUDA_VISIBLE_DEVICES=$1 /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/train_alpha.py --dataset maskq --maskq-dir $M/data/maskq/_shardtest --out $M/runs/_shardtest_$2 --alpha-feat vector --bs 1 --accum 16 --epochs 1 > $M/logs/_shardtest_train_$2.log 2>&1
echo TRAIN_EXIT $?
