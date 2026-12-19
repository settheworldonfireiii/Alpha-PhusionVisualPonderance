export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 CHECK_CH=64
cd /scratch.global/radke149/mask_protocol
CUDA_VISIBLE_DEVICES=$1 /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/_shardcheck.py > logs/_shardcheck3.log 2>&1; echo EXIT $?
