export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CF_SHARD=1 CF_CHUNK_ATTN=1 EVALBOX_OOM_RETRY=1
M=/scratch.global/radke149/mask_protocol; cd $M; rm -rf $M/results/_shardtest
CUDA_VISIBLE_DEVICES=$1 /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/eval_box.py gen --dataset maskq --maskq-dir $M/data/maskq/_shardtest --variant alpha --run $M/runs/_shardtest_g2 --name alpha --out $M/results/_shardtest > logs/_shardtest_gen.log 2>&1; echo GEN_EXIT $?
