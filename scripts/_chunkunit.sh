cd /scratch.global/radke149/mask_protocol
CUDA_VISIBLE_DEVICES=$1 /scratch.global/radke149/envs/slake-clinfusion/bin/python scripts/_chunkunit3.py 2>&1 | grep -v Warning | tail -3
