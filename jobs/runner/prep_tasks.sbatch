# copied from /scratch.global/radke149/opd_cf2medix/jobs/prep_tasks.sbatch on 2026-12-18
#!/bin/bash
#SBATCH -J prep-tasks
#SBATCH -p msismall,amdsmall,agsmall
#SBATCH -A boleydl
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o /scratch.global/radke149/opd_cf2medix/logs/prep_tasks_%j.out
R=/scratch.global/radke149/opd_cf2medix
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache
cd $R/data/pmc_src && [ -s images_2.zip ] || curl -sL -o images_2.zip https://huggingface.co/datasets/RadGenome/PMC-VQA/resolve/main/images_2.zip
ls -la $R/data/pmc_src
/scratch.global/radke149/envs/slake-vllm/bin/python -u $R/scripts/prep_tasks.py "$@"
echo "=== exit $?"
