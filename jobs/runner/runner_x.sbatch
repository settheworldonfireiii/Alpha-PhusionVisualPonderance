# copied from /scratch.global/radke149/opd_cf2medix/jobs/runner_x.sbatch on 2026-12-18
#!/bin/bash
#SBATCH -J opd-runner-x
# runner_x.sbatch = runner.sbatch with its own queue (queue_x/): cross-tokenizer OPD pipeline (teacher selection, smoke, training, evals).
#SBATCH -p interactive-gpu
#SBATCH -A boleydl
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 24
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o /scratch.global/radke149/opd_cf2medix/logs/runner_x_%j.out
# Holds 4 GPUs (A40 or L40S, both 48 GB, the only types in interactive-gpu) and runs the scripts dropped into
# queue/ one at a time, in name order. Each script's output goes to logs/<name>.log and the script moves to
# queue/done/. Touch queue/EXIT to end the job.
set -u
R=/scratch.global/radke149/opd_cf2medix
Q=$R/queue_x
mkdir -p "$Q/done" "$R/logs"
rm -f "$Q/EXIT"  # an EXIT left by the previous runner job must not end this one at once
ls "$Q"/*.sh > /dev/null 2>&1 || { echo "queue empty at start: nothing to do"; exit 0; }
idle=0
echo "runner on $(hostname), job ${SLURM_JOB_ID:-}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
while [ ! -e "$Q/EXIT" ]; do
  f=$(ls "$Q"/*.sh 2>/dev/null | sort | head -1)
  if [ -n "$f" ]; then
    n=$(basename "$f" .sh)
    mv "$f" "$Q/done/$n.sh"
    echo "=== $(date '+%F %T') start $n"
    bash "$Q/done/$n.sh" > "$R/logs/$n.log" 2>&1
    echo "=== $(date '+%F %T') exit $? $n"
    # a failed script can leave vLLM workers holding GPU memory (02/12: they made 80 and 81 fail): kill them
    left=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
    [ -n "$left" ] && { echo "=== killing GPU processes left by $n: $left"; kill -9 $left 2>/dev/null; sleep 10; }
    idle=0
  else
    sleep 15
    idle=$((idle + 15))
    [ $idle -ge 6000 ] && { echo "=== $(date '+%F %T') queue empty for 100 min: runner exit"; break; }
  fi
done
echo "=== $(date '+%F %T') runner exit"
