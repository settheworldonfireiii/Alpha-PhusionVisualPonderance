# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_q_cascade.sh on 2026-12-18
#!/bin/bash
# User orders 13/12: DEIMv2 cascade test on SLAKE CT/MRI (700 test questions), right AFTER organq (zzzx_p), before zzzy_*.
# The question decides which DEIMv2 boxes (-> Medical-SAM3 masks) the AlphaCLIP CaSL stage gets; each box kept if its own
# confidence >= threshold; no kept region -> ClinFusion alone answers. Factors: parser (keyword rules | Qwen3-14B) x
# threshold (0.25 0.4 0.5 0.75) x no-disease variant (organ named | all boxes) = 16 configs, cap 8 regions.
# ONE stage per config, trained with the same rule (97 bis recipe: stage only, lr 1e-4, 1 x 16, 130 steps), 6 seeds;
# report = best seed per config (user rule) + mean. Kept weights (test 6 alpha_vector, 97 bis v2 pred s1) tested as-is.
# Then cap follow-up: best / worst / closest-to-mean config, caps 6 and 10, the config's 3 best cap-8 seeds.
# Rules and choices: mask_protocol/scripts/cascade.py docstring. Idempotent; re-queues itself when time runs short.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_q_cascade
M=/scratch.global/radke149/mask_protocol; S=$M/scripts
D=$M/data/cascade; RES=$M/results/cascade; RUNS=$M/runs/cascade; LOG=$M/logs
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
SPY=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
left() { echo $(( $(date -d "$JOB_END" +%s) - $(date +%s) )); }
requeue() { cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
            echo "cascade: $1: re-queued"; exit 0; }
fail() { echo "=== $(date '+%F %T') cascade FAILED: $1"; exit 1; }
mkdir -p $D $RES $RUNS $LOG; cd $M
THRS="0.25 0.4 0.5 0.75"; tcode() { printf "%02d" $(python3 -c "print(round($1*100))"); }
CFGS=(); for p in rules llm; do for t in $THRS; do for v in organ all; do CFGS+=("${p}_t$(tcode $t)_$v"); done; done; done

# ---------------------------------------------------------------- 1. DEIMv2 (all 39 CT/MRI classes) + Qwen3-14B parse
if [ ! -s $D/counts.json ]; then
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left before the preparation"
  echo "=== $(date '+%F %T') detection + LLM parse"
  $VPY -I $S/cascade.py items || fail items
  rm -f $D/*_failed
  ( CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/bestdet.py raw --items $D/items_det.jsonl --out $D/det > $LOG/cascade_det.log 2>&1 \
      || touch $D/det_failed ) &
  ( [ -s $D/llm_parse.jsonl ] || CUDA_VISIBLE_DEVICES=${G[1]} $VPY -I $S/cascade.py llm > $LOG/cascade_llm.log 2>&1 \
      || touch $D/llm_failed ) &
  wait
  for x in det llm; do [ -e $D/${x}_failed ] && { tail -15 $LOG/cascade_$x.log; fail $x; }; done
  tail -2 $LOG/cascade_llm.log
  echo "=== $(date '+%F %T') Medical-SAM3 on every DEIMv2 box"
  CUDA_VISIBLE_DEVICES=${G[0]} $SPY -I $S/cascade.py sam3 > $LOG/cascade_sam3.log 2>&1 || { tail -15 $LOG/cascade_sam3.log; fail sam3; }
  $VPY -I $S/cascade.py assemble || fail assemble
fi

# ---------------------------------------------------------------- helpers
train_one() {  # gpu cfg seed cap
  local g=$1 c=$2 k=$3 cap=$4 n=casc_$2_s$3 qd=$2 t=${2#*_t}; t=${t%%_*}
  [ $cap = 8 ] || { n=casc_$2_c$4_s$3; qd=$2_c$4; }
  [ -s $RUNS/$n/trainable.pt ] && return 0
  rm -rf $RUNS/$n
  SLAKE_QDIR=$D/q_$qd CUDA_VISIBLE_DEVICES=$g $PY scripts/train_dam_lora.py --out $RUNS/$n \
    --encoder alpha --alpha-feat vector --pred-dir $D/maps_t$t --no-lora --freeze-alpha --train-src pred --regions named \
    --max-regions $cap --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $k > $LOG/train_$n.log 2>&1 \
    || { tail -5 $LOG/train_$n.log; echo "TRAIN FAILED $n"; return 1; }
  grep -h "questions,\|saved" $LOG/train_$n.log
}
gen_one() {  # gpu run_dir result_name qdir t
  local g=$1 run=$2 n=$3 qd=$4 t=$5
  [ -s $RES/${n}_pred_medix_gen.jsonl ] && return 0
  SLAKE_QDIR=$D/q_$qd CUDA_VISIBLE_DEVICES=$g $PY scripts/eval_dam.py gen --run $run --name $n --test-src pred \
    --pred-dir $D/maps_t$t --out $RES > $LOG/gen_$n.log 2>&1 || { tail -5 $LOG/gen_$n.log; echo "GEN FAILED $n"; return 1; }
}
waves() {  # fn, then one "args" string per job; 4 at a time (one per GPU)
  local fn=$1; shift; local jobs=("$@") i=0
  while [ $i -lt ${#jobs[@]} ]; do
    [ $(left) -lt 3000 ] && requeue "less than 50 min left for a $fn wave"
    local pids=() j
    for j in 0 1 2 3; do
      [ $((i + j)) -lt ${#jobs[@]} ] || break
      $fn ${G[$j]} ${jobs[$((i + j))]} & pids+=($!)
    done
    local bad=0 p; for p in "${pids[@]}"; do wait $p || bad=1; done
    [ $bad = 0 ] || fail "$fn wave starting at job $i"
    i=$((i + 4))
  done
}
judge() {
  [ $(left) -lt 5400 ] && requeue "less than 1.5 h left for the judge"
  echo "=== $(date '+%F %T') judge"
  CUDA_VISIBLE_DEVICES=${G[0]},${G[1]},${G[2]},${G[3]} $VPY scripts/eval_dam.py judge --out $RES --tp 4 >> $LOG/judge_cascade.log 2>&1 \
    || { tail -20 $LOG/judge_cascade.log; fail judge; }
}

# ---------------------------------------------------------------- 2. train 16 configs x 6 seeds (cap 8)
TJ=(); for k in 0 1 2 3 4 5; do for c in "${CFGS[@]}"; do [ -s $RUNS/casc_${c}_s$k/trainable.pt ] || TJ+=("$c $k 8"); done; done
echo "=== $(date '+%F %T') training: ${#TJ[@]} of $((16 * 6)) stages to do"
[ ${#TJ[@]} -gt 0 ] && waves train_one "${TJ[@]}"

# ---------------------------------------------------------------- 3. generation: 96 stages + 2 kept weights x 16 configs
GJ=()
for c in "${CFGS[@]}"; do t=${c#*_t}; t=${t%%_*}
  for k in 0 1 2 3 4 5; do GJ+=("$RUNS/casc_${c}_s$k casc_${c}_s$k $c $t"); done
  for w in test6 m97b; do GJ+=("$RUNS/kept_$w kept_${w}_$c $c $t"); done
done
TODO=(); for j in "${GJ[@]}"; do set -- $j; [ -s $RES/${2}_pred_medix_gen.jsonl ] || TODO+=("$j"); done
echo "=== $(date '+%F %T') generation: ${#TODO[@]} of ${#GJ[@]} to do"
[ ${#TODO[@]} -gt 0 ] && waves gen_one "${TODO[@]}"
judge
$VPY -I $S/cascade.py report || fail report

# ---------------------------------------------------------------- 4. cap follow-up: caps 6 and 10, 3 seeds per config
[ -s $RES/followup.json ] || fail "no followup.json (missing results?)"
FJ=(); FG=()
for role in best worst closest_to_mean; do
  c=$(python3 -c "import json;print(json.load(open('$RES/followup.json'))['$role'])"); t=${c#*_t}; t=${t%%_*}
  for k in $(python3 -c "import json;print(*json.load(open('$RES/followup.json'))['seeds']['$c'])"); do
    for cap in 6 10; do
      if cmp -s $D/q_${c}_c$cap/questions_train.jsonl $D/q_$c/questions_train.jsonl \
         && cmp -s $D/q_${c}_c$cap/questions_test.jsonl $D/q_$c/questions_test.jsonl; then
        echo "cap $cap = cap 8 data for $c (no question over the cap): not retrained"; continue
      fi
      [ -s $RUNS/casc_${c}_c${cap}_s$k/trainable.pt ] || FJ+=("$c $k $cap")
      FG+=("$RUNS/casc_${c}_c${cap}_s$k casc_${c}_c${cap}_s$k ${c}_c$cap $t")
    done
  done
done
echo "=== $(date '+%F %T') cap follow-up: ${#FJ[@]} stages to train, ${#FG[@]} to generate"
[ ${#FJ[@]} -gt 0 ] && waves train_one "${FJ[@]}"
TODO=(); for j in "${FG[@]}"; do set -- $j; [ -s $RES/${2}_pred_medix_gen.jsonl ] || TODO+=("$j"); done
[ ${#TODO[@]} -gt 0 ] && { waves gen_one "${TODO[@]}"; judge; }
$VPY -I $S/cascade.py report2 || fail report2
echo "=== $(date '+%F %T') cascade done"
