# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_n_region_test6.sh on 2026-12-18
#!/bin/bash
# User order 09/12: EXACT test-6 protocol on the downloaded region-VQA datasets MeCoVQA-Region and MedRegInstruct
# region2text, + RadGenome-ChestCT (user 09/12 'ajoute RadGenome'; 2D slice adaptation, see region_prep.py), + ClinFusion alone on the same questions. Placed after zzzx_m97b, before zzzy_* and zzzz.
# Protocol: Medical-SAM3 untuned, box prompt only (box = the question's region) -> mask; ClinFusion-8B + AlphaCLIP frozen,
# ONLY the AlphaCLIP stage trained (train_alpha.py defaults: lr 1e-4, 2 epochs, warmup 3%), bs 1 x accum 16; base =
# ClinFusion alone; Qwen3-14B judge, MediX protocol. Data/choices: mask_protocol/scripts/region_prep.py docstring.
set -uo pipefail
# 11/12 RUN 3 (user 11/12 'fixe toutes les OOM et re-entraine en maniere prioritaire avec plusieurs GPU'). Run 2 (23h45
# opt-in A) dropped 306 accumulation windows of mecovqa_region and 2 of medreg_r2t, and gave empty answers to OOM questions.
# Run 3: NO question dropped. Same model, data, hyper-parameters, batch sizes; only memory handling changes (opt-ins in
# train_alpha.py / train_dam_lora.py, checked on 11/12, see logs/_shardcheck*.log):
#  CF_SHARD=1        ClinFusion vision side (+ region stage) alone on GPU a, language model on GPU b (2 GPUs per process)
#  CF_CHUNK_ATTN=1   vision cross-attentions over slices of 2048 tokens, fusion/stage FFNs over slices of 16384 tokens
#                    (only large images; below that the original call), trained stage FFN/attention recomputed in backward
#  CF_ANSWER_LOGITS=1 training loss: vocabulary logits only at answer positions (same mean token cross-entropy)
#  EVALBOX_OOM_RETRY=1 a generation batch of 8 that does not fit is generated one question at a time; any question that
#                    still does not fit makes this job FAIL (checked below), none is scored as an empty answer.
# MASKQ_SKIP_OOM is NOT set: a training OOM fails the job.
# Re-done: mecovqa_region + medreg_r2t training and alpha generation, all base generations whose log has an OOM question
# or that are missing, all judging. Kept: radgenome alpha (no OOM). Run-2 artifacts moved to *.run2_skipoom*.
set -uo pipefail
export CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 EVALBOX_OOM_RETRY=1
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; Q=$M/data/maskq; RES=$M/results/region; LOG=$M/logs
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
DSS="mecovqa_region medreg_r2t radgenome"
mkdir -p $RES; cd $M
fail() { echo "=== $(date '+%F %T') region_test6 FAILED: $*"; exit 1; }
# 0. SA-Med2D extraction (CPU job region_extract.sbatch) must be finished
# 10/12: if the CPU extraction job has not finished, wait for it while it RUNS; if it is still PENDING, cancel it and
# run the same extraction here on the runner node (CPU only), so this job never waits days for a CPU slot.
if ! grep -qx EXTRACT_DONE $LOG/region_extract_*.out 2>/dev/null; then
  ej=$(squeue -u $USER -h -n samed2d-extract -o "%i %T" | head -1)
  if [ -n "$ej" ] && [ "${ej#* }" = RUNNING ]; then
    for i in $(seq 1 16); do grep -qx EXTRACT_DONE $LOG/region_extract_*.out 2>/dev/null && break; echo "extraction job running, waiting ($i/16)"; sleep 900; done
  else
    [ -n "$ej" ] && scancel ${ej%% *}
    echo "=== $(date '+%F %T') extraction here on the runner node"
    bash $S/region_extract.sbatch > $LOG/region_extract_inrunner.out 2>&1
  fi
fi
grep -qx EXTRACT_DONE $LOG/region_extract_*.out 2>/dev/null || fail "SA-Med2D extraction not finished"
for i in $(seq 1 8); do
  ls $LOG/region_extract_rg_*.out >/dev/null 2>&1 && grep -q RG_EXTRACT_DONE $LOG/region_extract_rg_*.out && break
  echo "waiting for the RadGenome mask extraction ($i/8, 15 min)"; sleep 900
done
grep -q RG_EXTRACT_DONE $LOG/region_extract_rg_*.out 2>/dev/null || fail "RadGenome mask extraction not finished"
# 1. boxes + Medical-SAM3 masks
for ds in $DSS; do [ -s $Q/$ds/built_test.jsonl ] || { $VPY -I $S/region_prep.py build || fail build; break; }; done
for ds in $DSS; do [ -s $Q/$ds/gtbox/questions_test.jsonl ] || { CUDA_VISIBLE_DEVICES=${G[0]} $PYM -I $S/region_prep.py sam3 > $LOG/region_sam3.log 2>&1 || { tail -20 $LOG/region_sam3.log; fail sam3; }; break; }; done
tail -4 $LOG/region_sam3.log 2>/dev/null
# 2. archive run-2 artifacts that run 3 re-does
for ds in mecovqa_region medreg_r2t; do
  run=$M/runs/region_$ds
  [ -e $run/trainable.pt ] && mv $run/trainable.pt $run/trainable.run2_skipoom.pt
  [ -e $run/train_log.jsonl ] && mv $run/train_log.jsonl $run/train_log.run2_skipoom.jsonl
  for f in train_region_$ds gen_region_${ds}_alpha; do [ -e $LOG/$f.log ] && mv $LOG/$f.log $LOG/$f.run2_skipoom.log; done
  [ -e $RES/$ds/alpha_medix_gen.jsonl ] && mv $RES/$ds/alpha_medix_gen.jsonl $RES/$ds/alpha_medix_gen.run2_skipoom.jsonl
  # priority pre-training done on 11/12 with the same command on free GPUs (scripts/r3_pretrain.sh): use it if finished
  picked=0
  if [ -s $M/runs/region_${ds}_r3/trainable.pt ] && ! grep -aq oom_skipped $LOG/train_region_$ds.r3.log; then
    picked=1
    mv $M/runs/region_${ds}_r3/trainable.pt $M/runs/region_${ds}_r3/train_log.jsonl $M/runs/region_${ds}_r3/args.json $run/
    mv $LOG/train_region_$ds.r3.log $LOG/train_region_$ds.log; echo "$ds: run-3 training done beforehand (r3_pretrain.sh)"
  fi
  # same for the alpha generation (scripts/r3_pregen.sh), only with the stage trained above and no OOM question
  if [ $picked = 1 ] && [ -s $M/results/region_r3/$ds/alpha_medix_gen.jsonl ] \
     && ! grep -aq oom_question $LOG/gen_region_${ds}_alpha.r3.log; then
    mv $M/results/region_r3/$ds/alpha_medix_gen.jsonl $RES/$ds/; mv $LOG/gen_region_${ds}_alpha.r3.log $LOG/gen_region_${ds}_alpha.log
    echo "$ds: run-3 alpha generation done beforehand (r3_pregen.sh)"
  fi
done
for ds in $DSS; do
  if [ -e $RES/$ds/base_medix_gen.jsonl ] && grep -aq oom_question $LOG/gen_region_${ds}_base.log 2>/dev/null; then
    mv $RES/$ds/base_medix_gen.jsonl $RES/$ds/base_medix_gen.run2_skipoom.jsonl
  fi
  [ -e $LOG/gen_region_${ds}_base.log ] && [ ! -e $RES/$ds/base_medix_gen.jsonl ] && mv $LOG/gen_region_${ds}_base.log $LOG/gen_region_${ds}_base.run2_skipoom.log
  # base generation done beforehand on free GPUs (scripts/r3_pregen.sh <ds> <gpus> base): use it if complete, no OOM question
  if [ ! -e $RES/$ds/base_medix_gen.jsonl ] && [ -s $M/results/region_r3/$ds/base_medix_gen.jsonl ] \
     && ! grep -aq oom_question $LOG/gen_region_${ds}_base.r3.log; then
    mv $M/results/region_r3/$ds/base_medix_gen.jsonl $RES/$ds/; mv $LOG/gen_region_${ds}_base.r3.log $LOG/gen_region_${ds}_base.log
    echo "$ds: run-3 base generation done beforehand (r3_pregen.sh)"
  fi
  for f in $RES/$ds/*_medix_eval.jsonl; do [ -e "$f" ] && mv "$f" "${f%.jsonl}.run2_skipoom.jsonl"; done
done
# 3. train the stage + generate (alpha), and ClinFusion alone (base); each process on a pair of GPUs
one() {  # ds gpus
  local ds=$1 g=$2 run=$M/runs/region_$1
  if [ ! -s $run/trainable.pt ]; then
    CUDA_VISIBLE_DEVICES=$g $PY $S/train_alpha.py --dataset maskq --maskq-dir $Q/$ds/gtbox --out $run --alpha-feat vector \
      --bs 1 --accum 16 > $LOG/train_region_$ds.log 2>&1 || { tail -20 $LOG/train_region_$ds.log; return 1; }
    grep -a "questions,\|saved\|CF_" $LOG/train_region_$ds.log
  fi
  CUDA_VISIBLE_DEVICES=$g $PY $S/eval_box.py gen --dataset maskq --maskq-dir $Q/$ds/gtbox --variant alpha --run $run \
    --name alpha --out $RES/$ds > $LOG/gen_region_${ds}_alpha.log 2>&1 || { tail -20 $LOG/gen_region_${ds}_alpha.log; return 1; }
}
base() {  # ds gpus
  [ -s $RES/$1/base_medix_gen.jsonl ] && { echo "base $1 kept (run 2, no OOM question)"; return 0; }
  CUDA_VISIBLE_DEVICES=$2 $PY $S/eval_box.py gen --dataset maskq --maskq-dir $Q/$1/gtbox --variant base --name base \
    --out $RES/$1 > $LOG/gen_region_${1}_base.log 2>&1 || { tail -20 $LOG/gen_region_${1}_base.log; return 1; }
}
P01=${G[0]},${G[1]}; P23=${G[2]},${G[3]}
echo "=== $(date '+%F %T') train + generate (run 3: $P01 | $P23)"
( one mecovqa_region $P01 && base radgenome $P01 ) & p0=$!
( one medreg_r2t $P23 && base medreg_r2t $P23 && base mecovqa_region $P23 ) & p1=$!
bad=0; for p in $p0 $p1; do wait $p || bad=1; done
[ $bad = 0 ] || fail "train/gen"
for ds in $DSS; do
  n=$(cat $LOG/gen_region_${ds}_alpha.log $LOG/gen_region_${ds}_base.log 2>/dev/null | grep -ac oom_question); echo "$ds: OOM questions in generation logs: $n"
  [ "$n" = 0 ] || fail "OOM question in $ds generation"
done
for ds in mecovqa_region medreg_r2t; do grep -aq oom_skipped $LOG/train_region_$ds.log && fail "OOM window in $ds training"; done
# 4. judge + report
echo "=== $(date '+%F %T') judge"
for ds in $DSS; do
  $VPY $S/eval_box.py judge --dataset maskq --out $RES/$ds --tp ${#G[@]} > $LOG/judge_region_$ds.log 2>&1 || { tail -20 $LOG/judge_region_$ds.log; fail judge $ds; }
done
$VPY -I - <<'PY' | tee $RES/report.txt
import json, os, math
R = "/scratch.global/radke149/mask_protocol/results/region"
Q = "/scratch.global/radke149/mask_protocol/data/maskq"
def rj(p): return [json.loads(l) for l in open(p) if l.strip()]
print("Test 6 protocol on region-VQA datasets: ClinFusion alone (base) vs ClinFusion + AlphaCLIP stage (alpha),"
      " Medical-SAM3 untuned box-prompted masks. Accuracy % (n), Qwen3-14B judge (MediX protocol).")
for ds in ["mecovqa_region", "medreg_r2t", "radgenome"]:
    b = {r["id"]: r for r in rj(f"{R}/{ds}/base_medix_eval.jsonl")}
    a = {r["id"]: r for r in rj(f"{R}/{ds}/alpha_medix_eval.jsonl")}
    ids = [i for i in a if i in b]  # questions with a non-empty mask (alpha is only generated on those)
    acc = lambda d, s: 100 * sum(bool(d[i]["score"]) for i in s) / max(1, len(s))
    w = sum(bool(a[i]["score"]) and not b[i]["score"] for i in ids); l = sum(bool(b[i]["score"]) and not a[i]["score"] for i in ids)
    p = math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0  # McNemar, normal approximation
    print(f"{ds}: all test questions {len(b)}, with a mask {len(ids)}")
    print(f"   base (all {len(b)})       {acc(b, list(b)):5.1f}")
    print(f"   base  (mask subset)      {acc(b, ids):5.1f}   alpha {acc(a, ids):5.1f}   gained {w} lost {l}  McNemar p={p:.3g}")
    print(f"   judge failures: base {sum(r['score'] is None for r in b.values())}, alpha {sum(r['score'] is None for r in a.values())}")
PY
echo "=== $(date '+%F %T') region_test6 done"
