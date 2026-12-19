# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_oy_bestdet_rerun.sh on 2026-12-18
#!/bin/bash
# User order 10/12: re-run every test that used YOLO26x-ft boxes (trained WITH horizontal flips, which swap the 18
# Left/Right SLAKE classes) with the detector pilot's best flip-free fine-tuned detector (scripts/bestdet.py):
#   A) z98 box version (SLAKE-other, VQA-RAD, PathVQA)   B) 97 bis (all 36 runs; scripts/m97b_bestdet.sh)
#   (organq: runs after this job and uses the best detector directly.)
# New data/runs/results dirs (*_bestdet, runs/bestdet); old results untouched. User 10/12: right after zzzx_o_vindr_pred + pilot, before organq, zzzy, zzzz.
set -uo pipefail
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; LOG=$M/logs/bestdet
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python; VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
RUNS=$M/runs/bestdet; mkdir -p $LOG $RUNS; cd $M
fail() { echo "=== $(date '+%F %T') bestdet FAILED: $*"; exit 1; }
/usr/bin/grep -aq "det_pilot done" $R/logs/zzzx_ox_det_pilot.log 2>/dev/null || fail "detector pilot not finished"
echo "=== $(date '+%F %T') select"
$VPY -I $S/bestdet.py select | tee $LOG/select.log || fail select

# ---------------------------------------------------------------- A) z98 box version
NR=$M/data/maskq_bestdet; RA=$M/results/maskq_bestdet
if [ ! -e $RA/A_done ]; then
  echo "=== $(date '+%F %T') A) z98 box version"
  cp $M/data/maskq/choice.json $NR/ 2>/dev/null || { mkdir -p $NR; cp $M/data/maskq/choice.json $NR/; }
  for ds in slake_other rad_vqa path_vqa; do
    mkdir -p $NR/$ds/raw $RA/$ds
    cp $M/data/maskq/$ds/questions_{train,test}.jsonl $M/data/maskq/$ds/items_{train,test}.jsonl $NR/$ds/
    for src in $(ls $M/data/maskq/$ds/raw); do [ $src = yolo_ft ] || ln -sfn $M/data/maskq/$ds/raw/$src $NR/$ds/raw/$src; done
    for sp in train test; do
      CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/bestdet.py raw --items $NR/$ds/items_$sp.jsonl --out $NR/$ds/raw/yolo_ft/$sp >> $LOG/A_raw.log 2>&1 || { tail -20 $LOG/A_raw.log; fail "A raw $ds $sp"; }
    done
    cp $M/results/maskq/$ds/base_medix_{gen,eval}.jsonl $RA/$ds/   # ClinFusion alone: same questions, no mask
  done
  i=0; pids=()
  for ds in slake_other rad_vqa path_vqa; do
    g=${G[$i]}; i=$((i+1))
    ( MASKQ_ROOT=$NR CUDA_VISIBLE_DEVICES=$g $PYM -I $S/maskq_assemble.py --ds $ds --version box > $LOG/A_assemble_$ds.log 2>&1 || exit 1
      run=$RUNS/maskq_${ds}_box
      if [ ! -s $run/trainable.pt ]; then
        MASKQ_SKIP_OOM=1 CUDA_VISIBLE_DEVICES=$g $PY $S/train_alpha.py --dataset maskq --maskq-dir $NR/$ds/box --out $run --alpha-feat vector \
          --bs 1 --accum 16 > $LOG/A_train_$ds.log 2>&1 || exit 1
      fi
      CUDA_VISIBLE_DEVICES=$g $PY $S/eval_box.py gen --dataset maskq --maskq-dir $NR/$ds/box --variant alpha --run $run --name box \
        --out $RA/$ds > $LOG/A_gen_$ds.log 2>&1 ) & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || { tail -5 $LOG/A_*.log; fail "A train/gen"; }; done
  for ds in slake_other rad_vqa path_vqa; do
    $VPY $S/eval_box.py judge --dataset maskq --out $RA/$ds --tp ${#G[@]} > $LOG/A_judge_$ds.log 2>&1 || { tail -20 $LOG/A_judge_$ds.log; fail "A judge $ds"; }
  done
  touch $RA/A_done
fi
$VPY -I - <<'PY' | tee $RA/report.txt
import json, math
M = "/scratch.global/radke149/mask_protocol"
def ev(p):
    try: return {json.loads(l)["id"]: bool(json.loads(l)["score"]) for l in open(p) if l.strip()}
    except FileNotFoundError: return None
print("z98 box version re-run with the best flip-free detector. Same questions (those every run answered).")
print(f"{'dataset':<12}{'n':>6}{'base':>7}{'box old':>9}{'box new':>9}{'word':>7}   new vs base W/L p")
for ds in ["slake_other", "rad_vqa", "path_vqa"]:
    r = {"base": ev(f"{M}/results/maskq/{ds}/base_medix_eval.jsonl"), "old": ev(f"{M}/results/maskq/{ds}/box_medix_eval.jsonl"),
         "new": ev(f"{M}/results/maskq_bestdet/{ds}/box_medix_eval.jsonl"), "word": ev(f"{M}/results/maskq/{ds}/word_medix_eval.jsonl")}
    ids = set.intersection(*[set(v) for v in r.values() if v])
    a = {k: 100 * sum(v[i] for i in ids) / len(ids) for k, v in r.items() if v}
    w = sum(r["new"][i] and not r["base"][i] for i in ids); l = sum(r["base"][i] and not r["new"][i] for i in ids)
    p = math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0
    print(f"{ds:<12}{len(ids):>6}{a['base']:7.1f}{a['old']:9.1f}{a['new']:9.1f}{a['word']:7.1f}   {w}/{l} {p:.3f}")
print("base = ClinFusion alone; box old = stage with YOLO26x-ft (flip) boxes; box new = best flip-free detector; word = BiomedParse masks. McNemar p.")
PY

# ---------------------------------------------------------------- B) 97 bis
if ! /usr/bin/grep -aq "m97b_bestdet done" $LOG/B_m97b.log 2>/dev/null; then
  echo "=== $(date '+%F %T') B) 97 bis"
  mkdir -p $M/data/m97b_bestdet
  bash $S/m97b_bestdet.sh 2>&1 | tee -a $LOG/B_m97b.log
  [ -e $QX/EXIT ] && { echo "B: runner time limit, job re-queued"; exit 0; }
  /usr/bin/grep -aq "m97b_bestdet done" $LOG/B_m97b.log || fail "B 97 bis"
fi

# C) organq: not needed here any more — user 10/12 moved the pilot + re-run before organq, so zzzx_p_organq uses the
#    best detector directly (bestdet.py raw in place of YOLO26x-ft).
echo "=== $(date '+%F %T') bestdet_rerun done"
