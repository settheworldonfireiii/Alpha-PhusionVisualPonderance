#!/bin/bash
# User 08/12 (before zzzz_stage_nomask): test-6 replica with PREDICTED masks on the OTHER SLAKE questions (no disease box),
# VQA-RAD and PathVQA, two versions: box (best box producer -> best box-prompted masker) and word (best text-prompted
# model). Stages (each skips what is already done):
#   select : GT-box masker test (maskq_gtbox.py: Medical-SAM3, Medical-SAM3 FT, SAM ViT-H) + YOLO-ft boxes on MSD
#            + gt_eval.py + maskq_select.py -> data/maskq/choice.json
#   masks  : maskq_prep.py, raw model outputs for the chosen sources, maskq_assemble.py (box, word) x 3 datasets
#   train  : per dataset x version, ONLY the AlphaCLIP stage trained as test 6 (ClinFusion + AlphaCLIP frozen, lr 1e-4,
#            bs 1 x accum 16, 2 epochs), then generation; base = ClinFusion alone on every term question
#   judge  : Qwen3-14B MediX judge (tp 4) + report -> results/maskq/<ds>/report.txt
# SMOKE=1: tiny limits, everything under $MASKQ_ROOT (default runs/_smoke_maskq), nothing of the real run touched
# except per-image gtbox / yolo_ft outputs in seg_viz/data/out (complete per image, reused).
# usage: maskq_pipeline.sh <stage> [<stage> ...]
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; B=/scratch.global/radke149/seg_viz
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python
PYS=$B/envs/segviz/bin/python; PYU=$B/envs/unibiomed/bin/python; PYB=$B/envs/biomedparse/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  export MASKQ_ROOT=${MASKQ_ROOT:-$M/runs/_smoke_maskq/data}; RUNS=$M/runs/_smoke_maskq/runs; RES=$M/runs/_smoke_maskq/results
  LIM="--limit 2"; TLIM="--max-steps 2 --limit 16"; GLIM="--limit 4"
else
  export MASKQ_ROOT=$M/data/maskq; RUNS=$M/runs; RES=$M/results/maskq; LIM=""; TLIM=""; GLIM=""
fi
Q=$MASKQ_ROOT; LOG=$M/logs/maskq$([ "$SMOKE" = 1 ] && echo _smoke); mkdir -p $Q $RUNS $RES $LOG
DSS="slake_other rad_vqa path_vqa"
FAIL=0
fail() { echo "FAILED: $*"; FAIL=1; }

pysrc() {  # source -> "python script"
  case $1 in
    yolo_ft) echo "$PYS $B/scripts/run_yolo_ft.py";; medrov) echo "$PYS $B/scripts/run_medrov.py";;
    biomedparse) echo "$PYB $B/scripts/run_biomedparse.py";; unibiomed) echo "$PYU $B/scripts/run_unibiomed.py";;
    medsam3) echo "$PYM $B/scripts/run_medsam3.py";; medclipsam2) echo "$PYS $B/scripts/run_medclipsam2.py";;
    *) echo "UNKNOWN";;
  esac
}

select_stage() {
  echo "=== $(date '+%F %T') select: GT-box maskers + YOLO-ft on MSD"
  local lim=""; [ "$SMOKE" = 1 ] && lim="--limit 2"
  ( CUDA_VISIBLE_DEVICES=${G[0]} $PYM -I $M/scripts/maskq_gtbox.py --masker medsam3 $lim > $LOG/gtbox_medsam3.log 2>&1 || { tail -5 $LOG/gtbox_medsam3.log; exit 1; } ) & p0=$!
  ( CUDA_VISIBLE_DEVICES=${G[$(( 1 % ${#G[@]} ))]} $PYM -I $M/scripts/maskq_gtbox.py --masker medsam3_ft $lim > $LOG/gtbox_medsam3_ft.log 2>&1 || { tail -5 $LOG/gtbox_medsam3_ft.log; exit 1; } ) & p1=$!
  ( CUDA_VISIBLE_DEVICES=${G[$(( 2 % ${#G[@]} ))]} $PYS -I $M/scripts/maskq_gtbox.py --masker sam_vith $lim > $LOG/gtbox_sam_vith.log 2>&1 || { tail -5 $LOG/gtbox_sam_vith.log; exit 1; } ) & p2=$!
  ( for s in msd_brain msd_liver msd_lung; do
      CUDA_VISIBLE_DEVICES=${G[$(( 3 % ${#G[@]} ))]} $PYS -I $B/scripts/run_yolo_ft.py --items $B/data/gt_${s}_items.jsonl --out $B/data/out/yolo_ft/gt_$s >> $LOG/yolo_msd.log 2>&1 || { tail -5 $LOG/yolo_msd.log; exit 1; }
    done ) & p3=$!
  # box from a word on SLAKE test CT/MRI (user 08/12): producers not yet run there (UniBiomed / BiomedParse already are)
  SD=$B/data/slakedet_items.jsonl
  ( CUDA_VISIBLE_DEVICES=${G[0]} $PYM $B/scripts/run_medsam3.py --items $SD --out $B/data/out/medsam3/slakedet > $LOG/word_box_medsam3.log 2>&1 || { tail -5 $LOG/word_box_medsam3.log; exit 1; } ) & w0=$!
  ( CUDA_VISIBLE_DEVICES=${G[$(( 2 % ${#G[@]} ))]} $PYS $B/scripts/run_medclipsam2.py --items $SD --out $B/data/out/medclipsam2/slakedet > $LOG/word_box_medclipsam2.log 2>&1 || { tail -5 $LOG/word_box_medclipsam2.log; exit 1; } ) & w1=$!
  ( CUDA_VISIBLE_DEVICES=${G[$(( 3 % ${#G[@]} ))]} $PYS -I $B/scripts/run_yolo_ft.py --items $SD --out $B/data/out/yolo_ft/slakedet > $LOG/word_box_yolo.log 2>&1 \
    && CUDA_VISIBLE_DEVICES=${G[$(( 3 % ${#G[@]} ))]} $PYS $B/scripts/run_medrov.py --items $SD --out $B/data/out/medrov/slakedet >> $LOG/word_box_yolo.log 2>&1 || { tail -5 $LOG/word_box_yolo.log; exit 1; } ) & w2=$!
  wait $w0 || fail word-box medsam3; wait $w1 || fail word-box medclipsam2; wait $w2 || fail word-box yolo/medrov
  wait $p0 || fail gtbox medsam3; wait $p1 || fail gtbox medsam3_ft; wait $p2 || fail gtbox sam_vith; wait $p3 || fail yolo_ft MSD
  [ $FAIL = 0 ] || return 1
  if [ "$SMOKE" = 1 ]; then echo "(smoke: gt_eval not rerun, it would score partial outputs)"; else
    $PYS -I $B/scripts/gt_eval.py > $LOG/gt_eval.log 2>&1 || { tail -5 $LOG/gt_eval.log; fail gt_eval; return 1; }
    /usr/bin/grep -a "yolo_ft " $B/results/gt_report.txt
  fi
  $PY -I $M/scripts/maskq_select.py > $LOG/select.log 2>&1 || { tail -5 $LOG/select.log; fail select; return 1; }
  cat $LOG/select.log
}

masks_stage() {
  echo "=== $(date '+%F %T') masks: prep"
  $PY $M/scripts/maskq_prep.py > $LOG/prep.log 2>&1 || { tail -5 $LOG/prep.log; fail prep; return 1; }
  cat $LOG/prep.log
  local srcs word
  srcs=$($PY -c "import json; c=json.load(open('$Q/choice.json')); print(' '.join(dict.fromkeys(['yolo_ft']+c['box_rank'][:2]+[c['word_model']])))")
  echo "sources: $srcs"
  for ds in $DSS; do for sp in train test; do
    if [ "$SMOKE" = 1 ]; then head -3 $Q/$ds/items_$sp.jsonl > $Q/$ds/items_${sp}.tmp && mv $Q/$ds/items_${sp}.tmp $Q/$ds/items_$sp.jsonl; fi
  done; done
  local i=0 pids=()
  for s in $srcs; do
    local g=${G[$((i % ${#G[@]}))]}; i=$((i+1))
    ( for ds in $DSS; do
        [ "$s" = yolo_ft ] && [ "$ds" != slake_other ] && ! $PY -c "import json,sys; sys.exit(0 if 'yolo_ft' in json.load(open('$Q/choice.json'))['box_rank'][:2] else 1)" && continue
        for sp in train test; do
          CUDA_VISIBLE_DEVICES=$g $(pysrc $s) --items $Q/$ds/items_$sp.jsonl --out $Q/$ds/raw/$s/$sp >> $LOG/raw_$s.log 2>&1 \
            || { tail -5 $LOG/raw_$s.log; exit 1; }
        done
      done; echo "raw $s done" ) & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || fail raw source; done
  [ $FAIL = 0 ] || return 1
  echo "=== $(date '+%F %T') masks: assemble"
  local mk mpy
  mk=$($PY -c "import json; print(json.load(open('$Q/choice.json'))['box_masker'])")
  mpy=$PYM; [ "$mk" = sam_vith ] && mpy=$PYS
  i=0; pids=()
  for ds in $DSS; do
    local g=${G[$((i % ${#G[@]}))]}; i=$((i+1))
    ( CUDA_VISIBLE_DEVICES=$g $mpy -I $M/scripts/maskq_assemble.py --ds $ds --version box >> $LOG/assemble_${ds}.log 2>&1 \
      && CUDA_VISIBLE_DEVICES=$g $PYM -I $M/scripts/maskq_assemble.py --ds $ds --version word >> $LOG/assemble_${ds}.log 2>&1 \
      || { tail -5 $LOG/assemble_${ds}.log; exit 1; }; /usr/bin/grep -a "questions with" $LOG/assemble_${ds}.log | tail -4 ) & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || fail assemble; done
  [ $FAIL = 0 ]
}

one() {  # ds version gpu: train the stage, then generate
  local ds=$1 v=$2 g=$3 run=$RUNS/maskq_${1}_${2}
  if [ ! -s $run/trainable.pt ]; then
    CUDA_VISIBLE_DEVICES=$g $PY $M/scripts/train_alpha.py --dataset maskq --maskq-dir $Q/$ds/$v --out $run --alpha-feat vector \
      --bs 1 --accum 16 $TLIM > $LOG/train_${ds}_$v.log 2>&1 || { tail -20 $LOG/train_${ds}_$v.log; return 1; }
    /usr/bin/grep -a "questions,\|saved" $LOG/train_${ds}_$v.log
  fi
  CUDA_VISIBLE_DEVICES=$g $PY $M/scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/$ds/$v --variant alpha --run $run \
    --name $v --out $RES/$ds $GLIM > $LOG/gen_${ds}_$v.log 2>&1 || { tail -20 $LOG/gen_${ds}_$v.log; return 1; }
}

base() {  # ds gpu
  CUDA_VISIBLE_DEVICES=$2 $PY $M/scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/$1/box --variant base --name base \
    --out $RES/$1 $GLIM > $LOG/gen_${1}_base.log 2>&1 || { tail -20 $LOG/gen_${1}_base.log; return 1; }
}

train_stage() {
  echo "=== $(date '+%F %T') train + generate (6 stage runs, 3 base)"
  if [ "$SMOKE" = 1 ]; then  # one GPU: sequential
    for ds in $DSS; do one $ds box ${G[0]} && one $ds word ${G[0]} && base $ds ${G[0]} || { fail smoke $ds; return 1; }; done
    return 0
  fi
  ( one path_vqa box ${G[0]} ) & a0=$!
  ( one path_vqa word ${G[1]} ) & a1=$!
  ( one slake_other box ${G[2]} && one slake_other word ${G[2]} && base slake_other ${G[2]} && base path_vqa ${G[2]} ) & a2=$!
  ( one rad_vqa box ${G[3]} && one rad_vqa word ${G[3]} && base rad_vqa ${G[3]} ) & a3=$!
  wait $a0 || fail path box; wait $a1 || fail path word; wait $a2 || fail slake/base; wait $a3 || fail rad/base
  [ $FAIL = 0 ]
}

judge_stage() {
  echo "=== $(date '+%F %T') judge + report"
  for ds in $DSS; do
    $VPY $M/scripts/eval_box.py judge --dataset maskq --out $RES/$ds --tp ${#G[@]} > $LOG/judge_$ds.log 2>&1 \
      || { tail -20 $LOG/judge_$ds.log; fail judge $ds; continue; }
    $PY $M/scripts/eval_box.py report --dataset maskq --maskq-dir $Q/$ds/box --out $RES/$ds > $RES/$ds/report.txt 2>&1 \
      || { cat $RES/$ds/report.txt; fail report $ds; continue; }
    cat $RES/$ds/report.txt
  done
  [ $FAIL = 0 ]
}

for st in "$@"; do
  ${st}_stage || { echo "=== $(date '+%F %T') STAGE $st FAILED"; exit 1; }
done
echo "=== $(date '+%F %T') maskq stages done: $*"
