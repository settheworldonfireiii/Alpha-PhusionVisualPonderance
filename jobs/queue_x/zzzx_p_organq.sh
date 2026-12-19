# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_p_organq.sh on 2026-12-18
#!/bin/bash
# User order 10/12: organ-region chain on the test-6 questions (no reference box): (1) Qwen3-14B, text only, names the
# organ(s) the question's decision is about; (2) organ masks, z98 sources: box (YOLO26x-ft -> Medical-SAM3-ft) and word
# (BiomedParse); box = the detector pilot's BEST flip-free detector (zzzx_oy, bestdet.py), not the flip-trained
# YOLO26x-ft (user 10/12); (3) AlphaCLIP stage exactly as test 6. Crop chain: bounding box of the organ masks (+10%) -> crop;
# regimes CROP only (ClinFusion alone on the crop) and CROP + AlphaCLIP. Details: mask_protocol/scripts/organq.py.
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; B=/scratch.global/radke149/seg_viz; LOG=$M/logs/organq
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python; VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python; PYS=$B/envs/segviz/bin/python; PYB=$B/envs/biomedparse/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MASKQ_ROOT=$M/data/organq; Q=$MASKQ_ROOT; D=$Q/slake_dis; RES=$M/results/organq
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
mkdir -p $LOG $RES; cd $M
fail() { echo "=== $(date '+%F %T') organq FAILED: $*"; exit 1; }
echo "=== $(date '+%F %T') 1) organs (Qwen3-14B, text only)"
[ -s $D/organs_test.jsonl ] || CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/organq.py organs > $LOG/organs.log 2>&1 || { tail -20 $LOG/organs.log; fail organs; }
/usr/bin/grep -a "questions;" $LOG/organs.log
$VPY -I $S/organq.py prep | tee $LOG/prep.log || fail prep
echo "=== $(date '+%F %T') 2) organ masks"
for sp in train test; do
  ( [ -s $M/data/bestdet/choice.json ] || exit 1  # user 10/12: best flip-free pilot detector in the 'yolo_ft' slot
    CUDA_VISIBLE_DEVICES=${G[0]} $VPY -I $S/bestdet.py raw --items $D/items_$sp.jsonl --out $D/raw/yolo_ft/$sp >> $LOG/raw_yolo_ft.log 2>&1 ) & a=$!
  ( CUDA_VISIBLE_DEVICES=${G[1]} $PYB $B/scripts/run_biomedparse.py --items $D/items_$sp.jsonl --out $D/raw/biomedparse/$sp >> $LOG/raw_biomedparse.log 2>&1 ) & b=$!
  wait $a || { tail -20 $LOG/raw_yolo_ft.log; fail "yolo_ft $sp"; }; wait $b || { tail -20 $LOG/raw_biomedparse.log; fail "biomedparse $sp"; }
done
( CUDA_VISIBLE_DEVICES=${G[0]} $PYM -I $S/maskq_assemble.py --ds slake_dis --version box > $LOG/assemble_box.log 2>&1 ) & a=$!
( CUDA_VISIBLE_DEVICES=${G[1]} $PYM -I $S/maskq_assemble.py --ds slake_dis --version word > $LOG/assemble_word.log 2>&1 ) & b=$!
wait $a || { tail -20 $LOG/assemble_box.log; fail "assemble box"; }; wait $b || { tail -20 $LOG/assemble_word.log; fail "assemble word"; }
/usr/bin/grep -a "questions with" $LOG/assemble_*.log | tail -4
for v in box word; do $VPY -I $S/organq.py crop --version $v | tee -a $LOG/crop.log || fail "crop $v"; done
echo "=== $(date '+%F %T') 3) train + generate"
one() {  # name maskqdir gpu outdir genname
  local run=$M/runs/organq_$1
  if [ ! -s $run/trainable.pt ]; then
    CUDA_VISIBLE_DEVICES=$3 $PY $S/train_alpha.py --dataset maskq --maskq-dir $2 --out $run --alpha-feat vector --bs 1 --accum 16 \
      > $LOG/train_$1.log 2>&1 || { tail -20 $LOG/train_$1.log; return 1; }
  fi
  CUDA_VISIBLE_DEVICES=$3 $PY $S/eval_box.py gen --dataset maskq --maskq-dir $2 --variant alpha --run $run --name $5 --out $4 \
    > $LOG/gen_$1.log 2>&1 || { tail -20 $LOG/gen_$1.log; return 1; }
}
base() {  # name maskqdir gpu outdir
  CUDA_VISIBLE_DEVICES=$3 $PY $S/eval_box.py gen --dataset maskq --maskq-dir $2 --variant base --name base --out $4 \
    > $LOG/gen_base_$1.log 2>&1 || { tail -20 $LOG/gen_base_$1.log; return 1; }
}
( one box $D/box ${G[0]} $RES/slake_dis box && base full $D/box ${G[0]} $RES/slake_dis ) & p0=$!
( one word $D/word ${G[1]} $RES/slake_dis word ) & p1=$!
( one cropbox $Q/slake_dis_cropbox/crop ${G[2]} $RES/slake_dis_cropbox crop && base cropbox $Q/slake_dis_cropbox/crop ${G[2]} $RES/slake_dis_cropbox ) & p2=$!
( one cropword $Q/slake_dis_cropword/crop ${G[3]} $RES/slake_dis_cropword crop && base cropword $Q/slake_dis_cropword/crop ${G[3]} $RES/slake_dis_cropword ) & p3=$!
wait $p0 || fail "box/base"; wait $p1 || fail word; wait $p2 || fail cropbox; wait $p3 || fail cropword
echo "=== $(date '+%F %T') judge + report"
for d in slake_dis slake_dis_cropbox slake_dis_cropword; do
  $VPY $S/eval_box.py judge --dataset maskq --out $RES/$d --tp ${#G[@]} > $LOG/judge_$d.log 2>&1 || { tail -20 $LOG/judge_$d.log; fail "judge $d"; }
done
$VPY -I $S/organq.py report || fail report
echo "=== $(date '+%F %T') organq done"
