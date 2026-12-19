# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_rz_organq_fix.sh on 2026-12-18
#!/bin/bash
# RE-RUN 13/12 (user: "regle l'echec et fixe ... re-essaie"): first run invalid, organ parser dropped malformed JSON
# (2/233 test questions kept). Parser fixed (organq.py parse, backup .bak_pre_parsefix), organs re-parsed from the stored
# Qwen3-14B answers (130/233 test, 529/1038 train), invalid outputs moved to mask_protocol/_invalid_organq_13dec.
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
# 15/12 OOM fix (user: "repare les echecs et replace-les"). Memory handling only: same model, data, hyper-parameters.
#  training: CF_CHUNK_ATTN=1 (sliced cross-attention, stage recomputed in backward) + CF_ANSWER_LOGITS=1 (logits at answer
#  positions only), as region_test6 run 3 (11/12). Generation: unchanged, EVALBOX_OOM_RETRY=1 retries a batch that does not
#  fit one question at a time. Whatever still runs out of memory is re-run ALONE on 2 GPUs (CF_SHARD=1). No question is
#  dropped: an output holding an empty out-of-memory answer is deleted and counts as a failure.
TRENV="CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1"
export EVALBOX_OOM_RETRY=1
no_oom() {  # gen-file: fails (and deletes the file) if any answer is an out-of-memory placeholder
  grep -q '"oom": true' "$1" || return 0
  echo "out-of-memory answers in $1: deleted"; rm -f "$1"; return 1
}
R=/scratch.global/radke149/opd_cf2medix; QX=$R/queue_x; NAME=zzzx_rz_organq_fix
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %e | tr T ' ')
if [ $(( $(date -d "$JOB_END" +%s) - $(date +%s) )) -lt 10800 ]; then
  cp $QX/done/$NAME.sh $QX/; touch $QX/EXIT; sbatch --dependency=afterany:$SLURM_JOB_ID $R/jobs/runner_x.sbatch
  echo "organq: less than 3 h left: re-queued"; exit 0
fi
echo "=== $(date '+%F %T') 1) organs (Qwen3-14B, text only)"
[ -s $D/organs_test.jsonl ] || fail "organs file missing (re-parsed 13/12)"; $VPY -I $S/organq.py reparse | tee $LOG/organs.log || fail reparse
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
    env $TRENV ${SHARD:+CF_SHARD=1} CUDA_VISIBLE_DEVICES=$3 $PY $S/train_alpha.py --dataset maskq --maskq-dir $2 --out $run --alpha-feat vector --bs 1 --accum 16 \
      > $LOG/train_$1.log 2>&1 || { tail -20 $LOG/train_$1.log; return 1; }
  fi
  env ${SHARD:+CF_SHARD=1 CF_CHUNK_ATTN=1} CUDA_VISIBLE_DEVICES=$3 $PY $S/eval_box.py gen --dataset maskq --maskq-dir $2 --variant alpha --run $run --name $5 --out $4 \
    > $LOG/gen_$1.log 2>&1 || { tail -20 $LOG/gen_$1.log; return 1; }
  no_oom $4/$5_medix_gen.jsonl
}
base() {  # name maskqdir gpu outdir
  env ${SHARD:+CF_SHARD=1 CF_CHUNK_ATTN=1} CUDA_VISIBLE_DEVICES=$3 $PY $S/eval_box.py gen --dataset maskq --maskq-dir $2 --variant base --name base --out $4 \
    > $LOG/gen_base_$1.log 2>&1 || { tail -20 $LOG/gen_base_$1.log; return 1; }
  no_oom $4/base_medix_gen.jsonl
}
c_box() { one box $D/box $1 $RES/slake_dis box && base full $D/box $1 $RES/slake_dis; }
c_word() { one word $D/word $1 $RES/slake_dis word; }
c_cropbox() { one cropbox $Q/slake_dis_cropbox/crop $1 $RES/slake_dis_cropbox crop && base cropbox $Q/slake_dis_cropbox/crop $1 $RES/slake_dis_cropbox; }
c_cropword() { one cropword $Q/slake_dis_cropword/crop $1 $RES/slake_dis_cropword crop && base cropword $Q/slake_dis_cropword/crop $1 $RES/slake_dis_cropword; }
C=(c_box c_word c_cropbox c_cropword); P=(); BAD=()
for i in 0 1 2 3; do ${C[$i]} ${G[$i]} & P+=($!); done
for i in 0 1 2 3; do wait ${P[$i]} || BAD+=(${C[$i]}); done
for c in "${BAD[@]}"; do echo "retry on 2 GPUs: $c"; SHARD=1 $c ${G[0]},${G[1]} || fail "$c (also on 2 GPUs)"; done
echo "=== $(date '+%F %T') judge + report"
for d in slake_dis slake_dis_cropbox slake_dis_cropword; do
  $VPY $S/eval_box.py judge --dataset maskq --out $RES/$d --tp ${#G[@]} > $LOG/judge_$d.log 2>&1 || { tail -20 $LOG/judge_$d.log; fail "judge $d"; }
done
$VPY -I $S/organq.py report || fail report
echo "=== $(date '+%F %T') organq done"
