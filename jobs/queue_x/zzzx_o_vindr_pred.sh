# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_o_vindr_pred.sh on 2026-12-18
#!/bin/bash
# User order 10/12: VinDr-CXR-VQA test 6 with PREDICTED boxes (in VinDr-CXR-VQA's protocol the box is a target, so no
# reference box is given): YOLO26x trained on VinDr train boxes vs UniBiomed (text -> mask -> box), the better one on a
# held-out 10% of the train images; box -> Medical-SAM3 untuned -> mask; test-6 training/eval; base = ClinFusion alone.
# After zzzx_n_region_test6, before zzzy_* and zzzz. Details: mask_protocol/scripts/vindr_pred.py docstring.
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; Q=$M/data/maskq; D=$M/data/vindr_pred; RES=$M/results/vindr_pred; LOG=$M/logs
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python
VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python
B=/scratch.global/radke149/seg_viz; PYS=$B/envs/segviz/bin/python; PYU=$B/envs/unibiomed/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
mkdir -p $D $RES; cd $M
fail() { echo "=== $(date '+%F %T') vindr_pred FAILED: $*"; exit 1; }
echo "=== $(date '+%F %T') box producers: YOLO26x on VinDr (GPU ${G[0]}) | UniBiomed (GPU ${G[1]})"
[ -s $D/yolo/vindr.yaml ] || $VPY -I $S/vindr_pred.py yolo_data || fail yolo_data
[ -s $D/uni_items.jsonl ] || $VPY -I $S/vindr_pred.py uni_items || fail uni_items
( [ -s $D/yolo/yolo26_vindr/weights/best.pt ] || CUDA_VISIBLE_DEVICES=${G[0]} $PYS -I $S/vindr_pred.py yolo_train > $LOG/vindr_pred_yolo_train.log 2>&1 || exit 1
  [ -s $D/yolo_dets.json ] || CUDA_VISIBLE_DEVICES=${G[0]} $PYS -I $S/vindr_pred.py yolo_pred > $LOG/vindr_pred_yolo_pred.log 2>&1 ) & p0=$!
( CUDA_VISIBLE_DEVICES=${G[1]} $PYU $B/scripts/run_unibiomed.py --items $D/uni_items.jsonl --out $D/unibiomed > $LOG/vindr_pred_unibiomed.log 2>&1 ) & p1=$!
wait $p0 || { tail -20 $LOG/vindr_pred_yolo_*.log; fail yolo; }
wait $p1 || { tail -20 $LOG/vindr_pred_unibiomed.log; fail unibiomed; }
$VPY -I $S/vindr_pred.py select | tee $RES/choice.txt || fail select
[ -s $Q/vindr_pred/box/questions_test.jsonl ] || CUDA_VISIBLE_DEVICES=${G[0]} $PYM -I $S/vindr_pred.py masks > $LOG/vindr_pred_masks.log 2>&1 || { tail -20 $LOG/vindr_pred_masks.log; fail masks; }
tail -2 $LOG/vindr_pred_masks.log
echo "=== $(date '+%F %T') train + generate"
run=$M/runs/vindr_pred_alpha
( if [ ! -s $run/trainable.pt ]; then
    CUDA_VISIBLE_DEVICES=${G[0]} $PY $S/train_alpha.py --dataset maskq --maskq-dir $Q/vindr_pred/box --out $run --alpha-feat vector \
      --bs 1 --accum 16 > $LOG/train_vindr_pred.log 2>&1 || exit 1
  fi
  CUDA_VISIBLE_DEVICES=${G[0]} $PY $S/eval_box.py gen --dataset maskq --maskq-dir $Q/vindr_pred/box --variant alpha --run $run \
    --name alpha --out $RES > $LOG/gen_vindr_pred_alpha.log 2>&1 ) & a=$!
( CUDA_VISIBLE_DEVICES=${G[1]} $PY $S/eval_box.py gen --dataset maskq --maskq-dir $Q/vindr_pred/box --variant base --name base \
    --out $RES > $LOG/gen_vindr_pred_base.log 2>&1 ) & b=$!
wait $a || { tail -20 $LOG/train_vindr_pred.log $LOG/gen_vindr_pred_alpha.log; fail "train/gen alpha"; }
wait $b || { tail -20 $LOG/gen_vindr_pred_base.log; fail "gen base"; }
$VPY $S/eval_box.py judge --dataset maskq --out $RES --tp ${#G[@]} > $LOG/judge_vindr_pred.log 2>&1 || { tail -20 $LOG/judge_vindr_pred.log; fail judge; }
$VPY -I - <<'PY' | tee $RES/report.txt
import json, math, collections
R = "/scratch.global/radke149/mask_protocol/results/vindr_pred"
def rj(p): return [json.loads(l) for l in open(p) if l.strip()]
qs = {q["medix_id"]: q for q in rj("/scratch.global/radke149/mask_protocol/data/maskq/vindr_pred/questions_test.jsonl")}
b = {r["id"]: r for r in rj(f"{R}/base_medix_eval.jsonl")}; a = {r["id"]: r for r in rj(f"{R}/alpha_medix_eval.jsonl")}
ids = [i for i in a if i in b]
print(f"VinDr-CXR-VQA, predicted boxes ({open(R + '/choice.txt').read().strip().splitlines()[-1]}). test {len(b)} Qs, {len(ids)} with a predicted mask.")
print(f"{'type':<10} {'n':>5} {'base':>6} {'alpha':>6} {'gain':>6} {'won':>4} {'lost':>4} {'p':>7}")
for t in ["all", "Where", "Which", "What", "How_many", "Is_there", "Yes_No"]:
    s = [i for i in ids if t == "all" or qs[i]["type"] == t]
    if not s: continue
    w = sum(bool(a[i]["score"]) and not b[i]["score"] for i in s); l = sum(bool(b[i]["score"]) and not a[i]["score"] for i in s)
    p = math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0
    ba = 100 * sum(bool(b[i]["score"]) for i in s) / len(s); aa = 100 * sum(bool(a[i]["score"]) for i in s) / len(s)
    print(f"{t:<10} {len(s):>5} {ba:6.1f} {aa:6.1f} {aa - ba:+6.1f} {w:>4} {l:>4} {p:7.3g}")
print("base = ClinFusion alone; alpha = stage trained and tested with predicted-box masks. McNemar p (normal approx.). Judge Qwen3-14B, MediX protocol.")
PY
echo "=== $(date '+%F %T') vindr_pred done"
