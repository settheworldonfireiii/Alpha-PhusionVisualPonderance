# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/zzzx_oz_radgenome_det.sh on 2026-12-18
#!/bin/bash
# User order 11/12: RadGenome-ChestCT region test with PREDICTED boxes: test 6 with the box of the BEST detector of our
# other experiments (detector pilot choice, data/bestdet/choice.json), fine-tuned on RadGenome train region boxes; its
# box quality vs the reference boxes is reported (held-out 10% of train volumes + test), vs region_test6
# (reference box: alpha 74.0, base 42.2). RadGenome only (user: MedReg / MeCoVQA's box IS the question).
# User choices 11/12: detector data = 1 slice per train volume, pilot recipe (100 epochs, eff. batch 16, seed 0, no
# flip); position: user 11/12 ~21h "juste apres on determine le meilleur detecteur" -> right after zzzx_oy_bestdet_rerun
# (renamed from zzzy_zz_radgenome_det; first plan was end of the queue). Details: mask_protocol/scripts/rg_det.py docstring.
set -uo pipefail
M=/scratch.global/radke149/mask_protocol; S=$M/scripts; Q=$M/data/maskq; RES=$M/results/radgenome_pred; LOG=$M/logs
B=/scratch.global/radke149/seg_viz; SC=$B/scripts; E=$B/envs; D=$M/data/rg_det
PY=/scratch.global/radke149/envs/slake-clinfusion/bin/python; VPY=/scratch.global/radke149/envs/slake-vllm/bin/python
PYM=/scratch.global/radke149/envs/medsam3/bin/python
export HF_HOME=/scratch.global/radke149/fastdllm/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 TMPDIR=/scratch.global/radke149/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DETPILOT_W=$B/radgenome_det DETPILOT_P=$B/detpilot_radgenome DETPILOT_ITEMS=$D/items.jsonl RF_HOME=$B/detpilot_radgenome/weights
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
mkdir -p $RES $LOG/rg_det $TMPDIR $DETPILOT_P; cd $M
fail() { echo "=== $(date '+%F %T') radgenome_det FAILED: $*"; exit 1; }
# 1. data: detector dataset (1 slice / train volume, 10% volumes held out) + items (held-out, train questions, test)
[ -s $D/items.jsonl ] || $VPY -I $S/rg_det.py data || fail data
[ -e $DETPILOT_P/weights ] || ln -s $B/detpilot/weights $DETPILOT_P/weights
[ -s $DETPILOT_P/coco/val/_annotations.coco.json ] || (cd $SC && $E/segviz/bin/python detpilot_common.py coco) || fail coco
mkdir -p $DETPILOT_P/rfdetr_ds; for p in "train train" "valid val" "test val"; do set -- $p; [ -e $DETPILOT_P/rfdetr_ds/$1 ] || ln -s ../coco/$2 $DETPILOT_P/rfdetr_ds/$1; done
# 2. the bestdet detector, same command as zzzx_ox_det_pilot, on RadGenome data (DETPILOT_* env)
cd $SC
one() {  # gpu name train-cmd... ; detect = same command with train->detect
  local g=$1 n=$2; shift 2
  [ -s $DETPILOT_P/det_${n}.json ] && return 0
  CUDA_VISIBLE_DEVICES=$g "$@" > $LOG/rg_det/train_$n.log 2>&1 || { echo "detector $n: TRAIN failed"; tail -5 $LOG/rg_det/train_$n.log; return 1; }
  local d=("$@"); for i in "${!d[@]}"; do [ "${d[$i]}" = train ] && d[$i]=detect; done
  CUDA_VISIBLE_DEVICES=$g "${d[@]}" > $LOG/rg_det/detect_$n.log 2>&1 || { echo "detector $n: DETECT failed"; tail -5 $LOG/rg_det/detect_$n.log; return 1; }
  echo "=== $(date '+%F %T') $n done"
}
# User 11/12 ~20h30: NO detector comparison on RadGenome; the detector = the BEST one of our other experiments, i.e. the
# detector pilot's choice (mask_protocol/data/bestdet/choice.json, written by zzzx_oy_bestdet_rerun / bestdet.py select).
# Its RadGenome classes do not exist in SLAKE, so the same architecture/recipe is fine-tuned on the RadGenome region boxes.
BD=$M/data/bestdet/choice.json
[ -s $BD ] || fail "no bestdet choice ($BD): zzzx_ox_det_pilot / zzzx_oy_bestdet_rerun must have run"
best=$($VPY -c "import json;print(json.load(open('$BD'))['choice'])")
echo "=== $(date '+%F %T') detector = $best (bestdet choice)"
declare -A TR=(
  [yolo26_ft]="$E/segviz/bin/python detpilot_ultra.py train yolo26" [yoloe_ft]="$E/segviz/bin/python detpilot_ultra.py train yoloe"
  [rfdetr_l_ft]="$E/rfdetr/bin/python detpilot_rfdetr.py train" [deimv2_ft]="$E/detr/bin/python detpilot_detr.py train deimv2"
  [llmdet_ft]="$E/detov_mm/bin/python detpilot_ov.py train llmdet" [dinov3l_ft]="$E/detr/bin/python detpilot_detr.py train dinov3l")
[ -n "${TR[$best]:-}" ] || fail "bestdet choice $best has no RadGenome training command (medrov_ft is SLAKE-specific): ask the user"
one ${G[0]} $best ${TR[$best]} || fail "detector $best"
cd $M
# 3. its box quality vs the reference boxes (held-out val + test), then masks
$VPY -I $S/rg_det.py select | tee $RES/detectors.txt || fail select
[ -s $Q/radgenome_pred/box/questions_test.jsonl ] || CUDA_VISIBLE_DEVICES=${G[0]} $PYM -I $S/rg_det.py masks > $LOG/rg_det/masks.log 2>&1 || { tail -20 $LOG/rg_det/masks.log; fail masks; }
tail -2 $LOG/rg_det/masks.log
# 4. test 6 with predicted masks (train + test), base = ClinFusion alone (region_test6's base answers reused: same questions)
run=$M/runs/radgenome_pred_alpha
if [ ! -s $run/trainable.pt ]; then
  CUDA_VISIBLE_DEVICES=${G[0]} $PY $S/train_alpha.py --dataset maskq --maskq-dir $Q/radgenome_pred/box --out $run --alpha-feat vector \
    --bs 1 --accum 16 > $LOG/train_radgenome_pred.log 2>&1 || { tail -20 $LOG/train_radgenome_pred.log; fail train; }
fi
grep -a "questions,\|saved" $LOG/train_radgenome_pred.log
CUDA_VISIBLE_DEVICES=${G[0]} $PY $S/eval_box.py gen --dataset maskq --maskq-dir $Q/radgenome_pred/box --variant alpha --run $run \
  --name alpha --out $RES > $LOG/gen_radgenome_pred.log 2>&1 || { tail -20 $LOG/gen_radgenome_pred.log; fail gen; }
$VPY $S/eval_box.py judge --dataset maskq --out $RES --tp ${#G[@]} > $LOG/judge_radgenome_pred.log 2>&1 || { tail -20 $LOG/judge_radgenome_pred.log; fail judge; }
$VPY -I - <<'PY' | tee $RES/report.txt
import json, math
R = "/scratch.global/radke149/mask_protocol/results"
rj = lambda p: {x["id"]: x for x in map(json.loads, open(p))}
a = rj(f"{R}/radgenome_pred/alpha_medix_eval.jsonl"); g = rj(f"{R}/region/radgenome/alpha_medix_eval.jsonl"); b = rj(f"{R}/region/radgenome/base_medix_eval.jsonl")
q = {x["id"]: x for x in map(json.loads, open("/scratch.global/radke149/mask_protocol/data/maskq/radgenome_pred/box/questions_test.jsonl"))}
ch = json.load(open("/scratch.global/radke149/mask_protocol/data/rg_det/choice.json"))["choice"]
ids = [i for i in b if i in g]  # the 1,997 test questions
acc = lambda d, s: 100 * sum(bool(d[i]["score"]) for i in s) / max(1, len(s))
def mc(x, y, s):
    w = sum(bool(x[i]["score"]) and not y[i]["score"] for i in s); l = sum(bool(y[i]["score"]) and not x[i]["score"] for i in s)
    return w, l, (math.erfc(abs(w - l) / math.sqrt(2 * (w + l))) if w + l else 1.0)
found = [i for i in ids if i in a]; miss = [i for i in ids if i not in a]
print(f"RadGenome test 6, box producer = {ch} (best on held-out). Accuracy % (n), Qwen3-14B judge (MediX).")
print(f"  region found by {ch}: {len(found)} / {len(ids)} test questions (alpha with predicted box is generated only on those, as vindr_pred)")
print(f"  found subset      n {len(found):5d}   base {acc(b, found):5.1f}   alpha reference box {acc(g, found):5.1f}   alpha predicted box {acc(a, found):5.1f}")
print(f"  not-found subset  n {len(miss):5d}   base {acc(b, miss):5.1f}   alpha reference box {acc(g, miss):5.1f}   alpha predicted box: no region (not generated)")
for lab, x, y in [("pred vs base (found)", a, b), ("pred vs reference box (found)", a, g)]:
    w, l, p = mc(x, y, found); print(f"  {lab}: gained {w} lost {l} McNemar p={p:.3g}")
print("  judge failures (pred):", sum(a[i]["score"] is None for i in found))
PY
echo "=== $(date '+%F %T') radgenome_det done"
