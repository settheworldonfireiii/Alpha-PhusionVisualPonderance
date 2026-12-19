# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/z98b_maskq_train_eval.sh on 2026-12-18
#!/bin/bash
# 09/12 22h40 (monitoring loop, "corrige les échecs"): RERUN of z98b. First run: maskq_rad_vqa_word training hit CUDA OOM on
# the A40 (peak 43.5 GiB of 44.4) at 21:50, so train_stage FAILED. Everything already done is skipped (trained runs keep
# trainable.pt, eval_box gen skips existing outputs). Only change: MASKQ_SKIP_OOM=1 -> train_alpha.py drops an accumulation
# window (16 questions) that runs out of memory instead of crashing; the count is printed in
# mask_protocol/logs/maskq/train_rad_vqa_word.log. Same settings otherwise (lr 1e-4, bs 1 x accum 16, 2 epochs).
# First-run log (snapshot taken 22h40, with the OOM traceback): logs/z98b_maskq_train_eval.run1_oom.log.
R=/scratch.global/radke149/opd_cf2medix; M=/scratch.global/radke149/mask_protocol
for f in choice.json {slake_other,rad_vqa,path_vqa}/{box,word}/questions_test.jsonl; do
  [ -s $M/data/maskq/$f ] || { echo "z98a output missing: $f; not started"; exit 1; }
done
W=$M/runs/maskq_rad_vqa_word
[ -s $W/trainable.pt ] || { [ -f $W/train_log.jsonl ] && mv $W/train_log.jsonl $W/train_log.run1_oom.jsonl; \
  [ -f $M/logs/maskq/train_rad_vqa_word.log ] && mv $M/logs/maskq/train_rad_vqa_word.log $M/logs/maskq/train_rad_vqa_word.run1_oom.log; }
export MASKQ_SKIP_OOM=1
bash $M/scripts/maskq_pipeline.sh train judge
rc=$?
/usr/bin/grep -a "OOM:" $M/logs/maskq/train_rad_vqa_word.log 2>/dev/null
exit $rc
