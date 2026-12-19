# copied from /scratch.global/radke149/opd_cf2medix/queue_x/done/z98a_maskq_select_masks.sh on 2026-12-18
#!/bin/bash
# User 08/12: "après ça [97], faire le test [comme le test 6, +11.9] sur les AUTRES questions SLAKE, par boîte PRÉDITE par le
# meilleur prédicteur de masques, ainsi que sur PathVQA et VQA-RAD, AVANT zz_nomask (poussé à la fin). Si nécessaire,
# déterminer le meilleur prédicteur de masque 1) si on a la boîte 2) si on a le mot; deux versions: 1) masque prédit par
# boîte par le meilleur prédicteur par boîte 2) masque prédit par mot par le meilleur prédicteur par mot. Les tests du
# meilleur prédicteur AVANT 1) et 2)."
# Part 1/2: select (GT-box masker test: Medical-SAM3, Medical-SAM3 FT, SAM ViT-H; YOLO-ft boxes on MSD; choice.json),
# then masks (questions, raw model outputs, box + word masks for SLAKE-other / VQA-RAD / PathVQA).
# Code: mask_protocol/scripts/maskq_*.py, maskq_pipeline.sh (smoke-tested on 1 GPU, job 9125617).
bash /scratch.global/radke149/mask_protocol/scripts/maskq_pipeline.sh select masks
