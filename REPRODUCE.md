# Reproducing every result where the region stage (or a control) beats ClinFusion-8B alone

State of 2026-12-18. Everything below was traced from the job scripts, `runs/*/args.json`, `runs/*/train_log.jsonl`,
`logs/` and `results/` of this repository and from the external folders it depends on. Every number in the tables was
recomputed from the judged answer files (`results/**/*_medix_eval.jsonl`) with `tools/compare_eval.py` (section 6).
Where the files do not say how something was done, the text says `UNKNOWN: ...` instead of guessing.

Project in one paragraph: a trainable **region stage** (one more CaSL cross-attention stage, 808.6 M trainable
parameters, `scripts/dam_stage.py` + `scripts/alpha_stage.py`) feeds region features into a **frozen ClinFusion-8B**
(Qwen3-VL-8B based medical VLM). Region chain: a box (ground truth, or predicted by a fine-tuned DEIMv2-X / YOLO26x) is
given to **Medical-SAM3** as its only prompt (whole image + box coordinates, no crop, no text); the mask becomes the alpha
channel of **AlphaCLIP ViT-L/14@336** (frozen), which gives one 768-d vector per region; the stage injects that vector at
the image tokens the mask covers. Scoring: **Qwen3-14B judge** (MediX-R1 protocol) served by vLLM. "ClinFusion alone"
(Seul, base) = ClinFusion-8B with no region, same questions, same generation path, same judge.

Contents
1. [Summary table](#1-summary-table)
2. [Glossary](#2-glossary)
3. [Setup](#3-setup): variables, path remapping, hardware, code and commits, environments, weights, credentials, job runner, judge
4. [Shared preparation](#4-shared-preparation) P1-P10
5. Experiments: [E1](#e1-slake-test-6-alphaclip-stage-and-test-7-dam-stage) [E2](#e2-test-6-with-ground-truth-masks-at-test-time-82-ctmri-questions)
   [E3](#e3-test-6-x-ray-questions-with-retrained-x-ray-detectors) [E4](#e4-organ-chain-organq-on-test-6-questions)
   [E5](#e5-grid-59a2-lora--trained-alphaclip--stage-and-the-nodam-lora-control) [E6](#e6-grid-97-stage-only)
   [E7](#e7-97-bis-with-yolo-flip-boxes) [E8](#e8-97-bis-with-deimv2-boxes) [E9](#e9-deimv2-cascade-and-its-lora-control)
   [E10](#e10-z98-vqa-rad-deimv2-box-and-pathvqa-biomedparse-word) [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls)
   [E12](#e12-vindr-cxr-vqa) [E13](#e13-region-datasets-mecovqa-region-medreginstruct-region2text-radgenome)
   [E14](#e14-radgenome-with-deimv2-predicted-boxes)
6. [Verifying the numbers](#6-verifying-the-numbers)
7. [UNKNOWN items](#7-unknown-items)
8. [Inconsistencies and caveats](#8-inconsistencies-and-caveats)
9. [Files of this guide, and what must be committed](#9-files-of-this-guide-and-what-must-be-committed)

---

## 1. Summary table

Accuracy in %. W/L = questions the run gets right and ClinFusion alone gets wrong / the reverse. Two-sided McNemar p in
two variants, both recomputed from the eval files: **p χ²** = chi-square without continuity correction
(= `erfc(|W-L|/sqrt(2(W+L)))`, the variant of `results/TABLEAU_GLOBAL.md` and of most report scripts, "normal approx.");
**p exact** = exact binomial test (the variant of `results/slake_xray_det/report.txt`, and of the 17/12 recalculations).
"Best seed" follows the project rule (13/12): report the best seed per configuration, list the others.
Rows marked **CONTROL** have no region at all (LoRA on ClinFusion).

| # | Experiment (variant, run) | Test set (n) | ClinFusion alone | With stage | W/L | p χ² | p exact | Seed (others) | Source file | Section |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | SLAKE test 6: AlphaCLIP vector stage, GT disease box -> Medical-SAM3 (`runs/alpha_vector`) | SLAKE disease-box Qs, all modalities (233) | 70.8 | **77.7** | 32/16 | 0.021 | 0.029 | s0 (single run) | results/slake_box/report.txt | [E1](#e1-slake-test-6-alphaclip-stage-and-test-7-dam-stage) |
| S2 | SLAKE test 7: same with DAM-3B region encoder (`runs/dam_full`) | same (233) | 70.8 | 75.5 | 25/14 | 0.078 | 0.108 | s0 | results/slake_box/report.txt | [E1](#e1-slake-test-6-alphaclip-stage-and-test-7-dam-stage) |
| S3 | Test-6 stage S1, **ground-truth masks** at test | test-6 CT/MRI Qs (82) | 67.1 | 79.3 | 15/5 | 0.025 | 0.041 | s0 (S1 weights) | results/slake_box_gtmask/report.txt | [E2](#e2-test-6-with-ground-truth-masks-at-test-time-82-ctmri-questions) |
| S4 | Same 82 Qs, Medical-SAM3 masks regenerated (control of S3) | (82) | 67.1 | 79.3 | 15/5 | 0.025 | 0.041 | s0 | results/slake_box_gtmask/report.txt | [E2](#e2-test-6-with-ground-truth-masks-at-test-time-82-ctmri-questions) |
| S5 | Test 6 X-ray, YOLO26x-VinDr fine-tuned on SLAKE X-ray boxes, stage retrained | test-6 X-ray Qs (151) | 72.8 | 76.8 | 7/1 | 0.034 | 0.070 | s1 (s0-s5: 74.8 76.8 74.2 75.5 63.6 75.5) | results/slake_xray_det/report.txt | [E3](#e3-test-6-x-ray-questions-with-retrained-x-ray-detectors) |
| S6 | Test 6 X-ray, DEIMv2-X fine-tuned, stage retrained | (151) | 72.8 | 76.2 | 6/1 | 0.059 | 0.125 | s4 (s0-s5: 72.8 74.2 74.8 74.8 76.2 74.2) | results/slake_xray_det/report.txt | [E3](#e3-test-6-x-ray-questions-with-retrained-x-ray-detectors) |
| S7 | Test 6 X-ray, DEIMv2-X fine-tuned, test-6 weights as is | (151) | 72.8 | 74.8 | 5/2 | 0.257 | 0.453 | S1 weights | results/slake_xray_det/report.txt | [E3](#e3-test-6-x-ray-questions-with-retrained-x-ray-detectors) |
| S8 | Organ chain: Qwen3-14B names organs -> DEIMv2 box -> Medical-SAM3-ft -> stage | test-6 Qs with an organ (130) | 76.9 | 80.0 | 14/10 | 0.414 | 0.541 | s0 | results/organq/report.txt | [E4](#e4-organ-chain-organq-on-test-6-questions) |
| S9 | Organ chain, BiomedParse word masks -> stage | (130) | 76.9 | 78.5 | 13/11 | 0.683 | 0.839 | s0 | results/organq/report.txt | [E4](#e4-organ-chain-organq-on-test-6-questions) |
| S10 | Grid 59a2 B1: LoRA + trained AlphaCLIP + stage, GT masks, all regions (`alpha_gt_all`, test gt) | SLAKE CT/MRI test (700) | 89.4 | 89.7 | 29/27 | 0.789 | 0.894 | s0 | results/slake/report.txt | [E5](#e5-grid-59a2-lora--trained-alphaclip--stage-and-the-nodam-lora-control) |
| S11 | Grid 59a2 B4: same, GT box -> Medical-SAM3-ft masks, named regions (`alpha_pred_named`, test pred) | (700) | 89.4 | 90.0 | 26/22 | 0.564 | 0.665 | s0 | results/slake/report.txt | [E5](#e5-grid-59a2-lora--trained-alphaclip--stage-and-the-nodam-lora-control) |
| S12 | **CONTROL** nodam: LoRA r64 on ClinFusion, no region (`runs/nodam`) | (700) | 89.4 | 91.1 | 28/16 | 0.070 | 0.096 | s0 | results/slake/report.txt | [E5](#e5-grid-59a2-lora--trained-alphaclip--stage-and-the-nodam-lora-control) |
| S13 | Grid 97 B12: stage only, mix masks, named regions (`stage_mix_named`, test mix) | (700) | 89.4 | 90.3 | 24/18 | 0.355 | 0.441 | s0 | results/slake_stageonly/report.txt | [E6](#e6-grid-97-stage-only) |
| S14 | 97 bis YOLO-flip C2: v1, gt, named (`m97b_v1_gt_named_s0`) | kept CT/MRI Qs (113) | 79.6 | 84.1 | 11/6 | 0.225 | 0.332 | s0 (84.1 62.8 82.3) | results/m97b/report.txt | [E7](#e7-97-bis-with-yolo-flip-boxes) |
| S15 | 97 bis YOLO-flip C6: v1, mix, named (`m97b_v1_mix_named_s2`) | (113) | 79.6 | 81.4 | 8/6 | 0.593 | 0.791 | s2 (76.1 77.0 81.4) | results/m97b/report.txt | [E7](#e7-97-bis-with-yolo-flip-boxes) |
| S16 | 97 bis YOLO-flip C12: v2, mix, named (`m97b_v2_mix_named_s0`) | (102) | 78.4 | 79.4 | 7/6 | 0.782 | 1.000 | s0 (79.4 68.6 73.5) | results/m97b/report.txt | [E7](#e7-97-bis-with-yolo-flip-boxes) |
| S17 | 97 bis DEIMv2 D-C2: v1, gt, named (`bestdet/m97b_v1_gt_named_s0`) | (125) | 78.4 | 83.2 | 13/7 | 0.180 | 0.263 | s0 (83.2 77.6 78.4) | results/m97b_bestdet/report.txt | [E8](#e8-97-bis-with-deimv2-boxes) |
| S18 | 97 bis DEIMv2 D-C4: v1, pred, named (`..._v1_pred_named_s2`) | (125) | 78.4 | 80.8 | 11/8 | 0.491 | 0.648 | s2 (79.2 75.2 80.8) | results/m97b_bestdet/report.txt | [E8](#e8-97-bis-with-deimv2-boxes) |
| S19 | 97 bis DEIMv2 D-C8: v2, gt, named (`..._v2_gt_named_s1`) | (118) | 77.1 | 78.8 | 9/7 | 0.617 | 0.804 | s1 (77.1 78.8 76.3) | results/m97b_bestdet/report.txt | [E8](#e8-97-bis-with-deimv2-boxes) |
| S20 | 97 bis DEIMv2 D-C10: v2, pred, named (`..._v2_pred_named_s2`) | (118) | 77.1 | 78.0 | 8/7 | 0.796 | 1.000 | s2 (77.1 75.4 78.0) | results/m97b_bestdet/report.txt | [E8](#e8-97-bis-with-deimv2-boxes) |
| S21 | 97 bis DEIMv2 D-C12: v2, mix, named (`..._v2_mix_named_s0`) | (118) | 77.1 | 78.0 | 11/10 | 0.827 | 1.000 | s0 (78.0 65.3 77.1) | results/m97b_bestdet/report.txt | [E8](#e8-97-bis-with-deimv2-boxes) |
| S22 | DEIMv2 cascade, config llm_t40_organ (`runs/cascade/casc_llm_t40_organ_s0`) | SLAKE CT/MRI test (700; 191 routed) | 89.4 | 90.1 | 15/10 | 0.317 | 0.424 | s0 (90.1 88.3 88.6 89.6 88.0 89.3) | results/cascade/report.txt | [E9](#e9-deimv2-cascade-and-its-lora-control) |
| S23 | **CONTROL** LoRA r296, cascade target, trained on the routed Qs, routed eval | (700) | 89.4 | 90.0 | 19/15 | 0.493 | 0.608 | s0 | results/lora_control/report.txt | [E9](#e9-deimv2-cascade-and-its-lora-control) |
| S24 | z98 VQA-RAD, DEIMv2 box -> Medical-SAM3-ft (`runs/bestdet/maskq_rad_vqa_box`) | VQA-RAD term Qs with a mask (239) | 72.8 | 73.2 | 14/13 | 0.847 | 1.000 | s0 | results/maskq_bestdet/report.txt | [E10](#e10-z98-vqa-rad-deimv2-box-and-pathvqa-biomedparse-word) |
| S25 | z98 PathVQA, BiomedParse word masks (`runs/maskq_path_vqa_word`) | PathVQA term Qs with a mask (1,867) | 80.2 | 80.6 | 92/86 | 0.653 | 0.708 | s0 | results/maskq/path_vqa/report.txt | [E10](#e10-z98-vqa-rad-deimv2-box-and-pathvqa-biomedparse-word) |
| S26 | Transfer VQA-RAD: cascade stage llm_t40_organ s0, source a, fine-tuned (`ft_a_llm_t40_organ_s0_s2`) | all VQA-RAD test Qs (451; 243 routed) | 71.0 | 72.5 | 19/12 | 0.209 | 0.281 | ft s2 (3-seed mean 70.7) | results/transfer/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S27 | Same run, z98 question set | (243) | 71.6 | 74.5 | 19/12 | 0.209 | 0.281 | ft s2 | results/transfer/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S28 | Transfer PathVQA: cascade stage rules_t50_organ s0, source a, fine-tuned (`ft_a_rules_t50_organ_s0_s1`) | all PathVQA test Qs (6,719; 1,867 routed) | 65.7 | 66.1 | 88/58 | 0.013 | 0.016 | ft s1 (3-seed mean 65.3) | results/transfer/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S29 | Same run, z98 question set | (1,867) | 80.0 | 81.6 | 88/58 | 0.013 | 0.016 | ft s1 | results/transfer/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S30 | **CONTROL** LoRA r64 on all VQA-RAD train Qs, answers all Qs | (451) | 71.0 | 72.7 | 24/16 | 0.206 | 0.268 | s2 | results/lora_control/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S31 | **CONTROL** LoRA r64 on all PathVQA train Qs, answers all Qs | (6,719) | 65.7 | 67.6 | 371/239 | 9.1e-8 | 1.0e-7 | s1 | results/lora_control/report.txt | [E11](#e11-transfer-of-cascade-stages-to-vqa-rad-and-pathvqa-and-lora-controls) |
| S32 | VinDr-CXR-VQA, radiologist box -> Medical-SAM3 (`runs/vindr_alpha_vector`) | 300 test images (1,211) | 27.7 | 51.9 | 368/74 | 2.0e-44 | 5.9e-48 | s0 | results/vindr_box/report.txt | [E12](#e12-vindr-cxr-vqa) |
| S33 | VinDr-CXR-VQA, YOLO26x-VinDr box -> Medical-SAM3, train and test (`runs/vindr_pred_alpha`) | Qs with a predicted region (694) | 25.2 | 45.2 | 187/48 | 1.2e-19 | 1.5e-20 | s0 | results/vindr_pred/report.txt | [E12](#e12-vindr-cxr-vqa) |
| S34 | MeCoVQA-Region (`runs/region_mecovqa_region`) | all test Qs (2,637) | 7.1 | 55.5 | 1323/47 | 2.0e-260 | <1e-300 | s0 | results/region/report.txt | [E13](#e13-region-datasets-mecovqa-region-medreginstruct-region2text-radgenome) |
| S35 | MedRegInstruct region2text (`runs/region_medreg_r2t`) | 2,000 random test Qs | 5.0 | 36.1 | 653/31 | 5.0e-125 | 1.2e-152 | s0 | results/region/report.txt | [E13](#e13-region-datasets-mecovqa-region-medreginstruct-region2text-radgenome) |
| S36 | RadGenome-ChestCT, reference region box (`runs/region_radgenome`) | validation split Qs (1,997) | 42.2 | 74.0 | 671/36 | 4.8e-126 | 1.3e-152 | s0 | results/region/report.txt | [E13](#e13-region-datasets-mecovqa-region-medreginstruct-region2text-radgenome) |
| S37 | RadGenome-ChestCT, DEIMv2-X fine-tuned box (`runs/radgenome_pred_alpha`) | Qs whose region was found (1,996) | 42.2 | 73.9 | 665/32 | 4.9e-127 | 5.7e-155 | s0 | results/radgenome_pred/report.txt | [E14](#e14-radgenome-with-deimv2-predicted-boxes) |

Other results above ClinFusion alone (non-best seeds, other test-mask sources, kept weights, other LoRA controls) are
listed in the "Other results above ClinFusion alone" line of each section. Results never above ClinFusion alone
(test 5, z98 SLAKE-other, all-question cascade, any-box cascade, cap follow-up, medsig) are out of scope; the MedSigLIP
job (`zzzx_u_medsiglip`) has no scores yet and is excluded.

---

## 2. Glossary

- **Seul / base / ClinFusion alone**: ClinFusion-8B without any region, on exactly the same questions, generated through
  the same HuggingFace path (greedy, at most 2,048 new tokens, MediX-R1 prompt = raw question, image first, no system
  prompt; test images = the JPEG MediX-R1 sends), judged identically. File name `base_medix_eval.jsonl` (or
  `base_full_medix_eval.jsonl` in the transfer test).
- **Stage / region stage / CaSL stage**: `AlphaStage` (`scripts/alpha_stage.py`, layout of `DamStage` in
  `scripts/dam_stage.py`): pre-projector Linear(768 -> ViT hidden) + local 3x3 cross-attention (each Qwen image token
  queries the region vectors of its neighbourhood) + 3 deepstack cross-attentions + FFNs + a learned null key; outputs
  zero-initialised, so at step 0 the model is exactly ClinFusion. 808.6 M trainable parameters. ClinFusion and AlphaCLIP
  stay frozen unless stated (grid 59a2 trains a LoRA and AlphaCLIP too).
- **Test 6**: SLAKE English questions, all modalities, that get >= 1 disease box (`scripts/disease_sel.py`: the question
  names the disease, or contains a generic disease word -> every disease box of the image). Masks: Medical-SAM3
  untuned `checkpoint_2D.pt`, the box as only prompt, confidence 0.1, best instance. Train 1,038 questions, test 233
  (CT 17, MRI 65, X-ray 151). Stage trained 2 epochs = 130 optimizer steps, batch 1 x accumulation 16, lr 1e-4.
  **Test 7**: the same with the DAM-3B vision tower as region encoder (mode `full`). **Test 5** (2-image overlay) never
  produced a score.
- **Grid 59a2**: SLAKE CT/MRI only (3,496 train / 700 test questions, X-ray excluded); ClinFusion + LoRA (r 64, alpha 128,
  q k v o gate up down) + AlphaCLIP **trained** (lr 1e-5) + stage; factors train-mask source x regions; 2 epochs = 437 steps.
  **Grid 97**: same data and masks, **stage only** (`--no-lora --freeze-alpha`). **nodam**: the LoRA alone, no region.
- **97 bis (m97b)**: 97's questions with test 6's recipe (stage only, 1 x 16, 130 steps), structures = the 6 CT/MRI
  diseases + liver, masks by untuned Medical-SAM3 from a box; questions with no predicted region are excluded (train and
  test, all three sources). **v1**: predicted regions from YOLO -> SAM3, plus BiomedParse (lung cancer, brain edema, and
  named diseases YOLO missed) and UniBiomed (liver); **v2**: YOLO -> SAM3 only. "YOLO-flip" = YOLO26x fine-tuned with
  ultralytics' default horizontal flip (`fliplr 0.5`); the DEIMv2 re-run replaces YOLO by DEIMv2-X fine-tuned without flip.
- **gt / pred / mix masks**: in 59a2 / 97: gt = SLAKE label map; pred = Medical-SAM3 **fine-tuned** on SLAKE train,
  prompted with the GT box; mix = per-image coin (seed 0 in training, 1 at test) between gt and pred. In 97 bis: gt = GT
  box -> untuned SAM3; pred = predicted (see v1/v2); mix as above. Test masks = training source unless stated.
- **named / all regions**: regions = only the structures the question names / all structures of the image.
- **z98 (maskq)**: test-6 replica with **predicted** masks on SLAKE questions without a disease box ("SLAKE-other"),
  VQA-RAD and PathVQA. Region = the lexicon terms the question names. **box** version: detector box (YOLO-flip, or DEIMv2
  in `maskq_bestdet`) -> Medical-SAM3 **fine-tuned**; fallback: BiomedParse mask -> bounding box -> SAM3-ft. **word**
  version: BiomedParse mask straight from the term.
- **Cascade**: on the 700 SLAKE CT/MRI test questions, the question decides which DEIMv2 boxes (-> SAM3 untuned) the
  stage gets; a box is kept if its own confidence >= threshold; no kept region -> ClinFusion alone answers. Config =
  parser (`rules` keyword regexes | `llm` Qwen3-14B text-only) x threshold (t25, t40, t50, t75 = 0.25 ... 0.75) x
  no-disease variant (`organ`: boxes of the organs named | `all`: every box). One stage per config, 6 seeds.
  **routed** = questions that got >= 1 region. **Kept weights** = test-6 stage and `m97b_v2_pred_all_s1` tested as is.
- **Transfer**: the 6 best cascade stages on VQA-RAD / PathVQA; **source a** = z98 DEIMv2 box masks (SAM3-ft),
  **source b** = the cascade rule as is; no-ft vs ft = fine-tuned 130 steps from the cascade stage, 3 seeds; question sets
  "z98 set" (questions with a source-a mask) and "all" (unrouted questions answered by ClinFusion alone).
- **organq**: organ chain on the test-6 questions without any reference box (Qwen3-14B names the organ(s), masks of
  those organs, stage as test 6).
- **CONTROL**: LoRA on ClinFusion with no region (nodam, `lora_control`).

---

## 3. Setup

### 3.1 Variables

The guide uses these shell variables. They point to the locations used on the cluster.

```bash
export S=/scratch.global/radke149                      # project scratch root on MSI
export ROOT=$S/mask_protocol                            # this repository
export SC=$S/slake_compare                              # slake_compare.py, ClinFusion/ and MediX-R1/ clones, MediX test items
export CF_ROOT=$SC/ClinFusion                           # ClinFusion code (git clone)
export CF_MODEL=$CF_ROOT/cache/models/ClinFusion-8B     # ClinFusion-8B weights (HF Alibaba-DAMO-Academy/ClinFusion-8B)
export MEDIX_ROOT=$SC/MediX-R1                          # MediX-R1 code (judge prompt, dataset loaders)
export HF_HOME=$S/fastdllm/hf_cache                     # HF cache: Medical-SAM3, DAM-3B, Qwen3-14B, BiomedParse, UniBiomed, datasets
export SAM3_DIR=$S/rad3d/repos/Medical-SAM3             # Medical-SAM3 code (pip -e installed in envs/medsam3)
export SAM3_CK0=$HF_HOME/hub/models--ChongCong--Medical-SAM3/snapshots/6ea30a225c29e685f00d526cf064303041567181/checkpoint_2D.pt
export SAM3_FT=$ROOT/runs/medsam3_slake2d_box/checkpoints/checkpoint.pt   # produced in P5
export ALPHA_REPO=$S/rad3d/repos/AlphaCLIP
export ALPHA_CKPT=$S/rad3d/ckpt/alphaclip/clip_l14_336_grit_20m_4xe.pth
export DAM_REPO=$S/rad3d/repos/describe-anything
export SEGVIZ=$S/seg_viz                                # detector / text-segmenter scripts (copies in jobs/seg_viz), repos, envs, detector runs
export OPD=$S/opd_cf2medix                              # queue runner, VQA-RAD/PathVQA train prompts, prep_tasks.py
export DATA=$S/data                                     # vindr_cxr/, region_ds/
export ENVS=$S/envs
export PY=$ENVS/slake-clinfusion/bin/python             # ClinFusion training and generation
export VPY=$ENVS/slake-vllm/bin/python                  # vLLM judge, LLM parsers, data prep, reports
export SPY=$ENVS/medsam3/bin/python                     # Medical-SAM3 masks and fine-tuning, SLAKE prep
export KPY=$ENVS/kaggle_cli/bin/python                  # Kaggle CLI, VinDr DICOM -> PNG
export PYS=$SEGVIZ/envs/segviz/bin/python               # ultralytics YOLO26x, COCO export, MedROV
export PYD=$SEGVIZ/envs/detr/bin/python                 # DEIMv2-X
export PYB=$SEGVIZ/envs/biomedparse/bin/python          # BiomedParse v1
export PYU=$SEGVIZ/envs/unibiomed/bin/python            # UniBiomed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=0
```

### 3.2 Remapping the cluster paths

The Python code and the job scripts **hardcode** absolute paths under `/scratch.global/radke149/` (in this repo: e.g.
`scripts/dam_stage.py` `DAM_REPO, DAM_SNAP, P, MEDIX_ITEMS`; `scripts/alpha_stage.py` `ALPHA_REPO, ALPHA_CKPT`;
`scripts/train_dam_lora.py` / `eval_dam.py` `W`; `scripts/eval_box.py` `REF`; `scripts/prep_slake.py` `ROOT, HF`;
`configs/medsam3_slake2d_box.yaml` `paths:`; 46 files under `scripts/` and `configs/`, 97 including `jobs/`).
The variables above only document where things are.
The top-level folders the code refers to are: `mask_protocol, envs, seg_viz, fastdllm/hf_cache, opd_cf2medix, rad3d,
data, slake_compare, tmp, dataset_search_20261130`. Two ways to run elsewhere:

```bash
# Option A: recreate the same absolute layout (symlinks are fine), then use the commands as written.
# Option B: rewrite the prefix in a copy of the code (this repo + the copied external scripts):
NEW=/your/prefix
grep -rl /scratch.global/radke149 scripts configs jobs tools | xargs sed -i "s#/scratch.global/radke149#$NEW#g"
# then put the external copies back where the code imports them from:
cp jobs/slake_compare/slake_compare.py $NEW/slake_compare/        # imported by train_dam_lora.py and eval_dam.py
cp jobs/opd_cf2medix/prep_tasks.py   $NEW/opd_cf2medix/scripts/
mkdir -p $NEW/seg_viz/scripts $NEW/seg_viz/stubs && cp jobs/seg_viz/*.py $NEW/seg_viz/scripts/ && cp -r jobs/seg_viz/stubs/mpi4py $NEW/seg_viz/stubs/
```

Every file in `jobs/` starts with one provenance line `# copied from <original path> on 2026-12-18`. Shell and Python
files run unchanged. **For `.sbatch` files, delete that first line before `sbatch`** (sbatch requires `#!` on line 1).

### 3.3 Hardware

MSI Slurm, partition `interactive-gpu` (group account as in the runner script): 1 node, 4 GPUs, 24 CPUs, 128 GB RAM, 24 h
(`jobs/runner/runner_x.sbatch`). The partition holds NVIDIA **A40 48 GB** and **L40S 48 GB** nodes; the runner logs
(`$OPD/logs/runner_x_<jobid>.out`) show which one each job got:

| GPU | Runner job | Jobs (dates 2026-12) |
|---|---|---|
| 4x A40 | 8656785 | 58_mask_tests (03/12, tests 6 and 7) |
| 4x A40 | 8793144 | 59a1 Medical-SAM3 fine-tune (04-05/12), 59a2, 59a3 (05/12), 99_slake_det (YOLO-flip, 05/12) |
| 4x A40 | 8860803 | 97_alpha_stage_only (06/12) |
| 4x A40 | 9161641 | z98a, z98b (09-10/12) |
| 4x A40 | 9330431, 9425712 | zzz_vindr_test6, zzzx_m97b (10/12), zzzx_n_region_test6 run 3 (11/12), zzzx_o_vindr_pred (11-12/12) |
| 4x **L40S** | 9542381 | zzzx_ox_det_pilot (DEIMv2), zzzx_oy_bestdet_rerun (z98 DEIMv2, 97 bis DEIMv2), zzzx_oz_radgenome_det, zzzx_q_cascade, first step of zzzx_r_transfer (cascade_allq) (13-14/12) |
| 4x A40 | 9914465, 10173079 | zzzx_t_xray_det (15/12), zzzx_r_transfer fine-tuning and generation (15-17/12), zzzx_rz_organq_fix, zzzx_s_lora_control (17/12) |

`scripts/slake_gtmask_run.sh` (E2) ran outside the runner; its GPU type is UNKNOWN. Peak memory of one stage training
is 33-42 GiB (logged as `peak_gib` in `runs/*/train_log.jsonl`); one 48 GB GPU per training, 4 GPUs for the judge (vLLM
tensor parallel 4).

### 3.4 Code and commits

This repository: last commit `6cc7ea7` (test 6 only). **The guide needs the working tree of 2026-12-18**: six tracked
scripts are modified (`scripts/alpha_stage.py dam_stage.py eval_box.py eval_dam.py train_alpha.py train_dam_lora.py`;
reading the diff, the changes add options used by the later experiments: datasets `vindr`/`maskq`, `--no-lora`,
`--freeze-alpha`, `--init`, `SLAKE_QDIR`, `SLAKE_GTDIR`, `EVALBOX_*`, `EVALDAM_ROWS`, `CF_*` memory opt-ins, MedSigLIP
hooks; their defaults keep the earlier code paths; this was not re-tested by re-running) and most scripts are untracked
(list in section 9).

External code (clone at these commits):

| Repo | Local path | Commit | Notes |
|---|---|---|---|
| github.com/alibaba-damo-academy/ClinFusion | $CF_ROOT | 2db9d000f52479b42be75c952c1bac17d4868d07 | ClinFusion loader (`custom_model/medevalkit_adapter_qwen3_vl.py`, used through `slake_compare.clin_model`); `git lfs pull --include eval/Evaluation/datasets/general_eval_data_with_tags_v1.jsonl` (needed by `slake_compare.py prep`) |
| github.com/mbzuai-oryx/MediX-R1 | $MEDIX_ROOT | 8bf6a152a340f541df022e5d656da607a3e338b0 | judge prompt `eval/utils.py:evaluate` (temperature 0, majority vote), dataset loaders `eval/tasks.yaml` |
| github.com/AIM-Research-Lab/Medical-SAM3 | $SAM3_DIR | b610242cf814016191403986f2f58483b4d707fc | installed `pip install -e` in envs/medsam3; **plus `sam3/eval/` copied from an upstream facebookresearch/sam3 copy** (`$S/rad3d/repos/_sam3_upstream`, sam3 0.1.0 with the SAM 3.1 release notes; commit UNKNOWN), needed by the fine-tune config's evaluators; config symlinks `sam3/train/configs/medsam3_slake2d_box.yaml -> $ROOT/configs/medsam3_slake2d_box.yaml` |
| github.com/SunzeY/AlphaCLIP | $ALPHA_REPO | ef9262bc539728bf8ef2dfe9c402ae12bbfcd9ff | only `alpha_clip/model.py` is imported |
| github.com/NVlabs/describe-anything | $DAM_REPO | 153ad3d33c29324e9197f565547c6bc8500da02d | test 7 only (DAM vision tower) |
| github.com/Intellindust-AI-Lab/DEIMv2 | $SEGVIZ/repos/DEIMv2 | bb2376066a688acf22d3b267aec7bf36a9174cf7 | config `configs/deimv2/deimv2_dinov3_x_coco.yml` |
| github.com/microsoft/BiomedParse | $SEGVIZ/repos/BiomedParse_v1 | db5c10782dab2377db4f68bbc03f71c54572e51b | v1 code; untracked `configs/config.yaml` present (content not used by `run_biomedparse.py`, which loads `configs/biomedparse_inference.yaml`); `stubs/mpi4py` replaces mpi4py |
| github.com/XYPB/UniBiomed | $SEGVIZ/repos/UniBiomed | b1c87d35d21d71a82e2270400ec85a0bc5d79682 | the model is loaded from HF with remote code |
| outside-repo scripts | `$SC/slake_compare.py`, `$OPD/scripts/prep_tasks.py`, `$SEGVIZ/scripts/*.py` | not under git | copies in `jobs/slake_compare/`, `jobs/opd_cf2medix/`, `jobs/seg_viz/` |

### 3.5 Environments

Exports (`pip freeze`, taken 2026-12-18) are in `env/`. The last package install in each environment predates the
first experiment that used it (checked on the `*.dist-info` dates), so the exports reflect the experiment-time state.

| Env (path) | Export | Python | torch / CUDA | Key packages | Used for |
|---|---|---|---|---|---|
| $ENVS/slake-clinfusion (conda) | env/slake-clinfusion.txt | 3.11.18 | 2.8.0+cu128 / 12.8 | transformers 4.57.0, flash_attn 2.8.3 (cu128 torch2.8 wheel), peft 0.17.1, bitsandbytes 0.48.2, accelerate 1.16.0 | all stage / LoRA training and generation (`train_alpha.py`, `train_dam_lora.py`, `eval_box.py gen`, `eval_dam.py gen`) |
| $ENVS/slake-vllm (conda) | env/slake-vllm.txt | 3.12.16 | 2.14.0+cu130 / 13.0 | vllm 0.34.0, transformers 5.22.2 | judge (`... judge`), Qwen3-14B parsers (`cascade.py llm`, `organq.py organs`), data prep, reports, `bestdet.py` driver |
| $ENVS/medsam3 (conda) | env/medsam3.txt | 3.12.16 | 2.15.0+cu132 / 13.2 | sam3 (-e Medical-SAM3 @ b610242), pycocotools 2.0.11 | Medical-SAM3 masks and fine-tune, `prep_slake.py`, `maskq_assemble.py` |
| $ENVS/kaggle_cli (venv) | env/kaggle_cli.txt | 3.12.2 | - | kaggle 2.2.5, pydicom 3.0.2 | VinDr download, `vindr_data.py prep` |
| $SEGVIZ/envs/segviz (venv) | env/segviz.txt | 3.12.2 | 2.6.0+cu124 / 12.4 | ultralytics 8.4.227, segment_anything | YOLO26x training/inference, `detpilot_common.py`, MedROV |
| $SEGVIZ/envs/detr (conda) | env/detr.txt | 3.11.18 | 2.5.1+cu124 / 12.4 | transformers 4.57.6 | DEIMv2-X training/detection |
| $SEGVIZ/envs/biomedparse (conda) | env/biomedparse.txt | 3.9.19 | 2.4.1+cu124 / 12.4 | detectron2 (MaureenZOU fork @ 42121d7), transformers 4.34.0 | BiomedParse |
| $SEGVIZ/envs/unibiomed (venv) | env/unibiomed.txt | 3.12.2 | 2.4.1+cu124 / 12.4 | transformers 4.42.3 | UniBiomed |
| $SEGVIZ/envs/rfdetr, detov_mm | env/rfdetr.txt, env/detov_mm.txt | 3.12.2 / 3.10.22 | | | only the other detectors of the detector pilot (selection, P7) |

Some freeze lines are local wheels (`@ file:///...`, e.g. torch in `detr`, flash_attn, peft and bitsandbytes in
`slake-clinfusion`); install the same version from the public index or the vendor wheel.

### 3.6 Model weights

| Model | Exact file / id as used | Where the code loads it | Public? |
|---|---|---|---|
| ClinFusion-8B | HF `Alibaba-DAMO-Academy/ClinFusion-8B` @ 884c6ad8c3a970080640daca72deb2d216482aa5, downloaded to `$CF_MODEL` with `huggingface-cli download --local-dir` (ClinFusion README); also needs `facebook/dinov2-large` @ 47b73ee..., `laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup` and `Qwen/Qwen3-VL-8B-Instruct` @ 0c351dd... under `$CF_ROOT/cache/models/` | `train_dam_lora.load_clinfusion()` -> `slake_compare.clin_model()` -> ClinFusion's `CustomWrapper` | yes (Apache-2.0 model card, released on HF) |
| Medical-SAM3 | HF `ChongCong/Medical-SAM3` snapshot 6ea30a225c29e685f00d526cf064303041567181, file `checkpoint_2D.pt` | `$SAM3_CK0` | downloaded with `hf download` (`$S/rad3d/logs/download_models.log`); gating UNKNOWN |
| Medical-SAM3 fine-tuned | `runs/medsam3_slake2d_box/checkpoints/checkpoint.pt` (10 GB), produced in P5 | `$SAM3_FT`, `maskq_assemble.py CKPT_FT` | produced here |
| AlphaCLIP ViT-L/14@336 (GRIT-20M, 4 epochs) | `clip_l14_336_grit_20m_4xe.pth` (1,218,076,917 bytes) | `$ALPHA_CKPT` | yes: AlphaCLIP model zoo; file name = the OpenXLab link `download.openxlab.org.cn/models/SunzeY/AlphaCLIP/weight/clip_l14_336_grit_20m_4xe.pth` (Google Drive id 1dUq1deeLcou26RuxZbBG57m2ALPWev6-); UNKNOWN which link was used |
| DAM-3B | HF `nvidia/DAM-3B` snapshot 0797bedd98d645cd021379a4661ee233da279bba | `dam_stage.DAM_SNAP` | downloaded with `hf download` |
| Qwen3-14B (judge, parsers) | HF `Qwen/Qwen3-14B` snapshot 40c069824f4251a91eefaf281ebe4c544efd3e18 | resolved by vLLM from `$HF_HOME` | yes |
| DEIMv2-X COCO (init) | HF `Intellindust/DEIMv2_DINOv3_X_COCO` @ b1d81486dce5686b2afcd38a231d086d142c996d, `model.safetensors` converted to `$SEGVIZ/detpilot/weights/deimv2_x_coco.pth` by `detpilot_detr.py prep` | `detpilot_detr.INIT` | yes |
| YOLO26x (init) | `$SEGVIZ/yolo26x.pt` (118,667,365 bytes), fetched by ultralytics 8.4.227 on `YOLO("yolo26x.pt")` | `slake_det.py`, `vindr_pred.py` | yes (ultralytics release asset; exact URL UNKNOWN) |
| BiomedParse v1 | HF `microsoft/BiomedParse` snapshot e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2 (`hf_hub:microsoft/BiomedParse`) | `run_biomedparse.py` | gated (licence acceptance on HF, per the script docstring) |
| UniBiomed | HF `Luffy503/UniBiomed` snapshot 5ec17d5524d8c60ee9d351595a9fddae014c2f0d | `run_unibiomed.py` | downloaded from HF |

### 3.7 Credentials

No credential is stored in this repo or in `jobs/`. Gated HF downloads use the token of the HF account in `$HF_HOME`
(`hf auth login`, or `export HF_TOKEN=...` in your shell; never write it into a script). Kaggle (VinDr DICOMs): the
token is passed only through the environment variable `KAGGLE_API_TOKEN`, with `KAGGLE_CONFIG_DIR` pointing to an empty
directory, and is never written to disk:

```bash
export KAGGLE_CONFIG_DIR=$(mktemp -d)    # empty: no kaggle.json is read or written
read -rs KAGGLE_API_TOKEN && export KAGGLE_API_TOKEN
```

### 3.8 How the jobs were run

`jobs/runner/runner_x.sbatch` holds 4 GPUs and runs every `*.sh` dropped into `$OPD/queue_x/` in name order
(`bash <script> > $OPD/logs/<name>.log`), moving it to `queue_x/done/`. The job scripts in `jobs/queue_x/` can be run
directly with `bash` on a 4-GPU node (`CUDA_VISIBLE_DEVICES=0,1,2,3`). Scripts with a re-queue guard (`zzzx_m97b`,
`zzzx_q_cascade`, `zzzx_r_transfer`, `zzzx_s_lora_control`, `zzzx_t_xray_det`, `zzzx_rz_organq_fix`,
`m97b_bestdet.sh`) read `SLURM_JOB_ID` and copy themselves back into `$OPD/queue_x/`: run them inside a Slurm job, or
set the runner paths to a queue of your own. Never point them at a live queue you do not own. All steps are
idempotent (finished outputs are skipped).

### 3.9 Judge and reports (common to all experiments)

`eval_box.py judge` / `eval_dam.py judge` (env slake-vllm) call `slake_compare.judge`, which starts

```bash
$VPY -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-14B --port 8005 --tensor-parallel-size 4 \
     --max-model-len 16384 --max-num-seqs 256 --gpu-memory-utilization 0.9 --trust-remote-code
```

(log: `<out>/vllm_server.log`; vLLM 0.34.0 in every log), then scores every `*_medix_gen.jsonl` in `<out>` that has no
`*_medix_eval.jsonl` yet with MediX-R1's `evaluate()` (judge prompt with `/no_think`, temperature 0, text after
`</think>`; 3 tries, then `score: null` = wrong), 32 threads. Reports: `eval_box.py report`, `eval_dam.py report`,
`m97b_report.py`, `cascade.py report`, `transfer.py report`, `lora_control.py report`, `slake_xray_det.py report`,
`organq.py report`, or inline Python at the end of a job script (copied in `jobs/queue_x/`).

---

## 4. Shared preparation

### P1. SLAKE data

Sources: HF dataset `BoKelvin/SLAKE`. `train.json` / `test.json` in `$S/dataset_search_20261130/dl/slake_hf/` are
byte-identical to the HF snapshot a9083ce6c34ac3ffb17671a605962924d8a8f9e9; `imgs.zip` (212,343,373 bytes) is the
repo's `imgs.zip` (same size as the copy MediX-R1's loader fetched from
`https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/imgs.zip`); `mask.txt` (class codes) comes from the same
HF distribution (UNKNOWN: download command not recorded).

```bash
mkdir -p $S/dataset_search_20261130/dl/slake_hf $ROOT/data/slake && cd $S/dataset_search_20261130/dl/slake_hf
for f in train.json test.json mask.txt; do wget https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/$f; done
cd $ROOT/data/slake && wget https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/imgs.zip && unzip -q imgs.zip   # -> imgs/xmlab*/{source.jpg,mask.png,detection.json,question.json}
cd $ROOT && $SPY scripts/prep_slake.py
# -> data/slake_proc/{coco_train,coco_test}.json, gt/<img>.png (CT/MRI label maps), questions_{train,test}.jsonl, categories.json
```

`scripts/disease_sel.py` (imported, no output file) gives the test-6 selection: `python scripts/disease_sel.py` prints
the counts (train 1,038 / test 233 questions with >= 1 disease box).

### P2. MediX-protocol SLAKE test items (and the ClinFusion vLLM reference row)

The test generation uses MediX-R1's own SLAKE loader and the JPEG it sends; `eval_box.py` / `eval_dam.py` read
`$SC/slake_results/medix_items.jsonl` (1,061 English test questions, `medix_imgs/<id>.jpg`).

```bash
cd $SC   # contains slake_compare.py (copy: jobs/slake_compare/slake_compare.py), ClinFusion/, MediX-R1/
$VPY slake_compare.py prep --clin-root ClinFusion --medix-root MediX-R1 --out slake_results
```

`eval_box.py report` (E1) also prints a reference row `ref_vllm_clinfusion` from
`$SC/slake_results/clinfusion_medix_eval.jsonl` and fails if that file is missing. It is the earlier ClinFusion SLAKE run
through vLLM (70.0 on the 233 test-6 questions; not used for any comparison). To produce it:

```bash
$VPY slake_compare.py repack --clin-root ClinFusion --medix-root MediX-R1 --out slake_results
$PY  slake_compare.py embed  --clin-root ClinFusion --medix-root MediX-R1 --out slake_results
$VPY slake_compare.py gen --model clinfusion --protocol medix --clin-root ClinFusion --medix-root MediX-R1 --out slake_results --tp 4
$VPY slake_compare.py judge --protocol medix --clin-root ClinFusion --medix-root MediX-R1 --out slake_results --tp 4
```

### P3. VQA-RAD and PathVQA items and training questions

HF datasets `flaviagiammarino/vqa-rad` (snapshot bcf91e7...) and `flaviagiammarino/path-vqa` (snapshot 1685832...),
through MediX-R1's `tasks.yaml`. `prep_tasks.py` (copy: `jobs/opd_cf2medix/prep_tasks.py`) writes the MediX test items
(`$SC/medix_<task>/medix_items.jsonl` + JPEGs: VQA-RAD 451 questions, PathVQA 6,719) and the training prompt files.

```bash
cd $OPD
$VPY -u scripts/prep_tasks.py rad_vqa path_vqa          # test items (+ capped train files, unused here); was run inside jobs/queue_x/20_tasks_base.sh
# training files actually used (z98, transfer, LoRA control):
KEEP_TEST_IMAGES=1 PREP_SUFFIX=_all $VPY -u scripts/prep_tasks.py rad_vqa      # -> data/train_prompts_rad_vqa_all.jsonl (1,793 rows)
PREP_CAP=0 PREP_SUFFIX=_full $VPY -u scripts/prep_tasks.py path_vqa            # -> data/train_prompts_path_vqa_full.jsonl (19,654 rows)
```

UNKNOWN: the exact command lines of the last two calls were not saved; the environment variables above are inferred
from `prep_tasks.py` and from `$OPD/logs/prep_rad_all.log` ("rad_vqa train rows 1793 image in test 1059 (kept)") and
`prep_path_full.log` ("path_vqa train prompts written 19654"). Note: 1,059 of the 1,793 VQA-RAD training questions use
an image that is also a test image (kept on purpose, user decision of 01/12).

### P4. Untuned Medical-SAM3 box masks for test 6

Done inside E1: `$SPY -I scripts/predict_box_sam3.py --ckpt $SAM3_CK0 --out data/slake_proc/boxmask_orig` (every train
and test image with a disease box; one mask per box, box prompt only, threshold 0.1, best instance).

### P5. Medical-SAM3 fine-tuned on SLAKE train (needed by E4, E5, E6, E10, E11)

Job: `jobs/queue_x/59a1_medsam3_slake.sh` (4x A40, 04/12 23:03 -> 05/12 02:22). Config `configs/medsam3_slake2d_box.yaml`
(in this repo): init `checkpoint_2D.pt`; COCO data `data/slake_proc/coco_{train,test}.json` (P1); every query = one GT box
(`RandomizeInputBbox` std 0.1 max 20 px, then `TextQueryToVisual` probability 1, no text query); resolution 1008;
batch 1 per GPU, 4 GPUs; 20 epochs (82 iterations each); lr transformer 8e-5, vision backbone 2.5e-5, language backbone
5e-6, weight decay 0.1, warmup 20.

```bash
ln -sfn $ROOT/configs/medsam3_slake2d_box.yaml $SAM3_DIR/sam3/train/configs/medsam3_slake2d_box.yaml
cd $SAM3_DIR && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $SPY sam3/train/train.py -c configs/medsam3_slake2d_box --use-cluster 0 --num-gpus 4 > $ROOT/logs/sam3_train_full.log 2>&1
# 3 h 14 min; writes runs/medsam3_slake2d_box/checkpoints/checkpoint.pt after epoch 19, then crashes in the trainer's
# final validation (KeyError in an RLE resize). The job counts the run as finished when the log has
# "Train Epoch: [19][80/82]" and checkpoint.pt exists (the Dice is measured by our own script below).
cd $ROOT && CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/predict_box_all.py --ckpt $SAM3_FT --out data/slake_proc/predbox_ft --splits test train
# expected: test dice_mean_over_gt_structures 0.8748 (166 structures), log $OPD/logs/59a1_medsam3_slake.log
```

### P6. YOLO26x fine-tuned on SLAKE CT/MRI boxes, with horizontal flip ("YOLO-flip"; needed by E7)

Job: `jobs/queue_x/99_slake_det.sh` (A40). Code `jobs/seg_viz/slake_det.py`.

```bash
cd $SEGVIZ && $PYS scripts/slake_det.py prep    # slake_det/yolo_data (SLAKE train CT/MRI images, 10% held out, seed 0), slake.yaml (39 classes), data/slakedet_items.jsonl
CUDA_VISIBLE_DEVICES=0 $PYS scripts/slake_det.py train
# = YOLO("yolo26x.pt").train(data=slake_det/slake.yaml, epochs=100, imgsz=640, batch=16, seed=0) with ultralytics defaults
#   (fliplr 0.5, mosaic 1.0, close_mosaic 10, lr0 0.01, AMP); 0.247 h; weights slake_det/yolo26_slake/weights/best.pt
```

Boxes are produced by `jobs/seg_viz/run_yolo_ft.py` (best box per mapped class, confidence >= 0.25).

### P7. DEIMv2-X fine-tuned on SLAKE CT/MRI boxes, no flip (the "best detector"; needed by E4, E8-E11)

Job: `jobs/queue_x/zzzx_ox_det_pilot.sh` (detector pilot, 4x L40S, 13/12). Recipe (`jobs/seg_viz/detpilot_detr.py`):
init DEIMv2-X COCO, `configs/deimv2/deimv2_dinov3_x_coco.yml` minus `RandomHorizontalFlip`, 39 classes, 100 epochs
(flat 50, no-aug 8, aug policy [4,50,92], mixup [4,50], stop 92), warmup 18 iterations, batch 16 on 1 GPU, AMP, seed 0;
val = the 32 held-out train images; checkpoint = best val AP50:95 (`best_stg2.pth`, else `best_stg1.pth`).

```bash
cd $SEGVIZ/scripts && $PYS detpilot_common.py coco                 # COCO export of slake_det/yolo_data -> detpilot/coco/{train,val}
export RF_HOME=$SEGVIZ/detpilot/weights TMPDIR=$S/tmp
CUDA_VISIBLE_DEVICES=0 $PYD detpilot_detr.py train deimv2          # 35 min on 1 L40S; best epoch 92, val AP 0.658
CUDA_VISIBLE_DEVICES=0 $PYD detpilot_detr.py detect deimv2         # -> detpilot/det_deimv2_ft.json (conf >= 0.05)
$PYS detpilot_common.py report                                     # -> $SEGVIZ/results/detpilot_report.txt (200 SLAKE test boxes)
cd $ROOT && $VPY -I scripts/bestdet.py select                      # -> data/bestdet/choice.json {"choice": "deimv2_ft", ...}
```

The pilot also trained YOLO26x (flip-free), YOLOE-26X, RF-DETR-L, DINOv3 ViT-L + DEIMv2 head and LLMDet (same job), and
MedROV-ft (`jobs/queue_x/zzzx_ow_medrov_ft.sh`); `bestdet.py select` takes the highest mean IoU: DEIMv2 0.625 = RF-DETR-L
0.625, tie -> the first listed, `deimv2_ft`. To reproduce only the numbers, train DEIMv2 alone and write
`data/bestdet/choice.json` with `"choice": "deimv2_ft"`. Afterwards `bestdet.py raw --items X --out DIR` runs DEIMv2 on any
item list (best box per mapped class, confidence >= 0.25) in `run_yolo_ft.py`'s format.

### P8. z98 data and mask choice (needed by E10, E11)

Job: `jobs/queue_x/z98a_maskq_select_masks.sh` = `bash scripts/maskq_pipeline.sh select masks`.
`select` measures box-prompted maskers on GT boxes (Medical-SAM3, Medical-SAM3-ft, SAM ViT-H) and box/word producers on
MSD brain/liver/lung + SLAKE (needs `jobs/seg_viz/gt_dl.sbatch`, `gt_prep.py`, `gt_eval.py`, `run_*.py` outputs of the
seg_viz jobs) and writes `data/maskq/choice.json`. The choice used: `box_masker = medsam3_ft`,
`box_rank = [yolo_ft, biomedparse, unibiomed, medsam3, medrov, medclipsam2]`, `word_model = biomedparse`,
`slake_box_first = yolo_ft`. You can write this file by hand instead of running `select`. `masks` runs
`maskq_prep.py` (questions naming a lexicon term of `jobs/seg_viz/prompts.py`; VQA-RAD train = `train_prompts_rad_vqa_all`,
PathVQA train = `train_prompts_path_vqa_full`, tests = P3 items), the raw producers (YOLO-flip, BiomedParse) and
`maskq_assemble.py --version box|word`.

### P9. VinDr-CXR-VQA (needed by E3, E12)

Sources: HF dataset `Dangindev/VinDR-CXR-VQA` file `data_v1.json` (4,394 images, 17,597 questions; one radiologist box
per question = VinBigData box); Kaggle competition `vinbigdata-chest-xray-abnormalities-detection` (`train.csv`,
`train/<image_id>.dicom`). Download scripts copied in `jobs/data_download/` (`dl_one.sh` per file, `full_retry.sh` full
archive after a 429 rate limit); token as in 3.7.

```bash
mkdir -p $DATA/vindr_cxr && cd $DATA/vindr_cxr
# UNKNOWN: the command that fetched data_v1.json and wrote vqa_ids.txt (the 4,394 image ids), and the command that
# extracted those DICOMs from the full archive into train/, were not saved. Equivalent commands (not the originals):
#   $ENVS/slake-vllm/bin/hf download Dangindev/VinDR-CXR-VQA data_v1.json --repo-type dataset --local-dir .
#   python3 -c "import json; print('\n'.join(sorted({r['image_id'] for r in json.load(open('data_v1.json'))})))" > vqa_ids.txt
bash $ROOT/jobs/data_download/full_retry.sh        # full competition zip (152 GB) into full/
#   unzip -j full/vinbigdata-chest-xray-abnormalities-detection.zip $(sed 's#.*#train/&.dicom#' vqa_ids.txt) -d train/
cd $ROOT && $KPY scripts/vindr_data.py prep       # PNG longest side 1024, 300 test images (seed 0), answers without <loc>
```

### P10. Region datasets (needed by E13, E14)

Download script `jobs/data_download/dl2.sh <name>` (= `dl.sh` + size check `hf_verify.py`; HF CLI of slake-vllm):
`mecovqa` = Google Drive file `1zIZJ5OBmV3OPc41H_Iaz9mdEh7wHmHqv` via `gdown` -> `MeCoVQA_gdrive.zip` (+ HF
`jdh-algo/MeCoVQA-G-Plus`, unused here); `samed2d` = HF `OpenGVLab/SA-Med2D-20M` (split `raw/SA-Med2D-16M.zip`);
`medreginstruct` = HF `Luxuriant16/MedRegInstruct`; `radgenome` = HF `RadGenome/RadGenome-ChestCT`. UNKNOWN: whether
these HF repos are gated.

```bash
for n in mecovqa samed2d medreginstruct radgenome; do bash $ROOT/jobs/data_download/dl2.sh $n > $DATA/region_ds/logs/$n.log 2>&1; done
cd $ROOT && $VPY -I scripts/region_prep.py lists         # samples (train 1,038 per dataset, seed 0; test MeCoVQA 2,637, MedReg 2,000, RadGenome 2,000) + extraction lists
sbatch scripts/region_extract.sbatch                     # 7za extraction of the needed SA-Med2D images/masks (fallback zip -s 0)
sbatch scripts/region_extract_rg.sbatch                  # RadGenome region masks of the sampled volumes
$VPY -I scripts/region_prep.py build                     # boxes (MedReg: <box> in the question; MeCoVQA: GT mask bbox; RadGenome: slice + region-mask bbox)
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/region_prep.py sam3   # untuned Medical-SAM3 box masks -> data/maskq/<ds>/gtbox/
```

---

## E1. SLAKE test 6 (AlphaCLIP stage) and test 7 (DAM stage)

Job `jobs/queue_x/58_mask_tests.sh` (4x A40, 03/12 20:18 -> 21:24). Needs P1, P2.

```bash
cd $ROOT; RES=results/slake_box
CUDA_VISIBLE_DEVICES=2 $SPY -I scripts/predict_box_sam3.py --ckpt $SAM3_CK0 --out data/slake_proc/boxmask_orig   # P4
CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_box.py gen --variant base --out $RES                                       # ClinFusion alone
# test 6: stage only; args.json = encoder alpha, alpha_feat vector, boxmask_dir data/slake_proc/boxmask_orig, lora false,
# epochs 2, bs 1, accum 16, lr_stage 1e-4, warmup 0.03 (then cosine), seed 0; AdamW8bit (bitsandbytes) betas (0.9, 0.999),
# wd 0, grad clip 1.0, bf16 autocast, LM gradient checkpointing
CUDA_VISIBLE_DEVICES=2 $PY scripts/train_alpha.py --out runs/alpha_vector --alpha-feat vector --bs 1 --accum 16
#   -> 1,038 questions, 130 optimizer steps, 2,354 s on 1 A40, peak 37.5 GiB, trainable 808.6 M
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_box.py gen --variant alpha --run runs/alpha_vector --out $RES
# test 7: DAM-3B vision tower (mode full, frozen) as region encoder; same recipe
CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --encoder dam --dam-mode full --out runs/dam_full --bs 1 --accum 16
#   -> 1,038 questions, 130 steps, 2,469 s, trainable 810.2 M
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --variant dam --run runs/dam_full --out $RES
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_box.py judge --out $RES --tp 4
$VPY -I scripts/eval_box.py report --out $RES | tee $RES/report.txt      # needs P2's clinfusion_medix_eval.jsonl
```

Expected (`results/slake_box/report.txt`): `base 70.8(233)`, `alpha_vector 77.7(233)` (closed 92.1, open 68.8; CT 100.0,
MRI 72.3, X-ray 77.5), `dam_full 75.5(233)`. Generation batch 8 (default `--bs 8`).

## E2. Test 6 with ground-truth masks at test time (82 CT/MRI questions)

No training: the test-6 stage `runs/alpha_vector` is reused. Needs E1.

```bash
cd $ROOT
$PY scripts/slake_gtmask.py             # -> data/slake_proc/boxmask_gt/<img>.npz (label-map pixels of the box's disease, inside the box); prints SAM3-vs-GT Dice 0.751
bash scripts/slake_gtmask_run.sh 0      # GPU 0: gen with EVALBOX_BOXMASK_DIR=data/slake_proc/boxmask_gt (name alpha_vector_gtmask) and the
                                        # SAM3-mask control (alpha_vector_sam3), both with EVALBOX_MODALITIES=CT,MRI; judge --tp 1
bash scripts/_gtmask_feat.sh            # optional: AlphaCLIP vector cosine GT vs SAM3 (0.9968)
```

Expected: 82 questions, base 67.1, stage + GT masks 79.3, stage + SAM3 masks (regenerated) 79.3, 0/82 answers differ
(`results/slake_box_gtmask/report.txt`). UNKNOWN: the script that printed this report was not saved (inline); recompute
with section 6 (the base row is `results/slake_box/base_medix_eval.jsonl` on the 82 ids).
Other results above ClinFusion alone: the original test-6 answers on the same 82 questions: 78.0 (14/5).

## E3. Test 6 X-ray questions with retrained X-ray detectors

Job `jobs/queue_x/zzzx_t_xray_det.sh` (4x A40, 15/12). Needs E1, P9's YOLO26x-VinDr weights (E12, `vindr_pred.py
yolo_train`), P7's recipe. Code `scripts/slake_xray_det.py`.

```bash
cd $ROOT; export DETPILOT_W=$SEGVIZ/slake_xray_det DETPILOT_P=$SEGVIZ/detpilot_xray DETPILOT_ITEMS=$ROOT/data/slake_xray_det/items.jsonl
python3 scripts/slake_xray_det.py data       # 122 SLAKE train X-ray images (8 classes), 10% held out (seed 0)
ln -s $SEGVIZ/detpilot/weights $DETPILOT_P/weights; (cd $SEGVIZ/scripts && $PYS detpilot_common.py coco)
CUDA_VISIBLE_DEVICES=0 $PYS scripts/slake_xray_det.py yolo_train   # YOLO(VinDr best.pt).train(epochs 100, imgsz 640, batch 16, seed 0, fliplr 0.0); 0.133 h
CUDA_VISIBLE_DEVICES=0 $PYS scripts/slake_xray_det.py yolo_detect
(cd $SEGVIZ/scripts && CUDA_VISIBLE_DEVICES=1 $PYD detpilot_detr.py train deimv2 && CUDA_VISIBLE_DEVICES=1 $PYD detpilot_detr.py detect deimv2)   # 17 min
python3 scripts/slake_xray_det.py select     # threshold on the 12 held-out images: YOLO 0.15, DEIMv2 0.50 (results/slake_xray_det/detectors.txt)
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/slake_xray_det.py sam3 --ckpt $SAM3_CK0
$VPY scripts/slake_xray_det.py assemble      # test-6 rule with predicted boxes; data/slake_xray_det/<det>/ (maskq format)
for det in yolovindr_ft deimv2_ft; do for k in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --out runs/slake_xray_det/${det}_s$k --encoder alpha --alpha-feat vector \
    --dataset maskq --maskq-dir data/slake_xray_det/$det --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $k
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --variant alpha --dataset maskq --maskq-dir data/slake_xray_det/$det \
    --run runs/slake_xray_det/${det}_s$k --name ${det}_s$k --out results/slake_xray_det
done
  EVALBOX_ANY_RUN=1 EVALBOX_BOXMASK_DIR=data/slake_xray_det/$det/masks CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --variant alpha \
    --dataset maskq --maskq-dir data/slake_xray_det/$det --run runs/alpha_vector --name ${det}_t6w --out results/slake_xray_det
done
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_box.py judge --dataset maskq --out results/slake_xray_det --tp 4
python3 scripts/slake_xray_det.py report     # -> results/slake_xray_det/report.txt (exact McNemar)
```

Headline: YOLO26x-VinDr s1 76.8 (594 training questions, 130 steps, 2,706 s on 1 A40; 80/151 test questions routed),
DEIMv2-X s4 76.2 (377 training questions, 2,715 s; 47/151 routed), DEIMv2-X + test-6 weights 74.8; ClinFusion alone 72.8.
Other results above ClinFusion alone: YOLO s0 74.8, s2 74.2, s3 75.5, s5 75.5; DEIMv2 s1 74.2, s2 74.8, s3 74.8,
s5 74.2; test-6 GT boxes on the 151 X-ray questions 77.5 (18/11).

## E4. Organ chain (organq) on test-6 questions

First run `jobs/queue_x/zzzx_p_organq.sh` (13/12) stored the Qwen3-14B answers; its parser was wrong, outputs moved to
`_invalid_organq_13dec/`. Valid run: `jobs/queue_x/zzzx_rz_organq_fix.sh` (A40, 17/12), which re-parses the stored
answers. Needs P5, P7 (bestdet), BiomedParse.

```bash
cd $ROOT; export MASKQ_ROOT=$ROOT/data/organq; D=$MASKQ_ROOT/slake_dis
CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/organq.py organs      # Qwen3-14B (vLLM, tp 1, temperature 0, thinking off) -> organs_{train,test}.jsonl
                                                             # (the 13/12 run stored the raw answers; 'reparse' re-reads them with the fixed parser)
$VPY -I scripts/organq.py reparse && $VPY -I scripts/organq.py prep        # 130/233 test, 529/1,038 train questions with >= 1 organ
for sp in train test; do
  CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/bestdet.py raw --items $D/items_$sp.jsonl --out $D/raw/yolo_ft/$sp    # DEIMv2 in the yolo_ft slot
  CUDA_VISIBLE_DEVICES=1 $PYB $SEGVIZ/scripts/run_biomedparse.py --items $D/items_$sp.jsonl --out $D/raw/biomedparse/$sp
done
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/maskq_assemble.py --ds slake_dis --version box     # box -> Medical-SAM3-ft
CUDA_VISIBLE_DEVICES=1 $SPY -I scripts/maskq_assemble.py --ds slake_dis --version word
for v in box word; do
  CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 EVALBOX_OOM_RETRY=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --dataset maskq --maskq-dir $D/$v \
    --out runs/organq_$v --alpha-feat vector --bs 1 --accum 16          # 529 questions, 67 steps, ~1,290 s
  EVALBOX_OOM_RETRY=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $D/$v --variant alpha \
    --run runs/organq_$v --name $v --out results/organq/slake_dis
done
EVALBOX_OOM_RETRY=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $D/box --variant base --name base --out results/organq/slake_dis
$VPY scripts/eval_box.py judge --dataset maskq --out results/organq/slake_dis --tp 4
$VPY -I scripts/organq.py report             # also needs the crop runs of the job for its common question set (130)
```

Expected: base 76.9, organ box + stage 80.0 (14/10), organ word + stage 78.5 (13/11), test 6 GT box on the same 130:
80.8. Caveat: re-running `organs` calls the LLM again; identical organ lists to the stored ones are assumed, not verified.

## E5. Grid 59a2 (LoRA + trained AlphaCLIP + stage) and the nodam LoRA control

Jobs `jobs/queue_x/59a2_dam_grid.sh` (05/12) and `jobs/queue_x/59a3_alpha_retry.sh` (the `*_all` runs at bs 1 x 16
after an OOM at bs 2 x 8). 4x A40, one run per GPU. Needs P1, P2, P5.

```bash
cd $ROOT; PD=$ROOT/data/slake_proc/predbox_ft; RES=results/slake
# B1 (59a3): args = dam true, encoder alpha, alpha_feat vector, train_src gt, regions all, max_regions 8, pred_dir $PD,
# lora r 64 / alpha 128, lr_lora 1e-4, lr_stage 1e-4, lr_dam (AlphaCLIP) 1e-5, epochs 2, warmup 0.03, seed 0, mix_seed 0
CUDA_VISIBLE_DEVICES=0 $PY scripts/train_dam_lora.py --out runs/alpha_gt_all --encoder alpha --alpha-feat vector --train-src gt --regions all \
  --pred-dir $PD --bs 1 --accum 16            # 3,496 questions, 437 steps, 8,163 s; trainable lora 174.6 M + stage 808.6 M + AlphaCLIP 304.5 M
# B4 (59a2): same with train_src pred, regions named, bs 2 x accum 8
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_dam_lora.py --out runs/alpha_pred_named --encoder alpha --alpha-feat vector --train-src pred --regions named \
  --pred-dir $PD --bs 2 --accum 8             # 437 steps, 4,015 s
# CONTROL nodam (59a2): LoRA only
CUDA_VISIBLE_DEVICES=2 $PY scripts/train_dam_lora.py --out runs/nodam --no-dam --bs 2 --accum 8      # 437 steps, 3,477 s, lora 174.6 M
for n in alpha_gt_all alpha_pred_named nodam; do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_dam.py gen --run runs/$n --test-src pred gt mix --out $RES; done        # test mix coin seed 1 (default)
CUDA_VISIBLE_DEVICES=3 $PY scripts/eval_dam.py gen --run base --test-src pred gt mix --out $RES                    # ClinFusion alone
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_dam.py judge --out $RES --tp 4
$VPY -I scripts/eval_dam.py report --out $RES | tee $RES/report.txt
```

Expected (`results/slake/report.txt`): base 89.4, `alpha_gt_all_gt` 89.7, `alpha_pred_named_pred` 90.0, `nodam` 91.1.
Other results above ClinFusion alone (same runs, other test masks): `alpha_pred_named_gt` 90.1 (26/21),
`alpha_pred_named_mix` 90.0, `alpha_gt_all_pred` 90.0 (29/25), `alpha_gt_all_mix` 89.9 (29/26).

## E6. Grid 97 (stage only)

Job `jobs/queue_x/97_alpha_stage_only.sh` (A40, 06/12). Base and nodam are copied from `results/slake`.

```bash
cd $ROOT; PD=$ROOT/data/slake_proc/predbox_ft; RES=results/slake_stageonly; mkdir -p $RES
cp -n results/slake/base_medix_{gen,eval}.jsonl results/slake/nodam_medix_{gen,eval}.jsonl $RES/
CUDA_VISIBLE_DEVICES=0 $PY scripts/train_dam_lora.py --out runs/stage_mix_named --encoder alpha --alpha-feat vector --pred-dir $PD \
  --no-lora --freeze-alpha --train-src mix --regions named --bs 2 --accum 8     # 3,496 questions, 437 steps, 2,691 s; trainable 808.6 M
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_dam.py gen --run runs/stage_mix_named --test-src pred gt mix --out $RES
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_dam.py judge --out $RES --tp 4
$VPY -I scripts/eval_dam.py report --out $RES | tee $RES/report.txt
```

Expected: `stage_mix_named_mix` 90.3 (also 90.3 with gt and pred test masks); base 89.4.

## E7. 97 bis with YOLO-flip boxes

Job `jobs/queue_x/zzzx_m97b.sh` (A40, 10/12); protocol `PROTOCOL_m97b.md`. Needs P1, P2, P6, BiomedParse, UniBiomed, and
`results/slake_stageonly/base_medix_eval.jsonl` (E6) as ClinFusion alone.

```bash
cd $ROOT; D=$ROOT/data/m97b; RES=results/m97b
$VPY -I scripts/m97b_prep.py items
CUDA_VISIBLE_DEVICES=0 $PYS $SEGVIZ/scripts/run_yolo_ft.py --items $D/items_yolo.jsonl --out $D/yolo      # YOLO-flip (P6), conf >= 0.25
$VPY -I scripts/m97b_prep.py textitems
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/m97b_prep.py sam3                                                  # GT boxes and YOLO boxes -> untuned SAM3
CUDA_VISIBLE_DEVICES=1 $PYB $SEGVIZ/scripts/run_biomedparse.py --items $D/items_biomedparse.jsonl --out $D/biomedparse
CUDA_VISIBLE_DEVICES=2 $PYU $SEGVIZ/scripts/run_unibiomed.py --items $D/items_unibiomed.jsonl --out $D/unibiomed
$VPY -I scripts/m97b_prep.py assemble          # q_{v1,v2}_{all,named}/, pred_{v1,v2}/, gt/, counts.json (v1 named: 684 train / 113 test kept)
run() {  # variant source regions seed gpu
  n=m97b_$1_$2_$3_s$4
  SLAKE_QDIR=$D/q_$1_$3 SLAKE_GTDIR=$D/gt CUDA_VISIBLE_DEVICES=$5 $PY scripts/train_dam_lora.py --out runs/$n --encoder alpha --alpha-feat vector \
    --pred-dir $D/pred_$1 --no-lora --freeze-alpha --train-src $2 --regions $3 --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed $4
  SLAKE_QDIR=$D/q_$1_$3 SLAKE_GTDIR=$D/gt CUDA_VISIBLE_DEVICES=$5 $PY scripts/eval_dam.py gen --run runs/$n --name $n \
    --test-src gt pred mix --pred-dir $D/pred_$1 --out $RES
}
run v1 gt named 0 0; run v1 mix named 2 1; run v2 mix named 0 2      # the 3 headline runs (~1,040 s training each on 1 A40); the job runs all 36
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_dam.py judge --out $RES --tp 4
$VPY -I scripts/m97b_report.py | tee $RES/report.txt
```

Expected: C2 `m97b_v1_gt_named_s0_gt` 84.1 vs 79.6 (n 113); C6 `m97b_v1_mix_named_s2_mix` 81.4; C12
`m97b_v2_mix_named_s0_mix` 79.4 vs 78.4 (n 102). The seed sets the stage initialisation and the question order.
Other results above ClinFusion alone: C2 seed 2 82.3; cross-source tests: `v1_gt_named_s0` with pred / mix masks 83.2,
`v1_gt_named_s2` pred 81.4 / mix 82.3, `v1_mix_named_s2` gt/pred 81.4, `v1_pred_named_s2` gt 80.5,
`v2_mix_named_s0` gt/pred 79.4, `v1_gt_all_s0` pred 90.3 vs 90.1 (n 463).

## E8. 97 bis with DEIMv2 boxes

Job `jobs/queue_x/zzzx_oy_bestdet_rerun.sh` part B (4x L40S, 13/12) -> `bash scripts/m97b_bestdet.sh`: identical to E7
with `M97B_OUT=data/m97b_bestdet M97B_RES=results/m97b_bestdet`, runs in `runs/bestdet/`, and the YOLO step replaced by
DEIMv2 (P7):

```bash
cd $ROOT; export M97B_OUT=$ROOT/data/m97b_bestdet M97B_RES=$ROOT/results/m97b_bestdet; D=$M97B_OUT
$VPY -I scripts/m97b_prep.py items
CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/bestdet.py raw --items $D/items_yolo.jsonl --out $D/yolo
# then textitems / sam3 / BiomedParse / UniBiomed / assemble / train / gen / judge / m97b_report.py exactly as in E7,
# with runs/bestdet/m97b_<v>_<src>_<reg>_s<k> and logs/train_bestdet_*.log (~660 s per training on 1 L40S)
```

Expected (`results/m97b_bestdet/report.txt`): D-C2 `m97b_v1_gt_named_s0_gt` 83.2 vs 78.4 (n 125); D-C4
`v1_pred_named_s2_pred` 80.8; D-C8 `v2_gt_named_s1_gt` 78.8 vs 77.1 (n 118); D-C10 `v2_pred_named_s2_pred` 78.0;
D-C12 `v2_mix_named_s0_mix` 78.0. Other results above ClinFusion alone: D-C4 seed 0 79.2; cross-source:
`v1_gt_named_s0` pred 84.0 (15/8) / mix 83.2, `v1_gt_named_s2` pred/mix 79.2, `v1_pred_named_s0` gt/mix 79.2,
`v1_pred_named_s2` gt/mix 80.8, `v2_gt_named_s1` pred/mix 78.8, `v2_mix_named_s0` gt/pred 78.0.

## E9. DEIMv2 cascade and its LoRA control

Job `jobs/queue_x/zzzx_q_cascade.sh` (4x L40S, 13/12 17:14 -> 14/12 04:10); rules in `scripts/cascade.py` docstring.
Needs P1, P2, P7, E6's base file.

```bash
cd $ROOT; D=$ROOT/data/cascade; RES=results/cascade
$VPY -I scripts/cascade.py items
CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/bestdet.py raw --items $D/items_det.jsonl --out $D/det       # all 39 CT/MRI classes
CUDA_VISIBLE_DEVICES=1 $VPY -I scripts/cascade.py llm        # Qwen3-14B parser (vLLM, tp 1, max_model_len 4096, temperature 0, thinking off)
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/cascade.py sam3       # every DEIMv2 box -> untuned SAM3
$VPY -I scripts/cascade.py assemble                          # maps_t{25,40,50,75}/, q_<cfg>/ (llm_t40_organ: 982 train / 191 test routed)
SLAKE_QDIR=$D/q_llm_t40_organ CUDA_VISIBLE_DEVICES=0 $PY scripts/train_dam_lora.py --out runs/cascade/casc_llm_t40_organ_s0 \
  --encoder alpha --alpha-feat vector --pred-dir $D/maps_t40 --no-lora --freeze-alpha --train-src pred --regions named \
  --max-regions 8 --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed 0        # 982 questions, 130 steps, 688 s on 1 L40S
SLAKE_QDIR=$D/q_llm_t40_organ CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_dam.py gen --run runs/cascade/casc_llm_t40_organ_s0 \
  --name casc_llm_t40_organ_s0 --test-src pred --pred-dir $D/maps_t40 --out $RES
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_dam.py judge --out $RES --tp 4
$VPY -I scripts/cascade.py report      # needs all 16 configs x 6 seeds (+ kept weights); -> results/cascade/report.txt
```

The job trains 16 configs x seeds 0-5 (parser rules|llm, threshold 0.25|0.4|0.5|0.75, variant organ|all) and tests two
kept stages through hand-made run folders `runs/cascade/kept_test6` and `runs/cascade/kept_m97b` (an `args.json` with
`dam true, encoder alpha, alpha_feat vector, regions named, max_regions 8, lora false, alpha_trainable false` and a
symlink `trainable.pt -> runs/alpha_vector/trainable.pt` / `runs/m97b_v2_pred_all_s1/trainable.pt`; UNKNOWN: the command
that created them was not saved, the two `args.json` files are in `runs/cascade/kept_*`).
Expected: `llm_t40_organ` best seed s0 90.1 (routed 191) vs 89.4, W/L 15/10.
Other results above ClinFusion alone: llm_t50_organ s2 90.0 (10/6) and s4 89.9 (12/9); rules_t50_organ s0 89.7 (14/12);
llm_t75_organ s5 89.7 (6/4); rules_t25_organ s1 89.6 (15/14); llm_t40_organ s3 89.6 (11/10); kept 97 bis stage
(m97b_v2_pred_all_s1) on rules_t40/t50/t75_organ 89.7 and llm_t40/t50_organ 89.6.

**CONTROL** (job `jobs/queue_x/zzzx_s_lora_control.sh`, A40, 17/12): LoRA on ClinFusion, no region, same recipe and
seed as the winner (130 steps, 1 x 16, lr 1e-4), r 64 / alpha 128 (174.6 M) and r 296 / alpha 592 (807.5 M).

```bash
cd $ROOT; $VPY -I scripts/lora_control.py pick          # -> data/lora_control/targets.json
SLAKE_QDIR=$ROOT/data/cascade/q_llm_t40_organ CF_ANSWER_LOGITS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/train_dam_lora.py \
  --out runs/lora_control/cascade/lora_a_r296 --no-dam --lora-r 296 --lora-alpha 592 --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed 0
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_dam.py gen --run runs/lora_control/cascade/lora_a_r296 --name lora_a_r296 --out results/lora_control/cascade
# (train b = all SLAKE CT/MRI train questions: same command without SLAKE_QDIR; r64: --lora-r 64 --lora-alpha 128)
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_dam.py judge --out results/lora_control/cascade --tp 4
$VPY -I scripts/lora_control.py report
```

Expected (`results/lora_control/report.txt`): train a r296 routed 90.0 (19/15); also above ClinFusion alone: train a
r64 routed 89.9 (13/10), train b r64 on all questions 89.7 (24/22).

## E10. z98: VQA-RAD DEIMv2 box and PathVQA BiomedParse word

**PathVQA word** (jobs `jobs/queue_x/z98a_maskq_select_masks.sh`, `jobs/queue_x/z98b_maskq_train_eval.sh`, A40, 09-10/12;
z98b was re-run with `MASKQ_SKIP_OOM=1` after an OOM in the VQA-RAD word training). Needs P2, P3, P5, P8.

```bash
cd $ROOT; Q=$ROOT/data/maskq; RES=results/maskq
bash scripts/maskq_pipeline.sh select masks           # P8
CUDA_VISIBLE_DEVICES=1 $PY scripts/train_alpha.py --dataset maskq --maskq-dir $Q/path_vqa/word --out runs/maskq_path_vqa_word \
  --alpha-feat vector --bs 1 --accum 16                # 5,625 questions, 2 epochs = 704 steps, 8,619 s on 1 A40, no OOM window
CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/path_vqa/word --variant alpha --run runs/maskq_path_vqa_word \
  --name word --out $RES/path_vqa
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/path_vqa/box --variant base --name base --out $RES/path_vqa
$VPY scripts/eval_box.py judge --dataset maskq --out $RES/path_vqa --tp 4
$PY scripts/eval_box.py report --dataset maskq --maskq-dir $Q/path_vqa/box --out $RES/path_vqa > $RES/path_vqa/report.txt
```

Expected: word 80.6 vs base 80.2 on the 1,867 questions with a mask.

**VQA-RAD DEIMv2 box** (job `jobs/queue_x/zzzx_oy_bestdet_rerun.sh` part A, 1x L40S, 13/12). Needs the z98 data above and P7.

```bash
cd $ROOT; NR=$ROOT/data/maskq_bestdet; ds=rad_vqa; mkdir -p $NR/$ds/raw results/maskq_bestdet/$ds
cp data/maskq/choice.json $NR/; cp data/maskq/$ds/questions_{train,test}.jsonl data/maskq/$ds/items_{train,test}.jsonl $NR/$ds/
for src in $(ls data/maskq/$ds/raw); do [ $src = yolo_ft ] || ln -sfn $ROOT/data/maskq/$ds/raw/$src $NR/$ds/raw/$src; done
for sp in train test; do CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/bestdet.py raw --items $NR/$ds/items_$sp.jsonl --out $NR/$ds/raw/yolo_ft/$sp; done
cp results/maskq/$ds/base_medix_{gen,eval}.jsonl results/maskq_bestdet/$ds/
MASKQ_ROOT=$NR CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/maskq_assemble.py --ds $ds --version box        # DEIMv2 box (fallback BiomedParse bbox) -> SAM3-ft
MASKQ_SKIP_OOM=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --dataset maskq --maskq-dir $NR/$ds/box --out runs/bestdet/maskq_rad_vqa_box \
  --alpha-feat vector --bs 1 --accum 16                # 926 questions, 116 steps, 968 s on 1 L40S; 3 accumulation windows dropped for OOM (see section 8)
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $NR/$ds/box --variant alpha --run runs/bestdet/maskq_rad_vqa_box \
  --name box --out results/maskq_bestdet/$ds
$VPY scripts/eval_box.py judge --dataset maskq --out results/maskq_bestdet/$ds --tp 4
# report: the inline Python block at the end of part A of jobs/queue_x/zzzx_oy_bestdet_rerun.sh -> results/maskq_bestdet/report.txt
```

Expected: `rad_vqa 239 72.8 64.0 73.2 71.5 14/13 0.847` (base, box old YOLO-flip, box new DEIMv2, word).

## E11. Transfer of cascade stages to VQA-RAD and PathVQA, and LoRA controls

Job `jobs/queue_x/zzzx_r_transfer.sh` (L40S 14/12 for the all-question SLAKE step, then A40 15-17/12). Needs E9, E10's
`data/maskq_bestdet/<ds>/box`, P3. Training memory opt-ins `CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1` (same loss, sliced
attention), generation `EVALBOX_OOM_RETRY=1`; the headline runs needed no 2-GPU retry.

```bash
cd $ROOT; D=$ROOT/data/transfer
$VPY -I scripts/transfer.py pick          # -> data/transfer/top6.json (6 best cascade stages by 700-question score)
$VPY -I scripts/transfer.py prep          # data/transfer/<ds>/full (all test rows), items_det.jsonl
for ds in rad_vqa path_vqa; do CUDA_VISIBLE_DEVICES=0 $VPY -I scripts/bestdet.py raw --items $D/$ds/items_det.jsonl --out $D/$ds/det; done
CUDA_VISIBLE_DEVICES=1 $VPY -I scripts/transfer.py llm
for ds in rad_vqa path_vqa; do CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_box.py gen --variant base --dataset maskq --maskq-dir $D/$ds/full/x \
  --name base_full --out results/transfer/$ds; done                       # ClinFusion alone on ALL test questions
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/transfer.py sam3 && $VPY -I scripts/transfer.py assemble
# VQA-RAD headline: source a, init = cascade stage llm_t40_organ s0, fine-tune seed 2
CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --out runs/transfer/rad_vqa/ft_a_llm_t40_organ_s0_s2 \
  --encoder alpha --alpha-feat vector --dataset maskq --maskq-dir $ROOT/data/maskq_bestdet/rad_vqa/box \
  --init runs/cascade/casc_llm_t40_organ_s0/trainable.pt --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed 2    # 926 questions, 2,178 s (A40)
EVALBOX_OOM_RETRY=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --variant alpha --dataset maskq --maskq-dir $ROOT/data/maskq_bestdet/rad_vqa/box \
  --run runs/transfer/rad_vqa/ft_a_llm_t40_organ_s0_s2 --name ft_a_llm_t40_organ_s0_s2 --out results/transfer/rad_vqa
# PathVQA headline: source a, init = cascade stage rules_t50_organ s0, fine-tune seed 1
CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 CUDA_VISIBLE_DEVICES=1 $PY scripts/train_alpha.py --out runs/transfer/path_vqa/ft_a_rules_t50_organ_s0_s1 \
  --encoder alpha --alpha-feat vector --dataset maskq --maskq-dir $ROOT/data/maskq_bestdet/path_vqa/box \
  --init runs/cascade/casc_rules_t50_organ_s0/trainable.pt --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed 1  # 5,628 questions, 1,563 s
EVALBOX_OOM_RETRY=1 CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_box.py gen --variant alpha --dataset maskq --maskq-dir $ROOT/data/maskq_bestdet/path_vqa/box \
  --run runs/transfer/path_vqa/ft_a_rules_t50_organ_s0_s1 --name ft_a_rules_t50_organ_s0_s1 --out results/transfer/path_vqa
for ds in rad_vqa path_vqa; do CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_box.py judge --out results/transfer/$ds --tp 4; done
$VPY -I scripts/transfer.py report        # expects all 6 stages x {a,b} x {noft, ft s0-s2}
```

Score of a transfer run = its answer on the questions it got (routed), ClinFusion alone elsewhere. Expected
(`results/transfer/report.txt`): VQA-RAD ClinFusion alone 71.0 (all 451) / 71.6 (z98 set 243), `llm_t40_organ_s0` source a
ft best 72.5 / 74.5; PathVQA 65.7 / 80.0, `rules_t50_organ_s0` source a ft best 66.1 / 81.6.
Other results above ClinFusion alone (all-question score / z98 set): VQA-RAD `ft_a_rules_t50_organ_s0_s1` 72.5 / 74.5
(tie with the headline), `noft_a_llm_t50_organ_s2` 72.1 / 73.7, `noft_a_llm_t50_organ_s4` 71.8 / 73.3,
`ft_a_rules_t25_organ_s1_s2` 71.6 / 72.8, several source-b runs 71.2-71.6; PathVQA `ft_a_llm_t50_organ_s2_s1` and
`ft_a_llm_t75_organ_s5_s1` 66.1 / 81.5 (85/57), `ft_a_rules_t25_organ_s1_s1` 66.0 / 81.1, `ft_a_llm_t40_organ_s0_s2`
66.0 / 81.0, and every other source-a fine-tune 65.8-66.0. All-700 SLAKE step (`results/cascade_allq/report.txt`): none above.

**CONTROLS** (`jobs/queue_x/zzzx_s_lora_control.sh`): targets `transfer_rad_vqa` (seed 2) and `transfer_path_vqa`
(seed 1); train a = the winner's routed training questions (`data/lora_control/<ds>_routed_train`), train b = all
training questions (`data/transfer/<ds>/full`); evaluation rows `EVALDAM_ROWS=data/transfer/<ds>/full/questions_test.jsonl`.

```bash
SLAKE_QDIR=$ROOT/data/transfer/path_vqa/full CF_ANSWER_LOGITS=1 CUDA_VISIBLE_DEVICES=0 $PY scripts/train_dam_lora.py \
  --out runs/lora_control/transfer_path_vqa/lora_b_r64 --no-dam --lora-r 64 --lora-alpha 128 --bs 1 --accum 16 --epochs 1000 --max-steps 130 --seed 1
EVALDAM_ROWS=$ROOT/data/transfer/path_vqa/full/questions_test.jsonl CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_dam.py gen \
  --run runs/lora_control/transfer_path_vqa/lora_b_r64 --name lora_b_r64 --out results/lora_control/transfer_path_vqa
# VQA-RAD: same with transfer_rad_vqa, data/transfer/rad_vqa/full, --seed 2; then judge each folder and lora_control.py report
```

Expected: VQA-RAD train b r64 on all questions 72.7 (24/16); PathVQA train b r64 on all questions 67.6 (371/239).
Also above ClinFusion alone: VQA-RAD a r296 72.3 (routed and all), b r64 routed 72.1, a r64 routed 71.8 / all 71.6;
PathVQA a r64 all 67.2 (282/178), a r296 all 66.4 (322/273), b r296 all 66.4 (382/333), routed a r64 66.0, a r296 66.0,
b r64 65.9.

## E12. VinDr-CXR-VQA

**Radiologist box** (job `jobs/queue_x/zzz_vindr_test6.sh`, A40, 10/12). Needs P9.

```bash
cd $ROOT; RES=results/vindr_box
$KPY scripts/vindr_data.py prep                                         # 16,386 train / 1,211 test questions (300 test images)
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/vindr_boxmask.py --ckpt $SAM3_CK0 # radiologist box -> untuned SAM3
CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_box.py gen --dataset vindr --variant base --out $RES
CUDA_VISIBLE_DEVICES=2 $PY scripts/train_alpha.py --dataset vindr --out runs/vindr_alpha_vector --alpha-feat vector --bs 1 --accum 16 --epochs 1
#   -> 16,386 questions, 1 epoch = 1,025 steps, 21,288 s on 1 A40 (a first run hit the 24 h limit and was restarted from scratch)
CUDA_VISIBLE_DEVICES=2 $PY scripts/eval_box.py gen --dataset vindr --variant alpha --run runs/vindr_alpha_vector --out $RES
CUDA_VISIBLE_DEVICES=0,1,2,3 $VPY scripts/eval_box.py judge --out $RES --tp 4
$VPY -I scripts/eval_box.py report --dataset vindr --out $RES | tee $RES/report.txt
```

Expected: base 27.7, `vindr_alpha_vector` 51.9 (1,211). Is_there / Yes_No answers are almost all "Yes" in this dataset.

**YOLO-predicted box** (job `jobs/queue_x/zzzx_o_vindr_pred.sh`, A40, 11-12/12).

```bash
cd $ROOT; Q=$ROOT/data/maskq; RES=results/vindr_pred
$VPY -I scripts/vindr_pred.py yolo_data && $VPY -I scripts/vindr_pred.py uni_items     # 90% train images / 10% held out (seed 0)
CUDA_VISIBLE_DEVICES=0 $PYS -I scripts/vindr_pred.py yolo_train   # YOLO("$SEGVIZ/yolo26x.pt").train(vindr.yaml, 14 classes, epochs 100, imgsz 640, batch 16, seed 0), 2.18 h
CUDA_VISIBLE_DEVICES=0 $PYS -I scripts/vindr_pred.py yolo_pred    # conf >= 0.05; the question's box = highest-confidence box of its finding
CUDA_VISIBLE_DEVICES=1 $PYU $SEGVIZ/scripts/run_unibiomed.py --items data/vindr_pred/uni_items.jsonl --out data/vindr_pred/unibiomed  # only for the selection
$VPY -I scripts/vindr_pred.py select | tee $RES/choice.txt        # held-out class-mean IoU: yolo 0.110, unibiomed 0.042 -> yolo
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/vindr_pred.py masks        # box -> untuned SAM3; data/maskq/vindr_pred/box
CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --dataset maskq --maskq-dir $Q/vindr_pred/box --out runs/vindr_pred_alpha --alpha-feat vector --bs 1 --accum 16
#   -> 9,996 questions, 2 epochs = 1,250 steps, 25,972 s on 1 A40
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/vindr_pred/box --variant alpha --run runs/vindr_pred_alpha --name alpha --out $RES
CUDA_VISIBLE_DEVICES=1 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/vindr_pred/box --variant base --name base --out $RES
$VPY scripts/eval_box.py judge --dataset maskq --out $RES --tp 4
# report: inline Python block at the end of jobs/queue_x/zzzx_o_vindr_pred.sh -> results/vindr_pred/report.txt
```

Expected: 694 questions with a predicted region, base 25.2, alpha 45.2, won 187 lost 48. Also above ClinFusion alone:
the radiologist-box stage on the same 694 questions 45.1 (192/54); predicted vs radiologist box 31/30.

## E13. Region datasets: MeCoVQA-Region, MedRegInstruct region2text, RadGenome

Job `jobs/queue_x/zzzx_n_region_test6.sh` (= `scripts/zzzx_n_region_test6.run3.sh`, run 3, 4x A40, 11/12). Needs P10.
Run 3 sets `CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 EVALBOX_OOM_RETRY=1` (memory handling only; any OOM question
fails the job). The MeCoVQA and MedReg stages were trained beforehand with the same command by `scripts/r3_pretrain.sh`
(`runs/region_<ds>_r3`, moved into `runs/region_<ds>` by the job); the RadGenome stage is the one of run 2 (no opt-ins).

```bash
cd $ROOT; Q=$ROOT/data/maskq; RES=results/region
export CF_SHARD=1 CF_CHUNK_ATTN=1 CF_ANSWER_LOGITS=1 EVALBOX_OOM_RETRY=1
# the job runs two processes in parallel, each on a GPU pair (mecovqa_region on 0,1; medreg_r2t on 2,3; base generations
# shared out the same way); CF_SHARD only takes effect when the process sees >= 2 GPUs. Sequential equivalent:
for ds in mecovqa_region medreg_r2t radgenome; do
  CUDA_VISIBLE_DEVICES=0,1 $PY scripts/train_alpha.py --dataset maskq --maskq-dir $Q/$ds/gtbox --out runs/region_$ds --alpha-feat vector --bs 1 --accum 16
  CUDA_VISIBLE_DEVICES=0,1 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/$ds/gtbox --variant alpha --run runs/region_$ds --name alpha --out $RES/$ds
  CUDA_VISIBLE_DEVICES=2,3 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir $Q/$ds/gtbox --variant base --name base --out $RES/$ds
  $VPY scripts/eval_box.py judge --dataset maskq --out $RES/$ds --tp 4
done
# report: inline Python block at the end of the job -> results/region/report.txt (also report_run3.txt)
```

Training actually logged: MeCoVQA 973 questions with a non-empty mask, 122 steps, 2,854 s on 2 GPUs (CF_SHARD);
MedReg 1,016 questions, 127 steps, 1,019 s (1 GPU, CF_CHUNK_ATTN + CF_ANSWER_LOGITS); RadGenome 1,034 questions,
130 steps, 1,044 s (1 GPU, run 2, no opt-in). MeCoVQA's `<region>path</region>` is replaced in the question by
`<box>[[x0, y0, x1, y1]]</box>` (0-1000), for base and stage alike. ClinFusion was trained on RadGenome (not on the
other two). Expected: MeCoVQA 7.1 -> 55.5 (2,637), MedReg 5.0 -> 36.1 (2,000), RadGenome 42.2 -> 74.0 (1,997).

## E14. RadGenome with DEIMv2 predicted boxes

Job `jobs/queue_x/zzzx_oz_radgenome_det.sh` (L40S, 13/12). Needs E13 (base answers are reused), P7's recipe.

```bash
cd $ROOT; export DETPILOT_W=$SEGVIZ/radgenome_det DETPILOT_P=$SEGVIZ/detpilot_radgenome DETPILOT_ITEMS=$ROOT/data/rg_det/items.jsonl \
  RF_HOME=$SEGVIZ/detpilot_radgenome/weights TMPDIR=$S/tmp
$VPY -I scripts/rg_det.py data       # 1 axial slice per train volume (region of a random train question, seed 0), 10 classes, 10% volumes held out
ln -s $SEGVIZ/detpilot/weights $DETPILOT_P/weights; (cd $SEGVIZ/scripts && $PYS detpilot_common.py coco)
(cd $SEGVIZ/scripts && CUDA_VISIBLE_DEVICES=0 $PYD detpilot_detr.py train deimv2 && CUDA_VISIBLE_DEVICES=0 $PYD detpilot_detr.py detect deimv2)  # 57 min
$VPY -I scripts/rg_det.py select | tee results/radgenome_pred/detectors.txt   # held-out class-mean IoU 0.838; test 0.859, found 0.998
CUDA_VISIBLE_DEVICES=0 $SPY -I scripts/rg_det.py masks
CUDA_VISIBLE_DEVICES=0 $PY scripts/train_alpha.py --dataset maskq --maskq-dir data/maskq/radgenome_pred/box --out runs/radgenome_pred_alpha \
  --alpha-feat vector --bs 1 --accum 16          # 1,033 questions, 130 steps, 646 s on 1 L40S
CUDA_VISIBLE_DEVICES=0 $PY scripts/eval_box.py gen --dataset maskq --maskq-dir data/maskq/radgenome_pred/box --variant alpha \
  --run runs/radgenome_pred_alpha --name alpha --out results/radgenome_pred
$VPY scripts/eval_box.py judge --dataset maskq --out results/radgenome_pred --tp 4
# report: inline Python block at the end of the job -> results/radgenome_pred/report.txt
```

Expected: region found on 1,996 / 1,997 test questions; base 42.2, reference-box stage 74.0, predicted-box stage 73.9;
predicted vs reference box 10/11 (p 0.83).

---

## 6. Verifying the numbers

`tools/compare_eval.py` (stdlib only) recomputes accuracy, W/L and the three p variants from two eval files. All rows of
section 1 come from these commands (run in `$ROOT`, any Python 3).

**Note on the public repository:** the per-question answer files these commands read (`results/**/*_medix_eval.jsonl`)
are not published, except those already in `results/slake_box/`; they hold dataset questions and answers, some under
licences that do not allow redistribution (e.g. VinDr). Only the aggregate reports (`results/*/report.txt` and the other
`.txt` summaries) are in the repository. Run these commands on the cluster copy, or after regenerating the answer files
with sections E1-E14.

```bash
T="python3 -I tools/compare_eval.py"; R=results
$T --base $R/slake_box/base_medix_eval.jsonl --run $R/slake_box/alpha_vector_medix_eval.jsonl                       # S1
$T --base $R/slake_box/base_medix_eval.jsonl --run $R/slake_box/dam_full_medix_eval.jsonl                           # S2
$T --base $R/slake_box/base_medix_eval.jsonl --run $R/slake_box_gtmask/alpha_vector_gtmask_medix_eval.jsonl         # S3
$T --base $R/slake_box/base_medix_eval.jsonl --run $R/slake_box_gtmask/alpha_vector_sam3_medix_eval.jsonl           # S4
for r in yolovindr_ft_s1 deimv2_ft_s4 deimv2_ft_t6w; do                                                             # S5-S7
  $T --base $R/slake_box/base_medix_eval.jsonl --run $R/slake_xray_det/${r}_medix_eval.jsonl --mode fallback --filter modality=X-Ray; done
for v in box word; do $T --base $R/organq/slake_dis/base_medix_eval.jsonl --run $R/organq/slake_dis/${v}_medix_eval.jsonl; done   # S8-S9
for r in alpha_gt_all_gt alpha_pred_named_pred nodam; do $T --base $R/slake/base_medix_eval.jsonl --run $R/slake/${r}_medix_eval.jsonl; done   # S10-S12
$T --base $R/slake_stageonly/base_medix_eval.jsonl --run $R/slake_stageonly/stage_mix_named_mix_medix_eval.jsonl   # S13
for r in m97b_v1_gt_named_s0_gt m97b_v1_mix_named_s2_mix m97b_v2_mix_named_s0_mix; do                               # S14-S16
  $T --base $R/slake_stageonly/base_medix_eval.jsonl --run $R/m97b/${r}_medix_eval.jsonl --key imgq; done
for r in m97b_v1_gt_named_s0_gt m97b_v1_pred_named_s2_pred m97b_v2_gt_named_s1_gt m97b_v2_pred_named_s2_pred m97b_v2_mix_named_s0_mix; do   # S17-S21
  $T --base $R/slake_stageonly/base_medix_eval.jsonl --run $R/m97b_bestdet/${r}_medix_eval.jsonl --key imgq; done
$T --base $R/slake_stageonly/base_medix_eval.jsonl --run $R/cascade/casc_llm_t40_organ_s0_pred_medix_eval.jsonl --mode fallback   # S22
# S23 (routed LoRA): LoRA answers on the 191 routed questions, ClinFusion alone elsewhere
python3 - <<'EOF'
import json, sys; sys.path.insert(0, "tools"); from compare_eval import rows, compare
R = "results"; routed = {r["id"] for r in rows(f"{R}/cascade/casc_llm_t40_organ_s0_pred_medix_eval.jsonl")}
lora = [r for r in rows(f"{R}/lora_control/cascade/lora_a_r296_medix_eval.jsonl") if r["id"] in routed]
print(compare(rows(f"{R}/slake_stageonly/base_medix_eval.jsonl"), lora, mode="fallback"))
EOF
$T --base $R/maskq/rad_vqa/base_medix_eval.jsonl --run $R/maskq_bestdet/rad_vqa/box_medix_eval.jsonl --restrict $R/maskq/rad_vqa/box_medix_eval.jsonl   # S24
$T --base $R/maskq/path_vqa/base_medix_eval.jsonl --run $R/maskq/path_vqa/word_medix_eval.jsonl                     # S25
F=$R/transfer/rad_vqa/ft_a_llm_t40_organ_s0_s2_medix_eval.jsonl
$T --base $R/transfer/rad_vqa/base_full_medix_eval.jsonl --run $F --mode fallback                                   # S26
$T --base $R/transfer/rad_vqa/base_full_medix_eval.jsonl --run $F --mode fallback --restrict $F                     # S27
F=$R/transfer/path_vqa/ft_a_rules_t50_organ_s0_s1_medix_eval.jsonl
$T --base $R/transfer/path_vqa/base_full_medix_eval.jsonl --run $F --mode fallback                                  # S28
$T --base $R/transfer/path_vqa/base_full_medix_eval.jsonl --run $F --mode fallback --restrict $F                    # S29
$T --base $R/transfer/rad_vqa/base_full_medix_eval.jsonl --run $R/lora_control/transfer_rad_vqa/lora_b_r64_medix_eval.jsonl     # S30
$T --base $R/transfer/path_vqa/base_full_medix_eval.jsonl --run $R/lora_control/transfer_path_vqa/lora_b_r64_medix_eval.jsonl   # S31
$T --base $R/vindr_box/base_medix_eval.jsonl --run $R/vindr_box/vindr_alpha_vector_medix_eval.jsonl                 # S32
$T --base $R/vindr_pred/base_medix_eval.jsonl --run $R/vindr_pred/alpha_medix_eval.jsonl                            # S33
for ds in mecovqa_region medreg_r2t radgenome; do $T --base $R/region/$ds/base_medix_eval.jsonl --run $R/region/$ds/alpha_medix_eval.jsonl; done   # S34-S36
$T --base $R/region/radgenome/base_medix_eval.jsonl --run $R/radgenome_pred/alpha_medix_eval.jsonl                  # S37
```

Expected first line, for example: `n 233  ClinFusion alone 70.8  run 77.7  won 32 lost 16  p_chi2 0.0209  p_chi2_cc 0.0304  p_exact 0.0293`.

---

## 7. UNKNOWN items

1. AlphaCLIP checkpoint: which link was used (OpenXLab file of the same name, or the Google Drive copy) and the command.
2. SLAKE `mask.txt`: download command (the HF `BoKelvin/SLAKE` distribution is the source per the dataset report;
   `train.json`/`test.json` verified identical to the HF snapshot).
3. Exact command lines that wrote `train_prompts_rad_vqa_all.jsonl` and `train_prompts_path_vqa_full.jsonl`
   (environment variables inferred, P3).
4. VinDr: the commands that fetched `data_v1.json`, wrote `vqa_ids.txt`, obtained `train.csv`, and extracted the 4,394
   DICOMs from the full Kaggle archive (P9).
5. The facebookresearch/sam3 commit whose `sam3/eval/` was copied into Medical-SAM3 (`_sam3_upstream` has no git data).
6. The URL ultralytics used to fetch `yolo26x.pt`.
7. Whether `ChongCong/Medical-SAM3`, `RadGenome/RadGenome-ChestCT`, `Luxuriant16/MedRegInstruct` and
   `OpenGVLab/SA-Med2D-20M` are gated on HF.
8. The script that printed `results/slake_box_gtmask/report.txt` (inline, not saved; numbers recomputed in section 6).
9. The command that created the shim run folders `runs/cascade/kept_test6` and `runs/cascade/kept_m97b` (their
   `args.json` files exist).
10. GPU type of the E2 run (`scripts/slake_gtmask_run.sh` ran outside the runner).
11. Run-to-run determinism: no experiment was re-run with the same seed, so the variance across GPUs (A40 vs L40S) and
    library versions is unknown; the region stage varies strongly across seeds (see the seed lists).
12. Whether a fresh `organq.py organs` call reproduces the organ lists stored on 13/12 (E4).

## 8. Inconsistencies and caveats

1. `TABLEAU_GLOBAL.md` A3 (test 7) gives `p = 0.11`; the table's stated variant (uncorrected χ²) gives 0.078 for
   25/14; 0.11 is the continuity-corrected / exact value (0.109 / 0.108).
2. `TABLEAU_GLOBAL.md` F says each region stage used "1 038 Q d'entraînement": 1,038 were sampled, but only questions
   with a non-empty mask are trained on: MeCoVQA 973 (122 steps), MedReg 1,016 (127 steps), RadGenome 1,034 (130 steps).
3. `TABLEAU_GLOBAL.md` E1 has no W/L; recomputed 368/74. Its section H (13/12) still lists the cascade, transfer,
   organq, RadGenome-DEIMv2 and LoRA-control jobs as not run; their results now exist (E4, E9, E11, E14).
4. VQA-RAD transfer: two runs tie at 72.51 on all questions with the same W/L 19/12 (`ft_a_llm_t40_organ_s0_s2` and
   `ft_a_rules_t50_organ_s0_s1`); `lora_control.py pick` took the first.
5. `runs/bestdet/maskq_rad_vqa_box` (S24) was trained with `MASKQ_SKIP_OOM=1` and dropped 3 accumulation windows
   (48 questions, at steps 39, 41, 69) on an L40S; which windows overflow depends on the GPU, so a re-run may differ.
   (`runs/maskq_rad_vqa_word`, not in the tables, dropped 2.)
6. `results/slake_box/report.txt` has two ClinFusion rows: `base` 70.8 (HF path, the comparison point) and
   `ref_vllm_clinfusion` 70.0 (the earlier vLLM path).
7. Both 59a2 headline runs were trained with different micro-batch layouts (B1 1 x 16 after an OOM, B4 2 x 8), same
   effective batch 16.
8. 97 bis C1 (90.1 vs 90.1) and D-C10/D-C12 seed 0 / seed 2 (77.1 vs 77.1) are ties, not counted as above.
9. The test-6 and VinDr numbers use the GT/radiologist box at test time; the stage was never compared with a LoRA
   control on the test-6 question subset (controls exist only for the 700-question SLAKE set, VQA-RAD and PathVQA).
10. `results/blind_judge/key_SECRET.json` un-blinds a judge audit (not a stage result); decide whether to publish it.

## 9. Files of this guide, and what must be committed

Created on 2026-12-18 (untracked, to commit with the guide): `REPRODUCE.md`, `tools/compare_eval.py`, `env/*.txt`
(10 pip freezes), `jobs/` (copies, provenance on line 1):

- `jobs/queue_x/`: 20_tasks_base.sh, 58_mask_tests.sh, 59a1_medsam3_slake.sh, 59a2_dam_grid.sh, 59a3_alpha_retry.sh,
  97_alpha_stage_only.sh, 99_slake_det.sh, z98a_maskq_select_masks.sh, z98b_maskq_train_eval.sh, zzz_vindr_test6.sh,
  zzzx_m97b.sh, zzzx_n_region_test6.sh, zzzx_o_vindr_pred.sh, zzzx_ow_medrov_ft.sh, zzzx_ox_det_pilot.sh,
  zzzx_oy_bestdet_rerun.sh, zzzx_oz_radgenome_det.sh, zzzx_p_organq.sh, zzzx_rz_organq_fix.sh, zzzx_q_cascade.sh,
  zzzx_r_transfer.sh, zzzx_s_lora_control.sh, zzzx_t_xray_det.sh
- `jobs/runner/`: runner_x.sbatch, prep_tasks.sbatch; `jobs/opd_cf2medix/prep_tasks.py`; `jobs/slake_compare/slake_compare.py`
- `jobs/seg_viz/`: slake_det.py, run_yolo_ft.py, detpilot_common.py, detpilot_detr.py, detpilot_ultra.py, detpilot_rfdetr.py,
  detpilot_ov.py, detpilot_masks.py, medrov_ft.py, run_biomedparse.py, run_unibiomed.py, run_medsam3.py, run_medrov.py,
  run_medclipsam2.py, prompts.py, gt_eval.py, gt_prep.py, gt_dl.sbatch, stubs/mpi4py/__init__.py
- `jobs/data_download/`: dl_one.sh, full_retry.sh (VinDr), dl.sh, dl2.sh, hf_verify.py (region datasets)

Committed together with this guide (branch `reproduce-guide`): the scripts above plus `scripts/bestdet.py cascade.py
lora_control.py m97b_bestdet.sh m97b_prep.py m97b_report.py maskq_assemble.py maskq_gtbox.py maskq_pipeline.sh
maskq_prep.py maskq_select.py organq.py region_extract.sbatch region_extract_rg.sbatch region_prep.py rg_det.py
slake_gtmask.py slake_gtmask_run.sh slake_xray_det.py transfer.py vindr_boxmask.py vindr_data.py vindr_pred.py
r3_pretrain.sh r3_pregen.sh _gtmask_feat.py _gtmask_feat.sh zzzx_n_region_test6.run3.sh`, the versions of
`scripts/alpha_stage.py dam_stage.py eval_box.py eval_dam.py train_alpha.py train_dam_lora.py` that produced the results
(they differ from the first commit), `PROTOCOL_m97b.md`, `results/TABLEAU_GLOBAL.md` and the aggregate reports
`results/**/*.txt`. Not published: the per-question answer files (`results/**/*.jsonl`, except `results/slake_box/`),
`results/blind_judge/` (it holds the key that un-blinds a judge audit), and the git-ignored `runs/`, `data/` and `logs/`
(trained weights, masks and logs stay on the cluster).
