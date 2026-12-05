# Protocole masques — SLAKE (ClinFusion-8B d'abord, puis MediX-R1-30B)

Décisions de l'utilisateur, 2026-12-01 :
- Le code s'écrit maintenant, sur CPU. Le GPU sera utilisé après la file queue_x.
- DAM sert uniquement d'encodeur de région. On coupe avant son LLM : aucune description texte n'est générée. On prend ses jetons de région, un projecteur neuf les envoie dans ClinFusion, et ClinFusion est entraîné à s'en servir (LoRA, puis full SFT du 8B). L'encodeur de DAM est entraîné par la perte de réponse de ClinFusion.
- Pas encore tranché : les masques à utiliser au test. Prédits par Medical-SAM3, vrais masques SLAKE, ou les deux.

## Faits vérifiés

- **Données :** SLAKE dans `data/slake/imgs/xmlabN/` (source.jpg, mask.png, detection.json, question.json), avec le découpage `dataset_search_20261130/dl/slake_hf/{train,test}.json`.
  - Questions en anglais : 4 919 en entraînement sur 450 images, 1 061 en test sur 96 images.
  - Vrais masques, sur CT et IRM seulement : 284 images sur 450 en entraînement (CT 166, IRM 118), 57 sur 96 en test. Codes multiples de 5, listés dans `mask.txt`.
  - Radios : le `mask.png` n'est pas un masque. C'est l'image avec la boîte de détection dessinée dessus (vérifié à l'œil sur xmlab120). Les radios n'ont que des boîtes, dans `detection.json`.
- **ClinFusion :** son ViT fusionné produit pour chaque image `main` (les jetons fusionnés) et `deep` (les niveaux deepstack). Voir `slake_compare.py:embed`. Le LLM reçoit ces vecteurs comme `image_embeds` + `image_grid_thw`, en HF comme dans vLLM.
- **DAM-3B :** `encode_images_with_context` dans `describe-anything/dam/model/llava_arch.py:251`.
  - Entrée : SigLIP-384 avec 4 canaux (RGB + masque), plus un `context_provider` en attention croisée vers l'image entière.
  - Sortie : des caractéristiques de dimension 1152 avant `mm_projector`. On coupe à cet endroit.
  - Le dépôt n'a pas de code d'entraînement. On écrit notre propre boucle, sans le LLM de DAM.
- **Medical-SAM3 :** les poids sont `checkpoint_2D.pt` (HF ChongCong/Medical-SAM3). L'entraînement passe par `sam3/train/train.py` avec une config Hydra, et les données sont au format JSON SAM3 « video » (`SAM3_VIDEO_API_FROM_JSON`). Seule la config 3D est publiée : il faudra une config 2D pour SLAKE.

## Étapes

1. **prep_slake.py :** décoder les masques (CT et IRM avec mask.txt ; radios : boîtes seulement), produire un JSON SAM3 2D (concept texte = nom de la structure) et un fichier question → image → masques.
2. **Affinage de Medical-SAM3** sur le train SLAKE, à partir de checkpoint_2D.pt. Mesure : Dice par classe sur le test SLAKE. Puis prédiction des masques du test.
3. **dam_region.py :** encodeur DAM (vision tower + context provider), une région donne N jetons de dimension 1152, regroupés en K jetons. Projecteur vers la dimension de ClinFusion (4096 × (1 + 3 deepstack)).
4. **Injection (décision du 01/12) : comme DINOv2 et ConvNeXt.** On ajoute une étape CaSL dans `Qwen3VL_VisionWrapper` (`custom_model/modeling_multi_enc_qwen3_vl.py`) :
   - `dam_pre_projector` : une couche Linear de 1152 vers la dimension cachée du ViT Qwen, comme `dinov2_pre_projector` ;
   - `dam_cross_attn` : attention croisée locale, où les jetons Qwen interrogent les jetons DAM ;
   - `dam_cross_attn_deepstack` pour les niveaux deepstack.
   - Les nouvelles couches démarrent à une sortie nulle, pour qu'au premier pas le modèle soit exactement ClinFusion.
   - Il faut des jetons DAM alignés sur la grille de l'image. Par défaut, DAM tourne en mode « full » (image entière + canal masque), redimensionné comme DINOv2. L'autre choix serait de garder le recadrage focal de DAM et de replacer ses jetons dans la boîte.
5. **Entraînement A :** LoRA sur le LLM de ClinFusion + projecteur + encodeur DAM, sur la perte de réponse SLAKE (train en anglais).
   - **Contrôle :** même LoRA, sans jetons de région.
6. **Entraînement B :** full SFT du 8B (FSDP/ZeRO-3 + checkpointing sur 4 × 48 Go), avec le même contrôle.
7. **Évaluation :** protocole MediX (juge Qwen3-14B), comme pour le 88,9 de référence.
8. **MediX-R1-30B :** même chaîne, LoRA seulement (pas de full SFT possible ici).

## Points ouverts (à décider par l'utilisateur)

- **Masques au test :** prédits, vrais, ou les deux.
- **Quelles régions par question :**
  - toutes les structures de l'image ;
  - ou seulement celles que la question nomme.

## Grille décidée (01/12, ~16 h 40)

- **Masques à l'entraînement :** 1) vrais seulement, 2) prédits seulement, 3) mélange.
- **Masques au test :** prédits, vrais, mélange.
- **Régions :** toutes, ou seulement celles nommées.
- **Mode de DAM :** image entière, ou zoom replacé dans la boîte.
- **Total :** 12 LoRA (3 × 2 × 2), plus le contrôle sans DAM. Chacun est évalué trois fois (masques prédits, vrais, mélange).
- **Radios :** ignorées (décision de l'utilisateur) : exclues de l'entraînement et du test. Sous-ensemble CT/IRM : 3 496 questions en entraînement, 700 au test. Références sur ce sous-ensemble (protocole MediX) : ClinFusion 89,4, MediX 70,6.

## Avancement du code (01/12, soir)

- ✅ `scripts/prep_slake.py` : produit les fichiers de `data/slake_proc/`, déjà générés.
- ✅ `configs/medsam3_slake2d.yaml` : la recette officielle SAM3 d'affinage sur images (roboflow), avec la perte de segmentation activée et un départ depuis checkpoint_2D.pt. Un lien la rend visible dans `Medical-SAM3/sam3/train/configs/`. Vérifié sur CPU : la config se compose et le jeu de données charge ses 328 images. Lancement : `cd rad3d/repos/Medical-SAM3 && envs/medsam3/bin/python sam3/train/train.py -c configs/medsam3_slake2d --num-gpus 4`.
- ✅ `scripts/predict_sam3.py` : produit les cartes de labels prédites, puis le Dice par classe. On le lance deux fois : avec checkpoint_2D.pt, pour la référence avant affinage, puis avec le checkpoint affiné.
- ⏳ L'étape DAM dans ClinFusion (deux modes), la boucle LoRA et l'évaluation.

## Avancement du code (01/12, 18 h)

- ✅ `scripts/dam_stage.py` : l'encodeur DAM (coupé avant le LLM), l'étage CaSL et la préparation des régions.
  - L'encodeur est entraînable, avec checkpointing par paquets de 4 régions.
  - L'étage CaSL se place après DINOv2 → ConvNeXt et avant `fusion_projector` : `dam_pre_projector` 1152→4096, cross-attn locale 3×3, cross-attn deepstack ×3, FFN, plus une clé « nulle » apprise.
  - Les nouvelles couches démarrent à zéro, donc identité au départ.
  - Modes : full, ou focal (recadrage focal_crop de DAM, replacé dans la boîte ; les jetons hors boîte sont masqués). Régions : all ou named. Sources : gt, pred, mix.
  - mix = tirage par image, fixé ; pred quand l'image n'a pas de vrai masque. Au plus 8 régions, les plus grandes d'abord.
- ✅ `scripts/train_dam_lora.py` :
  - LoRA r=64, α=128 sur q/k/v/o/gate/up/down du LLM.
  - lr : LoRA 1e-4, étage 1e-4, encodeur DAM 1e-5.
  - 2 époques, batch effectif 16 (2×8), AdamW 8 bits, trainables en fp32 sous autocast bf16.
  - `--no-dam` donne le contrôle.
- ✅ `scripts/eval_dam.py` :
  - gen : en HF, glouton, 2048 jetons max, JPEG MediX, 700 questions CT/IRM, une génération par source de masques au test. `--run base` passe ClinFusion seul par le même chemin, pour comparer à 89,4.
  - judge : `slake_compare.judge`, juge Qwen3-14B.
  - report : précision sur toutes les questions, les fermées et les ouvertes.
- ✅ `tests/t_dam_stage.py` (CPU) : formes, identité au départ, gradient jusqu'à l'encodeur et au context provider, alignement des labels. Tout passe.
- Env slake-clinfusion : ajout de peft 0.17.1 et bitsandbytes 0.48.2.
- ⏳ `opd_cf2medix/queue_x/70_dam_grid.sh` : passe après 60.
  - D'abord un smoke test GPU (focal/all/mix, 3 pas). En cas d'OOM, il réessaie avec bs 1×16 ; si ça échoue encore, il s'arrête sans changer la méthode.
  - Ensuite les 13 entraînements, 4 GPU en parallèle, puis les générations (plus « base »), le juge et `results/slake/report.txt`.

## Décision du 03/12 (soir) : boîte seule, toutes structures ; grille AlphaCLIP en plus de DAM

- Après les tests 6 et 7 (AlphaCLIP 77.7, p=0.03 contre base ; DAM 75.5, p=0.11 ; 233 questions avec boîte de maladie).
- **Masques prédits :** Medical-SAM3 avec la **boîte seule** comme prompt (aucun texte), pour **toutes les structures** de CT/IRM, organes compris.
  - Affinage : `configs/medsam3_slake2d_box.yaml` = copie de medsam3_slake2d avec `TextQueryToVisual(probability 1, keep_text_queries false)`, comme la config stage 1 de Medical-SAM3 (qui l'utilise à 0.5). Run : `runs/medsam3_slake2d_box`.
  - Prédiction : `scripts/predict_box_all.py`, une boîte de detection.json par prompt, cartes de labels peintes du plus grand masque au plus petit, dans `data/slake_proc/predbox_{orig,ft}/{split}/`.
- **Grille 70 :** les 12 runs DAM + 6 runs AlphaCLIP (`alpha_{gt,pred,mix}_{all,named}`, `--encoder alpha --alpha-feat vector`, **encodeur AlphaCLIP entraîné** comme DAM, lr 1e-5) + le témoin nodam. Tous avec `--pred-dir predbox_ft`.
- Radios toujours exclues (décision du 01/12).
