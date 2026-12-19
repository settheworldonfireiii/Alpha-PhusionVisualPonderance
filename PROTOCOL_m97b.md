# Protocole m97b (« 97 bis »), ordre de l'utilisateur du 09/12/2026

Job : `opd_cf2medix/queue_x/zzzx_m97b.sh` (après zzz_vindr_test6, avant zzzy_st_medix_opd et zzzz_stage_nomask).
Code : `scripts/m97b_prep.py`, `scripts/m97b_report.py` ; résultats : `results/m97b/report.txt`.

## Ce qui est repris de 97
- ClinFusion-8B et AlphaCLIP ViT-L/14@336 gelés, seul l'étage est entraîné (vecteur de région), sans LoRA, lr 1e-4, montée 3 % puis cosinus.
- Questions : SLAKE anglais CT/IRM, 3 496 en entraînement, 700 en test, radiographies exclues.
- Juge Qwen3-14B, protocole MediX ; réponses gloutonnes, 2 048 tokens au plus.

## Ce qui est repris du test 6
- Lot : 1 × accumulation 16 ; **130 pas** exactement (le nombre d'époques s'adapte à la taille du jeu filtré).
- Structures masquées : maladies (œdème cérébral, tumeurs cérébrales rehaussée et non rehaussée, cancers du foie, du rein et du poumon), plus le foie (organe) sur décision de l'utilisateur.
- Producteur de masques à partir d'une boîte : Medical-SAM3 non affiné (checkpoint_2D), boîte comme seule invite, seuil 0,1, meilleure instance.

## Sources de masques (entraînement et test)
- **gt** : boîte de référence SLAKE (detection.json) → Medical-SAM3. Image sans boîte de référence : aucune région.
- **pred, variante 1** : tumeur du poumon et œdème cérébral → BiomedParse (mot seul, sans boîte) ; foie → UniBiomed (mot seul, sans boîte) ; autres maladies → boîte YOLO26x affiné → Medical-SAM3 ; maladie nommée dans une question de l'image mais non trouvée par YOLO → BiomedParse avec son nom. BiomedParse et UniBiomed tournent pour une structure si YOLO l'a trouvée ou si une question de l'image la nomme.
- **pred, variante 2** : boîte YOLO26x affiné → Medical-SAM3 pour toutes les structures.
- **mix** : pile ou face par image entre gt et pred (graine 0 à l'entraînement, 1 au test) ; pred si l'image n'a pas de boîte de référence.

## Exclusions (décision de l'utilisateur du 09/12, points 2 et 3)
- Variante 1 : question pour laquelle YOLO ne trouve rien et qui ne nomme aucune maladie → **exclue**.
- Variante 2 : question pour laquelle YOLO ne trouve rien → **exclue**.
- Règle appliquée : une question qui ne reçoit **aucune région** des cartes pred de sa variante est exclue (régions all : aucune structure sur l'image ; named : aucune des structures qu'elle nomme), en entraînement et au test, pour les trois sources (gt, pred, mix), afin que les trois tests portent sur les mêmes questions.
- Les effectifs gardés et exclus sont dans `data/m97b/counts.json` et en bas du rapport.

## Grille
- 2 variantes × 3 sources d'entraînement (gt, pred, mix) × 2 régions (all, named) = 12 configurations ; **3 graines (0, 1, 2)** chacune, sur demande de l'utilisateur (« quelques seeds ») = 36 entraînements. La graine fixe l'initialisation de l'étage et l'ordre des questions.
- Chaque modèle est testé avec les masques gt, pred et mix.
- Rapport : chaque graine, puis moyenne ± écart-type ; découpage « YOLO a trouvé » / « YOLO n'a rien trouvé » ; ClinFusion seul sur exactement les mêmes questions (génération de base de 97).

## Points à connaître
- YOLO26x affiné a été entraîné sur les boîtes SLAKE **train** : sur les images d'entraînement, ses boîtes sont prédites sur des images qu'il a vues.
- named_codes : maladies nommées (expressions de disease_sel) ; mot générique de maladie → les 6 maladies ; « liver » → foie.
- Témoin sans masque : zzzz_stage_nomask (dernier de la file), qui attend la réussite de m97b.
