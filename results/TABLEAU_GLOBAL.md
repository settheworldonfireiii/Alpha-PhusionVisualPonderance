# Tableau global — projet masques / régions sur ClinFusion-8B (01/12 → 13/12/2026)

Exactitude en % ; juge Qwen3-14B, protocole MediX ; génération déterministe. « Seul » = ClinFusion-8B sans région, sur exactement les
mêmes questions. G/P = questions gagnées / perdues par rapport à « Seul » ; p = McNemar. Pour les runs à 3 seeds : meilleure seed au test
(règle de l'utilisateur, 13/12), puis la moyenne et les 3 seeds.

## Légende des sources de masques
- **boîte vraie → SAM3** : boîte de detection.json (SLAKE) ou du radiologue (VinDr) → Medical-SAM3 non affiné, boîte seule, sans texte.
- **boîte vraie → SAM3-ft** : idem avec Medical-SAM3 affiné sur SLAKE train (grilles 59a2 et 97 : « pred » = ceci, la boîte reste vraie).
- **masque vrai** : carte d'étiquettes SLAKE.
- **YOLO-flip → SAM3** : boîte prédite par YOLO26x affiné avec retournement horizontal, puis SAM3. **DEIMv2 → SAM3** : idem, meilleur détecteur sans retournement.
- **BiomedParse (mot)** : masque prédit à partir d'un mot, sans boîte.
- **mix** : mélange au hasard des deux sources de la ligne.
- **régions all** : toutes les structures de l'image (selon l'expérience : maladies, maladies + foie, ou tous les organes) ; **named** : seulement celles nommées dans la question.

## A. SLAKE — questions avec boîte de maladie (protocole « test 6 »)

| # | Expérience | Test (n) | Ce qui est entraîné | Masques entraînement → test | Seul | Avec région | Écart | G/P (p) |
|---|---|---|---|---|---|---|---|---|
| A1 | Test 5 : 2 images (originale + masque superposé), sans entraînement | 1 061 | rien | — | — | — | — | **non mesuré** (manque de mémoire, pas relancé) |
| A2 | **Test 6** : étage CaSL AlphaCLIP (vecteur), `runs/alpha_vector` | 233 (CT 17, IRM 65, RX 151) | stage seul, 1 038 Q, 2 époques, seed 0 | boîte vraie → SAM3 / idem | 70,8 | **77,7** | +6,9 (ouvertes +11,9) | 32/16 (0,021) |
| A3 | Test 7 : étage CaSL DAM (encodeur DAM-3B, mode full) | 233 | stage seul | boîte vraie → SAM3 / idem | 70,8 | 75,5 | +4,7 | p = 0,11 |
| A4 | Test 6, masques vrais au test (même stage A2) | 82 CT/IRM | — (A2 réutilisé) | boîte vraie → SAM3 / **masque vrai** | 67,1 | 79,3 | +12,2 | 15/5 (0,025) |
| A5 | Témoin de A4 : même stage, masques SAM3 regénérés | 82 CT/IRM | — | boîte vraie → SAM3 / idem | 67,1 | 79,3 | +12,2 | 15/5 (0,025) ; 0/82 réponses différentes de A4 |

## B. SLAKE CT/IRM, 700 questions de test (grilles 59a2 et 97)

Seul = 89,4. Témoin **nodam** (LoRA sur ClinFusion, aucune région) = 91,1. Masques de test = même source que l'entraînement.

| # | Grille | Masques entraînement/test | Régions | Avec région | Écart vs Seul |
|---|---|---|---|---|---|
| B1 | 59a2 : LoRA + AlphaCLIP entraîné + stage | masque vrai | all | 89,7 | +0,3 |
| B2 | 59a2 | masque vrai | named | 87,9 | −1,5 |
| B3 | 59a2 | boîte vraie → SAM3-ft | all | 83,3 | −6,1 |
| B4 | 59a2 | boîte vraie → SAM3-ft | named | 90,0 | +0,6 |
| B5 | 59a2 | mix | all | 83,0 | −6,4 |
| B6 | 59a2 | mix | named | 84,0 | −5,4 |
| B7 | **97** : stage seul (ClinFusion et AlphaCLIP gelés), 2 époques, lot 2×8 | masque vrai | all | 80,7 | −8,7 |
| B8 | 97 | masque vrai | named | 88,7 | −0,7 |
| B9 | 97 | boîte vraie → SAM3-ft | all | 88,3 | −1,1 |
| B10 | 97 | boîte vraie → SAM3-ft | named | 80,9 | −8,5 |
| B11 | 97 | mix | all | 87,4 | −2,0 |
| B12 | 97 | mix | named | 90,3 | +0,9 |
| B13 | Grille 70 : 12 runs DAM | — | — | **non lancé** (retiré le 04/12) | — |

## C. SLAKE CT/IRM — 97 bis (stage seul, recette du test 6 : lot 1×16, 130 pas ; maladies + foie ; questions sans région prédite exclues)

v1 = YOLO-flip → SAM3, plus BiomedParse (tumeur pulmonaire, œdème cérébral), UniBiomed (foie). v2 = YOLO-flip → SAM3 seul.
« gt » = boîte vraie → SAM3. Masques de test = même source que l'entraînement.

| # | Var. | Masques | Régions | Test (n) | Seul | Meilleure seed | G/P (p) | Moyenne 3 seeds | Seeds 0 · 1 · 2 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | v1 | gt | all | 463 | 90,1 | 90,1 (s0) | 14/14 (1) | 89,3 | 90,1 · 89,6 · 88,3 |
| C2 | v1 | gt | named | 113 | 79,6 | **84,1** (s0) | 11/6 (0,23) | 76,4 | 84,1 · 62,8 · 82,3 |
| C3 | v1 | pred | all | 463 | 90,1 | 89,0 (s0) | 15/20 (0,40) | 87,0 | 89,0 · 84,0 · 88,1 |
| C4 | v1 | pred | named | 113 | 79,6 | 78,8 (s2) | 8/9 (0,81) | 75,2 | 77,0 · 69,9 · 78,8 |
| C5 | v1 | mix | all | 463 | 90,1 | 89,4 (s0) | 14/17 (0,59) | 88,2 | 89,4 · 88,6 · 86,6 |
| C6 | v1 | mix | named | 113 | 79,6 | 81,4 (s2) | 8/6 (0,59) | 78,2 | 76,1 · 77,0 · 81,4 |
| C7 | v2 | gt | all | 425 | 90,4 | 88,7 (s1) | 9/16 (0,16) | 84,9 | 82,1 · 88,7 · 83,8 |
| C8 | v2 | gt | named | 102 | 78,4 | 76,5 (s2) | 7/9 (0,62) | 72,9 | 75,5 · 66,7 · 76,5 |
| C9 | v2 | pred | all | 425 | 90,4 | 89,9 (s1) | 13/15 (0,71) | 83,2 | 86,1 · 89,9 · 73,6 |
| C10 | v2 | pred | named | 102 | 78,4 | 77,5 (s0) | 6/7 (0,78) | 73,5 | 77,5 · 70,6 · 72,5 |
| C11 | v2 | mix | all | 425 | 90,4 | 88,7 (s1) | 11/18 (0,19) | 86,9 | 83,5 · 88,7 · 88,5 |
| C12 | v2 | mix | named | 102 | 78,4 | 79,4 (s0) | 7/6 (0,78) | 73,9 | 79,4 · 68,6 · 73,5 |
| C13 | **97 bis avec DEIMv2** (mêmes configs, 13/12) — voir sous-tableau C-DEIMv2 | | | | | | | | |

### C-DEIMv2. 97 bis refait avec DEIMv2 → SAM3 (sans retournement) ; questions gardées : v1 522/125, v2 493/118

| # | Var. | Masques | Régions | Test (n) | Seul | Meilleure seed | G/P (p) | Moyenne | Seeds 0 · 1 · 2 |
|---|---|---|---|---|---|---|---|---|---|
| D-C1 | v1 | gt | all | 522 | 89,7 | 87,9 (s1) | 15/24 (0,15) | 86,8 | 87,9 · 87,9 · 84,5 |
| D-C2 | v1 | gt | named | 125 | 78,4 | **83,2** (s0) | 13/7 (0,18) | 79,7 | 83,2 · 77,6 · 78,4 |
| D-C3 | v1 | pred | all | 522 | 89,7 | 87,9 (s0) | 16/25 (0,16) | 87,4 | 87,9 · 87,4 · 87,0 |
| D-C4 | v1 | pred | named | 125 | 78,4 | 80,8 (s2) | 11/8 (0,49) | 78,4 | 79,2 · 75,2 · 80,8 |
| D-C5 | v1 | mix | all | 522 | 89,7 | 88,7 (s2) | 17/22 (0,42) | 87,7 | 87,0 · 87,5 · 88,7 |
| D-C6 | v1 | mix | named | 125 | 78,4 | 76,8 (s1) | 6/8 (0,59) | 76,5 | 76,8 · 76,8 · 76,0 |
| D-C7 | v2 | gt | all | 493 | 90,1 | 89,2 (s1) | 18/22 (0,53) | 85,9 | 87,6 · 89,2 · 80,9 |
| D-C8 | v2 | gt | named | 118 | 77,1 | 78,8 (s1) | 9/7 (0,62) | 77,4 | 77,1 · 78,8 · 76,3 |
| D-C9 | v2 | pred | all | 493 | 90,1 | 88,2 (s1) | 13/22 (0,13) | 80,4 | 86,4 · 88,2 · 66,5 |
| D-C10 | v2 | pred | named | 118 | 77,1 | 78,0 (s2) | 8/7 (0,80) | 76,8 | 77,1 · 75,4 · 78,0 |
| D-C11 | v2 | mix | all | 493 | 90,1 | 88,8 (s1) | 15/21 (0,32) | 87,8 | 88,2 · 88,8 · 86,4 |
| D-C12 | v2 | mix | named | 118 | 77,1 | 78,0 (s0) | 11/10 (0,83) | 73,4 | 78,0 · 65,3 · 77,1 |

## D. Autres jeux — z98 (stage seul, masques prédits, mêmes questions pour toutes les colonnes)

| # | Jeu | Test (n) | Seul | YOLO-flip → SAM3 | DEIMv2 → SAM3 | BiomedParse (mot) | DEIMv2 G/P (p) |
|---|---|---|---|---|---|---|---|
| D1 | SLAKE, questions sans boîte de maladie | 254 | 93,7 | 91,3 | 91,7 | 90,6 | 5/10 (0,20) |
| D2 | VQA-RAD | 239 | 72,8 | 64,0 | 73,2 | 71,5 | 14/13 (0,85) |
| D3 | PathVQA | 1 867 | 80,2 | 79,3 | 80,0 | 80,6 | 92/96 (0,77) |

## E. VinDr-CXR-VQA (radiographies thoraciques ; stage seul, recette test 6)

| # | Expérience | Test (n) | Seul | Avec région | Écart | G/P (p) |
|---|---|---|---|---|---|---|
| E1 | Boîte du radiologue → SAM3 | 1 211 | 27,7 | 51,9 | +24,2 | — |
| E2 | YOLO (affiné VinDr) → SAM3, entraînement et test | 694 (avec région prédite) | 25,2 | 45,2 | +20,0 | 187/48 (1e-19) |
| E3 | Même 694 questions, boîte du radiologue | 694 | 25,2 | 45,1 | +19,9 | E2 vs E3 : 31/30 |

Is_there / Yes_No : réponses presque toutes « Yes » dans ce jeu (100 % avec région).

## F. Jeux régionaux (protocole test 6, un stage par jeu, 1 038 Q d'entraînement, seed 0)

| # | Jeu | Boîte | Test (n) | Seul | Avec région | G/P (p) |
|---|---|---|---|---|---|---|
| F1 | MeCoVQA-Region | masque vrai → boîte (aussi écrite dans la question) | 2 637 | 7,1 | 55,5 | 1323/47 (2e-260) |
| F2 | MedRegInstruct region2text | dans la question | 2 000 | 5,0 | 36,1 | 653/31 (5e-125) |
| F3 | RadGenome (coupe axiale) | masque de région 3D → boîte | 1 997 | 42,2 | 74,0 | 671/36 (5e-126) |

ClinFusion n'a jamais été entraîné sur F1 ni F2 (le stage apprend aussi le format des réponses) ; il l'a été sur RadGenome.

## G. Détecteurs (pilote, SLAKE test CT/IRM, 200 boîtes vraies)

| Détecteur (affiné sans retournement sauf mention) | IoU moyen | Acc@0,5 | Dice masque SAM3 |
|---|---|---|---|
| boîte vraie | — | — | 0,856 |
| DEIMv2 (**choisi**) | 0,625 | 0,715 | 0,746 |
| RF-DETR-L | 0,625 | 0,710 | 0,742 |
| DINOv3 ViT-L + DETR | 0,607 | 0,695 | 0,733 |
| MedROV | 0,606 | 0,700 | 0,716 |
| LLMDet | 0,595 | 0,675 | 0,721 |
| YOLO26x avec retournement (ancien) | 0,595 | 0,680 | 0,710 |
| YOLO26x | 0,580 | 0,665 | 0,687 |
| YOLOE-26X | 0,571 | 0,645 | 0,683 |

VinDr : YOLO IoU par classe 0,110, UniBiomed 0,042.

## H. Pas encore fait

| Expérience | État |
|---|---|
| RadGenome avec boîtes DEIMv2 (`zzzx_oz`) | file d'attente |
| Chaîne d'organes organq + recadrage (`zzzx_p`) | file d'attente |
| Témoin stage sans région (`zzzz_stage_nomask`) | dernier de la file |
| Test en cascade DEIMv2 (16 configs × 6 seeds, poids gardés testés tels quels, puis plafond 6/10 × 3 seeds) | job écrit : `zzzx_q_cascade` |
| Transfert des 6 meilleurs stages de la cascade vers VQA-RAD / PathVQA (sources a et b, sans / avec affinage 3 seeds) | job écrit : `zzzx_r_transfer` |
| Tests croisés des stages (A2 sur les questions de 97 bis, C9 s1 sur les 1 038) ; 6 seeds DEIMv2 de plus | décisions en attente |
| Stabilité de l'entraînement du stage (Muon, Nesterov) | plus tard |
