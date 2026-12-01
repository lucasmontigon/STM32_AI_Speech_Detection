# Phase 1 — Protocole de comparaison des architectures

**Objectif :** trouver l'architecture qui donne la meilleure précision **dans le budget** de la carte NUCLEO-F446RE, en mesurant réellement chaque modèle sur la cible.

**Principe :** d'un essai à l'autre, **seule l'architecture change**. Données, prétraitement, recette d'entraînement, quantification, firmware et conditions de mesure sont figés par ce document. Toute modification de l'un d'eux oblige à refaire **tous** les essais.

---

## 1. Décisions figées

| Élément | Choix |
|---|---|
| Tâche | 12 classes standard : `yes no up down left right on off stop go` + `silence` + `unknown` |
| Budget latence | **≤ 20 ms** par inférence sur la carte (180 MHz) |
| Budget RAM | **≤ 40 Ko** d'arène TFLite Micro |
| Budget flash | **≤ 256 Ko** pour le modèle |
| Métrique principale | précision **int8** sur le jeu de test |
| Graines | **3** par architecture (0, 1, 2) |

Le budget laisse la place au buffer audio (32 Ko), au calcul des MFCC et au reste du firmware pour le fonctionnement en temps réel (une inférence toutes les 100 ms).

## 2. Données — `prepare_dataset.py` (lancé une seule fois)

| Point | Règle |
|---|---|
| Source | Google Speech Commands v2 |
| Découpage | **par locuteur**, règle officielle : `validation_list.txt` / `testing_list.txt` s'ils sont dans le zip, sinon le hachage officiel du nom du locuteur qui a servi à les créer (10 % validation, 10 % test). Un locuteur n'apparaît jamais dans deux ensembles. |
| `unknown` | les 25 autres mots, tirés au hasard : 10 % du nombre de mots-clés de chaque ensemble |
| `silence` | segments de bruit de fond (volume aléatoire 0 – 0,5) : 10 % du nombre de mots-clés. Chaque fichier de bruit est coupé dans le temps en 80 / 10 / 10 % : aucun bruit n'est partagé entre ensembles. |
| Augmentation | une copie de chaque exemple d'entraînement : décalage ± 100 ms + bruit de fond (volume 0 – 0,1). Calculée **une fois**, identique pour toutes les architectures. Validation et test : non augmentés. |
| Prétraitement | MFCC 49 × 10 de `features.py` (trames 40 / 20 ms, FFT 1 024, 40 bandes mel 20 Hz – 4 kHz, 10 coefficients) |
| Normalisation | moyenne / écart-type par coefficient, calculés sur l'entraînement |
| Graine | 1234 |

Sortie : `features_v1.npz` (MFCC des trois ensembles, statistiques de normalisation, 50 clips audio de test pour la phase 3) et `features_v1_meta.json` (effectifs, méthode de découpage, paramètres).

> Comparabilité : la tâche est celle des publications (12 classes, découpage officiel), mais pas le protocole exact de MLPerf Tiny (notre `silence` est du bruit réel, pas du silence numérique ; notre augmentation est figée). Les précisions sont comparables **entre nos modèles**, et seulement **indicatives** face aux chiffres publiés.

## 3. Entraînement — `train.py`

| Paramètre | Valeur |
|---|---|
| Optimiseur | Adam, taux d'apprentissage 10⁻³ |
| Lots | 64 |
| Époques | 50 au maximum, arrêt anticipé sur la précision de **validation** (patience 8), meilleurs poids restaurés |
| BatchNormalization | momentum 0,9 pour toutes les architectures qui en ont |
| Graine | fixée pour Python, NumPy et TensorFlow (`--seed`) |

Le jeu de **test** n'est utilisé qu'**une fois**, à la fin de chaque entraînement. Aucun choix (architecture, époques, hyperparamètres) n'est fait en le regardant.

## 4. Quantification — `quantize.py`

- Int8 complet post-entraînement (poids, activations, entrée, sortie), sans réentraînement.
- Lot figé à 1.
- Calibration : 300 exemples du jeu d'**entraînement**, tirage figé (graine 0).
- Évaluation int8 avec les noyaux de **référence** TFLite (mêmes arrondis que la carte).
- 20 vecteurs de test tirés avec une graine figée (1) pour la validation sur carte.

## 5. Mesure sur la carte — `bench_board.py`

| Point | Règle |
|---|---|
| Carte | NUCLEO-F446RE, 180 MHz (PLL + over-drive), caches flash et prefetch activés |
| Logiciel | TFLite Micro + CMSIS-NN, **même arbre `tflm/` pour tous les essais** : ne pas relancer `setup_tflm.sh` pendant la phase 1 (le commit utilisé est noté dans `tflm/VERSION` pour les prochaines générations) |
| Compilation | `arm-none-eabi-gcc`, `-O2`, options du Makefile inchangées |
| Opérations | même ensemble de 8 opérations pour tous les modèles (Conv2D, DepthwiseConv2D, MaxPool, AveragePool, Mean, Reshape, FullyConnected, Softmax), pour que la flash du firmware soit comparable |
| Arène | 48 Ko réservés pour pouvoir **mesurer** aussi les modèles hors budget ; la RAM réellement utilisée est comparée aux 40 Ko |
| Quels runs | la **graine 0** de chaque architecture : latence et mémoire dépendent de la forme du réseau, pas des valeurs des poids |
| Condition de validité | **20 / 20 sorties identiques au PC à l'octet près**, sinon la mesure est rejetée |
| Latence | moyenne des cycles DWT de `Invoke()` sur les 20 inférences, ramenée en ms à 180 MHz |

Pour vérifier l'hypothèse « la latence ne dépend pas des poids », mesurer une fois une même architecture avec deux graines : l'écart doit être négligeable.

## 6. Ce qui est mesuré

| Catégorie | Mesure | Source |
|---|---|---|
| Précision | test float32 et **int8**, rappel par classe, matrice de confusion | `train.py`, `quantize.py` |
| Robustesse | moyenne et écart-type sur 3 graines | `summarize.py` |
| Taille | paramètres, octets du modèle int8, flash du firmware | `quantize.py`, `bench_board.py` |
| Mémoire | arène utilisée, RAM statique du firmware | `bench_board.py` |
| Calcul | MACs, cycles, ms, profil par couche, surcoût de l'interpréteur | `export_to_c.py`, carte |

Tout est enregistré dans `runs/<arch>_s<graine>/metrics.json`, puis rassemblé par `summarize.py`.

## 7. Règle de décision (fixée avant les mesures)

1. **Éliminer** les modèles hors budget, et les mesures non validées à l'octet près.
2. **Tracer** la précision int8 (moyenne ± écart-type) en fonction de la latence, et identifier la **frontière de Pareto** : les modèles qu'aucun autre ne bat à la fois en précision et en vitesse.
3. **Retenir** le modèle le plus précis dans le budget. Si d'autres sont à moins d'un écart-type de lui, prendre **le plus rapide** de ceux-là.

`summarize.py` applique cette règle automatiquement.

## 8. Architectures candidates — `models.py`

Mêmes entrée (49 × 10 × 1) et sortie (12 classes) pour toutes. Valeurs ci-dessous calculées sur les modèles quantifiés (elles ne dépendent pas des données).

| Nom | Idée testée | Paramètres | MACs | Modèle int8 |
|---|---|---|---|---|
| `baseline` | référence actuelle : conv 3×3 (8 puis 16 canaux) + max-pooling | 5 868 | 178 128 | 10,3 Ko |
| `baseline_s2` | même réseau, première conv avec un **pas de 2** | 5 868 | 157 608 | 10,2 Ko |
| `cnn_large` | CNN plus large, canaux multiples de 8, global average pooling | 14 684 | 815 568 | 21,0 Ko |
| `tcnn` | **conv temporelle** : les 10 MFCC deviennent 10 canaux, plus de couche à canal unique | 16 780 | 251 136 | 25,6 Ko |
| `dscnn_xs` | DS-CNN réduit : conv d'entrée à pas de 2 + 3 blocs depthwise / pointwise, 32 canaux | 6 508 | 652 384 | 20,6 Ko |
| `dscnn_s` | DS-CNN « small » de référence (MLPerf Tiny) : 64 canaux, 4 blocs | 24 332 | 2 656 768 | 48,1 Ko |

Hypothèses à vérifier avec les mesures :
- `baseline_s2` devrait être nettement plus rapide que `baseline` : la première conv produit 4 fois moins de sorties.
- `tcnn` devrait avoir une bonne efficacité en cycles par MAC, puisqu'aucune couche n'a un seul canal d'entrée.
- `dscnn_s` risque de dépasser le budget de 20 ms ; il sert de référence de précision.

## 9. Déroulement

```bash
cd AI_speech_detection            # dossier qui contient les scripts de la phase 1
python -m pip install pyserial    # une fois, pour bench_board.py

# 1. Données (une seule fois, quelques minutes)
python prepare_dataset.py --zip "/chemin/vers/speech_commands_v0.02.zip"

# 2. Entraînement + quantification : 6 architectures x 3 graines
./run_phase1.sh

# 3. Mesure sur la carte (graine 0 de chaque architecture)
python bench_board.py --run runs/baseline_s0
python bench_board.py --run runs/baseline_s2_s0
python bench_board.py --run runs/cnn_large_s0
python bench_board.py --run runs/tcnn_s0
python bench_board.py --run runs/dscnn_xs_s0
python bench_board.py --run runs/dscnn_s_s0

# 4. Synthèse et décision
python summarize.py
```

**Organisation des résultats :**

```
features_v1.npz, features_v1_meta.json     données figées
runs/<arch>_s<graine>/
    model.keras                     modèle entraîné
    metrics.json                    toutes les mesures du run
    confusion_matrix.png            float32
    model_int8.tflite               modèle pour la carte
    quant_params.json, board_test_vectors.npz
    confusion_matrix_int8.png
    board_log.txt                   sortie complète du port série    (graine 0)
    board_layers.csv                profil par couche                (graine 0)
resultats_runs.csv                  une ligne par run
resultats.csv                       une ligne par architecture
pareto.png                          précision / latence, frontière de Pareto, choix
```

## 10. Ce qui ne doit pas changer pendant la phase 1

`features.py` · `features_v1.npz` · la recette de `train.py` · `quantize.py` · le dossier `tflm/` · le Makefile et `board.c` · la liste d'opérations et l'arène de `main.cc`.

Une nouvelle architecture s'ajoute **uniquement** dans `models.py`, puis suit les étapes 2 à 4.
