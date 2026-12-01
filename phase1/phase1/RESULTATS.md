# Phase 1 — Résultats

*Généré automatiquement par `make_report.py` le 20/11/2026 à 15:44, à partir des mesures de `runs/`. Ne pas modifier à la main : relancer le script.*

Protocole : voir [PROTOCOLE.md](PROTOCOLE.md). Présentation de la phase : [README.md](README.md).

## Conditions

| | |
|---|---|
| Tâche | 12 classes : `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`, `silence`, `unknown` |
| Découpage | par locuteur (listes officielles) |
| Exemples | entraînement 73846 (avec la copie augmentée), validation 4445, test 4890 |
| Runs | 18 (6 architectures) |
| Budget | ≤ 20 ms, arène ≤ 40 Ko, modèle ≤ 256 Ko |
| Carte | NUCLEO-F446RE, Cortex-M4 à 180 MHz, TensorFlow Lite Micro + CMSIS-NN |

## Décision

**Modèle retenu : `tcnn`** — précision int8 91,39 % ± 0,68, latence 5,68 ms sur la carte.

Le plus précis dans le budget est `cnn_large` (91,47 % ± 0,58) ; `tcnn` est à moins d'un écart-type de lui et plus rapide, il est donc retenu selon la règle du protocole.
Modèles statistiquement à égalité avec le plus précis : `tcnn`, `cnn_large`.

- Frontière de Pareto : `baseline_s2`, `tcnn`, `cnn_large`
- Hors budget : `dscnn_xs`, `dscnn_s`

![Précision et latence des architectures](pareto.png)

## Comparaison des architectures

Précision : jeu de test, moyenne ± écart-type sur les graines. Mesures sur carte : graine 0.

| Architecture | Paramètres | MACs | Modèle int8 | Précision float32 | Précision int8 | Latence | Cycles / MAC | Arène | Budget |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_s2` | 5 868 | 157 608 | 10,2 Ko | 83,07 % | 82,61 % ± 0,36 | 4,60 ms | 5,25 | 4,6 Ko | oui |
| **`tcnn`** | 16 780 | 251 136 | 25,6 Ko | 91,51 % | 91,39 % ± 0,68 | 5,68 ms | 4,07 | 4,7 Ko | oui |
| `baseline` | 5 868 | 178 128 | 10,3 Ko | 82,00 % | 81,72 % ± 0,50 | 7,77 ms | 7,85 | 6,3 Ko | oui |
| `cnn_large` | 14 684 | 815 568 | 21,0 Ko | 91,66 % | 91,47 % ± 0,58 | 15,74 ms | 3,47 | 8,4 Ko | oui |
| `dscnn_xs` | 6 508 | 652 384 | 20,6 Ko | 90,53 % | 90,45 % ± 1,47 | 25,67 ms | 7,08 | 11,4 Ko | **non** |
| `dscnn_s` | 24 332 | 2 656 768 | 48,1 Ko | 91,12 % | 91,05 % ± 1,07 | 71,57 ms | 4,85 | 22,3 Ko | **non** |

## Détail par graine

| Run | Validation (float) | Test float32 | Test int8 | Écart int8 | Époques (meilleure) |
|---|---|---|---|---|---|
| `baseline_s0` | 83,37 % | 81,78 % | 81,86 % | +0,08 pt | 50 (49) |
| `baseline_s1` | 84,41 % | 82,45 % | 82,13 % | -0,33 pt | 48 (40) |
| `baseline_s2` | 82,79 % | 81,76 % | 81,17 % | -0,59 pt | 50 (48) |
| `baseline_s2_s0` | 84,88 % | 83,23 % | 82,62 % | -0,61 pt | 50 (49) |
| `baseline_s2_s1` | 84,70 % | 83,37 % | 82,97 % | -0,41 pt | 50 (48) |
| `baseline_s2_s2` | 83,44 % | 82,60 % | 82,25 % | -0,35 pt | 50 (48) |
| `cnn_large_s0` | 92,24 % | 91,55 % | 91,39 % | -0,16 pt | 38 (30) |
| `cnn_large_s1` | 92,22 % | 92,23 % | 92,09 % | -0,14 pt | 48 (40) |
| `cnn_large_s2` | 92,17 % | 91,21 % | 90,94 % | -0,27 pt | 40 (32) |
| `dscnn_s_s0` | 93,30 % | 91,19 % | 91,19 % | +0,00 pt | 27 (19) |
| `dscnn_s_s1` | 93,30 % | 92,09 % | 92,04 % | -0,04 pt | 29 (21) |
| `dscnn_s_s2` | 92,58 % | 90,08 % | 89,92 % | -0,16 pt | 24 (16) |
| `dscnn_xs_s0` | 91,11 % | 89,16 % | 89,02 % | -0,14 pt | 34 (26) |
| `dscnn_xs_s1` | 92,01 % | 91,78 % | 91,96 % | +0,18 pt | 38 (30) |
| `dscnn_xs_s2` | 91,90 % | 90,65 % | 90,37 % | -0,29 pt | 28 (20) |
| `tcnn_s0` | 92,80 % | 91,25 % | 90,90 % | -0,35 pt | 24 (16) |
| `tcnn_s1` | 93,97 % | 92,15 % | 92,17 % | +0,02 pt | 47 (39) |
| `tcnn_s2` | 93,25 % | 91,12 % | 91,10 % | -0,02 pt | 39 (31) |

## Rappel par classe (int8, moyenne sur les graines)

| Classe | `baseline_s2` | `tcnn` | `baseline` | `cnn_large` | `dscnn_xs` | `dscnn_s` |
|---|---|---|---|---|---|---|
| `yes` | 93,3 % | 96,3 % | 90,9 % | 96,7 % | 96,3 % | 96,7 % |
| `no` | 87,2 % | 94,3 % | 84,5 % | 95,6 % | 93,1 % | 96,0 % |
| `up` | 83,3 % | 90,8 % | 79,4 % | 92,8 % | 91,0 % | 91,5 % |
| `down` | 82,3 % | 89,0 % | 82,3 % | 88,5 % | 88,7 % | 88,0 % |
| `left` | 86,6 % | 94,2 % | 84,7 % | 94,5 % | 93,7 % | 95,1 % |
| `right` | 86,8 % | 94,6 % | 85,8 % | 94,8 % | 92,9 % | 94,7 % |
| `on` | 84,9 % | 91,6 % | 87,6 % | 91,2 % | 90,2 % | 92,5 % |
| `off` | 76,5 % | 93,6 % | 79,9 % | 89,6 % | 91,9 % | 92,2 % |
| `stop` | 83,6 % | 92,5 % | 83,7 % | 92,9 % | 92,7 % | 90,7 % |
| `go` | 76,5 % | 87,7 % | 72,9 % | 86,2 % | 89,4 % | 86,2 % |
| `silence` | 90,1 % | 90,8 % | 89,5 % | 95,8 % | 90,2 % | 89,1 % |
| `unknown` | 59,7 % | 81,3 % | 59,5 % | 78,8 % | 75,2 % | 79,8 % |

Matrice de confusion du modèle retenu (graine 0, int8) :

![Matrice de confusion tcnn](runs/tcnn_s0/confusion_matrix_int8.png)

## Profils par couche sur la carte

Moyenne sur 20 inférences, graine 0. La dernière colonne est l'aperçu du modèle de coût issu de la baseline (cycles ≈ 1,75 × MACs + 171 × sorties), appliqué aux convolutions ; sa validation complète est l'objet de la phase 2.

### `baseline_s2`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | CONV_2D | 3x3, 1->8 ch | 9 000 | 1 000 | 188 818 | 22,8 % | 20,98 | 186 750 (-1 %) |
| 1 | CONV_2D | 3x3, 8->16 ch | 144 000 | 2 000 | 595 743 | 72,1 % | 4,14 | 594 000 (-0 %) |
| 2 | MAX_POOL_2D | 12x2x16 | – | 384 | 18 920 | 2,3 % | – | – |
| 3 | RESHAPE | 384 | – | 384 | 814 | 0,1 % | – | – |
| 4 | FULLY_CONNECTED | 384->12 | 4 608 | 12 | 15 100 | 1,8 % | 3,28 | – |
| 5 | SOFTMAX | 12 | – | 12 | 7 317 | 0,9 % | – | – |

### `tcnn`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | RESHAPE | 49x1x10 | – | 490 | 898 | 0,1 % | – | – |
| 1 | CONV_2D | 3x1, 10->32 ch | 24 000 | 800 | 130 744 | 12,8 % | 5,45 | 178 800 (+37 %) |
| 2 | CONV_2D | 3x1, 32->32 ch | 76 800 | 800 | 254 492 | 24,9 % | 3,31 | 271 200 (+7 %) |
| 3 | CONV_2D | 3x1, 32->48 ch | 59 904 | 624 | 196 922 | 19,3 % | 3,29 | 211 536 (+7 %) |
| 4 | CONV_2D | 3x1, 48->48 ch | 89 856 | 624 | 270 989 | 26,5 % | 3,02 | 263 952 (-3 %) |
| 5 | MEAN | 48 | – | 48 | 156 977 | 15,4 % | – | – |
| 6 | FULLY_CONNECTED | 48->12 | 576 | 12 | 3 769 | 0,4 % | 6,54 | – |
| 7 | SOFTMAX | 12 | – | 12 | 7 199 | 0,7 % | – | – |

### `baseline`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | CONV_2D | 3x3, 1->8 ch | 35 280 | 3 920 | 727 632 | 52,0 % | 20,62 | 732 060 (+1 %) |
| 1 | MAX_POOL_2D | 24x5x8 | – | 960 | 58 161 | 4,2 % | – | – |
| 2 | CONV_2D | 3x3, 8->16 ch | 138 240 | 1 920 | 569 963 | 40,8 % | 4,12 | 570 240 (+0 %) |
| 3 | MAX_POOL_2D | 12x2x16 | – | 384 | 18 927 | 1,4 % | – | – |
| 4 | RESHAPE | 384 | – | 384 | 803 | 0,1 % | – | – |
| 5 | FULLY_CONNECTED | 384->12 | 4 608 | 12 | 15 105 | 1,1 % | 3,28 | – |
| 6 | SOFTMAX | 12 | – | 12 | 7 406 | 0,5 % | – | – |

### `cnn_large`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | CONV_2D | 3x3, 1->16 ch | 18 000 | 2 000 | 280 563 | 9,9 % | 15,59 | 373 500 (+33 %) |
| 1 | CONV_2D | 3x3, 16->32 ch | 576 000 | 4 000 | 1 727 705 | 61,0 % | 3,00 | 1 692 000 (-2 %) |
| 2 | MAX_POOL_2D | 12x2x32 | – | 768 | 31 075 | 1,1 % | – | – |
| 3 | CONV_2D | 3x3, 32->32 ch | 221 184 | 768 | 590 126 | 20,8 % | 2,67 | 518 400 (-12 %) |
| 4 | MEAN | 32 | – | 32 | 191 191 | 6,8 % | – | – |
| 5 | FULLY_CONNECTED | 32->12 | 384 | 12 | 3 237 | 0,1 % | 8,43 | – |
| 6 | SOFTMAX | 12 | – | 12 | 7 572 | 0,3 % | – | – |

### `dscnn_xs`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | CONV_2D | 10x4, 1->32 ch | 160 000 | 4 000 | 965 190 | 20,9 % | 6,03 | 964 000 (-0 %) |
| 1 | DEPTHWISE_CONV_2D | dw 3x3, 32 ch | 36 000 | 4 000 | 421 471 | 9,1 % | 11,71 | 747 000 (+77 %) |
| 2 | CONV_2D | 1x1, 32->32 ch | 128 000 | 4 000 | 466 663 | 10,1 % | 3,65 | 908 000 (+95 %) |
| 3 | DEPTHWISE_CONV_2D | dw 3x3, 32 ch | 36 000 | 4 000 | 421 491 | 9,1 % | 11,71 | 747 000 (+77 %) |
| 4 | CONV_2D | 1x1, 32->32 ch | 128 000 | 4 000 | 466 668 | 10,1 % | 3,65 | 908 000 (+95 %) |
| 5 | DEPTHWISE_CONV_2D | dw 3x3, 32 ch | 36 000 | 4 000 | 421 459 | 9,1 % | 11,71 | 747 000 (+77 %) |
| 6 | CONV_2D | 1x1, 32->32 ch | 128 000 | 4 000 | 466 670 | 10,1 % | 3,65 | 908 000 (+95 %) |
| 7 | MEAN | 32 | – | 32 | 978 277 | 21,2 % | – | – |
| 8 | FULLY_CONNECTED | 32->12 | 384 | 12 | 3 227 | 0,1 % | 8,40 | – |
| 9 | SOFTMAX | 12 | – | 12 | 7 376 | 0,2 % | – | – |

### `dscnn_s`

| # | Couche | Forme | MACs | Sorties | Cycles | Part | Cycles / MAC | Prédiction (écart) |
|---|---|---|---|---|---|---|---|---|
| 0 | CONV_2D | 10x4, 1->64 ch | 320 000 | 8 000 | 1 582 271 | 12,3 % | 4,94 | 1 928 000 (+22 %) |
| 1 | DEPTHWISE_CONV_2D | dw 3x3, 64 ch | 72 000 | 8 000 | 829 815 | 6,4 % | 11,53 | 1 494 000 (+80 %) |
| 2 | CONV_2D | 1x1, 64->64 ch | 512 000 | 8 000 | 1 507 817 | 11,7 % | 2,94 | 2 264 000 (+50 %) |
| 3 | DEPTHWISE_CONV_2D | dw 3x3, 64 ch | 72 000 | 8 000 | 829 813 | 6,4 % | 11,53 | 1 494 000 (+80 %) |
| 4 | CONV_2D | 1x1, 64->64 ch | 512 000 | 8 000 | 1 507 809 | 11,7 % | 2,94 | 2 264 000 (+50 %) |
| 5 | DEPTHWISE_CONV_2D | dw 3x3, 64 ch | 72 000 | 8 000 | 829 817 | 6,4 % | 11,53 | 1 494 000 (+80 %) |
| 6 | CONV_2D | 1x1, 64->64 ch | 512 000 | 8 000 | 1 507 815 | 11,7 % | 2,94 | 2 264 000 (+50 %) |
| 7 | DEPTHWISE_CONV_2D | dw 3x3, 64 ch | 72 000 | 8 000 | 829 835 | 6,4 % | 11,53 | 1 494 000 (+80 %) |
| 8 | CONV_2D | 1x1, 64->64 ch | 512 000 | 8 000 | 1 507 806 | 11,7 % | 2,94 | 2 264 000 (+50 %) |
| 9 | MEAN | 64 | – | 64 | 1 936 272 | 15,0 % | – | – |
| 10 | FULLY_CONNECTED | 64->12 | 768 | 12 | 4 323 | 0,0 % | 5,63 | – |
| 11 | SOFTMAX | 12 | – | 12 | 7 049 | 0,1 % | – | – |

- Aperçu du modèle de coût, couches CONV_2D : écart absolu moyen 30 %, de -12 % à +95 % (20 couches).
- Aperçu du modèle de coût, couches DEPTHWISE_CONV_2D : écart absolu moyen 79 %, de 77 % à +80 % (7 couches).

