# Phase 2 — Modèle de coût : résultats

*Généré par `cost_model.py`. Ne pas modifier à la main : relancer le script.*

## Latence des modèles entiers

Validation : chaque modèle est prédit par des coefficients ajustés **sans** lui (ni les modèles de sa famille, comme `tcnn` et `tcnn_ap`).

| Modèle | Mesuré | Prédit (validation) | Écart | Prédit (toutes données) |
|---|---|---|---|---|
| `baseline` | 7,77 ms | 7,57 ms | -2.6 % | 7,61 ms |
| `baseline_s2` | 4,60 ms | 4,49 ms | -2.3 % | 4,53 ms |
| `cnn_large` | 15,74 ms | 16,03 ms | +1.9 % | 16,05 ms |
| `dscnn_s` | 71,57 ms | 79,67 ms | +11.3 % | 71,60 ms |
| `dscnn_xs` | 25,67 ms | 23,08 ms | -10.1 % | 24,74 ms |
| `tcnn` | 5,68 ms | 5,92 ms | +4.2 % | 5,80 ms |
| `tcnn_ap` | 4,85 ms | 5,09 ms | +4.8 % | 4,98 ms |

**Erreur absolue moyenne : 5,3 %** (max 11,3 %).

![Prédit / mesuré](pred_vs_mes.png)

## Erreur par type de couche

| Type | Couches | Formule v1 (baseline) | Validation | Toutes données |
|---|---|---|---|---|
| `conv` | 17 | 10,5 % (max 37 %) | 5,5 % (max 19 %) | 3,6 % (max 17 %) |
| `conv_1x1` | 7 | 69,2 % (max 95 %) | 21,8 % (max 24 %) | 0,0 % (max 0 %) |
| `dw` | 7 | 78,8 % (max 80 %) | 1,6 % (max 2 %) | 0,8 % (max 1 %) |
| `fc` | 7 | – | 0,2 % (max 0 %) | 0,1 % (max 0 %) |
| `pool` | 5 | – | 31,8 % (max 69 %) | 16,4 % (max 34 %) |
| `mean` | 4 | – | 1,9 % (max 3 %) | 1,4 % (max 2 %) |
| `softmax` | 7 | – | 2,3 % (max 4 %) | 1,8 % (max 4 %) |
| `reshape` | 4 | – | 7,1 % (max 10 %) | 5,0 % (max 6 %) |

## Coefficients (ajustés sur toutes les données)

| Type | Formes différentes | Cycles = |
|---|---|---|
| `conv` | 13 | 2,31 × macs + 88,85 × outputs + 605,22 × positions |
| `conv_1x1` | 2 | 2,24 × macs + 44,86 × outputs |
| `dw` | 2 | 11,62 × macs + 0,00 × outputs |
| `fc` | 4 | 2,81 × macs + 179,43 × outputs |
| `pool` | 5 | 9,82 × inputs + 0,00 × outputs |
| `mean` | 4 | 246,67 × inputs |
| `softmax` | 1 | 7 300 |
| `reshape` | 2 | 847 |

Plus un surcoût fixe de l'interpréteur : 1 230 cycles par inférence.
