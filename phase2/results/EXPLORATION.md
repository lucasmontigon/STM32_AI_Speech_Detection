# Phase 2 — Exploration des variantes de `tcnn_ap`

*Généré par `explore_tcnn.py`. Ne pas modifier à la main : relancer le script.*

204 variantes, construites avec des poids aléatoires et converties en int8 : latence prédite par le modèle de coût, sans entraînement ni passage sur la carte. 172 tiennent dans le budget de 20 ms.

Référence : `tcnn_ap` est prédit à 4.98 ms (mesuré : 4,85 ms).

![Exploration](explore.png)

## Variantes proposées pour l'entraînement

On part de `tcnn_ap` et on ne change qu'un paramètre à la fois. Après entraînement, on saura ce que chaque direction rapporte en précision pour chaque milliseconde ajoutée, et on pourra combiner les meilleures. Le modèle de coût ne dit rien de la précision : seul l'entraînement le dira.

| Changement | Variante | Largeurs | Profondeur | Noyau | Étages | Latence prédite | Paramètres | MACs |
|---|---|---|---|---|---|---|---|---|
| un 3e étage | `tcnn_v_32_48_d2_k3_s3` | 32 / 48 | 2 | 3 | 3 | 6.58 ms | 30 988 | 347 904 |
| noyau 5 au lieu de 3 | `tcnn_v_32_48_d2_k5_s2` | 32 / 48 | 2 | 5 | 2 | 7.12 ms | 27 148 | 418 176 |
| 3 conv par étage au lieu de 2 | `tcnn_v_32_48_d3_k3_s2` | 32 / 48 | 3 | 3 | 2 | 7.95 ms | 27 084 | 417 792 |
| 2e étage 2 fois plus large | `tcnn_v_32_96_d2_k3_s2` | 32 / 96 | 2 | 3 | 2 | 9.86 ms | 43 084 | 581 184 |

## Frontière (aucune variante plus rapide n'a plus de paramètres)

| Variante | Largeurs | Profondeur | Noyau | Étages | Latence prédite | Paramètres | MACs |
|---|---|---|---|---|---|---|---|
| `tcnn_v_16_32_d1_k3_s2` | 16 / 32 | 1 | 3 | 2 | 1.03 ms | 2 604 | 32 352 |
| `tcnn_v_16_48_d1_k3_s2` | 16 / 48 | 1 | 3 | 2 | 1.28 ms | 3 628 | 42 528 |
| `tcnn_v_16_32_d1_k5_s2` | 16 / 32 | 1 | 5 | 2 | 1.31 ms | 3 948 | 53 664 |
| `tcnn_v_16_32_d1_k3_s3` | 16 / 32 | 1 | 3 | 3 | 1.43 ms | 5 804 | 53 856 |
| `tcnn_v_24_32_d1_k3_s3` | 24 / 32 | 1 | 3 | 3 | 1.74 ms | 6 844 | 69 840 |
| `tcnn_v_16_32_d1_k5_s3` | 16 / 32 | 1 | 5 | 3 | 1.89 ms | 9 196 | 89 504 |
| `tcnn_v_16_48_d1_k3_s3` | 16 / 48 | 1 | 3 | 3 | 2.07 ms | 10 732 | 90 912 |
| `tcnn_v_24_32_d1_k5_s3` | 24 / 32 | 1 | 5 | 3 | 2.33 ms | 10 908 | 116 144 |
| `tcnn_v_24_48_d1_k3_s3` | 24 / 48 | 1 | 3 | 3 | 2.44 ms | 12 156 | 111 888 |
| `tcnn_v_32_32_d1_k5_s3` | 32 / 32 | 1 | 5 | 3 | 2.77 ms | 12 620 | 142 784 |
| `tcnn_v_32_48_d1_k3_s3` | 32 / 48 | 1 | 3 | 3 | 2.81 ms | 13 580 | 132 864 |
| `tcnn_v_16_48_d1_k5_s3` | 16 / 48 | 1 | 5 | 3 | 2.84 ms | 17 196 | 151 136 |
| `tcnn_v_24_64_d1_k3_s3` | 24 / 64 | 1 | 3 | 3 | 3.28 ms | 19 004 | 164 688 |
| `tcnn_v_24_48_d1_k5_s3` | 24 / 48 | 1 | 5 | 3 | 3.39 ms | 19 548 | 186 096 |
| `tcnn_v_32_64_d1_k3_s3` | 32 / 64 | 1 | 3 | 3 | 3.71 ms | 20 812 | 190 656 |
| `tcnn_v_32_48_d1_k5_s3` | 32 / 48 | 1 | 5 | 3 | 3.94 ms | 21 900 | 221 056 |
| `tcnn_v_16_64_d1_k5_s3` | 16 / 64 | 1 | 5 | 3 | 4.03 ms | 27 756 | 230 688 |
| `tcnn_v_24_64_d1_k5_s3` | 24 / 64 | 1 | 5 | 3 | 4.68 ms | 30 748 | 273 968 |
| `tcnn_v_16_96_d1_k3_s3` | 16 / 96 | 1 | 3 | 3 | 4.82 ms | 34 732 | 266 592 |
| `tcnn_v_24_96_d1_k3_s3` | 24 / 96 | 1 | 3 | 3 | 5.38 ms | 37 308 | 302 544 |
| `tcnn_v_32_96_d1_k3_s3` | 32 / 96 | 1 | 3 | 3 | 5.94 ms | 39 884 | 338 496 |
| `tcnn_v_16_48_d2_k5_s3` | 16 / 48 | 2 | 5 | 3 | 7.03 ms | 41 964 | 413 536 |
| `tcnn_v_48_96_d1_k3_s3` | 48 / 96 | 1 | 3 | 3 | 7.06 ms | 45 036 | 410 400 |
| `tcnn_v_16_96_d1_k5_s3` | 16 / 96 | 1 | 5 | 3 | 7.09 ms | 56 556 | 443 552 |
| `tcnn_v_24_96_d1_k5_s3` | 24 / 96 | 1 | 5 | 3 | 7.95 ms | 60 828 | 503 472 |
| `tcnn_v_32_96_d1_k5_s3` | 32 / 96 | 1 | 5 | 3 | 8.82 ms | 65 100 | 563 392 |
| `tcnn_v_48_96_d1_k5_s3` | 48 / 96 | 1 | 5 | 3 | 10.55 ms | 73 644 | 683 232 |
| `tcnn_v_24_64_d2_k5_s3` | 24 / 64 | 2 | 5 | 3 | 11.94 ms | 75 196 | 755 568 |
| `tcnn_v_64_96_d1_k5_s3` | 64 / 96 | 1 | 5 | 3 | 12.29 ms | 82 188 | 803 072 |
| `tcnn_v_16_96_d2_k3_s3` | 16 / 96 | 2 | 3 | 3 | 13.45 ms | 91 628 | 838 752 |
| `tcnn_v_24_96_d2_k3_s3` | 24 / 96 | 2 | 3 | 3 | 14.41 ms | 95 196 | 898 704 |
| `tcnn_v_32_96_d2_k3_s3` | 32 / 96 | 2 | 3 | 3 | 15.51 ms | 99 148 | 968 256 |
| `tcnn_v_16_64_d3_k5_s3` | 16 / 64 | 3 | 5 | 3 | 17.31 ms | 113 388 | 1 113 888 |
| `tcnn_v_24_64_d3_k5_s3` | 24 / 64 | 3 | 5 | 3 | 19.19 ms | 119 644 | 1 237 168 |
| `tcnn_v_16_96_d2_k5_s3` | 16 / 96 | 2 | 5 | 3 | 20.61 ms | 150 828 | 1 397 152 |
| `tcnn_v_24_96_d2_k5_s3` | 24 / 96 | 2 | 5 | 3 | 22.09 ms | 156 732 | 1 497 072 |
| `tcnn_v_32_96_d2_k5_s3` | 32 / 96 | 2 | 5 | 3 | 23.77 ms | 163 276 | 1 612 992 |
| `tcnn_v_48_96_d2_k5_s3` | 48 / 96 | 2 | 5 | 3 | 27.75 ms | 178 284 | 1 892 832 |
| `tcnn_v_64_96_d2_k5_s3` | 64 / 96 | 2 | 5 | 3 | 32.55 ms | 195 852 | 2 236 672 |
| `tcnn_v_16_96_d3_k5_s3` | 16 / 96 | 3 | 5 | 3 | 34.13 ms | 245 100 | 2 350 752 |
| `tcnn_v_24_96_d3_k5_s3` | 24 / 96 | 3 | 5 | 3 | 36.22 ms | 252 636 | 2 490 672 |
| `tcnn_v_32_96_d3_k5_s3` | 32 / 96 | 3 | 5 | 3 | 38.72 ms | 261 452 | 2 662 592 |
| `tcnn_v_48_96_d3_k5_s3` | 48 / 96 | 3 | 5 | 3 | 44.95 ms | 282 924 | 3 102 432 |
| `tcnn_v_64_96_d3_k5_s3` | 64 / 96 | 3 | 5 | 3 | 52.82 ms | 309 516 | 3 670 272 |
