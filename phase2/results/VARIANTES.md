# Phase 2 — Variantes de `tcnn_ap` : prédiction et résultats

*Généré par `check_variants.py`.*

| Variante | Graines | Validation float | Test int8 | Latence prédite | Mesurée | Écart | Gain de validation / ms ajoutée |
|---|---|---|---|---|---|---|---|
| `tcnn_ap (référence)` | 3 | 93,34 ± 0,48 % | 91,39 ± 0,56 % | 4,98 ms | 4,85 ms | +2,6 % | – pt/ms |
| `tcnn_v_32_48_d2_k3_s3` | 3 | 93,21 ± 0,29 % | 91,08 ± 0,47 % | 6,58 ms | 6,54 ms | +0,7 % | -0,08 pt/ms |
| `tcnn_v_32_48_d2_k5_s2` | 3 | 93,64 ± 0,27 % | 92,25 ± 0,48 % | 7,12 ms | 7,18 ms | -0,9 % | 0,13 pt/ms |
| `tcnn_v_32_48_d3_k3_s2` | 3 | 93,77 ± 0,24 % | 92,83 ± 0,52 % | 7,95 ms | 7,76 ms | +2,4 % | 0,15 pt/ms |
| `tcnn_v_32_48_d3_k5_s2` | 3 | 93,72 ± 0,21 % | 92,02 ± 0,93 % | 11,51 ms | 11,63 ms | -1,0 % | 0,06 pt/ms |
| `tcnn_v_32_96_d2_k3_s2` | 3 | 93,15 ± 0,40 % | 91,50 ± 0,42 % | 9,86 ms | 9,72 ms | +1,4 % | -0,04 pt/ms |

**Latence prédite avant entraînement : erreur moyenne 1,3 % (max 2,4 %) sur 5 modèle(s) jamais mesuré(s).**

Référence de précision : `tcnn` sur 3 graines (`tcnn_ap` a les mêmes poids). Une direction n'est intéressante que si son gain dépasse nettement l'écart-type entre graines.
