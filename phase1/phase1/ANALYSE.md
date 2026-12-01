# Phase 1 — Analyse des résultats

Ce document interprète les mesures de [RESULTATS.md](RESULTATS.md) (généré par `make_report.py`). Les chiffres viennent de ce fichier ; seuls les calculs de la section 5 (réajustement du modèle de coût) ont été faits à part, sur les `board_layers.csv`.

## En bref

- **`tcnn` est retenu** : 91,39 % ± 0,68 en int8, **5,68 ms**, 4,7 Ko d'arène. Il est à égalité statistique avec `cnn_large` (91,47 % ± 0,58, écart 0,08 pt) mais **2,8 fois plus rapide**.
- **Le choix ne dépend pas du jeu utilisé pour décider.** Sur la validation, `tcnn` est le meilleur modèle dans le budget sans ambiguïté (93,34 % en moyenne, contre 92,21 % pour `cnn_large`).
- **Les MACs ne prédisent pas la latence.** `dscnn_xs` fait 20 % de MACs en moins que `cnn_large` mais il est 1,6 fois plus lent, et sort du budget.
- **Deux opérations coûtent beaucoup plus que leurs calculs** : la convolution depthwise (≈ 11,6 cycles/MAC) et surtout `MEAN` (≈ 245 cycles par valeur moyennée), qui prend 15 % du temps de `tcnn` et 21 % de celui de `dscnn_xs`.
- **Corrigé après coup :** en remplaçant `MEAN` par un average pooling équivalent, `tcnn` passe de 5,68 à **4,85 ms (−15 %)**, sans réentraînement et sans perte de précision (section 3.1). Ce modèle, `tcnn_ap`, sert de base pour la suite.
- **La quantification int8 est presque gratuite** : écart moyen float → int8 ≤ 0,46 pt par architecture. Les 6 mesures sur carte sont identiques au PC à l'octet près (20 / 20).
- **Seule la latence limite.** L'arène la plus grande fait 22,3 Ko (budget 40 Ko) et le plus gros modèle 48,1 Ko (budget 256 Ko).

## 1. La décision

| | `tcnn` | `cnn_large` |
|---|---|---|
| Précision int8 (test, 3 graines) | 91,39 % ± 0,68 | 91,47 % ± 0,58 |
| Précision float (validation, 3 graines) | **93,34 %** | 92,21 % |
| Latence | **5,68 ms** | 15,74 ms |
| MACs | 251 k | 816 k |
| Arène | 4,7 Ko | 8,4 Ko |
| Modèle int8 | 25,6 Ko | 21,0 Ko |

La règle du protocole (le plus précis dans le budget, ou le plus rapide parmi ceux à moins d'un écart-type) désigne `tcnn`. L'écart de précision avec `cnn_large` (0,08 pt) est huit fois plus petit que l'écart-type entre graines : les deux modèles ne sont pas distinguables sur ce critère, alors que `tcnn` est 2,8 fois plus rapide.

La règle s'appuie sur le jeu de test, ce que le README signale comme limite. Le classement sur la validation donne le même résultat, avec une marge plus nette : le choix n'est donc pas un artefact du jeu de test. Pour les variantes de `tcnn`, la sélection se fera sur la validation.

Avec 5,68 ms pour un budget de 20 ms, il reste environ **3,5 fois de marge**, à utiliser pour les variantes et pour les MFCC sur la carte (phase 3).

## 2. Les hypothèses de départ

| Hypothèse | Résultat | Verdict |
|---|---|---|
| `baseline_s2` nettement plus rapide que `baseline` | 4,60 ms contre 7,77 ms (−41 %). La première conv passe de 727 k à 189 k cycles (÷ 3,9), proche du ÷ 4 attendu sur les valeurs de sortie. La précision ne baisse pas (+0,9 pt). | **confirmée** |
| `tcnn` efficace en cycles par MAC | 4,07 cycles/MAC au total, de 3,0 à 5,5 par convolution, contre 7,85 pour `baseline`. | **confirmée** |
| `dscnn_s` le plus précis, mais hors budget | Hors budget (71,6 ms), mais **pas le plus précis** : 91,05 % ± 1,07, derrière `cnn_large` et `tcnn`. | **en partie fausse** |

Résultat imprévu : `dscnn_xs` sort aussi du budget (25,7 ms), alors qu'il a moins de MACs que `cnn_large`. La section 3 explique pourquoi.

## 3. Pourquoi les MACs ne prédisent pas la latence

| Architecture | MACs | Latence | Cycles / MAC |
|---|---|---|---|
| `cnn_large` | 816 k | 15,74 ms | **3,47** |
| `tcnn` | 251 k | 5,68 ms | 4,07 |
| `dscnn_s` | 2 657 k | 71,57 ms | 4,85 |
| `baseline_s2` | 158 k | 4,60 ms | 5,25 |
| `dscnn_xs` | 652 k | 25,67 ms | 7,08 |
| `baseline` | 178 k | 7,77 ms | 7,85 |

D'un modèle à l'autre, le coût d'un MAC varie d'un facteur 2,3. Le profil par couche montre trois causes.

**Les couches avec peu de calcul par sortie.** Une conv 3×3 avec 1 canal d'entrée ne fait que 9 MACs par valeur de sortie : le coût fixe par sortie (biais, requantification, préparation des données) domine, d'où 16 à 21 cycles/MAC. `tcnn` évite ce cas en traitant les 10 MFCC comme des canaux : sa conv la moins efficace est à 5,45 cycles/MAC. `baseline_s2` le réduit autrement, en divisant par 4 le nombre de sorties de cette couche.

**La convolution depthwise.** Elle fait aussi 9 MACs par sortie (un filtre 3×3 par canal) et coûte 11,5 à 11,7 cycles/MAC. Dans `dscnn_xs`, les 3 couches depthwise représentent 17 % des MACs mais 27 % du temps. C'est l'inverse de leur réputation sur les gros processeurs : la depthwise réduit beaucoup les calculs, mais ici le coût par sortie reste.

**L'opération `MEAN` (global average pooling).** Elle ne fait aucun MAC, mais coûte **entre 242 et 252 cycles par valeur moyennée**, de façon très régulière sur les 4 modèles qui l'utilisent :

| Modèle | Valeurs moyennées | Cycles `MEAN` | Part du temps |
|---|---|---|---|
| `tcnn` | 624 | 157 k | 15,4 % |
| `cnn_large` | 768 | 191 k | 6,8 % |
| `dscnn_xs` | 4 000 | 978 k | 21,2 % |
| `dscnn_s` | 8 000 | 1 936 k | 15,0 % |

C'est 16 à 31 fois plus cher par valeur d'entrée que le `MAX_POOL_2D` (8 à 15 cycles par valeur) mesuré dans les mêmes modèles. L'explication : `MEAN` passe par le noyau générique de TFLite Micro, alors que les pooling 2D utilisent les noyaux optimisés de CMSIS-NN. La section 3.1 le confirme par la mesure.

Conséquence directe : sans `MEAN`, `dscnn_xs` passerait de 25,7 ms à environ 20,2 ms, à la limite du budget. Sa sortie du budget vient autant de cette opération que de son architecture.

### 3.1 Vérification : `tcnn_ap`

Une moyenne sur toute la durée peut s'écrire de deux façons dans Keras, qui calculent exactement la même chose :

- `GlobalAveragePooling2D`, qui devient `MEAN` dans le modèle TFLite ;
- `AveragePooling2D` avec une fenêtre couvrant toute la durée (13 × 1), qui devient `AVERAGE_POOL_2D`.

Ces couches n'ont pas de poids. `tcnn_ap` est donc `tcnn` réécrit avec la seconde forme, avec les poids de `tcnn_s0` recopiés tels quels, **sans réentraînement** (`make_tcnn_ap.py`). En float, les sorties des deux modèles sont identiques sur tout le jeu de test.

| | `tcnn` (graine 0) | `tcnn_ap` (mêmes poids) |
|---|---|---|
| Opération de moyenne | `MEAN` | `AVERAGE_POOL_2D` |
| Cycles de cette opération | 156 977 | **7 443** (÷ 21) |
| Cycles par valeur moyennée | 252 | 12 |
| Cycles par inférence | 1 023 171 | **873 579** |
| Latence | 5,68 ms | **4,85 ms (−15 %)** |
| Précision test float32 | 91,25 % | 91,25 % |
| Précision test int8 | 90,90 % | 90,84 % |
| Sorties identiques au PC | 20 / 20 | 20 / 20 |

- **Le gain correspond à ce que le profil annonçait** : les convolutions ne bougent pas (±20 cycles), toute la différence vient de la moyenne, qui coûte maintenant autant par valeur que le max-pooling.
- **La précision ne change pas** : 0,06 point d'écart en int8, soit environ 3 exemples sur 4 890, dû aux arrondis int8 différents des deux noyaux. C'est dix fois moins que la variation entre graines.
- **Les convolutions font maintenant 98 % du temps** de `tcnn_ap`. Les prochains gains de latence ne pourront venir que de la forme des convolutions.

Ce test ne vaut que pour la graine 0. Les poids ne changeant rien au coût de la moyenne, le résultat s'applique aux autres graines.

## 4. Précision

**Quantification.** L'écart moyen float → int8 va de −0,07 pt (`dscnn_s`) à −0,46 pt (`baseline_s2`), et ne dépasse jamais 0,61 pt sur un run. Pour `tcnn`, il est de −0,12 pt, et 98,4 % des prédictions int8 sont identiques à celles du float (graine 0). La calibration sur 300 exemples suffit.

**Variabilité entre graines.** Elle est du même ordre que les écarts entre les meilleurs modèles (σ de 0,36 à 1,47 pt). `dscnn_xs` est le plus instable : de 89,02 % à 91,96 % selon la graine. D'où l'intérêt des 3 graines : avec une seule, le classement entre `tcnn`, `cnn_large` et les DS-CNN aurait pu s'inverser.

**Arrêts précoces.** Plusieurs runs s'arrêtent tôt : la meilleure époque de `tcnn_s0` est la 16ᵉ, celles des DS-CNN entre la 16ᵉ et la 30ᵉ. La graine la plus faible de `tcnn` est justement celle qui s'arrête le plus tôt. Avec un taux d'apprentissage fixe et une patience de 8, une partie de la variance vient peut-être de l'entraînement plutôt que de l'architecture. Une décroissance du taux d'apprentissage est une piste pour les variantes (à choisir sur la validation).

**Par classe.** `unknown` est de loin la classe la plus difficile pour tous les modèles (59 à 81 %), suivie de `go` et `down`. `tcnn` a le meilleur rappel sur `unknown` (81,3 %) et `off` (93,6 %). Son point faible relatif est `silence` : 90,8 % contre 95,8 % pour `cnn_large`. C'est à surveiller pour le temps réel, où le modèle verra surtout du silence et du bruit.

## 5. Ce que les mesures disent du modèle de coût (aperçu de la phase 2)

La formule issue de la baseline (cycles ≈ 1,75 × MACs + 171 × sorties) prédit bien les convolutions de la baseline, mais pas les autres types de couches :

| Type de couche | Écart de la formule | Lecture |
|---|---|---|
| Conv « classique » (im2col) | −12 % à +37 % | même famille, coefficients à réajuster |
| Conv 1×1 | +50 % à +95 % | CMSIS-NN a un noyau 1×1 dédié, sans im2col : moins de coût fixe par sortie |
| Depthwise | +77 % à +80 % | autre noyau, autre coût par sortie |
| `MEAN`, pooling | non couverts | coût linéaire en nombre de valeurs (≈ 245 cycles par valeur pour `MEAN`) |

Un réajustement rapide sur les 13 convolutions classiques des 6 modèles, avec validation en laissant une architecture de côté à chaque fois :

| Modèle | Erreur moyenne | Erreur max |
|---|---|---|
| a × MACs + b × sorties | 12,9 % | 25 % |
| a × MACs + b × sorties + c × positions | **6,3 %** | 16 % |

Les « positions » sont les positions spatiales de sortie (sorties ÷ canaux de sortie). Ce terme représente la préparation des données (im2col), faite une fois par position et partagée entre tous les canaux de sortie. Avec les trois termes : cycles ≈ 2,17 × MACs + 109 × sorties + 480 × positions.

Ces chiffres sont un premier aperçu. La phase 2 devra : un jeu de coefficients par type de couche (conv classique, 1×1, depthwise, pooling, `MEAN`, fully-connected), la validation par architecture laissée de côté sur la latence totale de chaque modèle, et un graphique prédit / mesuré.

## 6. Ce qui reste à vérifier

- **La latence ne dépend pas des poids.** Le protocole prévoit de le vérifier en mesurant une architecture avec deux graines. Ce n'est pas encore fait.
- ~~**Le coût de `MEAN`.**~~ Vérifié avec `tcnn_ap` (section 3.1).

## 7. Suites

1. ~~**Remplacer `MEAN` par `AVERAGE_POOL_2D`**~~ : fait, `tcnn_ap` (−15 % de latence, précision inchangée).
2. **Variantes de `tcnn_ap`**, choisies sur la validation : largeur, profondeur, dilatation, taille des noyaux, et décroissance du taux d'apprentissage. Le budget laisse environ 4 fois de marge.
3. **Phase 2** : modèle de coût par type de couche, comme décrit en section 5, puis utilisation pour éliminer les variantes trop lentes avant de les entraîner.
4. **Phase 3** : MFCC sur la carte. Leur coût s'ajoutera aux 5,7 ms ; avec une inférence toutes les 100 ms, la marge reste large.
