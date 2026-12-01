# Phase 2 — Prédire la latence d'un réseau sans l'exécuter sur la carte

La phase 1 a montré que **le nombre de MACs ne prédit pas la latence** : selon le modèle, un MAC coûte de 3,5 à 7,9 cycles. La phase 2 construit un **modèle de coût** qui, à partir du seul fichier `.tflite`, prédit le nombre de cycles de chaque couche et du réseau entier sur la NUCLEO-F446RE.

**En bref :**
- le modèle de coût prédit chaque réseau de la phase 1 à **5,3 % près** sans l'avoir vu, et **5 nouveaux réseaux à 1,3 % près, avant même qu'ils existent** ;
- 204 variantes de `tcnn_ap` ont été évaluées en quelques minutes sans entraînement, 5 entraînées ;
- **modèle retenu : `tcnn_v_32_48_d2_k5_s2`** (noyau de 5), 7,18 ms, 93,64 % en validation, 92,25 % sur le test en int8.

- **Modèle de coût :** [results/RESULTATS.md](results/RESULTATS.md), généré par `cost_model.py`
- **Exploration :** [results/EXPLORATION.md](results/EXPLORATION.md), généré par `explore_tcnn.py`
- **Variantes entraînées :** [results/VARIANTES.md](results/VARIANTES.md), généré par `check_variants.py`

## À quoi ça sert

- **Trier des architectures avant de les entraîner** : une variante trop lente est éliminée en une seconde, sans entraînement ni passage sur la carte.
- **Comprendre où part le temps** : chaque coefficient a un sens physique (coût d'un MAC, coût fixe par sortie, coût de préparation des données).
- **Le même principe qu'en conception de processeur** : estimer les performances d'un matériel ou d'un logiciel avant de pouvoir le mesurer.

## La méthode

### 1. Les données

Pour chaque modèle mesuré en phase 1 (les 6 architectures et `tcnn_ap`) :

- `board_layers.csv` donne les **cycles mesurés** de chaque couche sur la carte (moyenne de 20 inférences) ;
- `model_int8.tflite` donne la **forme** de chaque couche : dimensions d'entrée et de sortie, taille du noyau, nombre de canaux.

Le script lit les deux et vérifie qu'ils correspondent couche par couche (même opération, même nombre de MACs).

### 2. Un modèle par type de couche

CMSIS-NN utilise un code différent pour chaque type de couche. Une seule formule pour toutes ne peut donc pas marcher : c'est ce qu'avait montré la formule de la version 1, fausse de +80 % sur les convolutions depthwise. Chaque type a ses propres termes :

| Type | Cycles ≈ | Ce que représente chaque terme |
|---|---|---|
| conv (avec im2col) | a × MACs + b × sorties + c × positions | calcul ; biais et requantification de chaque valeur de sortie ; copie de la fenêtre d'entrée, une fois par position et partagée entre les canaux de sortie |
| conv 1×1 | a × MACs + b × sorties | noyau dédié, sans copie de fenêtre |
| depthwise | a × MACs + b × sorties | noyau dédié |
| fully-connected | a × MACs + b × sorties | |
| pooling (max, average) | a × entrées + b × sorties | lecture de chaque valeur d'entrée |
| `MEAN` | a × entrées | noyau générique, lent |
| softmax, reshape | constante | |

Les « positions » sont les positions spatiales de sortie : le nombre de valeurs de sortie divisé par le nombre de canaux de sortie.

### 3. L'ajustement

Pour chaque type, on cherche les coefficients qui collent le mieux aux mesures, avec trois précautions :

- **Chaque forme de couche ne compte qu'une fois.** Les DS-CNN répètent 3 ou 4 fois le même bloc, et `tcnn_ap` a les mêmes convolutions que `tcnn`. Sans cette précaution, ces couches pèseraient plusieurs fois dans l'ajustement.
- **On minimise l'erreur relative**, pas l'erreur en cycles : une petite couche compte autant qu'une grosse.
- **Coefficients positifs ou nuls** : un coût négatif n'aurait pas de sens physique.

Si un type a moins de formes différentes que de termes, on ne garde que les premiers termes (on ne peut pas ajuster 2 inconnues avec 1 seul point).

### 4. La validation

Un modèle qui reproduit les données ayant servi à l'ajuster ne prouve rien. La vraie question : **prédit-il un réseau qu'il n'a jamais vu ?**

Pour chaque architecture, on ajuste donc les coefficients **sans elle**, puis on prédit sa latence et on compare à la mesure. C'est la validation en laissant une architecture de côté (*leave-one-out*). `tcnn` et `tcnn_ap` partagent leurs convolutions : ils sont laissés de côté ensemble.

Quand on laisse une architecture de côté, un type de couche peut ne plus avoir de données (par exemple l'average pooling n'existe que dans `tcnn_ap`). On emprunte alors le modèle du type le plus proche.

## Les résultats sur les modèles de la phase 1

**Chaque modèle est prédit à 5,3 % près en moyenne (11 % au pire), sans jamais avoir été vu.**

| Modèle | Mesuré | Prédit | Écart |
|---|---|---|---|
| `baseline` | 7,77 ms | 7,57 ms | −2,6 % |
| `baseline_s2` | 4,60 ms | 4,49 ms | −2,3 % |
| `cnn_large` | 15,74 ms | 16,03 ms | +1,9 % |
| `tcnn` | 5,68 ms | 5,92 ms | +4,2 % |
| `tcnn_ap` | 4,85 ms | 5,09 ms | +4,8 % |
| `dscnn_xs` | 25,67 ms | 23,08 ms | −10,1 % |
| `dscnn_s` | 71,57 ms | 79,67 ms | +11,3 % |

![Prédit / mesuré](results/pred_vs_mes.png)

Ce qu'on en retient :

- **Les convolutions classiques sont bien comprises** : 5,5 % d'erreur en validation, contre 10,5 % avec la formule de la version 1. Le terme par position (environ 600 cycles), qui représente la copie de la fenêtre d'entrée, explique pourquoi la formule à deux termes se trompait sur les couches à peu de canaux.
- **La depthwise coûte environ 11,6 cycles par MAC**, contre 2,3 pour une convolution classique : c'est pour ça que les DS-CNN sont lents sur cette cible.
- **Les deux DS-CNN sont les moins bien prédits** (10 à 11 %). Ce sont les seuls modèles avec des convolutions 1×1 et depthwise : quand on en laisse un de côté, ces types ne reposent plus que sur une seule forme de couche.

## Limites

- **Peu de formes pour certains types** : 2 formes seulement pour les conv 1×1 et les depthwise, et 5 pour le pooling. Leurs coefficients sont fiables pour des couches proches de celles mesurées, beaucoup moins au-delà.
- **Les petites couches sont moins bien prédites** (pooling, reshape), mais elles pèsent peu dans le total.
- **Une seule carte, un seul compilateur, une seule version de CMSIS-NN** : les coefficients sont propres à cette configuration.

## Utilisation du modèle : explorer les variantes de `tcnn_ap`

La latence ne dépend que de la forme du réseau. `explore_tcnn.py` construit donc **204 variantes** de `tcnn_ap` avec des poids aléatoires, les convertit en int8 et prédit leur latence : quelques minutes, sans entraînement ni carte. Les variantes changent la largeur des deux étages (16 à 96 canaux), le nombre de conv par étage (1 à 3), la taille du noyau (3 ou 5) et le nombre d'étages (2 ou 3). La famille est définie par `tcnn_v()` dans `phase1/phase1/models.py`.

![Exploration](results/explore.png)

- **172 variantes sur 204 tiennent dans le budget** de 20 ms. Les réseaux à 3 étages ont plus de paramètres pour la même latence : le 3e étage travaille sur 7 instants au lieu de 13.
- **`tcnn_ap` est prédit à 4,98 ms** pour 4,85 ms mesurées (+2,7 %).

Le modèle de coût ne dit rien de la précision. Le plan d'entraînement part donc de `tcnn_ap` et ne change **qu'un paramètre à la fois**, pour savoir ce que chaque direction rapporte en précision par milliseconde ajoutée :

| Changement | Variante | Latence prédite | Paramètres |
|---|---|---|---|
| un 3e étage | `tcnn_v_32_48_d2_k3_s3` | 6,58 ms | 30 988 |
| noyau 5 au lieu de 3 | `tcnn_v_32_48_d2_k5_s2` | 7,12 ms | 27 148 |
| 3 conv par étage au lieu de 2 | `tcnn_v_32_48_d3_k3_s2` | 7,95 ms | 27 084 |
| 2e étage 2 fois plus large | `tcnn_v_32_96_d2_k3_s2` | 9,86 ms | 43 084 |

Ces latences sont prédites **avant** que les modèles existent : les mesurer ensuite sur la carte est le vrai test du modèle de coût.

```bash
python explore_tcnn.py      # prédit les 204 variantes -> results/explore.csv, explore.png, EXPLORATION.md
bash run_variants.sh        # entraîne les 4 variantes (3 graines), quantifie, mesure la graine 0
python check_variants.py    # prédit / mesuré, et précision gagnée par ms -> results/VARIANTES.md
```

Les runs vont dans `phase1/phase1/runs_v/`, à part de ceux de la phase 1. La comparaison se fait sur la **validation** ; le test n'est donné que pour information.

## Résultats des variantes

Après les 4 directions, une 5ᵉ variante combine les deux meilleures (3 conv par étage et noyau de 5).

| Variante | Changement | Validation float | Test int8 | Latence prédite | Mesurée | Écart |
|---|---|---|---|---|---|---|
| `tcnn_ap` | référence | 93,34 ± 0,48 % | 91,39 ± 0,56 % | 4,98 ms | 4,85 ms | +2,6 % |
| `tcnn_v_32_48_d2_k3_s3` | un 3e étage | 93,21 ± 0,29 % | 91,08 ± 0,47 % | 6,58 ms | 6,54 ms | +0,7 % |
| **`tcnn_v_32_48_d2_k5_s2`** | **noyau 5** | **93,64 ± 0,27 %** | **92,25 ± 0,48 %** | 7,12 ms | **7,18 ms** | −0,9 % |
| `tcnn_v_32_48_d3_k3_s2` | 3 conv par étage | 93,77 ± 0,24 % | 92,83 ± 0,52 % | 7,95 ms | 7,76 ms | +2,4 % |
| `tcnn_v_32_96_d2_k3_s2` | 2e étage 2 fois plus large | 93,15 ± 0,40 % | 91,50 ± 0,42 % | 9,86 ms | 9,72 ms | +1,4 % |
| `tcnn_v_32_48_d3_k5_s2` | 3 conv par étage + noyau 5 | 93,72 ± 0,21 % | 92,02 ± 0,93 % | 11,51 ms | 11,63 ms | −1,0 % |

(moyennes et écarts-types sur 3 graines ; latence mesurée sur la graine 0, 20 / 20 sorties identiques au PC pour toutes)

**Le modèle de coût, testé sur des réseaux inédits.** Les 5 latences ont été prédites avant l'entraînement, à **1,3 % près en moyenne (2,4 % au pire)**. C'est mieux que sur la phase 1 (5,3 %) : ces variantes n'ont que des convolutions classiques, le type de couche le mieux mesuré.

**Ce que rapporte chaque direction.**
- **Élargir ou ajouter un étage ne sert à rien.** La variante large a 2,6 fois plus de paramètres que `tcnn_ap` sans être meilleure : le modèle n'est pas limité par sa taille.
- **Approfondir (+0,43 point) ou agrandir le noyau (+0,30 point) aide un peu**, à la limite de ce que 3 graines permettent de distinguer (environ 0,3 point d'incertitude sur l'écart entre deux moyennes). Le test va dans le même sens.
- **Les deux gains ne s'additionnent pas.** La combinaison coûte 50 % de temps en plus que la variante à 3 conv par étage, pour 93,72 % contre 93,77 %. Les deux changements apportent sans doute la même chose : voir plus loin dans le temps.
- **Toute la famille plafonne vers 93,5 – 93,8 % en validation.** Les meilleures époques tombent tôt (entre la 8e et la 17e pour la combinaison) : le plafond vient peut-être de la recette d'entraînement (taux d'apprentissage fixe, arrêt anticipé) plutôt que de l'architecture.

**Décision** (règle de la phase 1, appliquée à la validation). La plus précise est la variante à 3 conv par étage (93,77 %, σ = 0,24). La variante à noyau 5 et la combinaison sont à moins d'un écart-type d'elle ; la plus rapide des trois est retenue : **`tcnn_v_32_48_d2_k5_s2`**, 7,18 ms, 27 148 paramètres, 36,3 Ko de modèle, 4,9 Ko d'arène.

Pour la suite du projet, l'écart avec `tcnn_ap` (4,85 ms) compte peu : en temps réel, une inférence toutes les 100 ms environ laisse largement la place à l'un comme à l'autre.

## Suite possible : des micro-benchmarks

Pour fiabiliser les types de couches peu représentés, on peut générer des modèles d'**une seule couche** de formes variées (canaux, noyaux, tailles d'entrée) et les mesurer automatiquement sur la carte avec `bench_board.py`. Une trentaine de couches suffiraient, sans aucun entraînement : les poids peuvent être aléatoires, puisque la latence ne dépend que de la forme.

## Utilisation

```bash
cd phase2
python cost_model.py                                   # ajuste, valide, écrit results/
python cost_model.py --predict ../chemin/vers/model_int8.tflite   # latence prédite d'un modèle
```

Par défaut, le script lit les runs de `../phase1/phase1/runs/` et `../phase1/phase1/runs_ap/` (graine 0, ceux qui ont un `board_layers.csv`). Un autre emplacement s'indique avec `--runs`.
