# Phase 1 — Quelle architecture pour détecter des mots-clés sur un Cortex-M4 ?

La première version du projet a validé toute la chaîne, du PC jusqu'à la carte, avec un petit CNN. Son profil par couche a montré une chose importante : **le nombre de calculs ne prédit pas le temps d'exécution**. Sa première convolution, avec un seul canal d'entrée, faisait 20 % des calculs mais prenait 53 % du temps.

La phase 1 en tire la question suivante : **quelle architecture donne la meilleure précision dans le budget de la carte**, quand on mesure vraiment chaque modèle sur la cible ?

- **Résultats et décision :** [RESULTATS.md](RESULTATS.md), généré à partir des mesures
- **Analyse :** [ANALYSE.md](ANALYSE.md)
- **Règles de la comparaison :** [PROTOCOLE.md](PROTOCOLE.md)

## Résultat

**`tcnn` est retenu : 91,39 % ± 0,68 de précision int8 sur 12 classes, 5,68 ms par inférence, 4,7 Ko d'arène, 25,6 Ko de modèle.**

| Architecture | Précision int8 | Latence | Cycles / MAC | Budget |
|---|---|---|---|---|
| `baseline_s2` | 82,61 % ± 0,36 | 4,60 ms | 5,25 | oui |
| **`tcnn`** | **91,39 % ± 0,68** | **5,68 ms** | 4,07 | oui |
| `baseline` | 81,72 % ± 0,50 | 7,77 ms | 7,85 | oui |
| `cnn_large` | 91,47 % ± 0,58 | 15,74 ms | 3,47 | oui |
| `dscnn_xs` | 90,45 % ± 1,47 | 25,67 ms | 7,08 | non |
| `dscnn_s` | 91,05 % ± 1,07 | 71,57 ms | 4,85 | non |

Ce qu'on en retient :

- **`tcnn` est aussi précis que le meilleur modèle et 2,8 fois plus rapide.** L'écart avec `cnn_large` (0,08 pt) est bien inférieur à la variation entre graines. Sur la validation, `tcnn` est le meilleur sans ambiguïté.
- **Les MACs ne prédisent pas la latence.** `dscnn_xs` a 20 % de MACs en moins que `cnn_large` mais il est 1,6 fois plus lent. Le coût d'un MAC varie d'un facteur 2,3 d'un modèle à l'autre.
- **Deux opérations coûtent bien plus que leurs calculs :** la convolution depthwise (≈ 11,6 cycles/MAC) et `MEAN`, le global average pooling (≈ 245 cycles par valeur moyennée, 15 % du temps de `tcnn`).
- **Corrigé après coup :** `tcnn_ap`, le même réseau avec un average pooling équivalent à la place de `MEAN` et les mêmes poids, passe à **4,85 ms (−15 %)** sans réentraînement et sans perte de précision (90,84 % contre 90,90 % en int8, graine 0). Il sert de base pour la suite.
- **L'int8 est presque gratuit :** au plus 0,46 pt d'écart moyen avec le float, et sorties identiques au PC à l'octet près sur les 6 modèles.
- **Seule la latence limite :** toutes les arènes tiennent dans 23 Ko et tous les modèles dans 49 Ko.

Détails et explications : [ANALYSE.md](ANALYSE.md).

---

## La question, précisément

| | |
|---|---|
| Tâche | Google Speech Commands v2, **12 classes** : `yes no up down left right on off stop go` + `silence` + `unknown` |
| Cible | NUCLEO-F446RE : Cortex-M4F à 180 MHz, 128 Ko de RAM, 512 Ko de flash |
| Logiciel embarqué | TensorFlow Lite Micro + noyaux int8 CMSIS-NN |
| Budget | **≤ 20 ms** par inférence, **≤ 40 Ko** d'arène, **≤ 256 Ko** de modèle |
| Critère | précision **int8** sur le jeu de test, moyenne sur **3 graines** |

Le budget laisse la place au fonctionnement en temps réel prévu ensuite : buffer audio de 32 Ko, calcul des MFCC sur la carte, une inférence toutes les 100 ms.

## Les candidats

Mêmes entrée (49 × 10 MFCC) et sortie (12 classes) pour tous. Les paramètres, MACs et tailles ne dépendent que de la forme des réseaux.

| Architecture | Idée testée | Paramètres | MACs | Modèle int8 |
|---|---|---|---|---|
| `baseline` | référence : conv 3×3 (8 puis 16 canaux) + max-pooling | 5 868 | 178 128 | 10,3 Ko |
| `baseline_s2` | même réseau, première conv avec un **pas de 2** | 5 868 | 157 608 | 10,2 Ko |
| `cnn_large` | CNN plus large, canaux multiples de 8, global average pooling | 14 684 | 815 568 | 21,0 Ko |
| `tcnn` | **convolution temporelle** : les 10 MFCC deviennent 10 canaux | 16 780 | 251 136 | 25,6 Ko |
| `dscnn_xs` | DS-CNN réduit : 3 blocs depthwise / pointwise, 32 canaux | 6 508 | 652 384 | 20,6 Ko |
| `dscnn_s` | DS-CNN « small » de référence (MLPerf Tiny) : 4 blocs, 64 canaux | 24 332 | 2 656 768 | 48,1 Ko |

**Hypothèses de départ**, issues du profil de la baseline :
1. `baseline_s2` est nettement plus rapide que `baseline` : sa première convolution produit 4 fois moins de valeurs de sortie, donc 4 fois moins de coût fixe.
2. `tcnn` a une bonne efficacité en cycles par MAC : aucune de ses couches n'a un seul canal d'entrée.
3. `dscnn_s` est le plus précis mais risque de dépasser les 20 ms : il sert de référence de précision.

## La méthode, en bref

D'un essai à l'autre, **seule l'architecture change**. Tout le reste est figé par le protocole :

- **Données :** découpage officiel **par locuteur** (aucun locuteur dans deux ensembles), `unknown` et `silence` à 10 % chacun, bruits de fond séparés entre ensembles. Les MFCC, augmentation comprise, sont calculés **une seule fois** pour toutes les architectures.
- **Entraînement :** même recette pour tous (Adam, lots de 64, arrêt anticipé sur la validation), **3 graines** par architecture pour mesurer la variation due au hasard.
- **Test :** utilisé une seule fois par modèle, jamais pour faire un choix pendant l'entraînement.
- **Quantification :** int8 complet post-entraînement, calibration figée.
- **Mesure sur la carte :** même firmware, même version de TFLite Micro, graine 0 de chaque architecture (la latence dépend de la forme du réseau, pas des poids). Une mesure n'est retenue que si les 20 sorties de test sont **identiques au PC à l'octet près**.
- **Décision :** règle écrite **avant** les mesures. On élimine les modèles hors budget, on trace la frontière de Pareto précision / latence, puis on retient le plus précis. Si d'autres sont à moins d'un écart-type de lui, on retient le plus rapide d'entre eux.

## La chaîne

```mermaid
flowchart TD
    Z[("Speech Commands .zip")] --> P["prepare_dataset.py<br/>découpage, MFCC, augmentation"]
    P --> F[("features_v1.npz")]
    F --> T["train.py --arch --seed<br/>× 6 architectures × 3 graines"]
    M["models.py"] --> T
    T --> Q["quantize.py<br/>int8 + évaluation"]
    Q --> R[("runs/arch_sN/")]
    R --> B["bench_board.py<br/>export C, compilation, flash, lecture série"]
    B --> C["NUCLEO-F446RE<br/>TFLite Micro + CMSIS-NN"]
    C --> R
    R --> S["summarize.py · make_report.py"]
    S --> O[("resultats.csv · pareto.png · RESULTATS.md")]
```

## Reproduire

Depuis le dossier `phase1/` :

```bash
python -m pip install tensorflow numpy scipy matplotlib pyserial

# 1. Données figées (une seule fois)
python prepare_dataset.py --zip "/chemin/vers/speech_commands_v0.02.zip"

# 2. Entraînement + quantification : 6 architectures x 3 graines
#    (un run déjà fait est sauté : on peut relancer après une interruption)
./run_phase1.sh

# 3. Mesure sur la carte (graine 0 de chaque architecture), carte branchée
./bench_all.sh --fw ../nucleo-kws

# 4. Rapport : tableaux, graphique, décision
python make_report.py
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `PROTOCOLE.md` | règles figées de la comparaison |
| `RESULTATS.md` | **résultats**, générés par `make_report.py` |
| `ANALYSE.md` | interprétation des résultats (écrite à la main) |
| `make_tcnn_ap.py` | crée `tcnn_ap` à partir d'un run `tcnn`, sans réentraînement → `runs_ap/` |
| `prepare_dataset.py` | découpage par locuteur, MFCC, augmentation → `features_v1.npz` |
| `features.py` | calcul des MFCC (référence pour la version embarquée) |
| `models.py` | les 6 architectures ; seul fichier à modifier pour en ajouter une |
| `train.py` | entraîne une architecture avec une graine → `runs/<arch>_s<graine>/` |
| `quantize.py` | conversion int8, évaluation, vecteurs de test pour la carte |
| `export_to_c.py` | modèle et vecteurs de test → fichiers C du firmware |
| `bench_board.py` | mesure d'un run sur la carte, vérification du budget |
| `estimate_ram.py` | estimation sur PC de la RAM des activations |
| `run_phase1.sh` | tous les entraînements et quantifications |
| `bench_all.sh` | toutes les mesures sur carte, puis la synthèse |
| `summarize.py` | `resultats.csv`, `pareto.png`, application de la règle de décision |
| `make_report.py` | `RESULTATS.md` complet à partir des mesures |
| `plot_confusion.py` | matrices de confusion |

Chaque run contient : `metrics.json` (toutes les mesures), le modèle Keras et int8, les matrices de confusion, et pour la graine 0 la sortie de la carte (`board_log.txt`) et son profil par couche (`board_layers.csv`).

## Limites

- La tâche est celle des publications (12 classes, découpage officiel), mais pas le protocole exact de MLPerf Tiny : notre `silence` est du bruit de fond réel, et l'augmentation est figée. Les précisions sont comparables **entre nos modèles**, et seulement indicatives face aux chiffres publiés.
- La décision s'appuie sur le jeu de test. Le classement sur la validation donne le même choix, avec une marge plus nette. Pour les variantes du modèle retenu, la sélection se fera sur la **validation**, pour ne pas sur-adapter le choix au jeu de test.
- La latence mesurée ne couvre que le réseau : le calcul des MFCC sur la carte (phase 3) s'y ajoutera.
- L'hypothèse « la latence ne dépend pas des poids » n'a pas encore été vérifiée en mesurant une architecture avec deux graines.

## Suite

- ~~**Remplacer `MEAN` par `AVERAGE_POOL_2D` dans `tcnn`**~~ : fait, `tcnn_ap` (voir [ANALYSE.md](ANALYSE.md), section 3.1). Ses mesures sont dans `runs_ap/`, à part, pour ne pas fausser la synthèse des 6 architectures.
- **Variantes de `tcnn_ap`**, choisies sur la validation, pour utiliser la marge restante (environ 4 fois le temps actuel).
- **Phase 2 :** un modèle de coût par type de couche. L'aperçu de [ANALYSE.md](ANALYSE.md) montre qu'une seule formule ne suffit pas (conv 1×1 et depthwise mal prédites), et qu'un terme par position spatiale ramène l'erreur sur les convolutions classiques de 13 % à 6 %.
- **Phase 3 :** calculer les MFCC sur la carte, puis passer au temps réel avec un micro.