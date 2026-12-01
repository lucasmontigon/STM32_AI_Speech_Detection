# Phase 3 — Les MFCC calculés sur la carte

Jusqu'ici, la carte recevait des MFCC calculés sur PC. Avec la phase 3, elle prend **1 seconde d'audio brut** (16 000 échantillons int16) et fait toute la chaîne elle-même : audio → MFCC → réseau → mot reconnu. C'est le passage obligé avant de brancher un micro (phase 4).

**En bref :**
- les MFCC calculés sur la carte donnent **exactement** les mêmes entrées int8 au réseau que le Python d'entraînement : 0 valeur différente sur 24 500 (50 clips, sur PC) et sur 3 920 (8 clips, sur la carte) ;
- sur la carte, les 8 clips donnent la même sortie que le PC, à l'octet près, et les 8 mots sont reconnus ;
- **une trame de MFCC coûte 0,53 ms**, soit environ 3 % du processeur au rythme du temps réel (une trame toutes les 20 ms).

## Le principe : reproduire `features.py` à l'identique

Le réseau a appris à lire des MFCC calculés d'une façon bien précise. Un calcul un peu différent en C (autre fenêtre, autre échelle de FFT, autre log) ferait chuter la précision **sans rien faire planter**. Tout l'enjeu est donc la fidélité au Python.

Pour cela, **les tables ne sont pas réécrites en C : elles sont générées par `features.py` lui-même**. `gen_mfcc_data.py` lit la fenêtre de Hann et les filtres mel calculés par le code d'entraînement, construit la matrice de DCT et la vérifie contre `scipy`, puis écrit tout dans `nucleo-kws/generated/mfcc_tables.h`. Le C ne fait que relire ces tables.

| Étape (`mfcc.c`) | Sur la carte |
|---|---|
| 1. int16 → [−1, 1], fenêtre de Hann | table de 640 valeurs |
| 2. FFT réelle de 1 024 points | `arm_rfft_fast_f32` (CMSIS-DSP v1.18.0, version figée) |
| 3. Énergie \|X\|² | seulement les cases 0 à 255 : les filtres mel s'arrêtent à 4 kHz |
| 4. 40 filtres mel | stockés creux : 493 poids au lieu de 20 520 |
| 5. Log | `logf`, avec le même plancher (10⁻⁶) que le Python |
| 6. DCT, 10 coefficients | matrice 10 × 40 |
| 7. Normalisation et int8 | même ordre d'opérations et même arrondi (au pair) que `np.round` |

Le calcul se fait en float32 : le Cortex-M4F a une unité de calcul flottant. Le code traite **une trame à la fois** (`mfcc_frame`), comme le fera le temps réel.

## Validation en trois étages

1. **Sur PC, le même code C** (`host/`). `mfcc.c` est compilé pour le PC avec CMSIS-DSP en C pur, puis comparé à `features.py` sur les **50 clips audio du test** gardés par `prepare_dataset.py`.
2. **Sur la carte** (`bench_audio.py`), sur 8 clips stockés en flash (32 Ko chacun) : l'entrée int8 du réseau, sa sortie et le mot prédit sont comparés à ceux du PC.
3. **Mesure du temps** : cycles par trame, par étape, et latence totale audio → décision.

### Résultat sur PC (étage 1)

| | |
|---|---|
| Écart sur les MFCC float | moyen 1,5 × 10⁻⁶, max 4,2 × 10⁻⁵ |
| Entrées int8 du réseau différentes du Python | **0 sur 24 500** |
| Clips dont l'entrée int8 est identique au Python | **50 / 50** |

Même résultat en simulant les multiplications-additions fusionnées (FMA) du Cortex-M4. L'écart float vient de la FFT en float32 (le Python calcule en float64) : il est plus de 1 000 fois plus petit qu'un pas de quantification int8, donc il ne change aucune entrée du réseau.

### Résultat sur la carte (étages 2 et 3)

Modèle `tcnn_v_32_48_d2_k5_s2_s0`, 8 clips (un par mot différent), détail dans [results/board_audio_log.txt](results/board_audio_log.txt).

| | |
|---|---|
| Entrée int8 du réseau identique au PC | **8 / 8 clips** (0 valeur différente sur 3 920) |
| Sortie du réseau identique au PC, à l'octet près | **8 / 8** |
| Mot reconnu | 8 / 8 (le même que sur PC) |

**Temps (180 MHz)**

| | Cycles | Temps |
|---|---|---|
| MFCC d'une trame | 95 711 | **0,53 ms** |
| MFCC d'une seconde (49 trames) | 4 689 872 | 26,1 ms |
| Réseau | 1 292 571 | 7,18 ms |
| Total, audio d'1 s → décision | 5 982 443 | 33,2 ms |

D'une trame à l'autre, le temps ne varie que de 0,04 % : le calcul ne dépend pas du contenu audio.

**MFCC par étape (une trame)**

| Étape | Cycles | Part |
|---|---|---|
| Fenêtre (int16 → float, Hann) | 11 259 | 11,9 % |
| **FFT 1 024 points** | **62 576** | **66,2 %** |
| Énergie | 3 357 | 3,5 % |
| Filtres mel | 6 313 | 6,6 % |
| Log | 6 237 | 6,6 % |
| DCT | 4 681 | 4,9 % |

### Ce que ça veut dire pour le temps réel (phase 4)

Au fil de l'eau, on ne recalcule pas toute la seconde : une seule trame nouvelle arrive toutes les 20 ms.

- **MFCC seuls** : 0,53 ms toutes les 20 ms, soit environ **3 % du processeur**.
- **Avec une décision toutes les 100 ms** (5 trames + 1 inférence) : environ 9,8 ms sur 100, soit **10 %**.
- **Même en relançant le réseau à chaque trame** : 7,7 ms sur 20, soit environ 40 %.

La FFT représente les deux tiers du temps des MFCC. Elle pourrait être accélérée (tables de la flash copiées en RAM, par exemple), mais avec cette marge, ce n'est pas nécessaire.

### Un piège rencontré : la référence PC elle-même

Au premier essai, 2 clips sur 8 avaient une sortie différente du PC (±1 sur une valeur int8), alors que leurs entrées étaient identiques. La carte n'y était pour rien : les sorties de référence avaient été calculées sur PC avec l'interpréteur TFLite par défaut, qui utilise le délégué **XNNPACK**. Celui-ci arrondit parfois différemment des noyaux de référence et de CMSIS-NN. Avec les noyaux de référence (`OpResolverType.BUILTIN_REF`), comme en phase 1, les 8 sorties sont identiques. Pour une validation à l'octet près, la référence doit être calculée avec les noyaux de référence.

## Coût en mémoire

- **Code et tables MFCC + FFT** : environ 21 Ko de flash (dont 8 Ko de coefficients de FFT et 6 Ko de tables MFCC).
- **RAM** : environ 9 Ko pour les MFCC (tampon de trame, spectre, énergies), en plus des 5 Ko d'arène du réseau.
- **Firmware de test complet** : 434,5 Ko de flash sur 512, dont 250 Ko pour les 8 clips de test (32 Ko chacun) ; 65,5 Ko de RAM statique sur 128, dont 48 Ko réservés pour l'arène. Sans les clips, en phase 4, la flash redescendra vers 185 Ko. Pour plus de marge en test, utiliser `--n-board 6`.

## Utilisation

```bash
# une seule fois
cd nucleo-kws && ./setup_cmsis_dsp.sh && cd ..

# test sur PC du code C (aucune carte nécessaire)
cd phase3
python gen_mfcc_data.py --run ../phase1/phase1/runs_v/tcnn_v_32_48_d2_k5_s2_s0
bash host/run_host_test.sh

# mesure sur la carte (branchée) : export du modèle, tables, compilation, flash, lecture
python bench_audio.py --run ../phase1/phase1/runs_v/tcnn_v_32_48_d2_k5_s2_s0
```

Le firmware a maintenant deux programmes : `make` (test du réseau seul, phases 1 et 2, inchangé) et `make APP=audio` (phase 3). Les tables sont propres au modèle (échelle de l'entrée int8) : la carte s'arrête avec un message clair si le modèle flashé et les tables ne correspondent pas.

## Fichiers

| Fichier | Rôle |
|---|---|
| `gen_mfcc_data.py` | tables MFCC, clips pour la carte et résultats attendus, depuis `features.py` |
| `host/test_mfcc.c`, `host/run_host_test.sh` | test sur PC du code C de la carte |
| `bench_audio.py` | export, compilation, flash et mesure sur la carte → `results/` |
| `../nucleo-kws/mfcc.c`, `mfcc.h` | calcul des MFCC (portable : carte et PC) |
| `../nucleo-kws/main_audio.cc` | programme de test audio → MFCC → réseau |
| `../nucleo-kws/setup_cmsis_dsp.sh` | télécharge CMSIS-DSP v1.18.0 |

## Limites

- **Pas de clip `silence`** parmi les 50 clips audio gardés : `prepare_dataset.py` n'a gardé que des mots. Le bruit de fond seul n'est donc pas testé ici ; il le sera en phase 4 avec le micro.
- **Les clips gardés ont été réécrits en int16** avec un facteur 32 767 au lieu de 32 768. Sans effet sur la validation : le PC et la carte partent du même int16.
