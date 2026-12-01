# Phase 5 — Mesure en conditions réelles et fine-tuning

**Résultat : avec le modèle `ft1`, sur le même podcast jamais entendu, les fausses alarmes passent de 1 637 à 96 par heure (÷ 17), avec 46 mots-clés sur 50 détectés au lieu de 47. Un second essai (`ft3`), qui ajoutait des mots-clés enregistrés à la main, a été moins bon sur la carte alors que tous les contrôles sur PC étaient meilleurs : `ft1` reste le modèle déployé.**

Objectif : **mesurer** la détection en temps réel sur la carte (phase 4), puis la **corriger par un fine-tuning** sur des sons enregistrés à travers le micro de la carte, et **mesurer à nouveau** avec exactement le même protocole pour obtenir un avant / après chiffré.

## Le problème de départ

Les premiers essais de la phase 4 montrent deux choses :

- les mots-clés dits clairement sont bien reconnus (19/20 sur les enregistrements de la phase 4) ;
- dans une **conversation**, des syllabes de phrases ordinaires déclenchent des mots-clés. Monter le seuil de 70 % à 85 % réduit ces fausses alarmes sans les supprimer.

Le modèle a appris sur Speech Commands : des clips d'une seconde contenant un seul mot isolé. Sa classe `unknown` contient d'autres mots isolés, mais presque jamais de conversation continue. Il n'a donc jamais appris à rejeter ce qui l'induit en erreur ici.

## Étape 1 : mesurer (`mesure.py`)

### Le principe : enregistrer toutes les décisions, puis rejouer

Compter les détections à un seul seuil ne dit pas si un autre seuil aurait été meilleur. Le script enregistre donc **toutes les décisions** de la carte : avec la commande `v`, le firmware envoie la meilleure classe et son score moyen à chaque décision (`DBG <mot> <score>`, toutes les 100 ms).

Sur PC, le script **rejoue la règle exacte du firmware** (seuil, même mot ignoré 1 s, autre mot accepté après 300 ms) pour chaque seuil de 50 à 95 %. Avec une seule session de mots et une seule session de bruit, on obtient la courbe complète :

- **taux de détection** : parmi les mots-clés demandés, combien sont détectés (et avec le bon mot) dans les 3 s ;
- **fausses alarmes par heure** : détections pendant une conversation ou la télé, sans mot-clé dit exprès.

Choisir un seuil revient alors à choisir un point sur cette courbe. Un modèle meilleur a une courbe plus haute et plus à gauche : plus de mots détectés pour moins de fausses alarmes.

### Protocole

| Session | Contenu | Durée |
|---|---|---|
| `mots` | les 10 mots-clés, 5 fois chacun, dans le désordre ; un mot affiché toutes les 3,8 s | ~3 min |
| `bruit` | conversation, vidéo ou télé à côté du micro, sans dire exprès de mot-clé | 10 min |

Pour que l'avant / après soit honnête, on garde les mêmes conditions : même pièce, même distance au micro, même type de bruit (par exemple la même vidéo).

### Utilisation

Prérequis : le firmware temps réel tourne sur la carte (`make -C nucleo-kws APP=stream flash`).

```bash
cd phase5
python mesure.py mots  --nom avant
python mesure.py bruit --nom avant --minutes 10 --description "vidéo YouTube, conversation"
python mesure.py rapport avant            # tableau par seuil + courbe mesures/avant.png
```

Les sessions sont enregistrées dans `phase5/mesures/` (JSON). Plusieurs sessions du même nom sont cumulées dans le rapport. Le seuil de la carte n'a pas d'importance pendant la mesure, puisque toutes les décisions sont enregistrées ; il sert seulement à l'affichage en direct.

### Résultats avant fine-tuning

Mesure du 25/11/2026, modèle `tcnn_v_32_48_d2_k5_s2` : 50 mots (10 mots-clés x 5) et 10 min d'un podcast français sur le sucre et le sport, à côté du micro.

| Seuil | Mots détectés | Fausses alarmes par heure |
|---|---|---|
| 70 % | 45 / 50 | 2 447 |
| 85 % | **47 / 50** | **1 637** |
| 95 % | 44 / 50 | 1 038 |

- **La simulation est exacte** : rejouée sur PC, la règle de détection retrouve les 273 détections de la carte, une par une.
- **Sur les mots-clés dits exprès, le modèle est bon** : 47 / 50 à 85 % (1 raté, 2 mauvais mots).
- **Sur le podcast, il est inutilisable** : une fausse alarme toutes les 2 s à 85 %, et encore une toutes les 3 s à 95 %. Le seuil ne règle pas le problème : le modèle se trompe **avec assurance**.
- **`stop` et `off` font 78 % des fausses alarmes** (139 et 74 sur 273), régulièrement tout au long des 10 min. Le podcast parle de **sport** (proche de « stop ») et d'ef**fort** / de **forme** (proches de « off »). La classe `silence` ne gagne presque jamais (18 décisions sur 6 117) : la parole est continue.
- Le modèle n'a jamais entendu de français ni de conversation continue : sa classe `unknown` ne contient que des mots anglais isolés. C'est ce que le fine-tuning doit corriger.

**Limite attendue** : un mot français qui se prononce presque comme un mot-clé (« on », « non » / `no`) restera difficile, car le son est le même ; seul le contexte de la phrase les distingue, et le modèle n'entend qu'une seconde.

### Règle pour un avant / après honnête

- L'extrait de podcast de la mesure ne sert **qu'à mesurer**. Il n'est jamais utilisé pour l'entraînement, sinon la mesure « après » reviendrait à noter le modèle sur ses propres exemples.
- Après le fine-tuning, on mesure sur ce même extrait (comparaison directe), puis sur un **second contenu jamais entendu**, pour vérifier que le modèle a appris à rejeter la parole en général, et pas seulement ce podcast.

## Étape 2 : collecter des sons à travers la carte (`collecte.py`)

Pour que le modèle apprenne le son réel du micro (bruit de fond, ronflement du secteur, contrôle automatique de gain), les exemples sont enregistrés **à travers la carte**, pas sur le PC.

### Le mode continu de l'enregistreur

L'enregistreur de la phase 4 (`nucleo-kws/main_record.c`, `make APP=record`) a une commande de plus :

- `c` : le DMA passe en mode **circulaire** sur 2 x 320 échantillons. Chaque moitié pleine (20 ms de son) part en paquet binaire sur le port série pendant que le DMA remplit l'autre ;
- `s` : arrêt, puis un paquet de fin avec le nombre de paquets envoyés et de retards.

Un paquet fait 647 octets : `A5 5A 'D'`, un numéro sur 16 bits, 320 échantillons, une somme de contrôle. À 460 800 bauds, il part en 14 ms, moins que les 20 ms de son qu'il contient. Le PC vérifie la somme et la continuité des numéros : un paquet perdu ou corrompu est compté et remplacé, pour garder la bonne durée.

Le son est converti **exactement comme dans le firmware temps réel** (moyenne glissante retirée avec une constante de temps de 0,3 s, puis x16). Testé contre la boucle du firmware : au plus 1 pas d'écart sur 20 000 échantillons (arrondi float32).

### Quoi enregistrer

| Catégorie | Contenu | Deviendra |
|---|---|---|
| `parole` | podcasts, radio, télé, conversations, en français et en anglais (sans les mots-clés) ; d'autres podcasts sur le sport sont idéaux | `unknown` |
| `bruit` | son ambiant sans parole : pièce calme, ventilateur, rue, musique sans paroles | `silence` |

Viser une vingtaine de minutes de `parole` variée (plusieurs sources et voix) et quelques minutes de `bruit`. Jamais l'extrait de la mesure.

```bash
make -C nucleo-kws APP=record flash
cd phase5
python collecte.py parole --nom podcast_sport_2 --minutes 5 --note "autre podcast sport, volume normal"
python collecte.py bruit  --nom piece_calme --minutes 3
```

Les fichiers vont dans `phase5/collecte/<catégorie>/` : WAV 16 kHz, valeurs ADC brutes et une fiche (`_info.json`).

Seul `collecte/bruit/` est publié dans ce dépôt : `parole/` contient des enregistrements de podcasts de tiers, et `mots/` des enregistrements de voix personnels.

## Étape 3 : fine-tuning (`finetune.py`)

L'entraînement se fait sur le PC, comme en phase 1. La carte n'a servi que de micro.

### Ce que fait le script

- **Point de départ** : les poids du modèle déployé (`tcnn_v_32_48_d2_k5_s2_s0`). On ne réapprend pas tout, on ajuste.
- **Données** : tout le train de Speech Commands, pour ne pas oublier les mots-clés, plus les enregistrements de `collecte/`, découpés en clips d'1 s :
  - `parole/` → classe `unknown` ;
  - `bruit/` → classe `silence`.

  **Aucune nouvelle classe** : le modèle garde ses 12 sorties. La classe `unknown` (« aucun mot-clé ») ne contenait que des mots anglais isolés ; elle apprend maintenant aussi la parole continue entendue par le micro de la carte.
- **Découpage** : les premiers 80 % de chaque enregistrement servent à l'entraînement (un clip tous les 0,25 s, volume varié de 0,6 à 1,4), les derniers 20 % à la validation (un clip tous les 0,5 s, jamais entraînés). Les trous de la liaison série sont évités.
- **Recette** : pas d'apprentissage de 2e-4 (5 fois plus petit qu'en phase 1), au plus 15 époques, arrêt si la validation ne progresse plus pendant 4 époques.
- **Contrôle avant / après** sur des données jamais entraînées : test de Speech Commands, fin des enregistrements, et les 20 mots-clés enregistrés à travers la carte en phase 4.
- **Déploiement** (`--deployer`) : la même chaîne qu'en phases 2 et 3, avec `quantize.py` (int8), `export_to_c.py` (modèle en C) et `gen_mfcc_data.py` (tables MFCC de la carte).

```bash
cd phase5
python finetune.py --nom ft1               # entraîne, affiche avant / après -> runs/ft1/
python finetune.py --nom ft1 --deployer    # int8 + fichiers C dans nucleo-kws/generated/
make -C ../nucleo-kws APP=stream flash
python finetune.py --restaurer             # pour revenir au modèle d'origine
```

### Premier essai (5 min de podcast seulement, 3 époques)

Essai de validation du script, avec un seul enregistrement (`podcast_sport_2`, un autre podcast que celui de la mesure) :

| | Avant | Après |
|---|---|---|
| Speech Commands, test (float32) | 92,2 % | 93,0 % |
| Speech Commands, test (int8) | 92,1 % | 93,2 % |
| Fin du podcast (jamais entraînée) bien classée | 16,5 % | 94,2 % |
| Clips sans mot-clé acceptés comme mot-clé (≥ 85 %) | 40,5 % (dont 30 `stop`) | 2,5 % |
| Mots-clés de la phase 4 (à travers la carte) | 19 / 20 | 18 / 20 |

- Le podcast confirme la mesure : avant, `stop` est de loin le piège principal.
- Les mots-clés de Speech Commands ne sont pas oubliés ; ils progressent même légèrement.
- L'entrée int8 garde la même échelle (0,0460, point zéro 5) : seul le modèle change sur la carte, pas le firmware.
- **Prudence** : la validation vient du même podcast que l'entraînement (mêmes voix). La vraie preuve sera la mesure sur la carte, sur le podcast de la mesure, que le modèle n'a jamais entendu.

## Étape 4 : mesurer à nouveau (fait)

### Le modèle `ft1`

Fine-tuning à partir de `tcnn_v_32_48_d2_k5_s2_s0`, avec 18,9 min enregistrées à travers la carte :

| Catégorie | Enregistrements | Durée |
|---|---|---|
| `parole` → `unknown` | 3 autres podcasts sur le sport (`podcast_sport_2`, `_3`, `_4`) | 15,8 min |
| `bruit` → `silence` | pièce calme | 3,1 min |

14 époques (meilleure : 10), 83 s d'entraînement sur le PC.

| Contrôle sur PC (données jamais entraînées) | Avant | `ft1` |
|---|---|---|
| Speech Commands, test (int8) | 92,1 % | 92,8 % |
| Fin des enregistrements bien classée | 28,9 % | 99,8 % |
| Clips sans mot-clé acceptés comme mot-clé (≥ 85 %) | 29,1 % (dont 77 `stop`) | 0 % |
| Mots-clés de la phase 4 | 19 / 20 | 18 / 20 |

### Mesure sur la carte

Même protocole qu'avant le fine-tuning, le même jour : 50 mots (10 x 5) et **le même extrait de 10 min du podcast sur le sucre et le sport**, que le modèle n'a jamais entendu.

| Seuil | Avant : mots détectés | Avant : fausses alarmes / h | Après : mots détectés | Après : fausses alarmes / h |
|---|---|---|---|---|
| 70 % | 45 / 50 | 2 447 | 45 / 50 | 162 |
| 80 % | 48 / 50 | 1 883 | 45 / 50 | 126 |
| **85 %** | **47 / 50** | **1 637** | **46 / 50** | **96** |
| 90 % | 45 / 50 | 1 367 | 46 / 50 | 54 |
| 95 % | 44 / 50 | 1 038 | 43 / 50 | 48 |

![Détection et fausses alarmes selon le seuil, avant et après fine-tuning](mesures/avant_apres.png)

- **Les fausses alarmes sont divisées par 17 au seuil de 85 %** : 273 → 16 sur les mêmes 10 minutes. Sur ce podcast, la classe `unknown` gagne maintenant 96 % des décisions, contre 29 % avant.
- **`stop` n'est plus le piège principal** : 139 → 5 fausses alarmes. Restent `off` (5), `stop` (5), `on` (4), `right` et `left` (1 chacun).
- **Les mots-clés restent détectés** : 46 / 50 contre 47 / 50. Le modèle n'a pas appris seulement les 3 podcasts de la collecte : il rejette un podcast qu'il n'a jamais entendu.
- **Un défaut apparaît : `off` n'est plus détecté que 2 fois sur 5**, et les 3 autres sont pris pour `up` avec assurance (85 à 98 %). En apprenant que les sons proches de « off » dans le podcast (« ef**fort** », « en **forme** ») sont `unknown`, le modèle est devenu méfiant envers ce son et bascule vers `up`, son voisin habituel sur ce dataset. Piste de correction : enregistrer à travers la carte quelques répétitions des mots-clés (surtout `off` et `up`) et les ajouter au fine-tuning, pour équilibrer les exemples négatifs.

## Étape 5 : ajouter des mots-clés enregistrés à travers la carte (`ft3`, essai négatif)

### L'idée

Corriger le défaut de `ft1` sur `off` en montrant aussi au modèle **des mots-clés dits à travers la carte**, et pas seulement des exemples à rejeter. `finetune.py` lit pour cela `collecte/mots/<mot>_*.wav` :

- 96 enregistrements d'1 s faits avec `record.py` (`--out ../phase5/collecte/mots`) : 8 ou 9 de chaque mot, plus pour `off` (17) et `up` (14) ;
- les 20 % les plus récents de chaque mot en validation, les autres en entraînement ;
- 10 variantes par enregistrement d'entraînement : décalage de ±100 ms comblé avec le bruit de la pièce, volume de 0,6 à 1,4.

Le premier entraînement (`ft2`) a été refait après avoir supprimé un `off` mal synchronisé et réenregistré 4 `off` : c'est `ft3`.

### Ce que disaient les contrôles sur PC

| Contrôle sur PC | Avant | `ft1` | `ft3` |
|---|---|---|---|
| Speech Commands, test (int8) | 92,1 % | 92,8 % | 92,8 % |
| Clips sans mot-clé acceptés comme mot-clé (≥ 85 %) | 29,1 % | 0 % | 0 % |
| Mots-clés de la phase 4 | 19 / 20 | 18 / 20 | 19 / 20 |
| Mots-clés récents de la collecte (validation) | – | – | **22 / 22** |

Tout annonçait un modèle au moins aussi bon que `ft1`, avec `off` corrigé.

### Ce qu'a mesuré la carte

Même protocole, même extrait de podcast :

| Au seuil de 85 % | Avant | `ft1` | `ft3` |
|---|---|---|---|
| Fausses alarmes par heure | 1 637 | **96** | 648 |
| dont `up` | 228 | 0 | **312** |
| Mots-clés détectés | 47 / 50 | **46 / 50** | 42 / 50 |
| `off` détecté | 4 / 5 | 2 / 5 | **0 / 5** |

![Détection et fausses alarmes selon le seuil : avant, ft1 (« apres ») et ft3](mesures/avant_apres_ft3.png)

`ft3` reste bien meilleur que le modèle d'origine sur les fausses alarmes (÷ 2,5), mais nettement moins bon que `ft1` sur les deux critères. Sur la courbe, `ft1` (« apres ») domine à tous les seuils.

### Pourquoi

- **Des enregistrements défectueux** : sur les 31 enregistrements de `off` et `up`, 6 ont le mot coupé au début ou à la fin de la seconde enregistrée (par exemple `up` entre 875 et 1 000 ms seulement), et 2 autres contiennent de la parole sur presque toute la seconde, beaucoup trop long pour « off ». Ils viennent tous des sessions rapides, avec 3 à 7 s entre deux enregistrements. Multipliés par 10 variantes, ils ont appris au modèle que des **fragments** de son sont des `up` ou des `off` : c'est cohérent avec les 52 fausses alarmes `up` sur le podcast.
- **Une validation trop proche de l'entraînement** : les clips de validation venaient des mêmes sessions, avec la même voix, au même moment et avec les mêmes défauts. Le 22 / 22 mesurait la capacité du modèle à reconnaître ces sessions, pas à reconnaître des mots en conditions réelles.
- **Trop peu de données pour un ajustement stable** : 6 à 14 enregistrements par mot, contre environ 3 000 par mot dans Speech Commands. Quelques clips défectueux suffisent à déplacer le modèle, et le résultat varierait d'un entraînement à l'autre.

## Bilan de la phase 5

**Modèle retenu : `ft1`**, déployé sur la carte (`python finetune.py --nom ft1 --deployer`).

| Au seuil de 85 %, sur la carte | Modèle d'origine | `ft1` |
|---|---|---|
| Fausses alarmes, podcast jamais entendu | 1 637 / h | **96 / h** (÷ 17) |
| Mots-clés détectés | 47 / 50 | 46 / 50 |
| Speech Commands, test (int8) | 92,1 % | 92,8 % |
| Firmware, mémoire, temps de calcul | – | inchangés (seuls les poids changent) |

Ce qui a marché :

- **Mesurer avant de corriger.** Rejouer toutes les décisions de la carte sur PC donne la courbe complète « détection / fausses alarmes » à partir d'une seule session, et la simulation retrouve exactement les détections de la carte.
- **Montrer au modèle ce qui le trompe.** 19 minutes de podcasts et de bruit, enregistrées à travers le micro de la carte et ajoutées à la classe `unknown` existante, suffisent à diviser les fausses alarmes par 17. L'entraînement dure 83 s sur le PC.
- **Garder un examen jamais vu.** L'extrait de podcast de la mesure n'a jamais servi à l'entraînement : c'est ce qui rend la comparaison fiable.

Ce qu'il faut retenir :

- **Seule la mesure sur le matériel tranche.** `ft3` avait de meilleurs contrôles sur PC que `ft1` et s'est révélé moins bon sur la carte.
- **La qualité des données compte plus que leur quantité** quand on en a peu. Un enregistrement mal synchronisé, répété en 10 variantes, pèse lourd.
- **Limites restantes de `ft1`** : `off` n'est détecté que 2 fois sur 5 (confondu avec `up`). Les mots français proches d'un mot-clé (« on », « non ») restent difficiles. Toutes les mesures viennent d'un seul locuteur, d'une seule pièce et d'un seul podcast de test.

Pistes si l'on reprend :

- enregistrer les mots-clés **en continu** avec `collecte.py`, comme la carte les entend en usage réel, puis les découper automatiquement en écartant ceux qui touchent les bords ;
- faire écarter par `finetune.py` les enregistrements coupés, et donner moins de poids aux mots enregistrés à la main (moins de variantes) ;
- valider sur une session enregistrée **un autre jour**, et mesurer sur plusieurs podcasts et plusieurs voix.

### Reproduire

```bash
python finetune.py --nom ft1 --deployer
make -C ../nucleo-kws APP=stream flash
python mesure.py mots  --nom apres
python mesure.py bruit --nom apres --minutes 10 --description "podcast sucre et sport, même extrait"
python mesure.py rapport avant apres
python mesure.py rapport avant apres ft3   # avec l'essai ft3 (mesures nommées ft3)
```
