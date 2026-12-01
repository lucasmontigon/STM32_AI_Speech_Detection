🇬🇧 [English version](CAHIER_DES_CHARGES.md)

# Cahier des charges — Détection de mots-clés sur NUCLEO-F446RE

> **Statut de ce document.** Les budgets de ressources et la règle de choix du modèle (marqués **[origine]**) ont été fixés **avant** les mesures, dans [`phase1/phase1/PROTOCOLE.md`](phase1/phase1/PROTOCOLE.md). Les autres exigences ont été formalisées **à la fin du projet**, pour rassembler les objectifs suivis au fil des phases.
>
> Ce document ne contient que les objectifs. Les résultats mesurés face à chaque exigence, y compris quand l'objectif n'est pas atteint, sont dans le [README principal](README.fr.md#résultats-face-au-cahier-des-charges).

## 1. Objectif

Reconnaître des mots-clés prononcés à voix haute, **en continu et entièrement sur un microcontrôleur** : acquisition du micro, extraction des caractéristiques audio, réseau de neurones et décision tournent sur la carte, sans PC ni connexion.

Le projet doit aussi montrer une démarche d'ingénieur : choisir un modèle sur des mesures faites sur la cible, vérifier que la carte calcule exactement comme le PC, et mesurer le système en conditions réelles avant de le corriger.

## 2. Périmètre

| Inclus | Hors périmètre |
|---|---|
| 10 mots-clés anglais de Speech Commands : `yes no up down left right on off stop go`, plus `silence` et `unknown` (12 classes) | Autres langues, vocabulaire personnalisé |
| Un micro analogique (MAX9814) sur l'ADC de la carte | Micro numérique (I2S, PDM) |
| Firmware bare-metal, accès direct aux registres | RTOS, bibliothèque HAL de ST |
| Entraînement, quantification et vérification sur PC | Apprentissage sur la carte |
| Mesures avec un locuteur, une pièce, un podcast de test | Étude multi-locuteurs, multi-pièces |
| | Consommation d'énergie, mise en veille (non mesurées) |

## 3. Contraintes imposées

| Réf. | Contrainte |
|---|---|
| C1 | Cible : NUCLEO-F446RE, Cortex-M4F à 180 MHz, **128 Ko de RAM, 512 Ko de flash**, sans accélérateur |
| C2 | Outils libres : TensorFlow / TensorFlow Lite Micro, CMSIS-NN, CMSIS-DSP, GCC `arm-none-eabi`, Makefile |
| C3 | Pas de HAL ni de système d'exploitation : périphériques (horloges, ADC, DMA, timer, UART) programmés par registres |
| C4 | Audio 16 kHz, fenêtre d'analyse d'1 s, caractéristiques MFCC identiques à l'entraînement |
| C5 | Données d'entraînement publiques (Speech Commands v0.02), complétées uniquement par des sons enregistrés à travers la carte |

## 4. Exigences fonctionnelles

| Réf. | Exigence |
|---|---|
| F1 | Classer chaque fenêtre d'1 s parmi les 12 classes |
| F2 | Fonctionner **en continu et en autonomie** : acquisition, MFCC, réseau et décision sur la carte ; le PC ne sert qu'à afficher |
| F3 | Signaler chaque détection par la **LED** de la carte et par une ligne sur le **port série** |
| F4 | Ne pas annoncer deux fois le même mot, mais accepter **deux mots enchaînés** (« stop down ») |
| F5 | Régler le **seuil de détection sans reflasher** la carte |
| F6 | Signaler chaque seconde que la carte fonctionne, avec le nombre de blocs de son perdus (P8) |

## 5. Exigences de performance

Pour chaque exigence : un **minimum** à respecter, et un **objectif** plus ambitieux.

| Réf. | Exigence | Minimum | Objectif |
|---|---|---|---|
| P1 | Précision int8 sur le test de Speech Commands (12 classes, locuteurs jamais vus) | ≥ 90 % | **≥ 95 %** |
| P2 | Latence d'une inférence sur la carte **[origine]** | ≤ 20 ms | ≤ 10 ms |
| P3 | Chaîne complète sur la carte : 1 s d'audio → MFCC → décision | ≤ 50 ms | ≤ 40 ms |
| P4 | Charge processeur en fonctionnement continu | ≤ 25 % | ≤ 15 % |
| P5 | Fréquence des décisions | une toutes les 100 ms | |
| P6 | Mots-clés détectés en conditions réelles (dits au micro, un par un) | ≥ 90 % | ≥ 95 % |
| P7 | Fausses alarmes pendant une conversation (podcast jamais entendu à l'entraînement) | ÷ 10 par rapport au modèle de départ | ≤ 10 par heure |
| P8 | Aucun son perdu en fonctionnement continu (voir ci-dessous) | 0 bloc perdu sur 10 min | |

**P8 en détail.** Le son arrive par blocs de 20 ms (320 échantillons), que le DMA (Direct Memory Access) écrit en alternance dans deux moitiés d'un tampon. Pendant que le DMA remplit une moitié, le processeur doit avoir fini de traiter l'autre : calcul des MFCC, et toutes les 100 ms le réseau et la décision. S'il prend plus de 20 ms, le DMA réécrit la moitié suivante avant qu'elle ait été lue, et 20 ms de son sont perdus sans que rien ne le signale. Un mot peut alors être coupé ou manqué.

L'exigence : **sur une session de 10 minutes (30 000 blocs), aucun bloc ne doit être traité trop tard.** Le firmware le vérifie lui-même : si les deux moitiés du tampon sont pleines au moment où il en prend une, il a pris du retard, et il incrémente un compteur. Ce compteur et le pire temps de traitement d'un bloc sont envoyés chaque seconde sur le port série (ligne `LIVE … retards=<n> max=<µs>`), et enregistrés par `mesure.py` dans chaque session.

## 6. Exigences de ressources

L'objectif est de **laisser le maximum de place** sur la carte pour d'autres fonctions.

| Réf. | Exigence | Minimum | Objectif |
|---|---|---|---|
| R1 | Taille du modèle en flash **[origine]** | ≤ 256 Ko | le plus léger à performances équivalentes (§ 7) |
| R2 | Arène mémoire du réseau (RAM de travail) **[origine]** | ≤ 40 Ko | ≤ 10 Ko |
| R3 | Flash totale du firmware temps réel | ≤ 50 % (256 Ko) | |
| R4 | RAM statique du firmware temps réel | ≤ 50 % (64 Ko) | |

## 7. Règle de choix du modèle [origine]

Écrite avant les mesures, appliquée en phases 1 et 2 :

1. éliminer les modèles hors budget (P2, R1, R2) ;
2. tracer la frontière de Pareto précision / latence, avec la précision moyenne sur 3 graines ;
3. retenir le plus précis ; **si d'autres sont à moins d'un écart-type de lui, retenir le plus rapide d'entre eux.**

Autrement dit : à performances équivalentes (écart inférieur à la variation d'un entraînement à l'autre), on prend le modèle le plus léger en temps de calcul.

### Pourquoi entraîner chaque modèle avec 3 graines

Un entraînement contient du hasard : les poids de départ sont tirés au hasard, et les exemples sont présentés dans un ordre aléatoire. La **graine** est le nombre qui fixe ce hasard. Avec la même graine, on obtient exactement le même modèle ; avec une autre graine, on obtient un modèle un peu différent, et une précision un peu différente.

Ici, la précision d'un même réseau varie d'environ **0,2 à 0,5 point** d'une graine à l'autre. Or les réseaux comparés en phase 2 ne diffèrent souvent que de quelques dixièmes de point. Avec un seul entraînement par réseau, on risquerait de choisir celui qui a eu le tirage le plus favorable, et pas le meilleur.

Entraîner chaque réseau avec **3 graines** donne :

- une **moyenne**, plus fiable qu'un seul résultat ;
- un **écart-type**, qui mesure la variation due au hasard. C'est lui qui sert de seuil dans la règle : deux réseaux dont l'écart est inférieur à un écart-type sont considérés comme **équivalents**.

**Exemple (phase 2).** La variante à 3 convolutions par étage obtient 93,77 % ± 0,24, et la variante à noyau de 5 obtient 93,64 % ± 0,27. L'écart (0,13 point) est plus petit qu'un écart-type : les deux sont équivalentes, on retient donc la plus rapide, la variante à noyau de 5 (7,18 ms contre 7,76 ms).

La **latence**, elle, ne dépend pas de la graine : elle ne dépend que de la forme du réseau. Elle est donc mesurée une seule fois sur la carte, avec la graine 0.

Trois graines sont un compromis : c'est le minimum pour estimer un écart-type, pour un temps d'entraînement raisonnable. Avec 3 valeurs, cet écart-type reste approximatif ; plus de graines rendraient la comparaison plus sûre, mais l'entraînement plus long.

## 8. Exigences de qualité et de vérification

| Réf. | Exigence |
|---|---|
| Q1 | **Résultats identiques à l'octet près** entre le PC et la carte : sorties du réseau et entrée MFCC quantifiée |
| Q2 | **Règle de décision écrite avant les mesures** ; choix fait sur la validation, le test n'est donné que pour information |
| Q3 | **Données séparées** : découpage de Speech Commands par locuteur ; en phase 5, l'extrait de podcast de la mesure n'est jamais utilisé pour l'entraînement |
| Q4 | **Reproductibilité** : scripts versionnés, graines fixées, 3 graines par modèle, versions de CMSIS-DSP (v1.18.0) et CMSIS-Core (v6.1.0) figées |
| Q5 | **Prévoir la latence** d'un réseau sans l'exécuter (modèle de coût) : erreur ≤ 10 % sur des réseaux jamais vus |
| Q6 | **Valider sur le matériel** : toute amélioration est confirmée par une mesure sur la carte, pas seulement par un contrôle sur PC |

## 9. Déroulement du projet

Le projet avance **par phases**. Chaque phase ajoute une brique à la chaîne et répond à une question précise. Elle n'est terminée que lorsque son critère de validation est vérifié **sur la carte** : la phase suivante peut alors s'appuyer sur elle sans la remettre en cause.

```mermaid
flowchart LR
    V1["Version 1<br/>valider la chaîne"] --> P1["Phase 1<br/>choisir l'architecture"]
    P1 --> P2["Phase 2<br/>prévoir la latence"]
    P2 --> P3["Phase 3<br/>MFCC sur la carte"]
    P3 --> P4["Phase 4<br/>micro et temps réel"]
    P4 --> P5["Phase 5<br/>conditions réelles<br/>et fine-tuning"]
```

### Version 1 — Valider la chaîne PC → carte

- **Objectif :** vérifier, avec un réseau volontairement petit, que toute la chaîne fonctionne avant d'optimiser quoi que ce soit.
- **Travail prévu :** un petit CNN à 4 classes (`yes`, `no`, `silence`, `unknown`), entraîné sur PC, quantifié en int8, exporté en C et exécuté sur la carte avec TensorFlow Lite Micro et CMSIS-NN ; profil du temps passé dans chaque couche.
- **Terminée quand :** les sorties de la carte sont identiques à celles du PC, à l'octet près.
- **Exigences concernées :** Q1.

### Phase 1 — Choisir l'architecture du réseau

- **Objectif :** trouver l'architecture la plus précise qui tient dans le budget de la carte, en mesurant chaque candidat sur la cible plutôt qu'en se fiant au nombre de calculs.
- **Travail prévu :** passer aux 12 classes ; entraîner 6 architectures de familles différentes avec 3 graines chacune ; mesurer leur latence sur la carte ; appliquer la règle de choix (§ 7), écrite avant les mesures.
- **Terminée quand :** un modèle est retenu selon la règle, dans le budget, avec des sorties identiques au PC.
- **Exigences concernées :** P1, P2, R1, R2, Q1 à Q4.

### Phase 2 — Prévoir la latence sans la carte

- **Objectif :** comprendre où part le temps de calcul, et pouvoir trier des architectures sans les entraîner ni les exécuter.
- **Travail prévu :** construire un modèle de coût par type de couche à partir des mesures de la phase 1 ; le valider sur des réseaux qu'il n'a pas vus ; s'en servir pour explorer des variantes de l'architecture retenue, puis entraîner et mesurer les plus prometteuses.
- **Terminée quand :** le modèle de coût prédit la latence de réseaux inédits avec moins de 10 % d'erreur, et une variante est retenue selon la règle du § 7.
- **Exigences concernées :** Q5, P1, P2, R1.

### Phase 3 — Calculer les MFCC sur la carte

- **Objectif :** que la carte transforme elle-même l'audio brut en entrée du réseau, exactement comme pendant l'entraînement.
- **Travail prévu :** réécrire en C le calcul des MFCC de Python, avec la FFT de CMSIS-DSP ; vérifier ce code d'abord sur PC, puis sur la carte avec des clips stockés en flash ; mesurer le temps de chaque étape.
- **Terminée quand :** l'entrée int8 du réseau calculée par la carte est identique à celle de Python, et la chaîne complète (1 s d'audio → décision) tient dans le budget.
- **Exigences concernées :** Q1, P3.

### Phase 4 — Écouter un micro en temps réel

- **Objectif :** passer de clips enregistrés à l'écoute continue d'un vrai micro, sans PC.
- **Travail prévu :** brancher le micro et valider la qualité du son avec un enregistreur (comparaison des niveaux avec le dataset) ; écrire le firmware temps réel : acquisition par ADC et DMA, fenêtre glissante d'1 s, une décision toutes les 100 ms, lissage, seuil, LED et port série ; surveiller les retards de traitement.
- **Terminée quand :** les mots-clés sont détectés en continu sur la carte, sans perte de son.
- **Exigences concernées :** F2 à F6, P4, P5, P8.

### Phase 5 — Mesurer en conditions réelles et améliorer

- **Objectif :** savoir ce que vaut le système hors du dataset, puis corriger ses défauts, en le prouvant par une mesure.
- **Travail prévu :** un protocole de mesure fixe (mots-clés dits au micro, et 10 minutes de conversation qui ne servira jamais à l'entraînement) ; une première mesure de référence ; la collecte de sons à travers le micro de la carte ; un fine-tuning du modèle ; une nouvelle mesure avec exactement le même protocole.
- **Terminée quand :** une amélioration est mesurée sur la carte, sur un contenu jamais entendu à l'entraînement, et le modèle retenu est déployé.
- **Exigences concernées :** P6, P7, Q3, Q6.

## 10. Livrables

| Livrable | Emplacement |
|---|---|
| Entraînement, quantification, export en C | `phase1/phase1/` |
| Modèle de coût et exploration des variantes | `phase2/` |
| MFCC sur la carte, vérification PC / carte | `phase3/`, `nucleo-kws/mfcc.c` |
| Firmware temps réel et enregistreur | `nucleo-kws/main_stream.cc`, `nucleo-kws/main_record.c` |
| Outils de mesure, de collecte et de fine-tuning | `phase5/` |
| Rapport de chaque phase | `README.fr.md` de chaque dossier |
