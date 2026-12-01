🇬🇧 [English version](README.md)

# Détection de mots-clés en temps réel sur microcontrôleur : IA embarquée int8 sur STM32

Une carte **NUCLEO-F446RE** (Cortex-M4F à 180 MHz, 128 Ko de RAM) écoute en continu un micro et reconnaît 10 mots prononcés (« yes », « no », « stop », « go »…). Tout se passe sur la carte : acquisition du son, calcul des caractéristiques audio (MFCC), réseau de neurones quantifié en int8 et décision. Le PC ne sert qu'à entraîner le modèle et à afficher les résultats.

Le projet couvre toute la chaîne, des données jusqu'au firmware bare-metal, et la valide par des mesures sur la carte à chaque étape. Les objectifs sont fixés dans le **[cahier des charges](CAHIER_DES_CHARGES.fr.md)**, et les résultats sont comparés à ces objectifs [plus bas](#résultats-face-au-cahier-des-charges).

## Démo

[![Démo : mots-clés détectés en direct par la carte, puis parole normale sans détection](images/demo_thumbnail.jpg)](Lucas_KWS_demo_captioned.mp4)

*36 s, légendée en anglais. Mots-clés dits un par un (seuil à 85 %), puis deux phrases normales sans aucune détection (seuil monté à 95 %). La LED de la carte s'allume à chaque détection ; le terminal ne fait qu'afficher ce que la carte envoie sur le port série.*

## En bref

| | |
|---|---|
| Tâche | 12 classes de Speech Commands v2 : 10 mots-clés, `silence` et `unknown` |
| Modèle | réseau convolutif temporel, 27 148 paramètres, quantifié en int8 |
| Précision int8 (test, locuteurs jamais vus) | **92,8 %** |
| Inférence sur la carte | **7,18 ms** |
| Chaîne complète, 1 s d'audio → décision | **33,2 ms** |
| Charge du processeur en continu | **≈ 10 %** (une décision toutes les 100 ms) |
| Mémoire du réseau | **36,3 Ko** de flash, **4,9 Ko** de RAM de travail |
| Carte et PC | résultats **identiques à l'octet près** (MFCC et réseau) |
| Conditions réelles, au micro | 46 mots-clés sur 50 détectés |
| Fausses alarmes pendant une conversation | **÷ 17** après fine-tuning : de 1 637 à 96 par heure |

## La chaîne sur la carte

```mermaid
flowchart LR
    A[Micro MAX9814] --> B["ADC 12 bits<br/>16 kHz (TIM2)"]
    B --> C["DMA<br/>double tampon<br/>2 × 20 ms"]
    C --> D["MFCC<br/>CMSIS-DSP<br/>0,53 ms / trame"]
    D --> E["Anneau de<br/>49 trames (1 s)"]
    E --> F["Réseau int8<br/>TFLite Micro + CMSIS-NN<br/>7,18 ms, toutes les 100 ms"]
    F --> G["Lissage<br/>+ seuil"]
    G --> H[LED + port série]
```

Le firmware n'utilise ni système d'exploitation ni bibliothèque HAL : horloges, timer, ADC, DMA et UART sont programmés directement par leurs registres.

## Les étapes du projet

Chaque phase répond à une question, avec ses mesures et ses scripts.

| Phase | Question | Réponse | Détail |
|---|---|---|---|
| Version 1 | La chaîne PC → carte fonctionne-t-elle ? | Oui : petit CNN à 4 classes, sorties identiques au PC à l'octet près | `AI_speech_detection/`, `nucleo-kws/` |
| 1 | Quelle architecture pour cette carte ? | 6 architectures mesurées sur la carte. La convolution temporelle est aussi précise que la meilleure et 2,8 fois plus rapide. Le nombre de calculs ne prédit pas le temps d'exécution | [phase1/phase1/README.md](phase1/phase1/README.md) |
| 2 | Peut-on prévoir la latence sans la carte ? | Un modèle de coût par type de couche prédit la latence à **1,3 %** près sur des réseaux qui n'existaient pas encore. 204 variantes évaluées en quelques minutes | [phase2/README.md](phase2/README.md) |
| 3 | La carte peut-elle calculer les MFCC elle-même ? | Oui, **exactement** comme le Python d'entraînement : 0 valeur différente sur 3 920, en 0,53 ms par trame | [phase3/README.md](phase3/README.md) |
| 4 | Peut-on écouter un vrai micro en continu ? | Oui : ADC + DMA, détection en temps réel, LED et port série | [phase4/README.md](phase4/README.md) |
| 5 | Que vaut le système en conditions réelles, et comment l'améliorer ? | Bon sur les mots dits exprès, mais 1 637 fausses alarmes par heure de conversation. Un fine-tuning sur 19 minutes de sons captés par la carte les divise par 17 | [phase5/README.md](phase5/README.md) |

![Détection et fausses alarmes selon le seuil, avant et après fine-tuning](phase5/mesures/avant_apres_ft3.png)

*Mesuré sur la carte : 50 mots-clés dits au micro, et 10 minutes d'un podcast français jamais entendu pendant l'entraînement. « apres » est le modèle déployé (`ft1`) ; `ft3` est un second essai, écarté.*

## Résultats face au cahier des charges

Modèle déployé : `ft1`, c'est-à-dire `tcnn_v_32_48_d2_k5_s2` après fine-tuning (phase 5). Le détail de chaque exigence est dans le [cahier des charges](CAHIER_DES_CHARGES.fr.md).

| Réf. | Exigence | Cible | Résultat | Statut |
|---|---|---|---|---|
| F1 | Classes reconnues | 12 classes | 12 classes | Atteint |
| F2 | Fonctionnement autonome en continu | tout sur la carte | PC en affichage seul | Atteint |
| F3 | Signalement des détections | LED + port série | LED 300 ms + `KWS <mot> <score>` | Atteint |
| F4 | Pas de doublon, deux mots enchaînés | « stop down » reconnu | même mot ignoré 1 s, autre mot accepté après 300 ms | Atteint |
| F5 | Seuil réglable sans reflasher | oui | touches `+` / `-` | Atteint |
| F6 | Signe de vie, son perdu signalé | chaque seconde | ligne `LIVE` | Atteint |
| P1 | Précision int8 (test) | ≥ 90 %, objectif 95 % | **92,8 %** | Minimum atteint, **objectif non atteint** |
| P2 | Latence d'une inférence | ≤ 20 ms, objectif 10 ms | **7,18 ms** | Atteint |
| P3 | 1 s d'audio → décision | ≤ 50 ms, objectif 40 ms | **33,2 ms** | Atteint |
| P4 | Charge du processeur | ≤ 25 %, objectif 15 % | **≈ 10 %** (calculé à partir des temps mesurés) | Atteint |
| P5 | Fréquence des décisions | toutes les 100 ms | toutes les 100 ms | Atteint |
| P6 | Mots-clés détectés au micro | ≥ 90 %, objectif 95 % | **92 %** (46 / 50), mais `off` 2 / 5 | Minimum atteint, objectif non atteint |
| P7 | Fausses alarmes en conversation | ÷ 10, objectif ≤ 10 / h | **96 / h** au lieu de 1 637 (÷ 17) | Minimum atteint, **objectif non atteint** |
| P8 | Son perdu en continu | 0 bloc sur 10 min | **0 bloc perdu** sur 3 sessions de 10 min (90 000 blocs de 20 ms) | Atteint |
| R1 | Taille du modèle | ≤ 256 Ko, le plus léger | **36,3 Ko** | Atteint |
| R2 | RAM de travail du réseau | ≤ 40 Ko, objectif 10 Ko | **4,9 Ko** | Atteint |
| R3 | Flash du firmware temps réel | ≤ 256 Ko | **180 Ko** (mesuré avec `size`) | Atteint |
| R4 | RAM statique du firmware | ≤ 64 Ko | **28,6 Ko** (mesuré avec `size`, après réduction de l'arène de 48 à 8 Ko) | Atteint |
| Q1 | Carte et PC identiques | à l'octet près | MFCC : 0 valeur différente sur 3 920 ; sorties du réseau identiques | Atteint |
| Q2 | Règle de choix écrite avant les mesures | oui | `PROTOCOLE.md`, choix sur la validation | Atteint |
| Q3 | Données séparées | oui | par locuteur ; extrait de mesure jamais entraîné | Atteint |
| Q4 | Reproductibilité | oui | scripts, 3 graines par modèle, versions figées | Atteint |
| Q5 | Prédiction de la latence | erreur ≤ 10 % | **5,3 %**, et **1,3 %** sur des réseaux inédits | Atteint |
| Q6 | Validation sur la carte | chaque modèle mesuré | `ft3`, meilleur sur PC, écarté après mesure | Atteint |

### Écarts et explications

**Précision de 95 % (P1).** Toute la famille de réseaux explorée plafonne vers 93,5 – 93,8 % en validation : un réseau 2,6 fois plus gros ou un étage de plus n'apportent rien. Le plafond vient sans doute de la recette d'entraînement (taux d'apprentissage fixe, arrêt précoce) plutôt que de la taille du modèle. Le DS-CNN « small » de référence (MLPerf Tiny), testé en phase 1, n'a pas fait mieux (91,05 %) pour 71,6 ms. Pistes : taux d'apprentissage décroissant, entraînement plus long, augmentation de données plus forte.

**Conditions réelles (P6, P7).** Le modèle d'origine n'avait jamais entendu de conversation : dans un podcast sur le sport, « sport » déclenchait `stop` et « effort » déclenchait `off`. Le fine-tuning divise les fausses alarmes par 17, mais il en reste 96 par heure, et `off` est souvent confondu avec `up`. Un second essai, qui ajoutait des mots-clés enregistrés à la main (`ft3`), était meilleur sur PC mais moins bon sur la carte, à cause d'enregistrements coupés : il a été écarté. Pistes : enregistrer les mots-clés en continu, écarter automatiquement les enregistrements coupés, mesurer avec plusieurs voix et plusieurs contenus.

**RAM (R4), atteinte après correction.** La première mesure donnait 69 Ko de RAM statique, au-delà du budget de 64 Ko : le firmware réservait 48 Ko pour l'arène du réseau alors qu'il n'en utilisait que 4,9 Ko. L'arène est maintenant réservée à 8 Ko (`main_stream.cc`), ce qui ramène la RAM statique à 28,6 Ko (`size` : data 104 o + bss 29 224 o). Le firmware a été vérifié sur la carte après le changement.

## Matériel et logiciels

| | |
|---|---|
| Carte | NUCLEO-F446RE : STM32F446RE, Cortex-M4F à 180 MHz, 512 Ko de flash, 128 Ko de RAM |
| Micro | MAX9814 (préampli à gain automatique) sur l'entrée analogique PA0 |
| Firmware | C / C++ bare-metal, `arm-none-eabi-gcc`, Makefile, `st-flash` |
| Bibliothèques sur la carte | TensorFlow Lite Micro, CMSIS-NN, CMSIS-DSP v1.18.0, CMSIS-Core v6.1.0 |
| PC | Python, TensorFlow / Keras, NumPy, SciPy, Matplotlib, pySerial |
| Données | [Speech Commands v2](https://arxiv.org/abs/1804.03209), plus 19 minutes de sons enregistrés à travers la carte |

## Organisation du dépôt

```
.
├── README.md                 version anglaise : synthèse et résultats
├── README.fr.md              ce fichier : synthèse et résultats
├── CAHIER_DES_CHARGES.md     objectifs, contraintes, exigences chiffrées (version anglaise)
├── CAHIER_DES_CHARGES.fr.md  objectifs, contraintes, exigences chiffrées (version française)
├── Lucas_KWS_demo_captioned.mp4  vidéo de démonstration (36 s, légendée)
├── images/                   schéma de câblage, miniature de la démo
├── AI_speech_detection/      version 1, partie PC (4 classes)
├── phase1/phase1/            données, entraînement, quantification, export en C ; comparaison d'architectures
├── phase2/                   modèle de coût et exploration de 204 variantes
├── phase3/                   MFCC sur la carte, vérification PC / carte
├── phase4/                   micro : enregistreur, écoute en temps réel
├── phase5/                   mesure en conditions réelles, collecte de sons, fine-tuning
└── nucleo-kws/               firmware : temps réel, enregistreur, MFCC, carte
```

**Langue du code.** Le projet a été développé en français. Les commentaires et les messages du port série des fichiers principaux sont en anglais : le firmware temps réel (`nucleo-kws/main_stream.cc`), le calcul des MFCC sur la carte (`nucleo-kws/mfcc.c`, `mfcc.h`) et le script d'écoute (`phase4/listen.py`). Les autres scripts restent commentés en français.

## Câblage du micro

![Câblage du MAX9814 sur la NUCLEO-F446RE](images/cablage_micro.svg)

| Micro (MAX9814) | Carte (NUCLEO-F446RE) | Rôle |
|---|---|---|
| VDD | 3V3 | Alimentation du micro et du préampli |
| GND | GND | Masse commune |
| OUT | A0 (PA0) | Signal audio, entrée de l'ADC1 canal 0 |
| GAIN | VDD | Gain fixe de 40 dB |
| A/R | non branché | Réglage de la dynamique : laissé au réglage par défaut du fabricant |

Le MAX9814 est un micro à électret suivi d'un préampli. Sa sortie est analogique et centrée sur la moitié de la tension d'alimentation. La voix est donc un petit signal qui oscille autour de ce point central. L'ADC de la carte convertit cette tension sur 12 bits, à 16 kHz : un timer (TIM2) déclenche chaque conversion, et le DMA range les échantillons dans deux demi-tampons de 20 ms. Le gain est fixé par le câble GAIN → VDD et ne s'adapte pas au niveau sonore : un son fort ou faible est amplifié de la même façon.

Le branchement est aussi documenté dans le code (`phase4/` et `nucleo-kws/`).

## Essayer

```bash
# une seule fois : bibliothèques de la carte
cd nucleo-kws && ./setup_tflm.sh && ./setup_cmsis_dsp.sh && cd ..

# firmware temps réel, avec le modèle déployé
make -C nucleo-kws APP=stream flash
python -m pip install pyserial     # une seule fois, pour lire le port série
python phase4/listen.py            # affiche les mots détectés
```

Pour réentraîner, mesurer ou refaire le fine-tuning, voir le README de chaque phase.

## Limites

- **Un seul locuteur, une seule pièce, un seul podcast de test** pour les mesures en conditions réelles : les chiffres de la phase 5 sont un ordre de grandeur, pas une évaluation générale.
- **Mots proches des mots-clés.** Un mot français qui sonne comme un mot-clé (« on », « non ») reste difficile : le modèle n'entend qu'une seconde, sans le contexte de la phrase.
- **Consommation d'énergie non mesurée**, et pas de mise en veille entre deux trames.
- **Modèle de coût propre à cette configuration** : cette carte, ce compilateur, cette version de CMSIS-NN.
- **Comparaison avec les publications indicative** : même tâche à 12 classes et même découpage par locuteur, mais pas exactement le protocole de MLPerf Tiny.

## Références

- P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018. [arXiv:1804.03209](https://arxiv.org/abs/1804.03209)
- Y. Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*, 2017. [arXiv:1711.07128](https://arxiv.org/abs/1711.07128)
- C. Banbury et al., *MLPerf Tiny Benchmark*, 2021. [arXiv:2106.07597](https://arxiv.org/abs/2106.07597)
- [TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro), [CMSIS-NN](https://github.com/ARM-software/CMSIS-NN), [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP)
- STMicroelectronics, *RM0390 — STM32F446xx Reference Manual*.

---

**Auteur :** Lucas Montigon — ingénieur systèmes embarqués (Polytech Grenoble, IESE).
