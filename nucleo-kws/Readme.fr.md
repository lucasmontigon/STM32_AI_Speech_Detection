🇬🇧 [English version](Readme.md)

# Firmware : détection de mots-clés sur la NUCLEO-F446RE

Ce dossier contient la **partie carte** du projet : un firmware C / C++ bare-metal pour la NUCLEO-F446RE (Cortex-M4F à 180 MHz, 512 Ko de flash, 128 Ko de RAM), qui exécute un réseau de neurones quantifié avec **TensorFlow Lite Micro** et **CMSIS-NN**. Il n'y a ni système d'exploitation ni HAL : horloges, timer, ADC, DMA, UART et LED sont programmés directement par leurs registres.

La présentation du projet, les résultats face au cahier des charges et l'histoire phase par phase sont dans le [README principal](../README.fr.md) ([English version](../README.md)).

## État

| | |
|---|---|
| Modèle déployé | `tcnn_v_32_48_d2_k5_s2`, fine-tuné en phase 5 (`ft1`) |
| Précision int8 (jeu de test, locuteurs jamais vus) | 92,8 % |
| Inférence sur la carte | **7,18 ms** |
| Chaîne complète, 1 s d'audio → décision | 33,2 ms |
| Charge du processeur en utilisation continue | ≈ 10 % (une décision toutes les 100 ms) |
| Taille du modèle | 36,3 Ko de flash, 4,9 Ko de RAM de travail (arène) |
| Firmware temps réel en flash | 180 Ko, mesurés avec `size` (exigence R3, atteinte) |
| Firmware temps réel en RAM statique | 28,6 Ko, mesurés avec `size` (exigence R4, atteinte) |

## Programmes du firmware

Le même Makefile produit quatre programmes, choisis avec `APP` :

| `APP=` | Programme | Source | Phase | Usage |
|---|---|---|---|---|
| `model` (par défaut) | test du réseau | `main.cc` | 1, 2 | fait passer les exemples de test dans le réseau et les compare à ceux du PC, à l'octet près, avec le profil par couche |
| `audio` | audio → MFCC → réseau | `main_audio.cc`, `mfcc.c` | 3 | fait passer 1 s d'audio stocké dans toute la chaîne et compare le résultat à celui du PC |
| `record` | enregistreur micro | `main_record.c` | 4, 5 | enregistre 1 s sur commande, ou envoie le son en continu (`c` / `s`) vers le PC |
| `stream` | détection temps réel | `main_stream.cc`, `mfcc.c` | 4, 5 | écoute en continu et signale les détections sur le port série et par la LED |

## Compilation et programmation

À lancer depuis la racine du projet (`nucleo-f446re-blink/`).

```bash
# une seule fois : bibliothèques TensorFlow Lite Micro et CMSIS
cd nucleo-kws && ./setup_tflm.sh && ./setup_cmsis_dsp.sh && cd ..

# firmware temps réel avec le modèle déployé
make -C nucleo-kws APP=stream flash

# affiche la sortie série brute
make -C nucleo-kws serial

# taille du firmware (flash et RAM), pour les exigences R3 et R4
make -C nucleo-kws APP=stream size

# autres programmes
make -C nucleo-kws APP=model flash
make -C nucleo-kws APP=audio flash
make -C nucleo-kws APP=record flash
```

Le port série vaut par défaut `/dev/ttyACM0` ; on le change avec `PORT=...`. Pour écouter avec les détections mises en évidence, lancer `python phase4/listen.py` depuis la racine du projet.

Les fichiers du modèle dans `generated/` sont produits par les scripts PC : `export_to_c.py` (phases 1 et 2), `gen_mfcc_data.py` (phase 3), et `finetune.py --deployer` (phase 5, le modèle actuellement déployé). Dans le programme `audio`, les tables MFCC sont propres au modèle : la carte s'arrête avec un message si le modèle et les tables ne correspondent pas.

## Chaîne temps réel (`main_stream.cc`)

L'ADC et le DMA tournent en continu ; le processeur traite chaque demi-tampon dès qu'il est prêt, sans interruption (les drapeaux du DMA sont scrutés).

**Acquisition**

- **TIM2** déclenche la conversion de l'ADC1 sur **PA0** à 16 kHz.
- **DMA2**, en mode circulaire, double tampon de **2 × 320 échantillons** (20 ms chacun).

**Traitement de chaque demi-tampon de 20 ms**

1. **Suppression de la composante continue** : une moyenne glissante, de constante de temps 0,3 s (`DC_TAU`), est retirée de chaque échantillon.
2. **Conversion en int16** : `(adc − dc) × 16`, pour que la pleine échelle de l'ADC corresponde à la pleine échelle de l'int16.
3. **Fenêtre glissante** : les 320 nouveaux échantillons glissent dans une fenêtre de 640 échantillons (une trame MFCC).
4. **MFCC** de la fenêtre (10 coefficients, 0,53 ms), quantifiés en int8 et stockés dans un anneau de **49 trames** (1 s).

**Inférence, toutes les 5 trames (100 ms)**, une fois la première seconde remplie

5. Les 49 trames de l'anneau sont copiées dans l'entrée du réseau, de la plus ancienne à la plus récente.
6. **Inférence** avec TFLM et CMSIS-NN (7,18 ms).
7. **Lissage** : les probabilités des classes sont moyennées sur les **3 dernières décisions** (300 ms).
8. **Détection** si la meilleure classe est un mot-clé (ni `silence` ni `unknown`) et que sa moyenne dépasse le **seuil** (0,85 au départ, réglable en direct par pas de 5 % avec `+` et `-`) :
   - le **même mot** est ignoré pendant 10 décisions (1 s), pour ne pas l'annoncer plusieurs fois ;
   - un **autre mot** est accepté après 3 décisions (300 ms), pour pouvoir enchaîner deux mots (« stop down ») ;
   - la ligne `KWS <mot> <score>` est affichée, et la LED (PA5) est allumée pendant 15 trames (300 ms).
9. **Signe de vie** chaque seconde : `LIVE <s> late=<n> max=<µs> thr=<%>`. `late` compte les demi-tampons traités trop tard (il doit rester à 0), et `max` est le pire temps de traitement d'un demi-tampon.

Les délais (LED, périodes réfractaires) sont comptés en trames de 20 ms et non avec le compteur de cycles, qui déborde toutes les 24 s.

**Commandes série**

| Touche | Effet |
|---|---|
| `+` / `-` | seuil plus haut / plus bas de 5 % |
| `v` | affiche la meilleure classe et son score à chaque décision (`DBG <mot> <score>`), pour les mesures et le réglage du seuil |

**Budget de calcul**

| Tâche | Temps | Processeur |
|---|---|---|
| MFCC (par trame, 50 fois par seconde) | 0,53 ms | 2,7 % |
| Inférence (par décision, 10 fois par seconde) | 7,18 ms | 7,2 % |
| **Total** | | **≈ 10 %** |

## Mémoire

- L'arène du réseau est maintenant réservée à **8 Ko** (elle était de 48 Ko), alors que seuls **4,9 Ko** sont utilisés. Avec la réserve de 48 Ko, la RAM statique était de 69 Ko, au-delà du budget de 64 Ko ; elle est maintenant de 28,6 Ko (`size` : data 104 o + bss 29 224 o), vérifié sur la carte.
- Le code et les tables MFCC prennent environ 21 Ko de flash (coefficients de FFT et tables MFCC compris).
- Les chiffres complets du firmware temps réel (flash et RAM statique) restent à mesurer avec `make -C nucleo-kws APP=stream size`.

## Organisation du dossier

```
nucleo-kws/
├── Makefile                 compilation, programmation, port série, taille (APP = model | audio | record | stream)
├── setup_tflm.sh            construit la bibliothèque TensorFlow Lite Micro (une fois)
├── setup_cmsis_dsp.sh       télécharge CMSIS-DSP v1.18.0 (une fois)
├── main.cc                  test du réseau : validation par rapport au PC, profil par couche (APP=model)
├── main_audio.cc            test audio → MFCC → réseau (APP=audio)
├── main_record.c            enregistreur micro, modes unique et continu (APP=record)
├── main_stream.cc           détection de mots-clés temps réel (APP=stream)
├── mfcc.c, mfcc.h           calcul des MFCC, identique sur la carte et sur le PC
├── board.c, board.h         horloge 180 MHz, UART, LED, compteur de cycles, ADC et DMA
├── startup.c                code de démarrage et table des vecteurs
├── stm32f446re.ld           plan mémoire (flash et RAM)
├── generated/               modèle et tables produits par les scripts PC
├── tflm/                    TensorFlow Lite Micro (créé par setup_tflm.sh)
├── cmsis_dsp/, cmsis_core/  bibliothèques CMSIS (créées par les scripts d'installation)
```

## Version 1 et phases

- **La version 1** a validé la chaîne avec un CNN à 4 classes, dont les sorties sont identiques au PC à l'octet près. Ses fichiers sont dans `AI_speech_detection/` à la racine.
- **Phase 1** compare 6 architectures sur la carte : [phase1/phase1/README.fr.md](../phase1/phase1/README.fr.md).
- **Phase 2** prédit la latence des réseaux sans les exécuter : [phase2/README.md](../phase2/README.fr.md).
- **Phase 3** déplace le calcul des MFCC sur la carte : [phase3/README.md](../phase3/README.fr.md).
- **Phase 4** ajoute le micro et la détection temps réel : [phase4/README.md](../phase4/README.fr.md).
- **Phase 5** mesure les conditions réelles et fine-tune le modèle : [phase5/README.md](../phase5/README.fr.md).

## Limites connues

- **La consommation d'énergie n'est pas mesurée**, et il n'y a pas de mise en veille entre deux trames : le processeur scrute les drapeaux du DMA.
- **Un seul locuteur, une seule pièce, un seul podcast de test** pour les mesures en conditions réelles.
- **Les mots français courts proches d'un mot-clé** (comme « on » et « non ») restent difficiles : le modèle n'entend qu'une seconde.
- **Le mot `off`** n'est détecté que 2 fois sur 5 avec le modèle déployé (confondu avec `up`).
- **Une seule carte, un seul compilateur, une seule version de CMSIS-NN** : les chiffres de coût sont propres à cette configuration.

## Suite

- ~~Ramener la réserve de l'arène de 48 Ko à 8 Ko~~ : fait dans `main_stream.cc`, RAM statique de 28,6 Ko (R4 atteinte).
- Enregistrer les mots-clés en continu et écarter les enregistrements coupés avant le fine-tuning.
- Améliorer la recette d'entraînement pour dépasser le plafond de 93,5 à 93,8 % de la famille d'architectures.

---

**Auteur :** Lucas Montigon — ingénieur systèmes embarqués (Polytech Grenoble, IESE).
