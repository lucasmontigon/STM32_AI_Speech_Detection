# Phase 4 — Micro et temps réel

Objectif : la carte écoute en continu avec un micro, et reconnaît les mots-clés au fil de l'eau.

## Étape 1 : faire fonctionner le micro (fait)

Avant de brancher le réseau, on vérifie que le son du micro est exploitable : niveau, bruit de fond, saturation, et ressemblance avec les enregistrements de Speech Commands sur lesquels le modèle a été entraîné.

### Le micro : MAX9814

Micro électret avec préamplificateur et **contrôle automatique de gain** (AGC). Sortie analogique centrée sur 1,25 V, au maximum ±1 V : elle reste dans la plage de l'ADC de la carte (0 à 3,3 V).

| MAX9814 | NUCLEO-F446RE |
|---|---|
| VDD | 3V3 (connecteur CN6) : moins bruité que le 5 V de l'USB |
| GND | GND |
| OUT | A0 = **PA0** (ADC1, canal 0) |
| GAIN | VDD → 40 dB (GND : 50 dB, non branché : 60 dB) |
| A/R | non branché |

Le contrôle automatique de gain baisse l'amplification quand le son est fort. Il uniformise le niveau, un peu comme une normalisation du volume, mais l'échelle obtenue n'est pas forcément celle du dataset : c'est ce que l'enregistreur permet de mesurer.

### L'acquisition sur la carte (`nucleo-kws/main_record.c`)

Tout se fait par le matériel, sans interruption, en accès direct aux registres :

- **TIM2** déborde exactement 16 000 fois par seconde (90 MHz / 5 625) et déclenche à chaque fois une conversion ;
- **ADC1** convertit PA0 sur 12 bits (84 cycles d'échantillonnage, conversion en 4,3 µs) ;
- **DMA2** range chaque résultat dans un tampon d'1 s (16 000 échantillons, 32 Ko de RAM), sans le CPU.

Un enregistrement d'1 s démarre sur la commande `r` du PC ou sur un appui du bouton bleu ; la LED reste allumée pendant l'enregistrement. Le son est ensuite envoyé au PC en binaire à 460 800 bauds (0,7 s pour 1 s d'audio), avec une somme de contrôle.

### Le diagnostic sur PC (`record.py`)

Pour chaque enregistrement, le script :

1. sauvegarde le son en WAV (int16, composante continue retirée), plus les valeurs ADC brutes ;
2. mesure la composante continue, la crête, la saturation, le bruit de fond et le niveau de la parole, et les compare aux clips du dataset (bruit ≈ −69 dBFS, parole ≈ −16 dBFS en crête sur 20 ms) ;
3. passe le clip dans le modèle déployé **sur PC**, avec exactement la chaîne de la carte (MFCC de `features.py` + quantification int8), et affiche le mot reconnu.

On obtient ainsi une première mesure de la précision avec le vrai micro, sans rien changer à la carte.

### Utilisation

```bash
cd nucleo-kws
make APP=record flash            # flashe l'enregistreur

cd ../phase4
python record.py test            # un enregistrement + diagnostic
python record.py session --tous --repeter 2   # les 10 mots-clés, 2 fois chacun, avec le score du modèle
```

Les enregistrements vont dans `phase4/enregistrements/`. Ils serviront aussi à un éventuel réentraînement court sur le son du micro (étape 4). Ce sont des enregistrements de voix personnels : ils ne sont pas publiés dans ce dépôt.

### Résultats

**Le micro fonctionne, et le modèle reconnaît 19 mots-clés sur 20** avec son son (une session : les 10 mots-clés, 2 fois chacun, un seul locuteur), contre 92 % sur le jeu de test.

| | Micro de la carte (médiane) | Dataset |
|---|---|---|
| Composante continue | 1,23 V | – |
| Parole (crête sur 20 ms) | −15 dBFS | −16 dBFS |
| Bruit de fond | −44 dBFS | −69 dBFS |
| Saturation | aucune | – |

- **Le niveau de la parole est celui du dataset** : avec le gain de 40 dB, pas besoin de gain logiciel.
- **Le bruit de fond est 25 dB plus fort**. Il est surtout composé de ronflement du secteur (50 Hz), capté par les fils ou l'alimentation USB : dans les passages sans parole, plus de la moitié de son énergie est sous 100 Hz. Lors de premiers essais avec un mauvais contact, il atteignait le niveau de la voix.
- **Il ne gêne pas encore le modèle** : 18 mots sur 20 sont reconnus avec au moins 83 % de confiance. La seule erreur est un `off` pris pour `up` (65 %), et l'autre `off` n'est reconnu qu'à 55 % : c'est le mot le plus fragile, et `off` / `up` est une confusion classique sur ce dataset.
- **Pas de réentraînement nécessaire pour l'instant.** 20 enregistrements d'un seul locuteur restent un petit échantillon : l'étape 3 mesurera plus largement.

## Étape 2 : détection en temps réel (fait)

### Architecture du firmware (`nucleo-kws/main_stream.cc`)

L'ADC et le DMA tournent en continu, le CPU est libre entre les trames.

**Acquisition** (sans interruption, polling des drapeaux DMA) :

- **DMA2** en mode **circulaire**, double tampon de **2 × 320 échantillons** (20 ms chacun).
- Dès qu'une demi-période est prête (drapeau HT ou TC), le CPU traite les 320 nouveaux échantillons.

**Traitement par demi-trame (320 éch., 20 ms)** :

1. **Soustraction DC** (filtre IIR, tau ≈ 0,3 s) : élimine la composante continue de 1,23 V.
2. **Conversion int16** : les 12 bits ADC recentrés sont mis à l'échelle sur 16 bits (×16, pour que la pleine échelle de l'ADC corresponde à celle de l'int16).
3. **Fenêtre glissante** : les 320 nouveaux échantillons glissent dans un tampon de 640 (une trame MFCC), en écrasant les plus anciens.
4. **MFCC** de la fenêtre courante (10 coefficients, 0,53 ms) ; stockage dans un ring de 49 trames.

**Inférence (toutes les 5 nouvelles trames, soit 100 ms)**, une fois la première seconde écoulée :

5. Les 49 trames de l'anneau (déjà quantifiées en int8) sont copiées dans l'entrée du réseau, de la plus ancienne à la plus récente.
6. **Inférence** TFLM + CMSIS-NN : modèle `tcnn_v_32_48_d2_k5_s2` (7,18 ms).
7. **Lissage** : probabilités moyennées sur les **3 dernières décisions** (300 ms), ce qui évite de réagir à une seule décision isolée. Avec 5 décisions (500 ms), un mot court ne restait pas assez longtemps dans la fenêtre pour dépasser le seuil.
8. **Détection** si la meilleure classe est un mot-clé (ni `silence` ni `unknown`) et que sa moyenne dépasse le **seuil** (85 % au départ, réglable en direct avec `+` et `-`). Après une détection, le **même mot** est ignoré 1 s, sinon il serait annoncé plusieurs fois ; un **autre mot** est accepté dès 300 ms, pour pouvoir enchaîner deux mots (« stop down ») :
   - `KWS <mot> <score>` sur le port série ;
   - LED PA5 allumée 300 ms.
9. **Signe de vie** chaque seconde : `LIVE <s> late=<n> max=<µs> thr=<%>`. `late` compte les moitiés de tampon traitées trop tard (doit rester à 0), `max` est le pire temps de traitement d'une moitié.
10. La commande `v` (ou `listen.py --debug`) affiche la meilleure classe à chaque décision : utile pour régler le seuil à l'étape 3.

Les délais (LED, période réfractaire) sont comptés en trames de 20 ms et non avec le compteur de cycles, qui déborde toutes les 24 s.

**Budget CPU (par rapport à une seconde réelle)** :

| Tâche | Temps | CPU |
|---|---|---|
| MFCC (par trame, 50 × s) | 0,53 ms | 2,7 % |
| Inférence (par décision, 10 × s) | 7,18 ms | 7,2 % |
| **Total** | | **≈ 10 %** |

Le reste du temps, le CPU est en polling vide (ou pourrait dormir en WFI).

### Utilisation

```bash
# depuis la racine du projet (nucleo-f446re-blink/)
make -C nucleo-kws APP=stream flash

python phase4/listen.py            # détections
python phase4/listen.py --debug    # + chaque décision, pour régler le seuil
# pendant l'écoute : taper + ou - puis Entrée pour changer le seuil de 5 %
```

`make -C nucleo-kws serial` affiche les lignes brutes ; `listen.py` met les détections en évidence.

### Premiers essais

- La détection fonctionne en continu, sans PC (le PC ne sert qu'à afficher).
- **Fausses détections dans une conversation** : des syllabes de phrases ordinaires déclenchent des mots-clés. Le seuil est passé de 70 % à 85 %, ce qui les réduit sans les supprimer. Le modèle a appris sur des mots isolés et n'a presque jamais vu de conversation : la vraie correction est un réentraînement avec des enregistrements de conversation faits à travers le micro de la carte (étape 4).
- **Deux mots enchaînés** (« stop down ») : le second était perdu, à cause d'une période réfractaire de 1 s pour tous les mots et d'une moyenne sur 500 ms trop longue. Corrigé : réfractaire limité au même mot, moyenne sur 300 ms.

## Suite : phase 5

La mesure en conditions réelles (taux de détection et fausses alarmes par heure, selon le seuil) et le fine-tuning sur des sons enregistrés à travers la carte sont dans [`phase5/`](../phase5/README.md).
