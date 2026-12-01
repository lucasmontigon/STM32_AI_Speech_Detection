🇫🇷 [Version française](README.fr.md)

# Phase 5 — Real-condition measurement and fine-tuning

**Result: with the `ft1` model, on the same podcast never heard before, false alarms drop from 1,637 to 96 per hour (÷ 17), with 46 keywords out of 50 detected instead of 47. A second attempt (`ft3`), which added keywords recorded by hand, was worse on the board although all the PC checks were better: `ft1` remains the deployed model.**

Goal: **measure** real-time detection on the board (phase 4), then **correct it through fine-tuning** on sounds recorded through the board's microphone, and **measure again** with exactly the same protocol to get a quantified before / after.

## The starting problem

The first tests of phase 4 show two things:

- clearly spoken keywords are well recognised (19/20 on the phase 4 recordings);
- in a **conversation**, syllables of ordinary sentences trigger keywords. Raising the threshold from 70% to 85% reduces these false alarms without eliminating them.

The model learned on Speech Commands: one-second clips containing a single isolated word. Its `unknown` class contains other isolated words, but almost never continuous conversation. It has therefore never learned to reject what misleads it here.

## Step 1: measure (`mesure.py`)

### The principle: record every decision, then replay

Counting detections at a single threshold does not tell whether another threshold would have been better. The script therefore records **every decision** of the board: with the `v` command, the firmware sends the best class and its average score at each decision (`DBG <word> <score>`, every 100 ms).

On the PC, the script **replays the exact firmware rule** (threshold, same word ignored for 1 s, different word accepted after 300 ms) for each threshold from 50 to 95%. With one word session and one noise session, we get the complete curve:

- **detection rate**: among the requested keywords, how many are detected (and with the right word) within 3 s;
- **false alarms per hour**: detections during a conversation or on TV, without a keyword said on purpose.

Choosing a threshold then amounts to choosing a point on this curve. A better model has a curve that is higher and further to the left: more words detected for fewer false alarms.

### Protocol

| Session | Content | Duration |
|---|---|---|
| `mots` | the 10 keywords, 5 times each, in random order; one word shown every 3.8 s | ~3 min |
| `bruit` | conversation, video or TV next to the microphone, without saying any keyword on purpose | 10 min |

To keep the before / after honest, the conditions stay the same: same room, same distance to the microphone, same type of noise (for example, the same video).

### Usage

Prerequisite: the real-time firmware is running on the board (`make -C nucleo-kws APP=stream flash`).

```bash
cd phase5
python mesure.py mots  --nom avant
python mesure.py bruit --nom avant --minutes 10 --description "YouTube video, conversation"
python mesure.py rapport avant            # table by threshold + chart mesures/avant.png
```

The sessions are saved in `phase5/mesures/` (JSON). Several sessions with the same name are combined in the report. The board's threshold does not matter during measurement, since every decision is recorded; it is only used for the live display.

### Results before fine-tuning

Measurement of 25/11/2026, model `tcnn_v_32_48_d2_k5_s2`: 50 words (10 keywords × 5) and 10 min of a French podcast about sugar and sport, next to the microphone.

| Threshold | Words detected | False alarms per hour |
|---|---|---|
| 70% | 45 / 50 | 2,447 |
| 85% | **47 / 50** | **1,637** |
| 95% | 44 / 50 | 1,038 |

- **The simulation is exact**: replayed on the PC, the detection rule finds the board's 273 detections, one by one.
- **On keywords said on purpose, the model is good**: 47 / 50 at 85% (1 miss, 2 wrong words).
- **On the podcast, it is unusable**: one false alarm every 2 s at 85%, and still one every 3 s at 95%. The threshold does not solve the problem: the model is wrong **with confidence**.
- **`stop` and `off` make up 78% of the false alarms** (139 and 74 out of 273), regularly throughout the 10 min. The podcast talks about **sport** (close to "stop") and ef**fort** / **forme** (close to "off"). The `silence` class almost never wins (18 decisions out of 6,117): speech is continuous.
- The model has never heard French or continuous conversation: its `unknown` class contains only isolated English words. This is what fine-tuning must correct.

**Expected limit**: a French word that is pronounced almost like a keyword ("on", "non" / `no`) will remain difficult, because the sound is the same; only the context of the sentence distinguishes them, and the model hears only one second.

### Rule for an honest before / after

- The podcast excerpt of the measurement is used **only for measuring**. It is never used for training, otherwise the "after" measurement would amount to grading the model on its own examples.
- After fine-tuning, we measure on this same excerpt (direct comparison), then on a **second content never heard before**, to check that the model has learned to reject speech in general, and not just this podcast.

## Step 2: collect sounds through the board (`collecte.py`)

So that the model learns the real sound of the microphone (background noise, mains hum, automatic gain control), the examples are recorded **through the board**, not on the PC.

### The recorder's continuous mode

The phase 4 recorder (`nucleo-kws/main_record.c`, `make APP=record`) has one more command:

- `c`: the DMA switches to **circular** mode over 2 × 320 samples. Each full half-buffer (20 ms of sound) is sent as a binary packet on the serial port while the DMA fills the other one;
- `s`: stop, then an end packet with the number of packets sent and of delays.

A packet is 647 bytes: `A5 5A 'D'`, a 16-bit number, 320 samples, a checksum. At 460,800 baud, it is sent in 14 ms, less than the 20 ms of sound it contains. The PC checks the checksum and the continuity of the numbers: a lost or corrupted packet is counted and replaced, to keep the right duration.

The sound is converted **exactly as in the real-time firmware** (moving average removed with a time constant of 0.3 s, then ×16). Tested against the firmware loop: at most 1 step of difference over 20,000 samples (float32 rounding).

### What to record

| Category | Content | Will become |
|---|---|---|
| `parole` (speech) | podcasts, radio, TV, conversations, in French and in English (without the keywords); other sport podcasts are ideal | `unknown` |
| `bruit` (noise) | ambient sound without speech: quiet room, fan, street, music without lyrics | `silence` |

Aim for about twenty minutes of varied `parole` (several sources and voices) and a few minutes of `bruit`. Never the measurement excerpt.

```bash
make -C nucleo-kws APP=record flash
cd phase5
python collecte.py parole --nom podcast_sport_2 --minutes 5 --note "other sport podcast, normal volume"
python collecte.py bruit  --nom piece_calme --minutes 3
```

The files go to `phase5/collecte/<category>/`: 16 kHz WAV, raw ADC values and an information sheet (`_info.json`).

Only `collecte/bruit/` is published in this repository: `parole/` holds recordings of third-party podcasts, and `mots/` personal voice recordings.

## Step 3: fine-tuning (`finetune.py`)

Training is done on the PC, as in phase 1. The board served only as a microphone.

### What the script does

- **Starting point**: the weights of the deployed model (`tcnn_v_32_48_d2_k5_s2_s0`). We do not relearn everything, we adjust.
- **Data**: the whole Speech Commands training set, so as not to forget the keywords, plus the recordings from `collecte/`, cut into 1-second clips:
  - `parole/` → `unknown` class;
  - `bruit/` → `silence` class.

  **No new class**: the model keeps its 12 outputs. The `unknown` class ("no keyword") contained only isolated English words; it now also learns continuous speech heard through the board's microphone.
- **Split**: the first 80% of each recording are used for training (one clip every 0.25 s, varied volume from 0.6 to 1.4), the last 20% for validation (one clip every 0.5 s, never trained on). Gaps in the serial link are avoided.
- **Recipe**: learning rate of 2e-4 (5 times smaller than in phase 1), at most 15 epochs, stop if validation does not improve for 4 epochs.
- **Before / after check** on data never trained on: Speech Commands test set, the end of the recordings, and the 20 keywords recorded through the board in phase 4.
- **Deployment** (`--deployer`): the same chain as in phases 2 and 3, with `quantize.py` (int8), `export_to_c.py` (model in C) and `gen_mfcc_data.py` (board MFCC tables).

```bash
cd phase5
python finetune.py --nom ft1               # trains, shows before / after -> runs/ft1/
python finetune.py --nom ft1 --deployer    # int8 + C files in nucleo-kws/generated/
make -C ../nucleo-kws APP=stream flash
python finetune.py --restaurer             # to go back to the original model
```

### First trial (only 5 min of podcast, 3 epochs)

Trial run to validate the script, with a single recording (`podcast_sport_2`, a different podcast from the measurement one):

| | Before | After |
|---|---|---|
| Speech Commands, test (float32) | 92.2% | 93.0% |
| Speech Commands, test (int8) | 92.1% | 93.2% |
| End of the podcast (never trained on) correctly classified | 16.5% | 94.2% |
| Clips without a keyword accepted as a keyword (≥ 85%) | 40.5% (including 30 `stop`) | 2.5% |
| Phase 4 keywords (through the board) | 19 / 20 | 18 / 20 |

- The podcast confirms the measurement: before, `stop` is by far the main trap.
- The Speech Commands keywords are not forgotten; they even improve slightly.
- The int8 input keeps the same scale (0.0460, zero point 5): only the model changes on the board, not the firmware.
- **Caution**: the validation comes from the same podcast as the training (same voices). The real proof will be the measurement on the board, on the measurement podcast, which the model has never heard.

## Step 4: measure again (done)

### The `ft1` model

Fine-tuning from `tcnn_v_32_48_d2_k5_s2_s0`, with 18.9 min recorded through the board:

| Category | Recordings | Duration |
|---|---|---|
| `parole` → `unknown` | 3 other sport podcasts (`podcast_sport_2`, `_3`, `_4`) | 15.8 min |
| `bruit` → `silence` | quiet room | 3.1 min |

14 epochs (best: 10), 83 s of training on the PC.

| PC check (data never trained on) | Before | `ft1` |
|---|---|---|
| Speech Commands, test (int8) | 92.1% | 92.8% |
| End of the recordings correctly classified | 28.9% | 99.8% |
| Clips without a keyword accepted as a keyword (≥ 85%) | 29.1% (including 77 `stop`) | 0% |
| Phase 4 keywords | 19 / 20 | 18 / 20 |

### Measurement on the board

Same protocol as before fine-tuning, the same day: 50 words (10 × 5) and **the same 10-min excerpt of the sugar and sport podcast**, which the model has never heard.

| Threshold | Before: words detected | Before: false alarms / h | After: words detected | After: false alarms / h |
|---|---|---|---|---|
| 70% | 45 / 50 | 2,447 | 45 / 50 | 162 |
| 80% | 48 / 50 | 1,883 | 45 / 50 | 126 |
| **85%** | **47 / 50** | **1,637** | **46 / 50** | **96** |
| 90% | 45 / 50 | 1,367 | 46 / 50 | 54 |
| 95% | 44 / 50 | 1,038 | 43 / 50 | 48 |

![Detection and false alarms as a function of the threshold, before and after fine-tuning](mesures/before_after.png)

- **False alarms are divided by 17 at the 85% threshold**: 273 → 16 over the same 10 minutes. On this podcast, the `unknown` class now wins 96% of the decisions, against 29% before.
- **`stop` is no longer the main trap**: 139 → 5 false alarms. Remaining: `off` (5), `stop` (5), `on` (4), `right` and `left` (1 each).
- **Keywords remain detected**: 46 / 50 against 47 / 50. The model did not just learn the 3 collection podcasts: it rejects a podcast it has never heard.
- **One defect appears: `off` is detected only 2 times out of 5**, and the other 3 are taken for `up` with confidence (85 to 98%). By learning that sounds close to "off" in the podcast (ef**fort**, en **forme**) are `unknown`, the model became wary of this sound and tips over to `up`, its usual neighbour in this dataset. Possible fix: record a few repetitions of the keywords through the board (especially `off` and `up`) and add them to the fine-tuning, to balance the negative examples.

## Step 5: add keywords recorded through the board (`ft3`, a negative trial)

### The idea

Fix the `off` defect of `ft1` by also showing the model **keywords said through the board**, not just examples to reject. For this, `finetune.py` reads `collecte/mots/<word>_*.wav`:

- 96 one-second recordings made with `record.py` (`--out ../phase5/collecte/mots`): 8 or 9 of each word, plus more for `off` (17) and `up` (14);
- the 20% most recent recordings of each word in validation, the others in training;
- 10 variants per training recording: a ±100 ms shift filled with room noise, volume from 0.6 to 1.4.

The first training run (`ft2`) was redone after removing a badly synchronised `off` and re-recording 4 `off`: this is `ft3`.

### What the PC checks showed

| PC check | Before | `ft1` | `ft3` |
|---|---|---|---|
| Speech Commands, test (int8) | 92.1% | 92.8% | 92.8% |
| Clips without a keyword accepted as a keyword (≥ 85%) | 29.1% | 0% | 0% |
| Phase 4 keywords | 19 / 20 | 18 / 20 | 19 / 20 |
| Recent keywords from the collection (validation) | – | – | **22 / 22** |

Everything pointed to a model at least as good as `ft1`, with `off` corrected.

### What the board measured

Same protocol, same podcast excerpt:

| At the 85% threshold | Before | `ft1` | `ft3` |
|---|---|---|---|
| False alarms per hour | 1,637 | **96** | 648 |
| of which `up` | 228 | 0 | **312** |
| Keywords detected | 47 / 50 | **46 / 50** | 42 / 50 |
| `off` detected | 4 / 5 | 2 / 5 | **0 / 5** |

![Detection and false alarms as a function of the threshold: before, ft1 ("apres") and ft3](mesures/before_after_ft3.png)

`ft3` is still much better than the original model on false alarms (÷ 2.5), but clearly worse than `ft1` on both criteria. On the curve, `ft1` ("after") dominates at every threshold.

### Why

- **Defective recordings**: out of the 31 recordings of `off` and `up`, 6 have the word cut at the start or the end of the recorded second (for example `up` only between 875 and 1,000 ms), and 2 others contain speech over almost the whole second, much too long for "off". They all come from the quick sessions, with 3 to 7 s between recordings. Multiplied by 10 variants, they taught the model that **fragments** of sound are `up` or `off`: this is consistent with the 52 `up` false alarms on the podcast.
- **A validation too close to the training**: the validation clips came from the same sessions, with the same voice, at the same time and with the same defects. The 22 / 22 measured the model's ability to recognise these sessions, not its ability to recognise words in real conditions.
- **Too little data for a stable fit**: 6 to 14 recordings per word, against about 3,000 per word in Speech Commands. A few defective clips are enough to shift the model, and the result would vary from one training run to another.

## Phase 5 summary

**Selected model: `ft1`**, deployed on the board (`python finetune.py --nom ft1 --deployer`).

| At the 85% threshold, on the board | Original model | `ft1` |
|---|---|---|
| False alarms, podcast never heard before | 1,637 / h | **96 / h** (÷ 17) |
| Keywords detected | 47 / 50 | 46 / 50 |
| Speech Commands, test (int8) | 92.1% | 92.8% |
| Firmware, memory, computing time | – | unchanged (only the weights change) |

What worked:

- **Measure before correcting.** Replaying every board decision on the PC gives the complete "detection / false alarms" curve from a single session, and the simulation finds exactly the board's detections.
- **Show the model what misleads it.** 19 minutes of podcasts and noise, recorded through the board's microphone and added to the existing `unknown` class, are enough to divide false alarms by 17. Training takes 83 s on the PC.
- **Keep a test never seen before.** The measurement podcast excerpt was never used for training: this is what makes the comparison reliable.

What to remember:

- **Only the measurement on the hardware decides.** `ft3` had better PC checks than `ft1` and turned out worse on the board.
- **Data quality matters more than quantity** when you have little of it. A badly synchronised recording, repeated in 10 variants, weighs heavily.
- **Remaining limits of `ft1`**: `off` is detected only 2 times out of 5 (confused with `up`). French words close to a keyword ("on", "non") remain difficult. All measurements come from a single speaker, a single room and a single test podcast.

Next steps if we resume:

- record keywords **continuously** with `collecte.py`, as the board hears them in real use, then cut them automatically while discarding those touching the edges;
- have `finetune.py` discard cut recordings, and give less weight to hand-recorded keywords (fewer variants);
- validate on a session recorded **on another day**, and measure on several podcasts and several voices.

### Reproduce

```bash
python finetune.py --nom ft1 --deployer
make -C ../nucleo-kws APP=stream flash
python mesure.py mots  --nom apres
python mesure.py bruit --nom apres --minutes 10 --description "sugar and sport podcast, same excerpt"
python mesure.py rapport avant apres
python mesure.py rapport avant apres ft3   # with the ft3 trial (measurements named ft3)
```
