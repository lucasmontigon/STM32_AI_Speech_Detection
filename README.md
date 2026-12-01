🇫🇷 [Version française](README.fr.md)

# Real-time keyword spotting on a microcontroller: int8 embedded AI on STM32

A **NUCLEO-F446RE** board (Cortex-M4F at 180 MHz, 128 KB of RAM) listens to a microphone continuously and recognises 10 spoken words ("yes", "no", "stop", "go"…). Everything runs on the board: audio acquisition, audio feature extraction (MFCC), an int8-quantised neural network and the decision. The PC is only used to train the model and display the results.

The project covers the whole chain, from the data to the bare-metal firmware, and checks it with measurements on the board at each step. The objectives are set in the **[specifications](CAHIER_DES_CHARGES.md)**, and the results are compared with them [below](#results-against-the-specifications).

## Demo

[![Demo: keywords detected live by the board, then normal speech without detection](images/demo_thumbnail.jpg)](Lucas_KWS_demo_captioned.mp4)

*36 s, captioned. Keywords said one by one (85 % threshold), then two normal sentences without any detection (threshold raised to 95 %). The LED on the board lights up at each detection; the terminal only displays what the board sends on the serial port.*

## At a glance

| | |
|---|---|
| Task | 12 classes from Speech Commands v2: 10 keywords, `silence` and `unknown` |
| Model | temporal convolutional network, 27,148 parameters, int8-quantised |
| int8 accuracy (test, unseen speakers) | **92.8%** |
| Inference on the board | **7.18 ms** |
| Full chain, 1 s of audio → decision | **33.2 ms** |
| Continuous CPU load | **≈ 10%** (one decision every 100 ms) |
| Network memory | **36.3 KB** of flash, **4.9 KB** of working RAM |
| Board and PC | results **identical down to the byte** (MFCC and network) |
| Real conditions, with the microphone | 46 of 50 keywords detected |
| False alarms during a conversation | **÷ 17** after fine-tuning: from 1,637 to 96 per hour |

## The chain on the board

```mermaid
flowchart LR
    A[MAX9814 microphone] --> B["12-bit ADC<br/>16 kHz (TIM2)"]
    B --> C["DMA<br/>double buffer<br/>2 × 20 ms"]
    C --> D["MFCC<br/>CMSIS-DSP<br/>0.53 ms / frame"]
    D --> E["Ring of<br/>49 frames (1 s)"]
    E --> F["int8 network<br/>TFLite Micro + CMSIS-NN<br/>7.18 ms, every 100 ms"]
    F --> G["Smoothing<br/>+ threshold"]
    G --> H[LED + serial port]
```

The firmware uses neither an operating system nor the HAL library: clocks, timer, ADC, DMA and UART are programmed directly through their registers.

## Project phases

Each phase answers one question, with its measurements and scripts. The phase READMEs are currently available in French only.

| Phase | Question | Answer | Details |
|---|---|---|---|
| Version 1 | Does the PC → board chain work? | Yes: a small 4-class CNN, outputs identical to the PC down to the byte | `AI_speech_detection/`, `nucleo-kws/` |
| 1 | Which architecture suits this board? | 6 architectures measured on the board. The temporal convolution is as accurate as the best one and 2.8 times faster. The number of operations does not predict execution time | [phase1/phase1/README.md](phase1/phase1/README.md) |
| 2 | Can latency be predicted without the board? | A cost model per layer type predicts latency to within **1.3%** on networks that did not exist yet. 204 variants evaluated in a few minutes | [phase2/README.md](phase2/README.md) |
| 3 | Can the board compute the MFCCs itself? | Yes, **exactly** as the Python training code: 0 differing values out of 3,920, at 0.53 ms per frame | [phase3/README.md](phase3/README.md) |
| 4 | Can a real microphone be listened to continuously? | Yes: ADC + DMA, real-time detection, LED and serial port | [phase4/README.md](phase4/README.md) |
| 5 | How well does the system work in real conditions, and how can it be improved? | Good on words said on purpose, but 1,637 false alarms per hour of conversation. Fine-tuning on 19 minutes of sounds captured by the board divides them by 17 | [phase5/README.md](phase5/README.md) |

![Detections and false alarms as a function of the threshold, before and after fine-tuning](phase5/mesures/before_after_ft3.png)

*Measured on the board: 50 keywords said into the microphone, and 10 minutes of a French podcast never heard during training. "apres" is the deployed model (`ft1`); `ft3` is a second attempt, rejected.*

## Results against the specifications

Deployed model: `ft1`, that is `tcnn_v_32_48_d2_k5_s2` after fine-tuning (phase 5). The details of each requirement are in the [specifications](CAHIER_DES_CHARGES.md).

| Ref. | Requirement | Target | Result | Status |
|---|---|---|---|---|
| F1 | Recognised classes | 12 classes | 12 classes | Met |
| F2 | Continuous autonomous operation | everything on the board | PC for display only | Met |
| F3 | Signalling detections | LED + serial port | LED for 300 ms + `KWS <word> <score>` | Met |
| F4 | No duplicates, two words in a row | "stop down" recognised | same word ignored for 1 s, other word accepted after 300 ms | Met |
| F5 | Threshold adjustable without reflashing | yes | `+` / `-` keys | Met |
| F6 | Heartbeat, lost audio reported | every second | `LIVE` line | Met |
| P1 | int8 accuracy (test) | ≥ 90%, goal 95% | **92.8%** | Minimum met, **goal not met** |
| P2 | Latency of one inference | ≤ 20 ms, goal 10 ms | **7.18 ms** | Met |
| P3 | 1 s of audio → decision | ≤ 50 ms, goal 40 ms | **33.2 ms** | Met |
| P4 | CPU load | ≤ 25%, goal 15% | **≈ 10%** (computed from the measured times) | Met |
| P5 | Decision rate | every 100 ms | every 100 ms | Met |
| P6 | Keywords detected with the microphone | ≥ 90%, goal 95% | **92%** (46 / 50), but `off` 2 / 5 | Minimum met, goal not met |
| P7 | False alarms in conversation | ÷ 10, goal ≤ 10 / h | **96 / h** instead of 1,637 (÷ 17) | Minimum met, **goal not met** |
| P8 | Continuous audio loss | 0 block in 10 min | **0 block lost** over 3 sessions of 10 min (90,000 blocks of 20 ms) | Met |
| R1 | Model size | ≤ 256 KB, as light as possible | **36.3 KB** | Met |
| R2 | Network working RAM | ≤ 40 KB, goal 10 KB | **4.9 KB** | Met |
| R3 | Real-time firmware flash | ≤ 256 KB | **180 KB** (measured with `size`) | Met |
| R4 | Firmware static RAM | ≤ 64 KB | **28.6 KB** (measured with `size`, after reducing the arena from 48 to 8 KB) | Met |
| Q1 | Board and PC identical | byte for byte | MFCC: 0 differing values out of 3,920; network outputs identical | Met |
| Q2 | Selection rule written before the measurements | yes | `PROTOCOLE.md`, choice on validation | Met |
| Q3 | Separated data | yes | by speaker; measurement excerpt never trained on | Met |
| Q4 | Reproducibility | yes | scripts, 3 seeds per model, pinned versions | Met |
| Q5 | Latency prediction | error ≤ 10% | **5.3%**, and **1.3%** on unseen networks | Met |
| Q6 | Validation on the board | each model measured | `ft3`, best on PC, rejected after measurement | Met |

### Deviations and explanations

**95% accuracy (P1).** The whole family of networks explored plateaus around 93.5–93.8% on validation: a network 2.6 times larger, or one more layer, brings nothing. The plateau probably comes from the training recipe (fixed learning rate, early stopping) rather than the model size. The reference DS-CNN "small" (MLPerf Tiny), tested in phase 1, did no better (91.05%) for 71.6 ms. Next steps: decaying learning rate, longer training, stronger data augmentation.

**Real conditions (P6, P7).** The original model had never heard a conversation: in a sports podcast, "sport" triggered `stop` and "effort" triggered `off`. Fine-tuning divides false alarms by 17, but 96 per hour remain, and `off` is often confused with `up`. A second attempt, which added keywords recorded by hand (`ft3`), was better on the PC but worse on the board, because of cut recordings: it was rejected. Next steps: record keywords continuously, automatically discard cut recordings, measure with several voices and several contents.

**RAM (R4), met after a fix.** The first measurement gave 69 KB of static RAM, above the 64 KB budget: the firmware reserved 48 KB for the network's tensor arena while using only 4.9 KB of it. The arena is now reserved at 8 KB (`main_stream.cc`), which brings the static RAM down to 28.6 KB (`size`: data 104 B + bss 29,224 B). The firmware was checked on the board after the change.

## Hardware and software

| | |
|---|---|
| Board | NUCLEO-F446RE: STM32F446RE, Cortex-M4F at 180 MHz, 512 KB flash, 128 KB RAM |
| Microphone | MAX9814 (preamplifier with automatic gain) on the analogue input PA0 |
| Firmware | bare-metal C / C++, `arm-none-eabi-gcc`, Makefile, `st-flash` |
| Libraries on the board | TensorFlow Lite Micro, CMSIS-NN, CMSIS-DSP v1.18.0, CMSIS-Core v6.1.0 |
| PC | Python, TensorFlow / Keras, NumPy, SciPy, Matplotlib, pySerial |
| Data | [Speech Commands v2](https://arxiv.org/abs/1804.03209), plus 19 minutes of sounds recorded through the board |

## Repository layout

```
.
├── README.md                 this file (English): summary and results
├── README.fr.md              version française
├── CAHIER_DES_CHARGES.md     objectives, constraints, quantified requirements (English)
├── CAHIER_DES_CHARGES.fr.md  version française
├── Lucas_KWS_demo_captioned.mp4  demo video (36 s, captioned)
├── images/                   wiring diagram, demo thumbnail
├── AI_speech_detection/      version 1, PC part (4 classes)
├── phase1/phase1/            data, training, quantisation, C export; architecture comparison
├── phase2/                   cost model and exploration of 204 variants
├── phase3/                   MFCCs on the board, PC / board check
├── phase4/                   microphone: recorder, real-time listening
├── phase5/                   measurement in real conditions, sound collection, fine-tuning
└── nucleo-kws/               firmware: real time, recorder, MFCC, board
```

**Language of the code.** The project was developed in French. The READMEs and the specifications are available in English, and so are the comments and the serial-port messages of the main files: the real-time firmware (`nucleo-kws/main_stream.cc`), the on-board MFCC computation (`nucleo-kws/mfcc.c`, `mfcc.h`) and the listening script (`phase4/listen.py`). In the other scripts, the comments and the file and variable names (`mesure.py`, `collecte.py`, `resultats.csv`…) are still in French.

## Microphone wiring

![Wiring of the MAX9814 on the NUCLEO-F446RE](images/wiring_micro.svg)

| Microphone (MAX9814) | Board (NUCLEO-F446RE) | Role |
|---|---|---|
| VDD | 3V3 | Power supply for the microphone and preamplifier |
| GND | GND | Common ground |
| OUT | A0 (PA0) | Audio signal, input of ADC1 channel 0 |
| GAIN | VDD | Fixed gain of 40 dB |
| A/R | not connected | Dynamics setting: left at the manufacturer's default |

The MAX9814 is an electret microphone followed by a preamplifier. Its output is analogue and centred on half the supply voltage. The voice is therefore a small signal oscillating around that central point. The board's ADC converts this voltage at 12 bits, 16 kHz: a timer (TIM2) triggers each conversion, and the DMA stores the samples in two 20 ms half-buffers. The gain is set by the GAIN → VDD connection and does not adapt to the sound level: a loud or quiet sound is amplified in the same way.

The wiring is also documented in the code (`phase4/` and `nucleo-kws/`).

## Try it

```bash
# once: board libraries
cd nucleo-kws && ./setup_tflm.sh && ./setup_cmsis_dsp.sh && cd ..

# real-time firmware, with the deployed model
make -C nucleo-kws APP=stream flash
python -m pip install pyserial     # once, to read the serial port
python phase4/listen.py            # prints the detected words
```

To retrain, measure or redo the fine-tuning, see the README of each phase.

## Limitations

- **One speaker, one room, one test podcast** for the real-condition measurements: the phase 5 figures are an order of magnitude, not a general evaluation.
- **Words close to the keywords.** A French word that sounds like a keyword ("on", "non") remains difficult: the model only hears one second, without the context of the sentence.
- **Energy consumption not measured**, and no sleep mode between frames.
- **Cost model specific to this setup**: this board, this compiler, this version of CMSIS-NN.
- **Comparison with published results is indicative**: same 12-class task and same speaker split, but not exactly the MLPerf Tiny protocol.

## References

- P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018. [arXiv:1804.03209](https://arxiv.org/abs/1804.03209)
- Y. Zhang et al., *Hello Edge: Keyword Spotting on Microcontrollers*, 2017. [arXiv:1711.07128](https://arxiv.org/abs/1711.07128)
- C. Banbury et al., *MLPerf Tiny Benchmark*, 2021. [arXiv:2106.07597](https://arxiv.org/abs/2106.07597)
- [TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro), [CMSIS-NN](https://github.com/ARM-software/CMSIS-NN), [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP)
- STMicroelectronics, *RM0390 — STM32F446xx Reference Manual*.

---

**Author:** Lucas Montigon — embedded systems engineer (Polytech Grenoble, IESE).
