🇫🇷 [Version française](CAHIER_DES_CHARGES.fr.md)

# Specifications — Keyword spotting on the NUCLEO-F446RE

> **Status of this document.** The resource budgets and the model selection rule (marked **[origin]**) were set **before** the measurements, in [`phase1/phase1/PROTOCOLE.md`](phase1/phase1/PROTOCOLE.md). The other requirements were formalised **at the end of the project**, to bring together the objectives tracked across the phases.
>
> This document contains only the objectives. The measured results against each requirement, including when the objective is not met, are in the [main README](README.md#results-against-the-specifications).

## 1. Objective

Recognise keywords spoken aloud, **continuously and entirely on a microcontroller**: microphone acquisition, audio feature extraction, the neural network and the decision all run on the board, without a PC or a connection.

The project must also demonstrate an engineering approach: choosing a model based on measurements made on the target, verifying that the board computes exactly what the PC computes, and measuring the system in real conditions before correcting it.

## 2. Scope

| Included | Out of scope |
|---|---|
| 10 English keywords from Speech Commands: `yes no up down left right on off stop go`, plus `silence` and `unknown` (12 classes) | Other languages, custom vocabulary |
| One analogue microphone (MAX9814) on the board's ADC | Digital microphone (I2S, PDM) |
| Bare-metal firmware, direct register access | RTOS, ST's HAL library |
| Training, quantisation and verification on the PC | Training on the board |
| Measurements with one speaker, one room, one test podcast | Multi-speaker, multi-room study |
| | Energy consumption, sleep mode (not measured) |

## 3. Imposed constraints

| Ref. | Constraint |
|---|---|
| C1 | Target: NUCLEO-F446RE, Cortex-M4F at 180 MHz, **128 KB of RAM, 512 KB of flash**, no accelerator |
| C2 | Open tools: TensorFlow / TensorFlow Lite Micro, CMSIS-NN, CMSIS-DSP, `arm-none-eabi` GCC, Makefile |
| C3 | No HAL and no operating system: peripherals (clocks, ADC, DMA, timer, UART) programmed through registers |
| C4 | Audio at 16 kHz, 1 s analysis window, MFCC features identical to those used in training |
| C5 | Public training data (Speech Commands v0.02), supplemented only by sounds recorded through the board |

## 4. Functional requirements

| Ref. | Requirement |
|---|---|
| F1 | Classify each 1 s window among the 12 classes |
| F2 | Operate **continuously and autonomously**: acquisition, MFCC, network and decision on the board; the PC is only used for display |
| F3 | Signal each detection with the board's **LED** and with a line on the **serial port** |
| F4 | Do not announce the same word twice, but accept **two words in a row** ("stop down") |
| F5 | Adjust the **detection threshold without reflashing** the board |
| F6 | Report every second that the board is running, with the number of audio blocks lost (P8) |

## 5. Performance requirements

For each requirement: a **minimum** to meet, and a more ambitious **objective**.

| Ref. | Requirement | Minimum | Objective |
|---|---|---|---|
| P1 | int8 accuracy on the Speech Commands test set (12 classes, unseen speakers) | ≥ 90% | **≥ 95%** |
| P2 | Latency of one inference on the board **[origin]** | ≤ 20 ms | ≤ 10 ms |
| P3 | Full chain on the board: 1 s of audio → MFCC → decision | ≤ 50 ms | ≤ 40 ms |
| P4 | CPU load in continuous operation | ≤ 25% | ≤ 15% |
| P5 | Decision rate | one every 100 ms | |
| P6 | Keywords detected in real conditions (said into the microphone, one by one) | ≥ 90% | ≥ 95% |
| P7 | False alarms during a conversation (podcast never heard in training) | ÷ 10 compared with the starting model | ≤ 10 per hour |
| P8 | No audio lost in continuous operation (see below) | 0 block lost in 10 min | |

**P8 in detail.** Audio arrives in 20 ms blocks (320 samples), which the DMA (Direct Memory Access) writes alternately into the two halves of a buffer. While the DMA fills one half, the processor must have finished processing the other: MFCC computation, and every 100 ms the network and the decision. If it takes more than 20 ms, the DMA overwrites the next half before it has been read, and 20 ms of sound is lost without anything signalling it. A word can then be cut or missed.

The requirement: **over a 10-minute session (30,000 blocks), no block may be processed too late.** The firmware checks this itself: if both halves of the buffer are full when it takes one, it has fallen behind and increments a counter. This counter and the worst processing time of a block are sent every second on the serial port (line `LIVE … retards=<n> max=<µs>`), and recorded by `mesure.py` in each session.

## 6. Resource requirements

The objective is to **leave as much room as possible** on the board for other functions.

| Ref. | Requirement | Minimum | Objective |
|---|---|---|---|
| R1 | Model size in flash **[origin]** | ≤ 256 KB | the lightest at equivalent performance (§ 7) |
| R2 | Network memory arena (working RAM) **[origin]** | ≤ 40 KB | ≤ 10 KB |
| R3 | Total flash of the real-time firmware | ≤ 50% (256 KB) | |
| R4 | Static RAM of the real-time firmware | ≤ 50% (64 KB) | |

## 7. Model selection rule [origin]

Written before the measurements, applied in phases 1 and 2:

1. eliminate the models outside the budget (P2, R1, R2);
2. plot the accuracy / latency Pareto frontier, using the mean accuracy over 3 seeds;
3. keep the most accurate; **if others are within one standard deviation of it, keep the fastest of them.**

In other words: at equivalent performance (a gap smaller than the variation from one training run to another), we take the model that is lightest in computation time.

### Why train each model with 3 seeds

Training involves chance: the starting weights are drawn at random, and the examples are presented in random order. The **seed** is the number that fixes this randomness. With the same seed, one gets exactly the same model; with another seed, one gets a slightly different model and a slightly different accuracy.

Here, the accuracy of the same network varies by about **0.2 to 0.5 points** from one seed to another. Yet the networks compared in phase 2 often differ by only a few tenths of a point. With a single training run per network, one would risk choosing the one that had the most favourable draw, not the best one.

Training each network with **3 seeds** gives:

- a **mean**, more reliable than a single result;
- a **standard deviation**, which measures the variation due to chance. It is this that serves as the threshold in the rule: two networks whose gap is smaller than one standard deviation are considered **equivalent**.

**Example (phase 2).** The variant with 3 convolutions per stage scores 93.77% ± 0.24, and the variant with a kernel of 5 scores 93.64% ± 0.27. The gap (0.13 point) is smaller than one standard deviation: the two are equivalent, so we keep the faster one, the kernel-5 variant (7.18 ms against 7.76 ms).

Latency, on the other hand, does not depend on the seed: it depends only on the shape of the network. It is therefore measured once on the board, with seed 0.

Three seeds are a compromise: it is the minimum to estimate a standard deviation, for a reasonable training time. With 3 values, this standard deviation remains approximate; more seeds would make the comparison more reliable, but training longer.

## 8. Quality and verification requirements

| Ref. | Requirement |
|---|---|
| Q1 | **Results identical down to the byte** between the PC and the board: network outputs and quantised MFCC input |
| Q2 | **Decision rule written before the measurements**; the choice is made on validation, the test set is given for information only |
| Q3 | **Separated data**: Speech Commands split by speaker; in phase 5, the measurement podcast excerpt is never used for training |
| Q4 | **Reproducibility**: versioned scripts, fixed seeds, 3 seeds per model, pinned versions of CMSIS-DSP (v1.18.0) and CMSIS-Core (v6.1.0) |
| Q5 | **Predict the latency** of a network without running it (cost model): error ≤ 10% on networks never seen before |
| Q6 | **Validate on the hardware**: every improvement is confirmed by a measurement on the board, not only by a PC check |

## 9. Project timeline

The project proceeds **in phases**. Each phase adds a building block to the chain and answers a precise question. It is finished only when its validation criterion has been verified **on the board**: the next phase can then rely on it without revisiting it.

```mermaid
flowchart LR
    V1["Version 1<br/>validate the chain"] --> P1["Phase 1<br/>choose the architecture"]
    P1 --> P2["Phase 2<br/>predict the latency"]
    P2 --> P3["Phase 3<br/>MFCC on the board"]
    P3 --> P4["Phase 4<br/>microphone and real time"]
    P4 --> P5["Phase 5<br/>real conditions<br/>and fine-tuning"]
```

### Version 1 — Validate the PC → board chain

- **Objective:** verify, with a deliberately small network, that the whole chain works before optimising anything.
- **Planned work:** a small 4-class CNN (`yes`, `no`, `silence`, `unknown`), trained on the PC, quantised to int8, exported to C and run on the board with TensorFlow Lite Micro and CMSIS-NN; profile of the time spent in each layer.
- **Done when:** the board's outputs are identical to the PC's, down to the byte.
- **Requirements concerned:** Q1.

### Phase 1 — Choose the network architecture

- **Objective:** find the most accurate architecture that fits within the board's budget, by measuring each candidate on the target rather than relying on the number of operations.
- **Planned work:** move to the 12 classes; train 6 architectures from different families with 3 seeds each; measure their latency on the board; apply the selection rule (§ 7), written before the measurements.
- **Done when:** a model is selected according to the rule, within the budget, with outputs identical to the PC's.
- **Requirements concerned:** P1, P2, R1, R2, Q1 to Q4.

### Phase 2 — Predict the latency without the board

- **Objective:** understand where the computation time goes, and be able to sort architectures without training or running them.
- **Planned work:** build a cost model per layer type from the phase 1 measurements; validate it on networks it has not seen; use it to explore variants of the selected architecture, then train and measure the most promising ones.
- **Done when:** the cost model predicts the latency of unseen networks with less than 10% error, and a variant is selected according to the rule in § 7.
- **Requirements concerned:** Q5, P1, P2, R1.

### Phase 3 — Compute the MFCCs on the board

- **Objective:** have the board itself transform the raw audio into the network input, exactly as during training.
- **Planned work:** rewrite the Python MFCC computation in C, using CMSIS-DSP's FFT; check this code first on the PC, then on the board with clips stored in flash; measure the time of each step.
- **Done when:** the int8 network input computed by the board is identical to the Python one, and the full chain (1 s of audio → decision) fits within the budget.
- **Requirements concerned:** Q1, P3.

### Phase 4 — Listen to a microphone in real time

- **Objective:** move from recorded clips to continuous listening through a real microphone, without a PC.
- **Planned work:** connect the microphone and validate the sound quality with a recorder (comparison of levels with the dataset); write the real-time firmware: acquisition by ADC and DMA, a 1 s sliding window, one decision every 100 ms, smoothing, threshold, LED and serial port; monitor processing delays.
- **Done when:** the keywords are detected continuously on the board, without any loss of sound.
- **Requirements concerned:** F2 to F6, P4, P5, P8.

### Phase 5 — Measure in real conditions and improve

- **Objective:** know what the system is worth outside the dataset, then correct its defects, proving it with a measurement.
- **Planned work:** a fixed measurement protocol (keywords said into the microphone, and 10 minutes of conversation that will never be used for training); an initial reference measurement; collection of sounds through the board's microphone; fine-tuning of the model; a new measurement with exactly the same protocol.
- **Done when:** an improvement is measured on the board, on content never heard in training, and the selected model is deployed.
- **Requirements concerned:** P6, P7, Q3, Q6.

## 10. Deliverables

| Deliverable | Location |
|---|---|
| Training, quantisation, C export | `phase1/phase1/` |
| Cost model and exploration of variants | `phase2/` |
| MFCCs on the board, PC / board verification | `phase3/`, `nucleo-kws/mfcc.c` |
| Real-time firmware and recorder | `nucleo-kws/main_stream.cc`, `nucleo-kws/main_record.c` |
| Measurement, collection and fine-tuning tools | `phase5/` |
| Report of each phase | `README.md` in each folder |
