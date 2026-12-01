🇫🇷 [Version française](README.fr.md)

# Phase 1 — Which architecture for keyword spotting on a Cortex-M4?

The first version of the project validated the whole chain, from the PC to the board, with a small CNN. Its per-layer profile showed something important: **the number of operations does not predict execution time**. Its first convolution, with a single input channel, accounted for 20% of the operations but took 53% of the time.

Phase 1 follows up with the question: **which architecture gives the best accuracy within the board's budget, when each model is actually measured on the target?**

- **Results and decision:** [RESULTATS.md](RESULTATS.md), generated from the measurements
- **Analysis:** [ANALYSE.md](ANALYSE.md)
- **Rules of the comparison:** [PROTOCOLE.md](PROTOCOLE.md)

## Result

**`tcnn` is selected: 91.39% ± 0.68 int8 accuracy on 12 classes, 5.68 ms per inference, 4.7 KB arena, 25.6 KB model.**

| Architecture | int8 accuracy | Latency | Cycles / MAC | Within budget |
|---|---|---|---|---|
| `baseline_s2` | 82.61% ± 0.36 | 4.60 ms | 5.25 | yes |
| **`tcnn`** | **91.39% ± 0.68** | **5.68 ms** | 4.07 | yes |
| `baseline` | 81.72% ± 0.50 | 7.77 ms | 7.85 | yes |
| `cnn_large` | 91.47% ± 0.58 | 15.74 ms | 3.47 | yes |
| `dscnn_xs` | 90.45% ± 1.47 | 25.67 ms | 7.08 | no |
| `dscnn_s` | 91.05% ± 1.07 | 71.57 ms | 4.85 | no |

What we take from it:

- **`tcnn` is as accurate as the best model and 2.8 times faster.** The gap with `cnn_large` (0.08 pt) is well below the variation between seeds. On validation, `tcnn` is the best model without ambiguity.
- **MACs do not predict latency.** `dscnn_xs` has 20% fewer MACs than `cnn_large`, yet it is 1.6 times slower. The cost of one MAC varies by a factor of 2.3 from one model to another.
- **Two operations cost far more than their arithmetic:** the depthwise convolution (≈ 11.6 cycles/MAC) and `MEAN`, the global average pooling (≈ 245 cycles per averaged value, 15% of the time of `tcnn`).
- **Corrected afterwards:** `tcnn_ap`, the same network with an equivalent average pooling instead of `MEAN` and the same weights, runs at **4.85 ms (−15%)** without retraining and without loss of accuracy (90.84% against 90.90% in int8, seed 0). It is the base for what follows.
- **int8 is almost free:** at most 0.46 pt average gap with float, and outputs identical to the PC down to the byte on all 6 models.
- **Only latency is the limit:** all arenas fit in 23 KB and all models in 49 KB.

Details and explanations: [ANALYSE.md](ANALYSE.md).

---

## The question, precisely

| | |
|---|---|
| Task | Google Speech Commands v2, **12 classes**: `yes no up down left right on off stop go` + `silence` + `unknown` |
| Target | NUCLEO-F446RE: Cortex-M4F at 180 MHz, 128 KB RAM, 512 KB flash |
| Embedded software | TensorFlow Lite Micro + CMSIS-NN int8 kernels |
| Budget | **≤ 20 ms** per inference, **≤ 40 KB** arena, **≤ 256 KB** model |
| Criterion | **int8** accuracy on the test set, mean over **3 seeds** |

The budget leaves room for the real-time operation planned next: a 32 KB audio buffer, MFCC computation on the board, and one inference every 100 ms.

## The candidates

Same input (49 × 10 MFCC) and output (12 classes) for all. Parameters, MACs and sizes depend only on the shape of the networks.

| Architecture | Idea tested | Parameters | MACs | int8 model |
|---|---|---|---|---|
| `baseline` | reference: 3×3 conv (8 then 16 channels) + max pooling | 5,868 | 178,128 | 10.3 KB |
| `baseline_s2` | same network, first conv with a **stride of 2** | 5,868 | 157,608 | 10.2 KB |
| `cnn_large` | wider CNN, channels in multiples of 8, global average pooling | 14,684 | 815,568 | 21.0 KB |
| `tcnn` | **temporal convolution**: the 10 MFCCs become 10 channels | 16,780 | 251,136 | 25.6 KB |
| `dscnn_xs` | reduced DS-CNN: 3 depthwise / pointwise blocks, 32 channels | 6,508 | 652,384 | 20.6 KB |
| `dscnn_s` | reference DS-CNN "small" (MLPerf Tiny): 4 blocks, 64 channels | 24,332 | 2,656,768 | 48.1 KB |

**Starting hypotheses**, drawn from the profile of the baseline:
1. `baseline_s2` is clearly faster than `baseline`: its first convolution produces 4 times fewer output values, so 4 times less fixed cost.
2. `tcnn` has good cycles-per-MAC efficiency: none of its layers has a single input channel.
3. `dscnn_s` is the most accurate but risks exceeding 20 ms: it serves as the accuracy reference.

## The method, briefly

From one trial to the next, **only the architecture changes**. Everything else is fixed by the protocol:

- **Data:** official **speaker-disjoint** split (no speaker in two sets), `unknown` and `silence` at 10% each, background noises split between sets. The MFCCs, augmentation included, are computed **once** for all architectures.
- **Training:** same recipe for all (Adam, batches of 64, early stopping on validation), **3 seeds** per architecture to measure the variation due to chance.
- **Test:** used once per model, never to make a choice during training.
- **Quantization:** full int8 post-training, frozen calibration.
- **Board measurement:** same firmware, same TFLite Micro version, seed 0 of each architecture (latency depends on the shape of the network, not on the weights). A measurement is kept only if the 20 test outputs are **identical to the PC down to the byte**.
- **Decision:** rule written **before** the measurements. Models outside the budget are eliminated, the accuracy / latency Pareto frontier is plotted, and the most accurate model is kept. If others are within one standard deviation of it, the fastest of them is kept.

## The chain

```mermaid
flowchart TD
    Z[("Speech Commands .zip")] --> P["prepare_dataset.py<br/>split, MFCC, augmentation"]
    P --> F[("features_v1.npz")]
    F --> T["train.py --arch --seed<br/>× 6 architectures × 3 seeds"]
    M["models.py"] --> T
    T --> Q["quantize.py<br/>int8 + evaluation"]
    Q --> R[("runs/arch_sN/")]
    R --> B["bench_board.py<br/>C export, build, flash, serial read"]
    B --> C["NUCLEO-F446RE<br/>TFLite Micro + CMSIS-NN"]
    C --> R
    R --> S["summarize.py · make_report.py"]
    S --> O[("resultats.csv · pareto.png · RESULTATS.md")]
```

## Reproduce

From the `phase1/` folder:

```bash
python -m pip install tensorflow numpy scipy matplotlib pyserial

# 1. Frozen data (once)
python prepare_dataset.py --zip "/path/to/speech_commands_v0.02.zip"

# 2. Training + quantization: 6 architectures x 3 seeds
#    (a run already done is skipped: you can restart after an interruption)
./run_phase1.sh

# 3. Board measurement (seed 0 of each architecture), board connected
./bench_all.sh --fw ../nucleo-kws

# 4. Report: tables, chart, decision
python make_report.py
```

## Files

| File | Role |
|---|---|
| `PROTOCOLE.md` | frozen rules of the comparison |
| `RESULTATS.md` | **results**, generated by `make_report.py` |
| `ANALYSE.md` | interpretation of the results (written by hand) |
| `make_tcnn_ap.py` | creates `tcnn_ap` from a `tcnn` run, without retraining → `runs_ap/` |
| `prepare_dataset.py` | speaker split, MFCC, augmentation → `features_v1.npz` |
| `features.py` | MFCC computation (reference for the embedded version) |
| `models.py` | the 6 architectures; the only file to edit to add one |
| `train.py` | trains one architecture with one seed → `runs/<arch>_s<seed>/` |
| `quantize.py` | int8 conversion, evaluation, test vectors for the board |
| `export_to_c.py` | model and test vectors → C files for the firmware |
| `bench_board.py` | measurement of a run on the board, budget check |
| `estimate_ram.py` | PC estimate of the activation RAM |
| `run_phase1.sh` | all trainings and quantizations |
| `bench_all.sh` | all board measurements, then the summary |
| `summarize.py` | `resultats.csv`, `pareto.png`, application of the decision rule |
| `make_report.py` | full `RESULTATS.md` from the measurements |
| `plot_confusion.py` | confusion matrices |

Each run contains: `metrics.json` (all measurements), the Keras and int8 models, the confusion matrices, and for seed 0 the board output (`board_log.txt`) and its per-layer profile (`board_layers.csv`).

## Limitations

- The task is the one used in the publications (12 classes, official split), but not the exact MLPerf Tiny protocol: our `silence` is real background noise, and the augmentation is frozen. Accuracies are comparable **between our models**, and only indicative against published figures.
- The decision relies on the test set. Ranking on validation gives the same choice, with a clearer margin. For variants of the selected model, selection will be done on **validation**, so as not to over-fit the choice to the test set.
- The measured latency covers only the network: MFCC computation on the board (phase 3) will be added to it.
- The assumption "latency does not depend on the weights" has not yet been verified by measuring an architecture with two seeds.

## Next

- ~~**Replace `MEAN` with `AVERAGE_POOL_2D` in `tcnn`**~~: done, `tcnn_ap` (see [ANALYSE.md](ANALYSE.md), section 3.1). Its measurements are in `runs_ap/`, kept apart so as not to distort the summary of the 6 architectures.
- **Variants of `tcnn_ap`**, chosen on validation, to use the remaining margin (about 4 times the current time).
- **Phase 2:** a cost model per layer type. The preview in [ANALYSE.md](ANALYSE.md) shows that a single formula is not enough (1×1 conv and depthwise are poorly predicted), and that a term per spatial position brings the error on classic convolutions from 13% down to 6%.
- **Phase 3:** compute the MFCCs on the board, then move to real time with a microphone.
