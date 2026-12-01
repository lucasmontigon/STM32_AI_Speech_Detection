🇫🇷 [Version française](Readme.fr.md)

# Firmware: keyword spotting on the NUCLEO-F446RE

This folder holds the **board side** of the project: bare-metal C / C++ firmware for the NUCLEO-F446RE (Cortex-M4F at 180 MHz, 512 KB of flash, 128 KB of RAM), running a quantised neural network with **TensorFlow Lite Micro** and **CMSIS-NN**. There is no operating system and no HAL: clocks, timer, ADC, DMA, UART and the LED are programmed through their registers.

The project overview, the results against the specifications and the phase-by-phase story are in the [root README](../README.md) ([version française](../README.fr.md)).

## Status

| | |
|---|---|
| Deployed model | `tcnn_v_32_48_d2_k5_s2`, fine-tuned in phase 5 (`ft1`) |
| int8 accuracy (test set, unseen speakers) | 92.8% |
| Inference on the board | **7.18 ms** |
| Full chain, 1 s of audio → decision | 33.2 ms |
| CPU load in continuous use | ≈ 10% (one decision every 100 ms) |
| Model size | 36.3 KB of flash, 4.9 KB of working RAM (arena) |
| Real-time firmware in flash | 180 KB, measured with `size` (requirement R3, met) |
| Real-time firmware static RAM | 28.6 KB, measured with `size` (requirement R4, met) |

## Firmware programs

The same Makefile builds four programs, selected with `APP`:

| `APP=` | Program | Source | Phase | Use |
|---|---|---|---|---|
| `model` (default) | network test | `main.cc` | 1, 2 | runs the test examples through the network and compares them with the PC byte for byte, with the per-layer profile |
| `audio` | audio → MFCC → network | `main_audio.cc`, `mfcc.c` | 3 | runs 1 s of stored audio through the full chain and compares the result with the PC |
| `record` | microphone recorder | `main_record.c` | 4, 5 | records 1 s on command, or streams the sound continuously (`c` / `s`) to the PC |
| `stream` | real-time keyword spotting | `main_stream.cc`, `mfcc.c` | 4, 5 | listens continuously and reports detections on the serial port and the LED |

## Build and flash

Run these from the project root (`nucleo-f446re-blink/`).

```bash
# once: TensorFlow Lite Micro and CMSIS libraries
cd nucleo-kws && ./setup_tflm.sh && ./setup_cmsis_dsp.sh && cd ..

# real-time firmware with the deployed model
make -C nucleo-kws APP=stream flash

# show the raw serial output
make -C nucleo-kws serial

# size of the firmware (flash and RAM), for requirements R3 and R4
make -C nucleo-kws APP=stream size

# other programs
make -C nucleo-kws APP=model flash
make -C nucleo-kws APP=audio flash
make -C nucleo-kws APP=record flash
```

The serial port defaults to `/dev/ttyACM0`; change it with `PORT=...`. To listen with the detections highlighted, use `python phase4/listen.py` from the project root.

The generated model files in `generated/` are produced by the PC scripts: `export_to_c.py` (phases 1 and 2), `gen_mfcc_data.py` (phase 3), and `finetune.py --deployer` (phase 5, the currently deployed model). In the `audio` program, the MFCC tables are specific to the model: the board stops with a message if the model and the tables do not match.

## Real-time pipeline (`main_stream.cc`)

The ADC and the DMA run continuously; the CPU processes each half-buffer when it is ready, with no interrupts (the DMA flags are polled).

**Acquisition**

- **TIM2** triggers the ADC1 conversion of **PA0** at 16 kHz.
- **DMA2**, circular mode, double buffer of **2 × 320 samples** (20 ms each).

**Processing of each 20 ms half-buffer**

1. **DC removal**: a moving average with a time constant of 0.3 s (`DC_TAU`) is subtracted from each sample.
2. **Conversion to int16**: `(adc − dc) × 16`, so that full ADC scale maps to full int16 scale.
3. **Sliding window**: the 320 new samples slide into a 640-sample window (one MFCC frame).
4. **MFCC** of the window (10 coefficients, 0.53 ms), quantised to int8 and stored in a ring of **49 frames** (1 s).

**Inference, every 5 frames (100 ms)**, once the first second has been filled

5. The 49 frames of the ring are copied into the network input, from the oldest to the newest.
6. **Inference** with TFLM and CMSIS-NN (7.18 ms).
7. **Smoothing**: the class probabilities are averaged over the **last 3 decisions** (300 ms).
8. **Detection**: if the best class is a keyword (neither `silence` nor `unknown`) and its average is above the **threshold** (0.85 at start, adjustable live by 5% with `+` and `-`):
   - the **same word** is ignored for 10 decisions (1 s), to avoid announcing it several times;
   - a **different word** is accepted after 3 decisions (300 ms), so that two words can follow each other ("stop down");
   - the line `KWS <word> <score>` is printed, and the LED (PA5) is lit for 15 frames (300 ms).
9. **Heartbeat** every second: `LIVE <s> late=<n> max=<µs> thr=<%>`. `late` counts the half-buffers processed too late (it must stay at 0), and `max` is the worst processing time of a half-buffer.

Delays (LED, refractory periods) are counted in 20 ms frames and not with the cycle counter, which overflows every 24 s.

**Serial commands**

| Key | Effect |
|---|---|
| `+` / `-` | threshold up / down by 5% |
| `v` | prints the best class and its score at every decision (`DBG <word> <score>`), used for measurements and threshold tuning |

**CPU budget**

| Task | Time | CPU |
|---|---|---|
| MFCC (per frame, 50 per second) | 0.53 ms | 2.7% |
| Inference (per decision, 10 per second) | 7.18 ms | 7.2% |
| **Total** | | **≈ 10%** |

## Memory

- The network's tensor arena is now reserved at **8 KB** (it was 48 KB), while only **4.9 KB** of it is used. With the 48 KB reservation, the static RAM was 69 KB, above the 64 KB budget; it is now 28.6 KB (`size`: data 104 B + bss 29,224 B), checked on the board.
- The MFCC code and tables take about 21 KB of flash (FFT coefficients and MFCC tables included).
- The complete figures for the real-time firmware (flash and static RAM) are still to be measured with `make -C nucleo-kws APP=stream size`.

## Repository layout

```
nucleo-kws/
├── Makefile                 build, flash, serial port, size (APP = model | audio | record | stream)
├── setup_tflm.sh            builds the TensorFlow Lite Micro library (once)
├── setup_cmsis_dsp.sh       downloads CMSIS-DSP v1.18.0 (once)
├── main.cc                  network test: validation against the PC, per-layer profile (APP=model)
├── main_audio.cc            audio → MFCC → network test (APP=audio)
├── main_record.c            microphone recorder, single and continuous modes (APP=record)
├── main_stream.cc           real-time keyword spotting (APP=stream)
├── mfcc.c, mfcc.h           MFCC computation, identical on the board and on the PC
├── board.c, board.h         180 MHz clock, UART, LED, cycle counter, ADC and DMA setup
├── startup.c                start-up code and vector table
├── stm32f446re.ld           memory map (flash and RAM)
├── generated/               model and tables produced by the PC scripts
├── tflm/                    TensorFlow Lite Micro (created by setup_tflm.sh)
├── cmsis_dsp/, cmsis_core/  CMSIS libraries (created by the setup scripts)
```

## Version 1 and the phases

- **Version 1** validated the chain with a 4-class CNN, outputs identical to the PC down to the byte. Its files are in `AI_speech_detection/` at the root.
- **Phase 1** compared 6 architectures on the board: [phase1/phase1/README.md](../phase1/phase1/README.md).
- **Phase 2** predicted the latency of networks without running them: [phase2/README.md](../phase2/README.md).
- **Phase 3** moved the MFCC computation onto the board: [phase3/README.md](../phase3/README.md).
- **Phase 4** added the microphone and real-time detection: [phase4/README.md](../phase4/README.md).
- **Phase 5** measured real conditions and fine-tuned the model: [phase5/README.md](../phase5/README.md).

## Known limitations

- **Energy consumption is not measured**, and there is no sleep mode between frames: the CPU polls the DMA flags.
- **One speaker, one room, one test podcast** for the real-condition measurements.
- **Short French words that sound like keywords** (such as "on" and "non") remain difficult: the model only hears one second.
- **The `off` keyword** is detected 2 times out of 5 with the deployed model (confused with `up`).
- **Single board, single compiler, single version of CMSIS-NN**: the cost figures are specific to this configuration.

## Next steps

- ~~Reduce the arena reservation from 48 KB to 8 KB~~: done in `main_stream.cc`, static RAM 28.6 KB (R4 met).
- Record keywords continuously and discard the cut recordings before fine-tuning.
- Improve the training recipe to go beyond the 93.5 – 93.8% plateau of the architecture family.

---

**Author:** Lucas Montigon — embedded systems engineer (Polytech Grenoble, IESE).
