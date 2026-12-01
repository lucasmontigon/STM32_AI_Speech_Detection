🇫🇷 [Version française](README.fr.md)

# Phase 4 — Microphone and real time

Goal: the board listens continuously through a microphone, and recognises the keywords as the audio flows.

## Step 1: make the microphone work (done)

Before connecting the network, we check that the microphone sound is usable: level, background noise, saturation, and resemblance to the Speech Commands recordings the model was trained on.

### The microphone: MAX9814

Electret microphone with preamplifier and **automatic gain control** (AGC). Analogue output centred on 1.25 V, at most ±1 V: it stays within the range of the board's ADC (0 to 3.3 V).

| MAX9814 | NUCLEO-F446RE |
|---|---|
| VDD | 3V3 (connector CN6): less noisy than the 5 V from USB |
| GND | GND |
| OUT | A0 = **PA0** (ADC1, channel 0) |
| GAIN | VDD → 40 dB (GND: 50 dB, not connected: 60 dB) |
| A/R | not connected |

The automatic gain control reduces the amplification when the sound is loud. It evens out the level, somewhat like volume normalisation, but the resulting scale is not necessarily that of the dataset: this is what the recorder lets us measure.

### Acquisition on the board (`nucleo-kws/main_record.c`)

Everything is done by hardware, without interrupts, through direct register access:

- **TIM2** overflows exactly 16,000 times per second (90 MHz / 5,625) and triggers a conversion each time;
- **ADC1** converts PA0 at 12 bits (84 sampling cycles, conversion in 4.3 µs);
- **DMA2** stores each result in a 1-second buffer (16,000 samples, 32 KB of RAM), without the CPU.

A 1-second recording starts with the `r` command from the PC or a press of the blue button; the LED stays on during the recording. The sound is then sent to the PC in binary at 460,800 baud (0.7 s for 1 s of audio), with a checksum.

### PC diagnosis (`record.py`)

For each recording, the script:

1. saves the sound as WAV (int16, DC component removed), plus the raw ADC values;
2. measures the DC component, the peak, the saturation, the background noise and the speech level, and compares them with the dataset clips (noise ≈ −69 dBFS, speech ≈ −16 dBFS peak over 20 ms);
3. runs the clip through the deployed model **on the PC**, with exactly the board's chain (`features.py` MFCCs + int8 quantization), and displays the recognised word.

This gives a first accuracy measurement with the real microphone, without changing anything on the board.

### Usage

```bash
cd nucleo-kws
make APP=record flash            # flashes the recorder

cd ../phase4
python record.py test            # one recording + diagnosis
python record.py session --tous --repeter 2   # the 10 keywords, 2 times each, with the model's score
```

The recordings go to `phase4/enregistrements/`. They will also serve for a possible short retraining on the microphone sound (step 4). They are personal voice recordings and are not published in this repository.

### Results

**The microphone works, and the model recognises 19 keywords out of 20** with its sound (one session: the 10 keywords, 2 times each, one speaker), against 92% on the test set.

| | Board microphone (median) | Dataset |
|---|---|---|
| DC component | 1.23 V | – |
| Speech (peak over 20 ms) | −15 dBFS | −16 dBFS |
| Background noise | −44 dBFS | −69 dBFS |
| Saturation | none | – |

- **The speech level matches the dataset**: with the 40 dB gain, no software gain is needed.
- **The background noise is 25 dB higher.** It is mostly mains hum (50 Hz), picked up by the wires or the USB power supply: in the passages without speech, more than half of its energy is below 100 Hz. During the first tests with a bad contact, it reached the level of the voice.
- **It does not disturb the model yet**: 18 words out of 20 are recognised with at least 83% confidence. The only error is an `off` taken for `up` (65%), and the other `off` is recognised only at 55%: this is the most fragile word, and `off` / `up` is a classic confusion on this dataset.
- **No retraining needed for now.** 20 recordings from a single speaker remain a small sample: step 3 will measure more broadly.

## Step 2: real-time detection (done)

### Firmware architecture (`nucleo-kws/main_stream.cc`)

The ADC and the DMA run continuously; the CPU is free between frames.

**Acquisition** (no interrupts, polling of the DMA flags):

- **DMA2** in **circular** mode, double buffer of **2 × 320 samples** (20 ms each).
- As soon as a half-period is ready (HT or TC flag), the CPU processes the 320 new samples.

**Processing per half-frame (320 samples, 20 ms)**:

1. **DC removal** (IIR filter, tau ≈ 0.3 s): removes the 1.23 V DC component.
2. **int16 conversion**: the recentred 12-bit ADC values are scaled to 16 bits (×16, so that full ADC scale maps to full int16 scale).
3. **Sliding window**: the 320 new samples slide into a 640-sample buffer (one MFCC frame), overwriting the oldest ones.
4. **MFCC** of the current window (10 coefficients, 0.53 ms); stored in a ring of 49 frames.

**Inference (every 5 new frames, that is every 100 ms)**, once the first second has elapsed:

5. The 49 frames of the ring (already quantised to int8) are copied into the network input, from the oldest to the most recent.
6. **TFLM + CMSIS-NN inference**: model `tcnn_v_32_48_d2_k5_s2` (7.18 ms).
7. **Smoothing**: probabilities averaged over the **last 3 decisions** (300 ms), which avoids reacting to a single isolated decision. With 5 decisions (500 ms), a short word did not stay long enough in the window to exceed the threshold.
8. **Detection** if the best class is a keyword (neither `silence` nor `unknown`) and its average exceeds the **threshold** (85% at the start, adjustable live with `+` and `-`). After a detection, the **same word** is ignored for 1 s, otherwise it would be announced several times; a **different word** is accepted as early as 300 ms, so that two words can follow each other ("stop down"):
   - `KWS <word> <score>` on the serial port;
   - PA5 LED on for 300 ms.
9. **Heartbeat** every second: `LIVE <s> late=<n> max=<µs> thr=<%>`. `late` counts the half-buffers processed too late (must stay at 0), `max` is the worst processing time of a half-buffer.
10. The `v` command (or `listen.py --debug`) displays the best class at each decision: useful for adjusting the threshold in step 3.

The delays (LED, refractory period) are counted in 20 ms frames and not with the cycle counter, which overflows every 24 s.

**CPU budget (relative to one real second)**:

| Task | Time | CPU |
|---|---|---|
| MFCC (per frame, 50 × per s) | 0.53 ms | 2.7% |
| Inference (per decision, 10 × per s) | 7.18 ms | 7.2% |
| **Total** | | **≈ 10%** |

The rest of the time, the CPU is in an empty polling loop (or could sleep with WFI).

### Usage

```bash
# from the project root (nucleo-f446re-blink/)
make -C nucleo-kws APP=stream flash

python phase4/listen.py            # detections
python phase4/listen.py --debug    # + every decision, to adjust the threshold
# during listening: type + or - then Enter to change the threshold by 5%
```

`make -C nucleo-kws serial` shows the raw lines; `listen.py` highlights the detections.

### First tests

- Detection works continuously, without a PC (the PC is only used for display).
- **False detections in a conversation**: syllables of ordinary sentences trigger keywords. The threshold went from 70% to 85%, which reduces them without eliminating them. The model learned on isolated words and has almost never seen conversation: the real fix is retraining with conversation recordings made through the board's microphone (step 4).
- **Two words in a row** ("stop down"): the second one was lost, because of a 1 s refractory period for all words and a 500 ms average that was too long. Fixed: refractory period limited to the same word, average over 300 ms.

## Next: phase 5

Real-condition measurement (detection rate and false alarms per hour, as a function of the threshold) and fine-tuning on sounds recorded through the board are in [`phase5/`](../phase5/README.md).
