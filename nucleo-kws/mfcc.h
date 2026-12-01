/*
 * MFCC computation on the board, identical to phase1/phase1/features.py (float32, CMSIS-DSP).
 *
 * int16 audio at 16 kHz -> for each frame of 640 samples (hop of 320):
 *   /32768, Hann window, 1024-point real FFT, power, 40 mel filters, log, DCT -> 10 coefficients.
 * Then normalisation (training-set mean / standard deviation) and int8 quantisation for the model input.
 *
 * The tables come from generated/mfcc_tables.h, produced by phase3/gen_mfcc_data.py.
 * Portable code: also compiles on a PC (test in phase3/host/), with CMSIS-DSP in plain C.
 */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Stages timed by mfcc_frame() when mfcc_clock is set (see mfcc_profile) */
enum { MFCC_STAGE_WINDOW, MFCC_STAGE_FFT, MFCC_STAGE_POWER, MFCC_STAGE_MEL,
       MFCC_STAGE_LOG, MFCC_STAGE_DCT, MFCC_NUM_STAGES };
extern const char *const mfcc_stage_names[MFCC_NUM_STAGES];

/* Optional clock for per-stage profiling (DWT cycle counter on the board), NULL otherwise */
extern uint32_t (*mfcc_clock)(void);
extern uint32_t mfcc_profile[MFCC_NUM_STAGES];   /* cycles accumulated per stage since mfcc_reset_profile() */

int  mfcc_init(void);                            /* 0 if OK */
void mfcc_reset_profile(void);

/* One frame: 640 int16 samples -> 10 float coefficients (not normalised, like features.mfcc) */
void mfcc_frame(const int16_t *samples, float coef[]);

/* 10 coefficients -> 10 int8 model inputs (training-set normalisation, then quantisation) */
void mfcc_quantize(const float coef[], int8_t out[]);

/* Whole clip: 16000 samples -> 49 x 10 int8 inputs, in the order expected by the model.
   If coef_out is not NULL, the 49 x 10 float coefficients are also stored there (for tests). */
void mfcc_clip(const int16_t *audio, int8_t *input, float *coef_out);

#ifdef __cplusplus
}
#endif
