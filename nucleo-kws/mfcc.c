/* MFCC computation on the board: see mfcc.h. Each stage follows features.py line by line. */
#include "mfcc.h"

#include <math.h>
#include <string.h>

#include "arm_math.h"
#include "generated/mfcc_tables.h"

const char *const mfcc_stage_names[MFCC_NUM_STAGES] = {
    "window", "FFT", "power", "mel filters", "log", "DCT"};
uint32_t (*mfcc_clock)(void) = 0;
uint32_t mfcc_profile[MFCC_NUM_STAGES];

static arm_rfft_fast_instance_f32 fft;
static float frame_buf[MFCC_FFT_LEN];   /* windowed frame + zeros; also used as scratch by the FFT */
static float spectrum[MFCC_FFT_LEN];    /* FFT output, CMSIS format (see below) */
static float power[MFCC_BIN_MAX];       /* power of the useful bins 0..MFCC_BIN_MAX-1 */

int mfcc_init(void)
{
    mfcc_reset_profile();
    return arm_rfft_fast_init_1024_f32(&fft) == ARM_MATH_SUCCESS ? 0 : -1;
}

void mfcc_reset_profile(void) { memset(mfcc_profile, 0, sizeof mfcc_profile); }

static inline uint32_t tick(void) { return mfcc_clock ? mfcc_clock() : 0; }
#define STAGE(id, t) do { uint32_t _n = tick(); mfcc_profile[id] += _n - (t); (t) = _n; } while (0)

void mfcc_frame(const int16_t *samples, float coef[])
{
    uint32_t t = tick();

    /* 1. int16 -> [-1, 1] then Hann window; the remaining 384 slots set to zero (1024-point FFT) */
    for (int i = 0; i < MFCC_FRAME_LEN; i++)
        frame_buf[i] = ((float)samples[i] / 32768.0f) * mfcc_window[i];
    memset(&frame_buf[MFCC_FRAME_LEN], 0, (MFCC_FFT_LEN - MFCC_FRAME_LEN) * sizeof(float));
    STAGE(MFCC_STAGE_WINDOW, t);

    /* 2. Real FFT. Note that frame_buf is modified (scratch). CMSIS output format:
          spectrum[0] = Re X[0], spectrum[1] = Re X[512], then (Re, Im) of X[1] .. X[511]. */
    arm_rfft_fast_f32(&fft, frame_buf, spectrum, 0);
    STAGE(MFCC_STAGE_FFT, t);

    /* 3. Power |X[k]|^2, only for the bins used by the mel filters (< 4 kHz) */
    power[0] = spectrum[0] * spectrum[0];
    for (int k = 1; k < MFCC_BIN_MAX; k++)
        power[k] = spectrum[2 * k] * spectrum[2 * k] + spectrum[2 * k + 1] * spectrum[2 * k + 1];
    STAGE(MFCC_STAGE_POWER, t);

    /* 4. Triangular mel filters (stored sparse) */
    float mel[MFCC_N_MEL];
    const float *w = mfcc_mel_weights;
    for (int m = 0; m < MFCC_N_MEL; m++) {
        const float *p = &power[mfcc_mel_start[m]];
        float acc = 0.0f;
        for (int j = 0; j < mfcc_mel_len[m]; j++) acc += w[j] * p[j];
        mel[m] = acc;
        w += mfcc_mel_len[m];
    }
    STAGE(MFCC_STAGE_MEL, t);

    /* 5. Logarithm, with the same floor as the Python code */
    for (int m = 0; m < MFCC_N_MEL; m++) mel[m] = logf(mel[m] + MFCC_LOG_EPS);
    STAGE(MFCC_STAGE_LOG, t);

    /* 6. Orthonormal DCT-II, first 10 coefficients */
    for (int k = 0; k < MFCC_N_COEF; k++) {
        const float *d = &mfcc_dct[k * MFCC_N_MEL];
        float acc = 0.0f;
        for (int m = 0; m < MFCC_N_MEL; m++) acc += d[m] * mel[m];
        coef[k] = acc;
    }
    STAGE(MFCC_STAGE_DCT, t);
}

void mfcc_quantize(const float coef[], int8_t out[])
{
    /* Same order of operations as train.load_features then quantize.py:
       v = (x - mean) / std;  q = round(v / scale + zp), rounding half to even like np.round */
    for (int k = 0; k < MFCC_N_COEF; k++) {
        float v = (coef[k] - mfcc_mean[k]) / mfcc_std[k];
        float q = rintf(v / MFCC_IN_SCALE + (float)MFCC_IN_ZP);
        if (q < -128.0f) q = -128.0f;
        if (q > 127.0f) q = 127.0f;
        out[k] = (int8_t)q;
    }
}

void mfcc_clip(const int16_t *audio, int8_t *input, float *coef_out)
{
    float coef[MFCC_N_COEF];
    for (int f = 0; f < MFCC_N_FRAMES; f++) {
        mfcc_frame(&audio[f * MFCC_FRAME_STEP], coef);
        mfcc_quantize(coef, &input[f * MFCC_N_COEF]);
        if (coef_out) memcpy(&coef_out[f * MFCC_N_COEF], coef, sizeof coef);
    }
}
