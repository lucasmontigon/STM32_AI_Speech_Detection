/*
 * PHASE 4, step 2 — Real-time keyword spotting on the NUCLEO-F446RE.
 *
 * Wiring: MAX9814 VDD -> 3V3, GND -> GND, OUT -> A0 (PA0), GAIN -> VDD (40 dB).
 *
 * Continuous acquisition (direct register access, no interrupts, RM0390):
 *   TIM2 (16 kHz) -> ADC1 on PA0 (12 bits) -> DMA2 stream 0 in CIRCULAR mode
 *   into a buffer of 2 x 320 samples. The DMA raises HTIF when the first half is
 *   full and TCIF when the second half is full, then starts over: while it fills one
 *   half, the CPU processes the other. These flags are polled.
 *
 * Every 20 ms (one half = 320 new samples):
 *   - DC offset removed (running average, ~0.3 s), scaled to int16 exactly as in
 *     phase4/record.py: (adc - average) x 16;
 *   - the 640-sample window moves forward by 320 -> one MFCC frame (mfcc_frame,
 *     ~0.53 ms) -> quantised to int8 -> stored in a ring of 49 frames (1 s).
 * Every 5 frames (100 ms):
 *   - the 49 frames, oldest first, are copied into the network input and the
 *     network runs (~7.2 ms);
 *   - probabilities are averaged over the last 3 decisions (300 ms);
 *   - a keyword is detected when its average is above the threshold. After a detection
 *     the same word is ignored for 1 s (otherwise it would be reported several times);
 *     a different word is accepted after 300 ms (two words in a row)
 *     -> "KWS <word> <score %>" on the serial port and the LED is lit for 300 ms.
 *
 * Serial port, 115,200 baud:
 *   "KWS <word> <score>"                  detection
 *   "LIVE <s> late=<n> max=<us> thr=<%>"  every second: the board is alive; late = buffer
 *                                         halves processed too late (must stay at 0);
 *                                         max = worst processing time of one half
 *   "DBG <word> <score>"                  after the 'v' command: best class at every
 *                                         decision (to tune the threshold); 'v' again: stop
 *   "THRESHOLD <n>"                       after '+' or '-': threshold raised or lowered by 5 %
 *
 *   make APP=stream flash   then   make serial   or   python ../phase4/listen.py
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "board.h"
#include "mfcc.h"
#include "generated/model_data.h"
#include "generated/mfcc_tables.h"

#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

/* ---- Registers ---------------------------------------------------------- */
#define REG(addr)    (*(volatile uint32_t *)(addr))
#define RCC_AHB1ENR  REG(0x40023830u)
#define RCC_APB1ENR  REG(0x40023840u)
#define RCC_APB2ENR  REG(0x40023844u)
#define GPIOA_MODER  REG(0x40020000u)
#define GPIOA_ODR    REG(0x40020014u)
#define USART2_SR    REG(0x40004400u)
#define USART2_DR    REG(0x40004404u)
#define TIM2_CR1     REG(0x40000000u)
#define TIM2_CR2     REG(0x40000004u)
#define TIM2_EGR     REG(0x40000014u)
#define TIM2_CNT     REG(0x40000024u)
#define TIM2_PSC     REG(0x40000028u)
#define TIM2_ARR     REG(0x4000002Cu)
#define ADC1_SR      REG(0x40012000u)
#define ADC1_CR1     REG(0x40012004u)
#define ADC1_CR2     REG(0x40012008u)
#define ADC1_SMPR2   REG(0x40012010u)
#define ADC1_SQR1    REG(0x4001202Cu)
#define ADC1_SQR3    REG(0x40012034u)
#define ADC1_DR_ADDR 0x4001204Cu
#define ADC_CCR      REG(0x40012304u)
#define DMA2_LISR    REG(0x40026400u)
#define DMA2_LIFCR   REG(0x40026408u)
#define DMA2_S0CR    REG(0x40026410u)
#define DMA2_S0NDTR  REG(0x40026414u)
#define DMA2_S0PAR   REG(0x40026418u)
#define DMA2_S0M0AR  REG(0x4002641Cu)

#define DMA_HTIF0    (1u << 4)
#define DMA_TCIF0    (1u << 5)

/* ---- Parameters --------------------------------------------------------- */
#define SAMPLE_RATE     16000u
#define TIM_CLK_HZ      90000000u
#define HOP             MFCC_FRAME_STEP          /* 320 samples = 20 ms = one buffer half */
#define N_FRAMES        MFCC_N_FRAMES            /* 49 frames = 1 s */
#define N_COEF          MFCC_N_COEF              /* 10 */
#define INPUT_LEN       (N_FRAMES * N_COEF)      /* 490 */

#define N_CLASSES       12
#define CLASS_SILENCE   10
#define CLASS_UNKNOWN   11
/* Order of the model outputs (same list as audio_class_names and record.py) */
static const char *const LABELS[N_CLASSES] = {
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "silence", "unknown"};

#define INFER_EVERY     5      /* one decision every 5 frames = 100 ms */
#define SMOOTH_N        3      /* average over 3 decisions = 300 ms */
#define THRESHOLD       0.85f  /* initial threshold (adjustable live with '+' and '-') */
#define REFRACT_SAME    10     /* same word: ignored for 10 decisions = 1 s (avoids duplicates) */
#define REFRACT_OTHER   3      /* other word: accepted after 3 decisions = 300 ms ("stop down") */
#define LED_FRAMES      15     /* LED lit for 15 frames = 300 ms */
#define DC_TAU          4800.0f/* time constant of the running average: 0.3 s */

/* ---- Memory ------------------------------------------------------------- */
constexpr int kArenaSize = 8 * 1024;   // the arena actually used is 4.9 KB (measured in phase 2); 8 KB leaves a margin
alignas(16) static uint8_t tensor_arena[kArenaSize];

static volatile uint16_t dma_buf[2 * HOP];       /* filled continuously by the DMA */
static int16_t window[MFCC_FRAME_LEN];           /* last 640 samples, int16 */
static int8_t  ring[N_FRAMES][N_COEF];           /* last 49 frames, already quantised */
static int     ring_head = 0;                    /* next slot to write = oldest frame */
static float   prob_hist[SMOOTH_N][N_CLASSES];   /* probabilities of the last SMOOTH_N decisions */

/* ======================================================================== */

static void halt(const char *msg)
{
    printf("ERROR: %s\n", msg);
    for (;;) { led_toggle(); delay_ms(100); }
}

static void led_set(int on)
{
    if (on) GPIOA_ODR |= (1u << 5); else GPIOA_ODR &= ~(1u << 5);
}

static int uart_getc_nowait(void)
{
    if (USART2_SR & (1u << 5)) return (int)(USART2_DR & 0xFFu);   /* RXNE */
    return -1;
}

static void acquisition_start(void)
{
    RCC_AHB1ENR |= (1u << 0) | (1u << 22);            /* GPIOA, DMA2 */
    RCC_APB1ENR |= (1u << 0);                         /* TIM2 */
    RCC_APB2ENR |= (1u << 8);                         /* ADC1 */
    GPIOA_MODER |= (3u << (0 * 2));                   /* PA0 analog */

    /* TIM2: 90 MHz / 5625 = 16 kHz, TRGO on update */
    TIM2_CR1 = 0;
    TIM2_PSC = 0;
    TIM2_ARR = TIM_CLK_HZ / SAMPLE_RATE - 1u;
    TIM2_CR2 = (2u << 4);
    TIM2_EGR = 1u;

    /* ADC1: same as main_record.c (22.5 MHz, 12 bits, 84 cycles, channel 0, triggered by TIM2) */
    ADC_CCR    = (ADC_CCR & ~(3u << 16)) | (1u << 16);
    ADC1_CR1   = 0;
    ADC1_SMPR2 = (4u << 0);
    ADC1_SQR1  = 0;
    ADC1_SQR3  = 0;
    ADC1_CR2   = (1u << 28) | (6u << 24) | (1u << 0);

    /* DMA2 stream 0 channel 0: 2 x 320 16-bit samples, circular */
    DMA2_S0CR = 0;
    while (DMA2_S0CR & 1u) { }
    DMA2_LIFCR  = 0x3Du;
    DMA2_S0PAR  = ADC1_DR_ADDR;
    DMA2_S0M0AR = (uint32_t)(uintptr_t)dma_buf;
    DMA2_S0NDTR = 2u * HOP;
    DMA2_S0CR   = (0u << 25)                          /* CHSEL = 0: ADC1 */
                | (1u << 13) | (1u << 11)             /* MSIZE = PSIZE = 16 bits */
                | (1u << 10)                          /* MINC */
                | (1u << 8)                           /* CIRC */
                | (1u << 0);                          /* EN */

    /* ADC: DMA + DDS (requests keep coming after each pass over the buffer) */
    ADC1_CR2 &= ~((1u << 8) | (1u << 9));
    ADC1_SR   = 0;
    ADC1_CR2 |= (1u << 9) | (1u << 8);

    TIM2_CNT = 0;
    TIM2_CR1 = 1u;                                    /* go */
}

/* 320 new ADC values -> one quantised MFCC frame in the ring */
static void process_hop(const volatile uint16_t *adc)
{
    static float dc = -1.0f;
    if (dc < 0.0f) dc = (float)adc[0];                /* first sample: starting point */

    /* The window moves forward by 320: the 320 most recent samples go to the end */
    memmove(window, window + HOP, (MFCC_FRAME_LEN - HOP) * sizeof(int16_t));
    int16_t *dst = window + (MFCC_FRAME_LEN - HOP);
    for (int i = 0; i < (int)HOP; i++) {
        float x = (float)adc[i];
        dc += (x - dc) * (1.0f / DC_TAU);
        float s = (x - dc) * 16.0f;                   /* ADC full scale = int16 full scale */
        if (s > 32767.0f) s = 32767.0f;
        if (s < -32768.0f) s = -32768.0f;
        dst[i] = (int16_t)(s >= 0.0f ? s + 0.5f : s - 0.5f);
    }

    float coef[N_COEF];
    mfcc_frame(window, coef);
    mfcc_quantize(coef, ring[ring_head]);
    ring_head = (ring_head + 1) % N_FRAMES;
}

/* ======================================================================== */

int main(void)
{
    board_init();
    RegisterDebugLogCallback(uart_puts);
    printf("\n=== PHASE 4: real-time KWS (MAX9814 microphone on PA0) ===\n");

    if (mfcc_init() != 0) halt("mfcc_init");

    const tflite::Model *model = tflite::GetModel(g_kws_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) halt("TFLite schema version");
    tflite::MicroMutableOpResolver<8> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddMean();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) halt("AllocateTensors");
    TfLiteTensor *input = interpreter.input(0);
    TfLiteTensor *output = interpreter.output(0);
    if (input->type != kTfLiteInt8 || input->bytes != INPUT_LEN) halt("unexpected input format");
    if ((int)output->bytes != N_CLASSES) halt("unexpected number of classes");
    long sc_model = (long)(input->params.scale * 1e6f + 0.5f), sc_tables = (long)(MFCC_IN_SCALE * 1e6f + 0.5f);
    if (sc_model != sc_tables || input->params.zero_point != MFCC_IN_ZP)
        halt("model and MFCC tables do not match: run gen_mfcc_data.py again");
    const float out_scale = output->params.scale;
    const int   out_zp = output->params.zero_point;

    printf("arena: %u / %d bytes\n", (unsigned)interpreter.arena_used_bytes(), kArenaSize);
    int thr_pct = (int)(THRESHOLD * 100.0f + 0.5f);   /* current threshold, in % */
    printf("decision every %d ms, averaged over %d, threshold %d %%\n",
           INFER_EVERY * 20, SMOOTH_N, thr_pct);
    printf("commands: 'v' shows every decision, '+' / '-' changes the threshold by 5 %%\n");
    printf("listening...\n");

    acquisition_start();

    uint32_t frames = 0;           /* frames processed since start-up */
    int      since_infer = 0;
    uint32_t decisions = 0;
    int      last_word = -1;       /* last detected word */
    int      since_det = 1000;     /* decisions since the last detection */
    int      led_frames = 0;       /* frames left with the LED on */
    int      verbose = 0;
    uint32_t late = 0;             /* halves processed too late */
    uint32_t worst = 0;            /* worst processing time of one half (cycles), over the last second */

    for (;;) {
        int c = uart_getc_nowait();
        if (c == 'v') { verbose = !verbose; printf("show decisions: %s\n", verbose ? "on" : "off"); }
        if (c == '+' && thr_pct < 95) { thr_pct += 5; printf("THRESHOLD %d\n", thr_pct); }
        if (c == '-' && thr_pct > 30) { thr_pct -= 5; printf("THRESHOLD %d\n", thr_pct); }

        /* Which half is ready? */
        uint32_t isr = DMA2_LISR;
        if (!(isr & (DMA_HTIF0 | DMA_TCIF0))) continue;
        if ((isr & DMA_HTIF0) && (isr & DMA_TCIF0)) late++;      /* both at once: we fell behind */
        int half;
        if (isr & DMA_HTIF0) { DMA2_LIFCR = DMA_HTIF0; half = 0; }
        else                 { DMA2_LIFCR = DMA_TCIF0; half = 1; }

        uint32_t t0 = cycles_now();
        process_hop(&dma_buf[half * HOP]);
        frames++;

        /* LED */
        if (led_frames > 0 && --led_frames == 0) led_set(0);

        /* One decision every INFER_EVERY frames, once the ring is full (1 s of audio) */
        if (frames >= N_FRAMES && ++since_infer >= INFER_EVERY) {
            since_infer = 0;

            /* Ring -> network input, from the oldest frame to the most recent */
            int8_t *in = input->data.int8;
            int first = N_FRAMES - ring_head;          /* frames from ring_head to the end */
            memcpy(in, ring[ring_head], first * N_COEF);
            memcpy(in + first * N_COEF, ring[0], ring_head * N_COEF);

            if (interpreter.Invoke() != kTfLiteOk) halt("Invoke");

            float *p = prob_hist[decisions % SMOOTH_N];
            for (int k = 0; k < N_CLASSES; k++)
                p[k] = (output->data.int8[k] - out_zp) * out_scale;
            decisions++;

            if (decisions >= SMOOTH_N) {
                int best = 0;
                float avg[N_CLASSES];
                for (int k = 0; k < N_CLASSES; k++) {
                    float s = 0.0f;
                    for (int j = 0; j < SMOOTH_N; j++) s += prob_hist[j][k];
                    avg[k] = s / SMOOTH_N;
                    if (avg[k] > avg[best]) best = k;
                }
                int pct = (int)(avg[best] * 100.0f + 0.5f);

                if (verbose) printf("DBG %s %d\n", LABELS[best], pct);

                if (since_det < 1000) since_det++;
                int blocked = (best == last_word) ? (since_det <= REFRACT_SAME) : (since_det <= REFRACT_OTHER);
                if (!blocked && best != CLASS_SILENCE && best != CLASS_UNKNOWN && pct >= thr_pct) {
                    printf("KWS %s %d\n", LABELS[best], pct);
                    led_set(1);
                    led_frames = LED_FRAMES;
                    last_word = best;
                    since_det = 0;
                }
            }
        }

        uint32_t dt = cycles_now() - t0;
        if (dt > worst) worst = dt;

        /* Every 50 frames (1 s): sign of life */
        if (frames % 50 == 0) {
            if (ADC1_SR & (1u << 5)) printf("ERROR: ADC overrun, acquisition stopped\n");
            printf("LIVE %lu late=%lu max=%lu thr=%d\n", (unsigned long)(frames / 50), (unsigned long)late,
                   (unsigned long)(worst / (SYSCLK_HZ / 1000000u)), thr_pct);
            worst = 0;
        }
    }
}

namespace tflite {
namespace micro {
uint32_t ticks_per_second() { return SYSCLK_HZ; }
uint32_t GetCurrentTimeTicks() { return cycles_now(); }
}  // namespace micro
}  // namespace tflite

extern "C" void __cxa_pure_virtual() { halt("pure virtual call"); }
