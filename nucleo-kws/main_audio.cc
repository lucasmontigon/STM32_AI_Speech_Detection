/*
 * PHASE 3 — Chaîne complète sur la carte : audio brut -> MFCC -> réseau -> mot reconnu.
 *
 * Pour chacun des clips audio de generated/audio_clips.h (1 s, int16, 16 kHz) :
 *   - calcule les MFCC sur la carte (mfcc.c, CMSIS-DSP) et les quantifie en int8,
 *   - compare cette entrée int8 à celle calculée sur PC par features.py (doit être identique),
 *   - exécute le réseau et compare sa sortie à celle du PC,
 *   - mesure les cycles des MFCC (par étape) et du réseau.
 * Résultats sur le port série (115200 bauds).
 *
 *   make APP=audio flash   puis   make serial
 */
#include <stdio.h>
#include <string.h>

#include "board.h"
#include "mfcc.h"
#include "generated/model_data.h"
#include "generated/audio_clips.h"
#include "generated/mfcc_tables.h"

#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

constexpr int kArenaSize = 48 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];

static int argmax(const int8_t *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static void halt(const char *msg)
{
    printf("ERREUR : %s\n", msg);
    for (;;) { led_toggle(); delay_ms(100); }
}

/* Affiche n cycles comme « 12345 (68.6 us) » */
static void print_cycles(uint32_t c)
{
    uint32_t ns10 = (uint32_t)((uint64_t)c * 10000u / (SYSCLK_HZ / 1000u));   /* dixièmes de µs */
    printf("%8lu cycles (%lu.%lu us)", (unsigned long)c, (unsigned long)(ns10 / 10), (unsigned long)(ns10 % 10));
}

int main(void)
{
    board_init();
    RegisterDebugLogCallback(uart_puts);
    printf("\n=== PHASE 3 : audio -> MFCC -> reseau, sur NUCLEO-F446RE ===\n");

    if (mfcc_init() != 0) halt("mfcc_init");
    mfcc_clock = cycles_now;

    const tflite::Model *model = tflite::GetModel(g_kws_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) halt("version du schema TFLite");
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
    if (input->type != kTfLiteInt8 || input->bytes != AUDIO_INPUT_LEN) halt("format d'entree inattendu");

    /* L'échelle d'entrée du modèle doit être celle utilisée par mfcc_quantize (tables générées pour ce modèle) */
    long sc_model = (long)(input->params.scale * 1e6f + 0.5f), sc_tables = (long)(MFCC_IN_SCALE * 1e6f + 0.5f);
    printf("tables    : MFCC et clips generes pour %s\n", AUDIO_RUN_NAME);
    printf("entree    : scale x1e6 = %ld (tables : %ld), zero_point = %ld (tables : %d)\n",
           sc_model, sc_tables, (long)input->params.zero_point, MFCC_IN_ZP);
    if (sc_model != sc_tables || input->params.zero_point != MFCC_IN_ZP)
        halt("le modele et les tables MFCC ne correspondent pas : relancer gen_mfcc_data.py avec le bon --run");
    printf("arene     : %u / %d octets\n", (unsigned)interpreter.arena_used_bytes(), kArenaSize);
    printf("horloge   : %lu MHz\n\n", (unsigned long)(SYSCLK_HZ / 1000000u));

    printf(" #  | vrai     | carte    | PC       | entree int8 != PC | sortie ecart max | MFCC (cycles) | reseau (cycles)\n");
    printf("----+----------+----------+----------+-------------------+------------------+---------------+----------------\n");

    int in_exact = 0, out_exact = 0, agree = 0, correct = 0, in_diff_total = 0, in_diff_max = 0;
    uint32_t sum_mfcc = 0, sum_net = 0, max_mfcc = 0, max_frame = 0;
    mfcc_reset_profile();

    for (int t = 0; t < AUDIO_NUM_CLIPS; t++) {
        int8_t *in = input->data.int8;

        /* 1. MFCC, trame par trame (comme le fera le temps réel), en chronométrant chaque trame */
        uint32_t c0 = cycles_now();
        float coef[MFCC_N_COEF];
        for (int f = 0; f < MFCC_N_FRAMES; f++) {
            uint32_t f0 = cycles_now();
            mfcc_frame(&audio_clips[t][f * MFCC_FRAME_STEP], coef);
            mfcc_quantize(coef, &in[f * MFCC_N_COEF]);
            uint32_t df = cycles_now() - f0;
            if (df > max_frame) max_frame = df;
        }
        uint32_t c1 = cycles_now();

        /* 2. Comparaison de l'entrée int8 avec celle du PC */
        int n_diff = 0, d_max = 0;
        for (int j = 0; j < AUDIO_INPUT_LEN; j++) {
            int d = in[j] - audio_expected_input[t][j];
            if (d < 0) d = -d;
            if (d) n_diff++;
            if (d > d_max) d_max = d;
        }

        /* 3. Réseau */
        uint32_t c2 = cycles_now();
        if (interpreter.Invoke() != kTfLiteOk) halt("Invoke");
        uint32_t c3 = cycles_now();

        const int8_t *out = output->data.int8;
        int o_max = 0;
        for (int k = 0; k < AUDIO_NUM_CLASSES; k++) {
            int d = out[k] - audio_expected_output[t][k];
            if (d < 0) d = -d;
            if (d > o_max) o_max = d;
        }
        int p_board = argmax(out, AUDIO_NUM_CLASSES), p_pc = argmax(audio_expected_output[t], AUDIO_NUM_CLASSES);

        in_exact += (n_diff == 0);
        out_exact += (o_max == 0);
        agree += (p_board == p_pc);
        correct += (p_board == audio_labels[t]);
        in_diff_total += n_diff;
        if (d_max > in_diff_max) in_diff_max = d_max;
        uint32_t dm = c1 - c0, dn = c3 - c2;
        sum_mfcc += dm; sum_net += dn;
        if (dm > max_mfcc) max_mfcc = dm;

        printf("%3d | %-8s | %-8s | %-8s | %5d / %d (max %d) | %16d | %13lu | %14lu\n", t,
               audio_class_names[audio_labels[t]], audio_class_names[p_board], audio_class_names[p_pc],
               n_diff, AUDIO_INPUT_LEN, d_max, o_max, (unsigned long)dm, (unsigned long)dn);
    }

    const int n = AUDIO_NUM_CLIPS, frames = AUDIO_NUM_CLIPS * MFCC_N_FRAMES;
    uint32_t avg_mfcc = sum_mfcc / n, avg_net = sum_net / n, avg_frame = sum_mfcc / frames;
    printf("\n=== BILAN (%d clips) ===\n", n);
    printf("entree int8 identique au PC       : %d / %d clips (%d valeurs differentes au total, ecart max %d)\n",
           in_exact, n, in_diff_total, in_diff_max);
    printf("sortie identique au PC (octet pres) : %d / %d\n", out_exact, n);
    printf("meme classe que le PC               : %d / %d\n", agree, n);
    printf("bonnes reponses                     : %d / %d\n", correct, n);

    printf("\n=== TEMPS ===\n");
    printf("MFCC d'une trame (moyenne)  : "); print_cycles(avg_frame); printf("\n");
    printf("MFCC d'une trame (pire cas) : "); print_cycles(max_frame); printf("\n");
    printf("MFCC d'1 s (49 trames)      : "); print_cycles(avg_mfcc); printf("   pire cas : "); print_cycles(max_mfcc); printf("\n");
    printf("reseau                      : "); print_cycles(avg_net); printf("\n");
    printf("total audio -> decision     : "); print_cycles(avg_mfcc + avg_net); printf("\n");

    printf("\n=== MFCC PAR ETAPE (moyenne par trame) ===\n");
    uint32_t stage_sum = 0;
    for (int s = 0; s < MFCC_NUM_STAGES; s++) stage_sum += mfcc_profile[s];
    for (int s = 0; s < MFCC_NUM_STAGES; s++) {
        uint32_t c = mfcc_profile[s] / frames;
        uint32_t pct10 = stage_sum ? (uint32_t)((uint64_t)mfcc_profile[s] * 1000u / stage_sum) : 0;
        printf("%-12s : %7lu cycles  %3lu.%lu %%\n", mfcc_stage_names[s], (unsigned long)c,
               (unsigned long)(pct10 / 10), (unsigned long)(pct10 % 10));
    }
    printf("(quantification int8 et appels : %lu cycles par trame)\n",
           (unsigned long)(avg_frame > stage_sum / frames ? avg_frame - stage_sum / frames : 0));
    printf("=== FIN ===\n");
    for (;;) { led_toggle(); delay_ms(500); }
}

namespace tflite {
namespace micro {
uint32_t ticks_per_second() { return SYSCLK_HZ; }
uint32_t GetCurrentTimeTicks() { return cycles_now(); }
}  // namespace micro
}  // namespace tflite

extern "C" void __cxa_pure_virtual() { halt("appel virtuel pur"); }
