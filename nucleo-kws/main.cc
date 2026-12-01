/*
 * Test d'inférence du modèle KWS int8 sur NUCLEO-F446RE avec TensorFlow Lite Micro.
 *
 * Pour chacun des 20 vecteurs de test (MFCC déjà quantifiés, calculés sur PC) :
 *   - exécute le réseau,
 *   - compare la sortie int8 à celle obtenue sur PC (doit être identique),
 *   - mesure le nombre de cycles de l'inférence.
 * Résultats sur le port série (115200 bauds).
 */
#include <stdio.h>
#include <string.h>

#include "board.h"
#include "generated/model_data.h"
#include "generated/test_vectors.h"
#include "generated/layer_info.h"

#include "tensorflow/lite/micro/compatibility.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

/*
 * Profileur par couche : TFLM appelle BeginEvent / EndEvent autour de chaque opération,
 * dans l'ordre d'exécution. On cumule les cycles DWT de chaque couche sur toutes les inférences.
 */
class LayerProfiler : public tflite::MicroProfilerInterface {
 public:
  uint32_t BeginEvent(const char *tag) override {
    uint32_t idx = next_++;
    if (idx < KWS_NUM_LAYERS) {
      tags_[idx] = tag;
      start_[idx] = cycles_now();
    }
    return idx;
  }
  void EndEvent(uint32_t idx) override {
    uint32_t now = cycles_now();
    if (idx < KWS_NUM_LAYERS) cycles_[idx] += now - start_[idx];
  }
  void StartInference() { next_ = 0; }          /* à appeler avant chaque Invoke() */
  uint32_t events() const { return next_; }     /* nombre de couches vues à la dernière inférence */
  const char *tag(int i) const { return tags_[i]; }
  uint32_t cycles(int i) const { return cycles_[i]; }

 private:
  uint32_t next_ = 0;
  const char *tags_[KWS_NUM_LAYERS] = {};
  uint32_t start_[KWS_NUM_LAYERS] = {};
  uint32_t cycles_[KWS_NUM_LAYERS] = {};
  TF_LITE_REMOVE_VIRTUAL_DELETE
};

/* Mémoire de travail de TFLM (activations, tenseurs).
   Phase 1 : 48 Ko pour pouvoir MESURER aussi les modèles qui dépassent le budget de 40 Ko ;
   la RAM réellement utilisée est affichée ("arene") et comparée au budget par bench_board.py. */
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
    for (;;) { led_toggle(); delay_ms(100); }        /* LED rapide = erreur */
}

int main(void)
{
    board_init();
    RegisterDebugLogCallback(uart_puts);              /* messages internes de TFLM -> UART */
    printf("\n=== KWS int8 sur NUCLEO-F446RE (TFLite Micro + CMSIS-NN) ===\n");

    /* 1. Chargement du modèle */
    const tflite::Model *model = tflite::GetModel(g_kws_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) halt("version du schema TFLite");

    /* 2. Opérations disponibles : le MÊME ensemble pour toutes les architectures de la phase 1,
          pour que la flash du firmware soit comparable d'un modèle à l'autre. */
    tflite::MicroMutableOpResolver<8> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddMean();
    resolver.AddReshape();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();

    /* 3. Interpréteur (avec profileur par couche) + allocation des tenseurs dans l'arène */
    LayerProfiler profiler;
    tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kArenaSize,
                                         nullptr, &profiler);
    if (interpreter.AllocateTensors() != kTfLiteOk) halt("AllocateTensors (arene trop petite ?)");

    TfLiteTensor *input = interpreter.input(0);
    TfLiteTensor *output = interpreter.output(0);
    if (input->type != kTfLiteInt8 || input->bytes != KWS_INPUT_LEN) halt("format d'entree inattendu");

    printf("run       : %s\n", KWS_RUN_NAME);
    printf("modele    : %u octets\n", g_kws_model_len);
    printf("arene     : %u / %d octets utilises\n",
           (unsigned)interpreter.arena_used_bytes(), kArenaSize);
    printf("entree    : scale x1e6 = %ld (attendu %d), zero_point = %ld (attendu %d)\n",
           (long)(input->params.scale * 1e6f + 0.5f), KWS_IN_SCALE_X1E6,
           (long)input->params.zero_point, KWS_IN_ZERO_POINT);
    printf("horloge   : %lu MHz\n\n", (unsigned long)(SYSCLK_HZ / 1000000u));

    /* 4. Exécution des vecteurs de test */
    printf(" #  | vrai     | carte    | PC       | ecart max | cycles\n");
    printf("----+----------+----------+----------+-----------+--------\n");

    int exact = 0, correct = 0, agree = 0;
    uint32_t total_cycles = 0, min_cycles = 0xFFFFFFFFu, max_cycles = 0;

    for (int t = 0; t < KWS_NUM_TESTS; t++) {
        memcpy(input->data.int8, kws_test_inputs[t], KWS_INPUT_LEN);

        profiler.StartInference();
        uint32_t c0 = cycles_now();
        TfLiteStatus st = interpreter.Invoke();
        uint32_t dc = cycles_now() - c0;
        if (st != kTfLiteOk) halt("Invoke");

        const int8_t *out = output->data.int8;
        int max_diff = 0;
        for (int k = 0; k < KWS_NUM_CLASSES; k++) {
            int d = out[k] - kws_test_expected[t][k];
            if (d < 0) d = -d;
            if (d > max_diff) max_diff = d;
        }
        int p_board = argmax(out, KWS_NUM_CLASSES);
        int p_pc = argmax(kws_test_expected[t], KWS_NUM_CLASSES);

        exact += (max_diff == 0);
        agree += (p_board == p_pc);
        correct += (p_board == kws_test_labels[t]);
        total_cycles += dc;
        if (dc < min_cycles) min_cycles = dc;
        if (dc > max_cycles) max_cycles = dc;

        printf("%3d | %-8s | %-8s | %-8s | %9d | %lu\n", t,
               kws_class_names[kws_test_labels[t]], kws_class_names[p_board],
               kws_class_names[p_pc], max_diff, (unsigned long)dc);
    }

    /* 5. Bilan */
    uint32_t avg = total_cycles / KWS_NUM_TESTS;
    printf("\n=== BILAN ===\n");
    printf("sorties identiques au PC (octet pres) : %d / %d\n", exact, KWS_NUM_TESTS);
    printf("meme classe que le PC                 : %d / %d\n", agree, KWS_NUM_TESTS);
    printf("bonnes reponses                       : %d / %d\n", correct, KWS_NUM_TESTS);
    printf("cycles par inference : moy %lu, min %lu, max %lu\n",
           (unsigned long)avg, (unsigned long)min_cycles, (unsigned long)max_cycles);
    printf("temps moyen          : %lu us a %lu MHz\n",
           (unsigned long)(avg / (SYSCLK_HZ / 1000000u)), (unsigned long)(SYSCLK_HZ / 1000000u));

    /* 6. Profil par couche (moyenne sur les inférences) */
    printf("\n=== PROFIL PAR COUCHE (moyenne sur %d inferences) ===\n", KWS_NUM_TESTS);
    if (profiler.events() != KWS_NUM_LAYERS)
        printf("ATTENTION : %lu couches executees, %d attendues (layer_info.h a regenerer ?)\n",
               (unsigned long)profiler.events(), KWS_NUM_LAYERS);

    printf(" #  | operation          | forme            |   MACs  |  cycles  |   %%   | cycles/MAC\n");
    printf("----+--------------------+------------------+---------+----------+-------+-----------\n");
    uint32_t sum_layers = 0, sum_macs = 0;
    for (int i = 0; i < KWS_NUM_LAYERS; i++) {
        uint32_t c = profiler.cycles(i) / KWS_NUM_TESTS;
        uint32_t pct10 = (uint32_t)((uint64_t)c * 1000u / avg);          /* pourcentage x10 */
        sum_layers += c;
        sum_macs += kws_layer_macs[i];
        const char *name = profiler.tag(i) ? profiler.tag(i) : kws_layer_ops[i];
        printf("%3d | %-18s | %-16s | %7lu | %8lu | %3lu.%lu |", i, name, kws_layer_desc[i],
               (unsigned long)kws_layer_macs[i], (unsigned long)c,
               (unsigned long)(pct10 / 10), (unsigned long)(pct10 % 10));
        if (kws_layer_macs[i]) {
            uint32_t cpm100 = (uint32_t)((uint64_t)c * 100u / kws_layer_macs[i]);  /* x100 */
            printf(" %4lu.%02lu\n", (unsigned long)(cpm100 / 100), (unsigned long)(cpm100 % 100));
        } else {
            printf("     -\n");
        }
    }
    uint32_t overhead = avg > sum_layers ? avg - sum_layers : 0;
    uint32_t cpm_all = (uint32_t)((uint64_t)avg * 100u / sum_macs);
    printf("----+--------------------+------------------+---------+----------+-------+-----------\n");
    printf("    | somme des couches                     | %7lu | %8lu |       |\n",
           (unsigned long)sum_macs, (unsigned long)sum_layers);
    printf("    | surcout interpreteur                  |         | %8lu |       |\n",
           (unsigned long)overhead);
    printf("    | total Invoke()                        |         | %8lu |       | %4lu.%02lu\n",
           (unsigned long)avg, (unsigned long)(cpm_all / 100), (unsigned long)(cpm_all % 100));

    printf("=== FIN ===\n");                          /* repère pour bench_board.py */
    for (;;) { led_toggle(); delay_ms(500); }        /* LED lente = test terminé */
}

/* Horloge utilisée par TFLM (profilage) : remplace cortex_m_generic/micro_time.cc,
   qui demandait un en-tête CMSIS absent. On réutilise le compteur de cycles DWT. */
namespace tflite {
namespace micro {
uint32_t ticks_per_second() { return SYSCLK_HZ; }
uint32_t GetCurrentTimeTicks() { return cycles_now(); }
}  // namespace micro
}  // namespace tflite

/* Appelée seulement en cas de bug grave (méthode virtuelle pure) : évite de lier libsupc++ */
extern "C" void __cxa_pure_virtual() { halt("appel virtuel pur"); }