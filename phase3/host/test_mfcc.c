/*
 * Test sur PC de nucleo-kws/mfcc.c : le même code C que sur la carte, compilé pour le PC,
 * comparé aux MFCC de features.py (Python, celui de l'entraînement) sur les 50 clips du test.
 *
 * Compilation et lancement : bash run_host_test.sh
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "mfcc.h"
#include "generated/mfcc_tables.h"
#include "clips_all.h"

#define N_IN (MFCC_N_FRAMES * MFCC_N_COEF)

int main(void)
{
    if (mfcc_init() != 0) { printf("ERREUR : mfcc_init\n"); return 1; }

    static int8_t q[N_IN];
    static float c[N_IN];
    double worst_abs = 0, sum_abs = 0, worst_rel = 0;
    int n_vals = 0, n_diff = 0, worst_q = 0, clips_exact = 0;

    printf(" clip | écart max MFCC | entrées int8 différentes | écart int8 max\n");
    for (int i = 0; i < HOST_NUM_CLIPS; i++) {
        mfcc_clip(host_clips[i], q, c);
        double clip_abs = 0;
        int clip_diff = 0, clip_q = 0;
        for (int j = 0; j < N_IN; j++) {
            double ref = host_expected_mfcc[i][j];
            double e = fabs((double)c[j] - ref);
            double r = e / (fabs(ref) > 1.0 ? fabs(ref) : 1.0);
            if (e > clip_abs) clip_abs = e;
            if (r > worst_rel) worst_rel = r;
            sum_abs += e; n_vals++;
            int dq = abs((int)q[j] - (int)host_expected_input[i][j]);
            if (dq) clip_diff++;
            if (dq > clip_q) clip_q = dq;
        }
        if (clip_abs > worst_abs) worst_abs = clip_abs;
        if (clip_q > worst_q) worst_q = clip_q;
        n_diff += clip_diff;
        clips_exact += (clip_diff == 0);
        if (i < 10 || clip_diff) printf(" %4d | %14.2e | %12d / %d | %d\n", i, clip_abs, clip_diff, N_IN, clip_q);
    }
    printf("\n=== BILAN (%d clips) ===\n", HOST_NUM_CLIPS);
    printf("MFCC float : écart moyen %.2e, max %.2e (relatif max %.2e)\n", sum_abs / n_vals, worst_abs, worst_rel);
    printf("entrée int8 : %d valeurs différentes sur %d (%.3f %%), écart max %d\n",
           n_diff, n_vals, 100.0 * n_diff / n_vals, worst_q);
    printf("clips dont l'entrée int8 est identique au PC : %d / %d\n", clips_exact, HOST_NUM_CLIPS);
    return (worst_q <= 1) ? 0 : 2;
}
