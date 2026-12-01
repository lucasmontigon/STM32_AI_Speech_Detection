#!/usr/bin/env bash
# Compile nucleo-kws/mfcc.c pour le PC (avec CMSIS-DSP en C pur) et le compare à features.py.
# Prérequis : python gen_mfcc_data.py (génère host/clips_all.h et les tables)
#             ../../nucleo-kws/cmsis_dsp/ (créé par nucleo-kws/setup_cmsis_dsp.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FW="$HERE/../../nucleo-kws"
DSP="$FW/cmsis_dsp"
[ -d "$DSP" ] || { echo "CMSIS-DSP absent : lance d'abord nucleo-kws/setup_cmsis_dsp.sh"; exit 1; }
[ -f "$HERE/clips_all.h" ] || { echo "host/clips_all.h absent : lance d'abord python gen_mfcc_data.py"; exit 1; }

# Mêmes fichiers CMSIS-DSP que le firmware (voir DSP_SRCS dans nucleo-kws/Makefile)
SRCS="$DSP/Source/TransformFunctions/arm_rfft_fast_f32.c
      $DSP/Source/TransformFunctions/arm_rfft_fast_init_f32.c
      $DSP/Source/TransformFunctions/arm_cfft_f32.c
      $DSP/Source/TransformFunctions/arm_cfft_init_f32.c
      $DSP/Source/TransformFunctions/arm_cfft_radix8_f32.c
      $DSP/Source/TransformFunctions/arm_bitreversal2.c
      $DSP/Source/CommonTables/arm_common_tables.c
      $DSP/Source/CommonTables/arm_const_structs.c"

# __GNUC_PYTHON__ : mode « PC » de CMSIS-DSP (C pur, sans en-têtes Cortex-M)
gcc -O2 -std=c11 -D__GNUC_PYTHON__ -ffp-contract=off \
    -I"$FW" -I"$DSP/Include" -I"$DSP/PrivateInclude" -I"$HERE" \
    "$HERE/test_mfcc.c" "$FW/mfcc.c" $SRCS -lm -o "$HERE/test_mfcc"
"$HERE/test_mfcc"
