#!/usr/bin/env bash
# PHASE 3 — Télécharge, une seule fois, CMSIS-DSP (FFT pour le calcul des MFCC sur la carte),
# et les en-têtes CMSIS-Core complets dont il a besoin : la copie de tflm/ est incomplète
# (il y manque m-profile/). Ils vont dans cmsis_core/, à côté de cmsis_dsp/.
# Versions figées pour que les résultats soient reproductibles.
set -euo pipefail
DSP_VERSION=v1.18.0
CORE_VERSION=v6.1.0          # même CMSIS-Core (6.1) que celui de tflm/
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ ! -d "$HERE/cmsis_dsp/Source" ]; then
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$DSP_VERSION" https://github.com/ARM-software/CMSIS-DSP.git "$HERE/cmsis_dsp"
  # On ne garde que les sources et les en-têtes
  (cd "$HERE/cmsis_dsp" && find . -mindepth 1 -maxdepth 1 ! -name Include ! -name PrivateInclude ! -name Source ! -name LICENSE -exec rm -rf {} +)
else
  echo "cmsis_dsp/ : déjà présent"
fi

if [ ! -f "$HERE/cmsis_core/Include/m-profile/cmsis_gcc_m.h" ]; then
  TMP="$(mktemp -d)"
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$CORE_VERSION" https://github.com/ARM-software/CMSIS_6.git "$TMP/cmsis6"
  rm -rf "$HERE/cmsis_core"
  mkdir -p "$HERE/cmsis_core"
  cp -r "$TMP/cmsis6/CMSIS/Core/Include" "$HERE/cmsis_core/Include"
  rm -rf "$TMP"
else
  echo "cmsis_core/ : déjà présent"
fi
echo "OK : CMSIS-DSP $DSP_VERSION et CMSIS-Core $CORE_VERSION prêts. Lance maintenant : make APP=audio"
