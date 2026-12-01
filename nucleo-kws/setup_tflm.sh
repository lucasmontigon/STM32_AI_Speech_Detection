#!/usr/bin/env bash
# Génère, une seule fois, le dossier tflm/ : sources de TensorFlow Lite Micro
# avec les noyaux optimisés CMSIS-NN pour Cortex-M4 (FPU).
#
# Prérequis : git, make, curl, unzip, python3 avec numpy et pillow
#   (dans ton env conda : python -m pip install numpy pillow)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/.tflite-micro-src"

if [ -d "$HERE/tflm" ]; then
  echo "tflm/ existe déjà, rien à faire (supprime-le pour régénérer)."
  exit 0
fi

echo "1) Téléchargement de TensorFlow Lite Micro..."
[ -d "$SRC" ] || git clone --depth 1 https://github.com/tensorflow/tflite-micro.git "$SRC"

echo "2) Génération de l'arbre source (télécharge aussi CMSIS et CMSIS-NN, quelques minutes)..."
cd "$SRC"
python3 tensorflow/lite/micro/tools/project_generation/create_tflm_tree.py \
  --makefile_options="TARGET=cortex_m_generic TARGET_ARCH=cortex-m4+fp OPTIMIZED_KERNEL_DIR=cmsis_nn" \
  "$HERE/tflm"

# Version figée pour la phase 1 : on note le commit utilisé (à citer avec les mesures)
git -C "$SRC" rev-parse HEAD > "$HERE/tflm/VERSION"
echo "   version TFLM : $(cat "$HERE/tflm/VERSION")"

echo "3) Nettoyage du dépôt téléchargé (gain de place)..."
cd "$HERE"
rm -rf "$SRC"

echo "OK : tflm/ prêt ($(du -sh tflm | cut -f1)). Lance maintenant : make"
