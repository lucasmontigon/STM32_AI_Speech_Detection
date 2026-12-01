#!/usr/bin/env bash
# PHASE 1 — Entraîne et quantifie toutes les architectures avec les 3 graines du protocole.
# La préparation du dataset (prepare_dataset.py) doit avoir été faite une fois avant.
#
#   ./run_phase1.sh                        toutes les architectures
#   ./run_phase1.sh tcnn dscnn_xs          seulement celles-ci
#
# Un run déjà quantifié est sauté : on peut relancer le script après une interruption.
set -euo pipefail
cd "$(dirname "$0")"

ARCHS=("$@")
[ ${#ARCHS[@]} -eq 0 ] && ARCHS=(baseline baseline_s2 cnn_large tcnn dscnn_xs dscnn_s)
SEEDS=(0 1 2)

[ -f features_v1.npz ] || { echo "features_v1.npz absent : lance d'abord prepare_dataset.py"; exit 1; }

for arch in "${ARCHS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run="runs/${arch}_s${seed}"
    if [ -f "$run/model_int8.tflite" ]; then
      echo "== $run déjà fait, sauté"
      continue
    fi
    echo "== entraînement $arch, graine $seed"
    python train.py --arch "$arch" --seed "$seed"
    echo "== quantification $run"
    python quantize.py --run "$run"
  done
done

echo
echo "Terminé. Étape suivante, carte branchée, pour chaque architecture (graine 0) :"
for arch in "${ARCHS[@]}"; do
  echo "   python bench_board.py --run runs/${arch}_s0"
done
echo "puis : python summarize.py"
