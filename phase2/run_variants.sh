#!/usr/bin/env bash
# PHASE 2 — Entraîne, quantifie et mesure les variantes proposées par explore_tcnn.py.
# 3 graines par variante (comme en phase 1), mesure sur la carte de la graine 0 seulement.
# Les runs vont dans phase1/phase1/runs_v/ : ni runs/ (synthèse de la phase 1) ni runs_ap/.
#
# Utilisation (carte branchée pour la mesure) :
#   bash run_variants.sh            # tout : entraînement + mesure
#   bash run_variants.sh --no-board # entraînement et quantification seulement
set -euo pipefail

VARIANTS=(
  tcnn_v_32_48_d2_k3_s3   # un 3e étage
  tcnn_v_32_48_d2_k5_s2   # noyau 5 au lieu de 3
  tcnn_v_32_48_d3_k3_s2   # 3 conv par étage au lieu de 2
  tcnn_v_32_96_d2_k3_s2   # 2e étage 2 fois plus large
  tcnn_v_32_48_d3_k5_s2   # combinaison : 3 conv par étage + noyau 5
)
SEEDS=(0 1 2)
BOARD=1; [[ "${1:-}" == "--no-board" ]] && BOARD=0

cd "$(dirname "$0")/../phase1/phase1"
for v in "${VARIANTS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run="runs_v/${v}_s${s}"
    if [[ -f "$run/quant_params.json" ]]; then echo "== $run déjà fait"; continue; fi
    echo "== entraînement $run"
    python train.py --arch "$v" --seed "$s" --runs runs_v
    python quantize.py --run "$run"
  done
  if [[ $BOARD == 1 && ! -f "runs_v/${v}_s0/board_layers.csv" ]]; then
    echo "== mesure sur la carte runs_v/${v}_s0"
    python bench_board.py --run "runs_v/${v}_s0" --fw ../../nucleo-kws
  fi
done
echo "Terminé. Pour comparer prédiction et mesure : cd ../../phase2 && python check_variants.py"
