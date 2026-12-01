#!/usr/bin/env bash
# PHASE 1 — Mesure sur la carte de toutes les architectures (graine 0), puis synthèse.
#
#   ./bench_all.sh                              firmware dans ../../nucleo-kws
#   ./bench_all.sh --fw <dossier>               autre emplacement du firmware
#   ./bench_all.sh --force                      remesure aussi ce qui l'a déjà été
#   ./bench_all.sh tcnn dscnn_xs                seulement ces architectures
#
# Une architecture déjà mesurée (validation 20/20) est sautée, sauf avec --force.
# Une mesure qui échoue n'arrête pas les suivantes : le bilan final dit lesquelles refaire.
set -uo pipefail
cd "$(dirname "$0")"

FW="../../nucleo-kws"
FORCE=0
ARCHS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --fw)    FW="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    *)       ARCHS+=("$1"); shift ;;
  esac
done
[ ${#ARCHS[@]} -eq 0 ] && ARCHS=(baseline baseline_s2 cnn_large tcnn dscnn_xs dscnn_s)

if [ ! -f "$FW/Makefile" ]; then
  echo "Makefile du firmware introuvable dans $FW : indique le dossier avec --fw"
  exit 1
fi
pkill -x screen 2>/dev/null && echo "(session screen fermée pour libérer le port série)"

ok=(); skipped=(); failed=(); missing=()
for arch in "${ARCHS[@]}"; do
  run="runs/${arch}_s0"
  if [ ! -f "$run/model_int8.tflite" ]; then
    echo "== $arch : pas encore entraîné / quantifié, sauté"
    missing+=("$arch"); continue
  fi
  if [ $FORCE -eq 0 ] && python -c "
import json, sys
b = json.load(open('$run/metrics.json')).get('board', {})
sys.exit(0 if b.get('valid') else 1)" 2>/dev/null; then
    echo "== $arch : déjà mesuré, sauté (--force pour remesurer)"
    skipped+=("$arch"); continue
  fi
  echo
  echo "================ $arch ================"
  if python bench_board.py --run "$run" --fw "$FW"; then
    ok+=("$arch")
  else
    failed+=("$arch")
    echo "!! échec de la mesure de $arch (voir $run/board_log.txt)"
  fi
done

echo
echo "================ BILAN ================"
echo "mesurés      : ${ok[*]:-–}"
echo "déjà faits   : ${skipped[*]:-–}"
echo "pas entraînés: ${missing[*]:-–}"
echo "en échec     : ${failed[*]:-–}"
echo
python summarize.py
[ ${#failed[@]} -eq 0 ]