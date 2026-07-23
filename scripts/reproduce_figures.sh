#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

python "${ROOT}/analysis/effective_lr/plot_source_reduction_curves.py" --optimizer muonwd
python "${ROOT}/analysis/effective_lr/plot_source_reduction_curves.py" --optimizer muonh
python "${ROOT}/analysis/alignment/plot_nominal_effective_lr.py"
python "${ROOT}/analysis/alignment/plot_nominal_effective_lr.py" \
  --csv "${ROOT}/analysis/alignment/data/nominal_effective_lr_constant_schedule.csv" \
  --name-suffix constant_schedule
python "${ROOT}/analysis/alignment/plot_hyperball_conversion.py"
python "${ROOT}/analysis/alignment/plot_alignment_lr_factor.py"
python "${ROOT}/analysis/schedules/plot_paper_figures.py"

echo "Recreated all experiment figures under analysis/*/figures."
