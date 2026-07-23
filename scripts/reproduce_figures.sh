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

cp "${ROOT}/analysis/effective_lr/figures/source_contributions_muonwd_linear018_reduction.pdf" "${ROOT}/Figure/MuonwdR.pdf"
cp "${ROOT}/analysis/effective_lr/figures/source_contributions_muonh_linear018_reduction.pdf" "${ROOT}/Figure/MuonHR.pdf"
cp "${ROOT}/analysis/alignment/figures/nominal_lr_constant_schedule.pdf" "${ROOT}/Figure/EX1LR.pdf"
cp "${ROOT}/analysis/alignment/figures/effective_lr_constant_schedule.pdf" "${ROOT}/Figure/EX1EFF.pdf"
cp "${ROOT}/analysis/alignment/figures/nominal_lr_identical_schedule.pdf" "${ROOT}/Figure/EX1-2LR.pdf"
cp "${ROOT}/analysis/alignment/figures/effective_lr_identical_schedule.pdf" "${ROOT}/Figure/EX1-2EFF.pdf"
cp "${ROOT}/analysis/alignment/figures/hyperball_conversion_muonh_align_wd.pdf" "${ROOT}/Figure/Ex2 Hto wd.pdf"
cp "${ROOT}/analysis/alignment/figures/alignment_lr_factor_muonh_align_wd.pdf" "${ROOT}/Figure/Ex2 LrHto wd.pdf"
cp "${ROOT}/analysis/alignment/figures/hyperball_conversion_muonwd_align_h.pdf" "${ROOT}/Figure/Ex2 WDto H.pdf"
cp "${ROOT}/analysis/alignment/figures/alignment_lr_factor_muonwd_align_h.pdf" "${ROOT}/Figure/Ex2 LrWDto H.pdf"
cp "${ROOT}/analysis/schedules/figures/val1.pdf" "${ROOT}/Figure/val1.pdf"
cp "${ROOT}/analysis/schedules/figures/lr2.pdf" "${ROOT}/Figure/lr2.pdf"
cp "${ROOT}/analysis/schedules/figures/val3.pdf" "${ROOT}/Figure/val3.pdf"
cp "${ROOT}/analysis/schedules/figures/lr4.pdf" "${ROOT}/Figure/lr4.pdf"

echo "Recreated and synchronized all paper figures."
