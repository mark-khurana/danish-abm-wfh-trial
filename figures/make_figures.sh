#!/bin/bash
# Redraw every figure from figures/data into figures/output (PDF and PNG).
set -euo pipefail
cd "$(dirname "$0")/.."
echo "Drawing figures"
for script in fig1_design fig2_effects_income fig3_spillover si_calibration si_results; do
  Rscript "figures/R/$script.R"
done
echo "Done: figures/output"
