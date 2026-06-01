#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

if [ "$#" -eq 0 ]; then
  python -m baseline.memoryless --dataset data/button_onoff.npz --outdir outputs/baseline_onoff --variant onoff
  python -m baseline.memoryless --dataset data/button_color_change.npz --outdir outputs/baseline_color_change --variant color_change
  bash scripts/evaluate.sh outputs/baseline_onoff/predictions.npz outputs/baseline_color_change/predictions.npz
else
  OUTDIR="${1:-outputs/baseline}"
  DATASET="${2:-data/button_task.npz}"
  VARIANT="${3:-onoff}"
  python -m baseline.memoryless --dataset "$DATASET" --outdir "$OUTDIR" --variant "$VARIANT"
  bash scripts/evaluate.sh "$OUTDIR/predictions.npz"
fi
