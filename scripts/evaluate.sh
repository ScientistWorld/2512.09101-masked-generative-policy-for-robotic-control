#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  INPUTS=(
    outputs/baseline_onoff/predictions.npz
    outputs/baseline_color_change/predictions.npz
    outputs/mgp_onoff/predictions.npz
    outputs/mgp_color_change/predictions.npz
  )
else
  INPUTS=("$@")
fi

EXISTING=()
for path in "${INPUTS[@]}"; do
  if [ -e "$path" ]; then
    EXISTING+=("$path")
  fi
done

if [ "${#EXISTING[@]}" -eq 0 ]; then
  echo "No prediction artifacts found to evaluate." >&2
  exit 1
fi

python -m eval.evaluate_button_task --inputs "${EXISTING[@]}" --output scoring/scores.json
