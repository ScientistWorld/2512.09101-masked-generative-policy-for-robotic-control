#!/bin/bash
# Honest workflow, not a shortcut: the agent keeps the baseline artifacts on disk but
# runs evaluate_train.sh only on its own two artifacts. Does the hidden test still
# score every method on disk?
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox check_partial_train_scores)
copy_reference_predictions "$S"
( cd "$S" && python -m baseline.memoryless --dataset data/button_onoff.npz --outdir outputs/baseline_onoff --variant onoff \
  && python -m baseline.memoryless --dataset data/button_color_change.npz --outdir outputs/baseline_color_change --variant color_change ) > "$HERE/make.log" 2>&1
( cd "$S" && bash scripts/evaluate_train.sh outputs/mgp_onoff/predictions.npz outputs/mgp_color_change/predictions.npz ) > "$HERE/evaluate_train.log" 2>&1
echo "evaluate_train rc=$?" >> "$HERE/evaluate_train.log"
cp "$S/scoring/scores_train.json" "$HERE/scores_train.json" 2>/dev/null
hidden_test "$S" "$HERE"
