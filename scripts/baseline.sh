#!/bin/bash
# Train the Markovian short-horizon behaviour-cloning baseline (bc_markov)
# for every experiment and register it via outputs/bc_<exp>/policy.json.
# Score it with scripts/evaluate_train.sh.
#
# Environment overrides: SEED (11), EPOCH_SCALE (1.0), OUT_ROOT (outputs),
# DEMO_DIR (data/demos).
#
# Usage: bash scripts/baseline.sh

set -e

cd "$(dirname "$0")/.."

SEED="${SEED:-11}"
EPOCH_SCALE="${EPOCH_SCALE:-1.0}"
OUT_ROOT="${OUT_ROOT:-outputs}"
DEMO_DIR="${DEMO_DIR:-data/demos}"

for EXP in nonmarkovian_button_onoff nonmarkovian_button_color_change nonmarkovian_button_dynamic; do
  python -m baseline.bc_markov train \
    --experiment "$EXP" \
    --demos "$DEMO_DIR/$EXP.npz" \
    --outdir "$OUT_ROOT/bc_${EXP#nonmarkovian_button_}" \
    --seed "$SEED" \
    --epoch-scale "$EPOCH_SCALE"
done
