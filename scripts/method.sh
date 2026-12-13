#!/bin/bash
# Train the paper's method (MGP: action tokenizer + masked generative
# transformer) for every experiment and register its policies
# (mgp_long, mgp_short, mgp_full_seq, mgp_wo_sm) via outputs/mgp_<exp>/policy.json.
#
# Environment overrides: SEED (11), EPOCH_SCALE (1.0), OUT_ROOT (outputs),
# DEMO_DIR (data/demos).
#
# Usage: bash scripts/method.sh

set -e

cd "$(dirname "$0")/.."

SEED="${SEED:-11}"
EPOCH_SCALE="${EPOCH_SCALE:-1.0}"
OUT_ROOT="${OUT_ROOT:-outputs}"
DEMO_DIR="${DEMO_DIR:-data/demos}"

for EXP in nonmarkovian_button_onoff nonmarkovian_button_color_change nonmarkovian_button_dynamic; do
  python -m method.train_mgp \
    --experiment "$EXP" \
    --demos "$DEMO_DIR/$EXP.npz" \
    --outdir "$OUT_ROOT/mgp_${EXP#nonmarkovian_button_}" \
    --seed "$SEED" \
    --epoch-scale "$EPOCH_SCALE"
done
