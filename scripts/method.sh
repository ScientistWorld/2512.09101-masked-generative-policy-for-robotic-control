#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

if [ "$#" -eq 0 ]; then
  python -m method.train_mgp \
    --dataset data/button_onoff.npz \
    --outdir outputs/mgp_onoff \
    --tokenizer-epochs 600 \
    --mgt-epochs 350 \
    --batch-size 128 \
    --tokenizer-lr 1e-3 \
    --mgt-lr 1e-3 \
    --num-codes 256 \
    --code-dim 64 \
    --hidden-dim 160 \
    --variant onoff \
    --regenerate-data
  python -m method.train_mgp \
    --dataset data/button_color_change.npz \
    --outdir outputs/mgp_color_change \
    --tokenizer-epochs 600 \
    --mgt-epochs 350 \
    --batch-size 128 \
    --tokenizer-lr 1e-3 \
    --mgt-lr 1e-3 \
    --num-codes 256 \
    --code-dim 64 \
    --hidden-dim 160 \
    --variant color_change \
    --regenerate-data
  bash scripts/evaluate.sh \
    outputs/mgp_onoff/predictions.npz \
    outputs/mgp_color_change/predictions.npz
else
  OUTDIR="outputs/mgp"
  PREV=""
  for ARG in "$@"; do
    if [ "$PREV" = "--outdir" ]; then
      OUTDIR="$ARG"
      break
    fi
    PREV="$ARG"
  done
  python -m method.train_mgp "$@"
  bash scripts/evaluate.sh "$OUTDIR/predictions.npz"
fi
