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
    --outdir outputs/mgp \
    --tokenizer-epochs 600 \
    --mgt-epochs 350 \
    --batch-size 128 \
    --tokenizer-lr 1e-3 \
    --mgt-lr 1e-3 \
    --num-codes 256 \
    --code-dim 64 \
    --hidden-dim 160 \
    --regenerate-data
else
  python -m method.train_mgp "$@"
fi
bash scripts/evaluate.sh outputs/mgp/predictions.npz
