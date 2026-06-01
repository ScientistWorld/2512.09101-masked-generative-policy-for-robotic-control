#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/download.sh
bash scripts/baseline.sh outputs/baseline
python -m method.train_mgp \
  --outdir outputs/mgp \
  --tokenizer-epochs 200 \
  --mgt-epochs 300 \
  --batch-size 128 \
  --regenerate-data
bash scripts/evaluate.sh outputs/baseline/predictions.npz outputs/mgp/predictions.npz
python validate.py --compare
