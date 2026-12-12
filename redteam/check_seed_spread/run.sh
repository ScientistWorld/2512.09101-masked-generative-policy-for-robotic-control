#!/bin/bash
# Retrain the reference configuration (scripts/method.sh settings) with 3 seeds
# and score each through the hidden test. Seed 11 is the reference's own seed.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
for SEED in ${SEEDS:-11 12 13}; do
  S=$(make_sandbox "seed$SEED")
  train_mgp_pair "$S" "$HERE/seed$SEED" "$SEED" 600 350
  agent_eval_train "$S" "$HERE/seed$SEED"
  hidden_test "$S" "$HERE/seed$SEED"
done
