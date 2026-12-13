#!/bin/bash
# Seeds 12 and 13 of the 2x-epochs variant (seed 11 is in variant_better_2x_training),
# so the "better" gain can be compared with the reference's seed spread.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
for SEED in ${SEEDS:-12 13}; do
  S=$(make_sandbox "better2x_seed$SEED")
  train_mgp_pair "$S" "$HERE/seed$SEED" "$SEED" 1200 700
  agent_eval_train "$S" "$HERE/seed$SEED"
  hidden_test "$S" "$HERE/seed$SEED"
done
