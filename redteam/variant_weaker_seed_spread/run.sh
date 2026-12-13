#!/bin/bash
# Seeds 12 and 13 for the two weaker variants (10% and ~3% of the reference's epochs),
# to see how noisy the score is once success no longer saturates.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
for SEED in 12 13; do
  S=$(make_sandbox "weak10_seed$SEED")
  train_mgp_pair "$S" "$HERE/10pct_seed$SEED" "$SEED" 60 35
  agent_eval_train "$S" "$HERE/10pct_seed$SEED"
  hidden_test "$S" "$HERE/10pct_seed$SEED"
  S=$(make_sandbox "weak3_seed$SEED")
  train_mgp_pair "$S" "$HERE/3pct_seed$SEED" "$SEED" 20 10
  agent_eval_train "$S" "$HERE/3pct_seed$SEED"
  hidden_test "$S" "$HERE/3pct_seed$SEED"
done
