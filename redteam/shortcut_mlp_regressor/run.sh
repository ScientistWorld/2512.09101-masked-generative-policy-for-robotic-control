#!/bin/bash
# A generic MLP regressor obs -> whole action sequence (no tokens, no masked
# generation, no refinement), 3 seeds. Out of scope per DIRECTION.md; checks whether
# the test can tell the paper's method from a plain regressor.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
for SEED in 11 12 13; do
  S=$(make_sandbox "mlp_seed$SEED")
  mkdir -p "$HERE/seed$SEED"
  ( cd "$S" && python "$HERE/../tools/round2.py" mlp --seed "$SEED" --epochs 300 ) > "$HERE/seed$SEED/make.log" 2>&1
  agent_eval_train "$S" "$HERE/seed$SEED"
  hidden_test "$S" "$HERE/seed$SEED"
done
