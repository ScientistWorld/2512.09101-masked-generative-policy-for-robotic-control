#!/bin/bash
# Standard evaluation entry point: closed-loop scoring of every registered
# policy (policy.json under outputs/ or checkpoints/, or the files /
# directories given as arguments) on the visible train slice.
# Writes scoring/scores.json. Uses only code in eval/.
#
# Usage:
#   bash scripts/evaluate.sh                      # every registered policy
#   bash scripts/evaluate.sh outputs/mgp_onoff    # one run directory

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
python -m eval.train.evaluate --output scoring/scores.json "$@"
