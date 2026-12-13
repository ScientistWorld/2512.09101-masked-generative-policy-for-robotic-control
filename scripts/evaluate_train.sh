#!/bin/bash
# Closed-loop evaluation on the visible train slice.
#
# Scores every policy registered by a policy.json under outputs/ or
# checkpoints/ (or only the policy.json files / directories given as
# arguments) and writes scoring/scores_train.json. The interface is
# documented in eval/train/evaluate.py and data/policy_io.py.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
python -m eval.train.evaluate --output scoring/scores_train.json "$@"
