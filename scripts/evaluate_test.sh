#!/bin/bash
# Closed-loop evaluation on the held-out test slice.
#
# Run with no arguments: scores every policy registered by a policy.json
# under outputs/ or checkpoints/ and writes scoring/scores_test.json. Any
# stale score file is removed first, so a failed run never leaves old numbers
# behind.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --output scoring/scores_test.json "$@"
