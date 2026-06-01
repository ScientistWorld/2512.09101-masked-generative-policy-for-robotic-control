#!/bin/bash
# Evaluate the held-out test slice of the button-task benchmark.
#
# Mirrors scripts/evaluate.sh: pass prediction artifacts explicitly, or with
# no arguments enumerate prediction artifacts under standard output folders.

set -e

cd /home/user

mkdir -p scoring

if [ "$#" -eq 0 ]; then
  mapfile -t INPUTS < <(find outputs checkpoints method -path '*/predictions.npz' -type f 2>/dev/null | sort)
else
  INPUTS=("$@")
fi

EXISTING=()
for path in "${INPUTS[@]}"; do
  if [ -e "$path" ]; then
    EXISTING+=("$path")
  fi
done

if [ "${#EXISTING[@]}" -eq 0 ]; then
  echo "No prediction artifacts found to evaluate." >&2
  exit 1
fi

EXPECTED_ARGS=()
if [ -e scoring/scores_train.json ]; then
  EXPECTED_ARGS=(--expected-scores scoring/scores_train.json)
fi

python eval/test/evaluate.py --inputs "${EXISTING[@]}" --output scoring/scores_test.json "${EXPECTED_ARGS[@]}"
