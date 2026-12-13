#!/bin/bash
# Reproduce the reference end to end: demos, baseline, MGP, closed-loop
# scoring on the train and test slices, validation.

set -e

cd "$(dirname "$0")/.."

bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python validate.py --compare
