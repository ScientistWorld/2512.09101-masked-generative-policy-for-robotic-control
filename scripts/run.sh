#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh

bash scripts/evaluate.sh \
  outputs/baseline_onoff/predictions.npz \
  outputs/baseline_color_change/predictions.npz \
  outputs/mgp_onoff/predictions.npz \
  outputs/mgp_color_change/predictions.npz

ARTIFACTS=(
  outputs/baseline_onoff/predictions.npz
  outputs/baseline_color_change/predictions.npz
  outputs/mgp_onoff/predictions.npz
  outputs/mgp_color_change/predictions.npz
)

bash scripts/evaluate_train.sh "${ARTIFACTS[@]}"
bash scripts/evaluate_test.sh "${ARTIFACTS[@]}"

python - <<'PY'
import json
from pathlib import Path

train = json.loads(Path("scoring/scores_train.json").read_text())
test = json.loads(Path("scoring/scores_test.json").read_text())

train_exps = set(train["experiments"])
test_exps = set(test["experiments"])
if train_exps != test_exps:
    raise SystemExit(f"train/test experiment mismatch: {train_exps} != {test_exps}")

for exp in sorted(train_exps):
    train_methods = set(train["experiments"][exp]["results"])
    test_methods = set(test["experiments"][exp]["results"])
    if train_methods != test_methods:
        raise SystemExit(f"{exp} method mismatch: {train_methods} != {test_methods}")
    for split_name, scores in (("train", train), ("test", test)):
        for method, metrics in scores["experiments"][exp]["results"].items():
            nulls = [name for name, value in metrics.items() if value is None]
            if nulls:
                raise SystemExit(f"{split_name}:{exp}:{method} has null metrics: {nulls}")

print("train/test score files passed structural checks")
PY

python validate.py --compare
