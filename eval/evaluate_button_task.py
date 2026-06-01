from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.button_task import STEPS_PER_PRESS


def press_success(actions: np.ndarray, targets: np.ndarray, tol: float = 0.28) -> float:
    successes = []
    for ep_actions, ep_targets in zip(actions, targets):
        ok = True
        for i, target in enumerate(ep_targets):
            segment = ep_actions[i * STEPS_PER_PRESS : (i + 1) * STEPS_PER_PRESS]
            press_xy = segment[-2:, :2].mean(axis=0)
            if float(np.linalg.norm(press_xy - target)) > tol:
                ok = False
                break
        successes.append(ok)
    return float(np.mean(successes))


def mean_final_error(actions: np.ndarray, targets: np.ndarray) -> float:
    errors = []
    for ep_actions, ep_targets in zip(actions, targets):
        for i, target in enumerate(ep_targets):
            segment = ep_actions[i * STEPS_PER_PRESS : (i + 1) * STEPS_PER_PRESS]
            errors.append(float(np.linalg.norm(segment[-1, :2] - target)))
    return float(np.mean(errors))


def sequence_token_count(actions: np.ndarray) -> float:
    return float(actions.shape[1] / 4.0)


def evaluate_file(path: Path):
    data = np.load(path)
    targets = data["test_targets"]
    experiment = str(data["experiment_name"]) if "experiment_name" in data.files else "nonmarkovian_button_onoff"
    results = {}
    for key in data.files:
        if not key.endswith("_actions"):
            continue
        method = key[: -len("_actions")]
        actions = data[key]
        results[method] = {
            "success_rate": press_success(actions, targets),
            "mean_press_error": mean_final_error(actions, targets),
            "sequence_tokens": sequence_token_count(actions),
        }
    return experiment, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", default="scoring/scores.json")
    args = p.parse_args()
    experiments = {}
    for item in args.inputs:
        experiment, results = evaluate_file(Path(item))
        experiments.setdefault(experiment, {"results": {}})
        experiments[experiment]["results"].update(results)
    scores = {
        "experiments": experiments
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
