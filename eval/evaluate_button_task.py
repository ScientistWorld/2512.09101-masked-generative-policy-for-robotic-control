from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.button_task import DATASET_VERSION, STEPS_PER_PRESS, save_dataset


EXPERIMENT_DATASETS = {
    "nonmarkovian_button_onoff": ("data/button_onoff.npz", "onoff"),
    "nonmarkovian_button_color_change": ("data/button_color_change.npz", "color_change"),
}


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


def _needs_refresh(path: Path, experiment: str) -> bool:
    if not path.exists():
        return True
    try:
        data = np.load(path)
        version = int(data["dataset_version"]) if "dataset_version" in data.files else 0
        saved_experiment = str(data["experiment_name"]) if "experiment_name" in data.files else ""
        return version != DATASET_VERSION or saved_experiment != experiment or "test_targets" not in data.files
    except Exception:
        return True


def fixed_targets_for_experiment(experiment: str) -> np.ndarray:
    if experiment not in EXPERIMENT_DATASETS:
        raise ValueError(f"unknown experiment_name in prediction artifact: {experiment}")
    dataset_path, variant = EXPERIMENT_DATASETS[experiment]
    path = Path(dataset_path)
    if _needs_refresh(path, experiment):
        save_dataset(str(path), variant=variant)
    data = np.load(path)
    return data["test_targets"].astype(np.float32)


def evaluate_file(path: Path):
    data = np.load(path)
    experiment = str(data["experiment_name"]) if "experiment_name" in data.files else "nonmarkovian_button_onoff"
    targets = fixed_targets_for_experiment(experiment)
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
