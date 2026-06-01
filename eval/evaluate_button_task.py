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
    distances = press_distances(actions, targets)
    return float(np.mean(np.all(distances <= tol, axis=1)))


def press_distances(actions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    distances = []
    for ep_actions, ep_targets in zip(actions, targets):
        ep_distances = []
        for i, target in enumerate(ep_targets):
            segment = ep_actions[i * STEPS_PER_PRESS : (i + 1) * STEPS_PER_PRESS]
            press_xy = segment[-2:, :2].mean(axis=0)
            ep_distances.append(float(np.linalg.norm(press_xy - target)))
        distances.append(ep_distances)
    return np.asarray(distances, dtype=np.float64)


def press_accuracy(actions: np.ndarray, targets: np.ndarray, tol: float = 0.28) -> float:
    distances = press_distances(actions, targets)
    return float(np.mean(distances <= tol))


def gripper_timing_error(actions: np.ndarray) -> float:
    expected = np.zeros(actions.shape[:2], dtype=np.float32)
    for i in range(actions.shape[1] // STEPS_PER_PRESS):
        start = i * STEPS_PER_PRESS + STEPS_PER_PRESS - 2
        stop = (i + 1) * STEPS_PER_PRESS
        expected[:, start:stop] = 1.0
    return float(np.mean(np.abs(actions[:, :, 2] - expected)))


def mean_final_error(actions: np.ndarray, targets: np.ndarray) -> float:
    errors = []
    for ep_actions, ep_targets in zip(actions, targets):
        for i, target in enumerate(ep_targets):
            segment = ep_actions[i * STEPS_PER_PRESS : (i + 1) * STEPS_PER_PRESS]
            errors.append(float(np.linalg.norm(segment[-1, :2] - target)))
    return float(np.mean(errors))


def action_horizon_units(actions: np.ndarray) -> float:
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
        if actions.shape[0] != targets.shape[0]:
            raise ValueError(
                f"{path}:{key} has {actions.shape[0]} episodes, expected {targets.shape[0]} benchmark episodes"
            )
        if actions.ndim != 3 or actions.shape[2] < 3:
            raise ValueError(f"{path}:{key} must have shape [episodes, steps, action_dim>=3]")
        if actions.shape[1] % STEPS_PER_PRESS != 0:
            raise ValueError(f"{path}:{key} step count must be divisible by STEPS_PER_PRESS={STEPS_PER_PRESS}")
        results[method] = {
            "success_rate": press_success(actions, targets),
            "press_accuracy": press_accuracy(actions, targets),
            "mean_press_error": mean_final_error(actions, targets),
            "gripper_timing_error": gripper_timing_error(actions),
            "action_horizon_units": action_horizon_units(actions),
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
