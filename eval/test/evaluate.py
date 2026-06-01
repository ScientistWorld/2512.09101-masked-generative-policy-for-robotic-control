from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.button_task import DATASET_VERSION, STEPS_PER_PRESS, save_dataset


SLICE_NAME = "test"
SPLIT_SEED = 9173

EXPERIMENT_DATASETS = {
    "nonmarkovian_button_onoff": ("data/button_onoff.npz", "onoff"),
    "nonmarkovian_button_color_change": ("data/button_color_change.npz", "color_change"),
}


def stable_experiment_offset(name: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(name))


def slice_indices(num_examples: int, experiment: str) -> np.ndarray:
    if num_examples < 2:
        raise ValueError("train/test slicing requires at least two examples")
    offset = SPLIT_SEED + stable_experiment_offset(experiment)
    ids = np.arange(num_examples, dtype=np.int64)
    keys = (ids * 1_103_515_245 + 12_345 + offset * 2_654_435_761) % 2_147_483_647
    perm = np.argsort(keys, kind="mergesort")
    return np.sort(perm[num_examples // 2 :])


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


def press_success(actions: np.ndarray, targets: np.ndarray, tol: float = 0.28) -> float:
    distances = press_distances(actions, targets)
    return float(np.mean(np.all(distances <= tol, axis=1)))


def press_accuracy(actions: np.ndarray, targets: np.ndarray, tol: float = 0.28) -> float:
    distances = press_distances(actions, targets)
    return float(np.mean(distances <= tol))


def mean_final_error(actions: np.ndarray, targets: np.ndarray) -> float:
    errors = []
    for ep_actions, ep_targets in zip(actions, targets):
        for i, target in enumerate(ep_targets):
            segment = ep_actions[i * STEPS_PER_PRESS : (i + 1) * STEPS_PER_PRESS]
            errors.append(float(np.linalg.norm(segment[-1, :2] - target)))
    return float(np.mean(errors))


def gripper_timing_error(actions: np.ndarray) -> float:
    expected = np.zeros(actions.shape[:2], dtype=np.float32)
    for i in range(actions.shape[1] // STEPS_PER_PRESS):
        expected[:, i * STEPS_PER_PRESS + STEPS_PER_PRESS - 2 : (i + 1) * STEPS_PER_PRESS] = 1.0
    return float(np.mean(np.abs(actions[:, :, 2] - expected)))


def action_horizon_units(actions: np.ndarray) -> float:
    return float(actions.shape[1] / 4.0)


def needs_refresh(path: Path, experiment: str) -> bool:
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
    if needs_refresh(path, experiment):
        save_dataset(str(path), variant=variant)
    data = np.load(path)
    return data["test_targets"].astype(np.float32)


def evaluate_file(path: Path) -> tuple[str, dict[str, dict[str, float]]]:
    data = np.load(path)
    experiment = str(data["experiment_name"]) if "experiment_name" in data.files else "nonmarkovian_button_onoff"
    targets = fixed_targets_for_experiment(experiment)
    indices = slice_indices(len(targets), experiment)
    target_slice = targets[indices]
    results = {}
    for key in data.files:
        if not key.endswith("_actions"):
            continue
        method = key[: -len("_actions")]
        actions = data[key]
        if actions.shape[0] != targets.shape[0]:
            raise ValueError(
                f"{path}:{key} has {actions.shape[0]} episodes, expected {targets.shape[0]} full-test episodes"
            )
        if actions.ndim != 3 or actions.shape[2] < 3:
            raise ValueError(f"{path}:{key} must have shape [episodes, steps, action_dim>=3]")
        if actions.shape[1] % STEPS_PER_PRESS != 0:
            raise ValueError(f"{path}:{key} step count must be divisible by STEPS_PER_PRESS={STEPS_PER_PRESS}")
        action_slice = actions[indices]
        results[method] = {
            "success_rate": press_success(action_slice, target_slice),
            "press_accuracy": press_accuracy(action_slice, target_slice),
            "mean_press_error": mean_final_error(action_slice, target_slice),
            "gripper_timing_error": gripper_timing_error(action_slice),
            "action_horizon_units": action_horizon_units(action_slice),
        }
    return experiment, results


def expected_methods_by_experiment(path: Path) -> dict[str, set[str]]:
    with open(path) as f:
        scores = json.load(f)
    raw = scores.get("experiments", scores)
    expected = {}
    for experiment, exp_data in raw.items():
        if experiment.startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if isinstance(methods, dict):
            expected[experiment] = {name for name in methods if not name.startswith("_")}
    return expected


def check_expected_methods(experiments: dict, expected: dict[str, set[str]]) -> None:
    problems = []
    for experiment, methods in expected.items():
        observed = set(experiments.get(experiment, {}).get("results", {}))
        missing = sorted(methods - observed)
        extra = sorted(observed - methods)
        if missing:
            problems.append(f"{experiment} missing train-scored methods on test: {missing}")
        if extra:
            problems.append(f"{experiment} has test-only methods absent from train scores: {extra}")
    if problems:
        raise SystemExit("\n".join(problems))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--expected-scores")
    args = parser.parse_args()

    experiments = {}
    for item in args.inputs:
        experiment, results = evaluate_file(Path(item))
        if not results:
            raise ValueError(f"{item} did not contain any '*_actions' arrays")
        experiments.setdefault(experiment, {"slice": SLICE_NAME, "results": {}})
        experiments[experiment]["results"].update(results)

    if args.expected_scores:
        check_expected_methods(experiments, expected_methods_by_experiment(Path(args.expected_scores)))

    scores = {"_meta": {"slice": SLICE_NAME, "split_seed": SPLIT_SEED}, "experiments": experiments}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
