from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.button_task import STEPS_PER_PRESS, save_dataset


def make_actions(targets: np.ndarray, memoryless: bool) -> np.ndarray:
    actions = []
    cursor = np.zeros(2, dtype=np.float32)
    chosen = [targets[0]] * 4 if memoryless else list(targets)
    for target in chosen:
        for k in range(STEPS_PER_PRESS):
            alpha = (k + 1) / STEPS_PER_PRESS
            xy = (1.0 - alpha) * cursor + alpha * target
            gripper = 1.0 if k >= STEPS_PER_PRESS - 2 else 0.0
            actions.append([xy[0], xy[1], gripper])
        cursor = target
    return np.asarray(actions, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/button_task.npz")
    p.add_argument("--outdir", default="outputs/baseline")
    p.add_argument("--variant", default="onoff", choices=["onoff", "color_change"])
    args = p.parse_args()
    if not Path(args.dataset).exists():
        save_dataset(args.dataset, variant=args.variant)
    data = np.load(args.dataset)
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    targets = data["test_targets"].astype(np.float32)
    experiment_name = str(data["experiment_name"]) if "experiment_name" in data.files else "nonmarkovian_button_onoff"
    memoryless = np.stack([make_actions(ep_targets, memoryless=True) for ep_targets in targets])
    oracle = np.stack([make_actions(ep_targets, memoryless=False) for ep_targets in targets])
    np.savez_compressed(
        Path(args.outdir) / "predictions.npz",
        experiment_name=np.array(experiment_name),
        test_targets=targets,
        memoryless_short_actions=memoryless,
        oracle_planner_actions=oracle,
    )


if __name__ == "__main__":
    main()
