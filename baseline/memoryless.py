from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.button_task import BUTTON_POSITIONS, ORDER, COLORS, STEPS_PER_PRESS, save_dataset


def layout_targets(obs: np.ndarray) -> np.ndarray:
    layout = obs.reshape(-1, len(COLORS))
    targets = []
    for color in ORDER:
        color_idx = COLORS.index(color)
        button = int(layout[:, color_idx].argmax())
        targets.append(BUTTON_POSITIONS[button])
    return np.stack(targets).astype(np.float32)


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
    args = p.parse_args()
    if not Path(args.dataset).exists():
        save_dataset(args.dataset)
    data = np.load(args.dataset)
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    obs = data["test_obs"]
    targets = data["test_targets"].astype(np.float32)
    memoryless = np.stack([make_actions(layout_targets(o), memoryless=True) for o in obs])
    oracle = np.stack([make_actions(layout_targets(o), memoryless=False) for o in obs])
    np.savez_compressed(
        Path(args.outdir) / "predictions.npz",
        test_targets=targets,
        memoryless_short_actions=memoryless,
        oracle_planner_actions=oracle,
    )


if __name__ == "__main__":
    main()
