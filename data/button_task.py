"""Procedural non-Markovian button-press imitation benchmark.

The environment mirrors the paper's color-order button task at small scale:
four colored buttons are randomly assigned to corners, and the controller must
press red, green, blue, then yellow. Observations contain the color layout but
not progress, so the next correct action is ambiguous unless the policy keeps
history or predicts the full trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


COLORS = ["red", "green", "blue", "yellow"]
ORDER = ["red", "green", "blue", "yellow"]
COLOR_CHANGE_ORDER = ["yellow", "red", "green", "blue"]
BUTTON_POSITIONS = np.array(
    [[-0.75, -0.75], [0.75, -0.75], [0.75, 0.75], [-0.75, 0.75]], dtype=np.float32
)
ACTION_DIM = 3
OBS_DIM = 16
STEPS_PER_PRESS = 8
EPISODE_STEPS = STEPS_PER_PRESS * len(ORDER)


@dataclass
class Episode:
    obs: np.ndarray
    actions: np.ndarray
    target_positions: np.ndarray
    color_to_button: Dict[str, int]


def _layout_to_obs(color_to_button: Dict[str, int]) -> np.ndarray:
    obs = np.zeros((len(BUTTON_POSITIONS), len(COLORS)), dtype=np.float32)
    for color_idx, color in enumerate(COLORS):
        obs[color_to_button[color], color_idx] = 1.0
    return obs.reshape(-1)


def generate_episode(rng: np.random.Generator, order: list[str] | None = None, noise: float = 0.0) -> Episode:
    order = ORDER if order is None else order
    perm = rng.permutation(len(BUTTON_POSITIONS))
    color_to_button = {color: int(perm[i]) for i, color in enumerate(COLORS)}
    obs = _layout_to_obs(color_to_button)
    cursor = np.zeros(2, dtype=np.float32)
    actions: List[np.ndarray] = []
    target_positions: List[np.ndarray] = []
    for color in order:
        target = BUTTON_POSITIONS[color_to_button[color]]
        for k in range(STEPS_PER_PRESS):
            alpha = (k + 1) / STEPS_PER_PRESS
            xy = (1.0 - alpha) * cursor + alpha * target
            gripper = 1.0 if k >= STEPS_PER_PRESS - 2 else 0.0
            action = np.array([xy[0], xy[1], gripper], dtype=np.float32)
            action[:2] += rng.normal(0.0, noise, size=2).astype(np.float32)
            actions.append(action)
        target_positions.append(target.copy())
        cursor = target.copy()
    return Episode(
        obs=obs,
        actions=np.stack(actions).astype(np.float32),
        target_positions=np.stack(target_positions).astype(np.float32),
        color_to_button=color_to_button,
    )


def make_dataset(num_episodes: int, seed: int, order: list[str] | None = None, noise: float = 0.0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    episodes = [generate_episode(rng, order=order, noise=noise) for _ in range(num_episodes)]
    return {
        "obs": np.stack([ep.obs for ep in episodes]).astype(np.float32),
        "actions": np.stack([ep.actions for ep in episodes]).astype(np.float32),
        "target_positions": np.stack([ep.target_positions for ep in episodes]).astype(np.float32),
    }


def save_dataset(
    path: str,
    num_train: int = 2048,
    num_test: int = 512,
    seed: int = 7,
    noise: float = 0.0,
    variant: str = "onoff",
) -> None:
    if variant == "onoff":
        order = ORDER
        experiment_name = "nonmarkovian_button_onoff"
    elif variant == "color_change":
        order = COLOR_CHANGE_ORDER
        experiment_name = "nonmarkovian_button_color_change"
    else:
        raise ValueError(f"unknown button task variant: {variant}")
    train = make_dataset(num_train, seed=seed, order=order, noise=noise)
    test = make_dataset(num_test, seed=seed + 10_000, order=order, noise=noise)
    np.savez_compressed(
        path,
        experiment_name=np.array(experiment_name),
        train_obs=train["obs"],
        train_actions=train["actions"],
        train_targets=train["target_positions"],
        test_obs=test["obs"],
        test_actions=test["actions"],
        test_targets=test["target_positions"],
    )
