"""Procedural non-Markovian button-press imitation benchmark.

The environment mirrors the paper's two color-order button tasks at small
scale.  In the on/off variant, four colored buttons are randomly assigned to
corners and the controller must press red, green, blue, then yellow.  In the
color-change variant, buttons start with distinct colors and the pressed button
cycles yellow -> red -> green -> blue -> off; targets are still ordered by the
initial colors.  Current observations do not identify task progress, so a
single-frame short-horizon policy is intentionally aliased.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


COLORS = ["red", "green", "blue", "yellow"]
STATES = ["red", "green", "blue", "yellow", "off"]
ORDER = ["red", "green", "blue", "yellow"]
COLOR_CYCLE = ["yellow", "red", "green", "blue", "off"]
BUTTON_POSITIONS = np.array(
    [[-0.75, -0.75], [0.75, -0.75], [0.75, 0.75], [-0.75, 0.75]], dtype=np.float32
)
ACTION_DIM = 3
OBS_DIM = 16
COLOR_CHANGE_OBS_DIM = 20
STEPS_PER_PRESS = 8
EPISODE_STEPS = STEPS_PER_PRESS * len(ORDER)
DATASET_VERSION = 2


@dataclass
class Episode:
    obs: np.ndarray
    actions: np.ndarray
    target_positions: np.ndarray
    color_to_button: Dict[str, int]
    stage_obs: np.ndarray | None = None


def _layout_to_obs(color_to_button: Dict[str, int]) -> np.ndarray:
    obs = np.zeros((len(BUTTON_POSITIONS), len(COLORS)), dtype=np.float32)
    for color_idx, color in enumerate(COLORS):
        obs[color_to_button[color], color_idx] = 1.0
    return obs.reshape(-1)


def _state_layout_to_obs(button_states: list[str]) -> np.ndarray:
    obs = np.zeros((len(BUTTON_POSITIONS), len(STATES)), dtype=np.float32)
    for button_idx, state in enumerate(button_states):
        obs[button_idx, STATES.index(state)] = 1.0
    return obs.reshape(-1)


def _advance_color(state: str) -> str:
    idx = COLOR_CYCLE.index(state)
    return COLOR_CYCLE[min(idx + 1, len(COLOR_CYCLE) - 1)]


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


def generate_color_change_episode(rng: np.random.Generator, noise: float = 0.0) -> Episode:
    perm = rng.permutation(len(BUTTON_POSITIONS))
    color_to_button = {color: int(perm[i]) for i, color in enumerate(COLORS)}
    button_states = ["off"] * len(BUTTON_POSITIONS)
    for color in COLORS:
        button_states[color_to_button[color]] = color
    obs = _state_layout_to_obs(button_states)
    cursor = np.zeros(2, dtype=np.float32)
    actions: List[np.ndarray] = []
    target_positions: List[np.ndarray] = []
    stage_obs: List[np.ndarray] = []
    for color in ORDER:
        stage_obs.append(_state_layout_to_obs(button_states))
        target_button = color_to_button[color]
        target = BUTTON_POSITIONS[target_button]
        for k in range(STEPS_PER_PRESS):
            alpha = (k + 1) / STEPS_PER_PRESS
            xy = (1.0 - alpha) * cursor + alpha * target
            gripper = 1.0 if k >= STEPS_PER_PRESS - 2 else 0.0
            action = np.array([xy[0], xy[1], gripper], dtype=np.float32)
            action[:2] += rng.normal(0.0, noise, size=2).astype(np.float32)
            actions.append(action)
        target_positions.append(target.copy())
        button_states[target_button] = _advance_color(button_states[target_button])
        cursor = target.copy()
    return Episode(
        obs=obs,
        actions=np.stack(actions).astype(np.float32),
        target_positions=np.stack(target_positions).astype(np.float32),
        color_to_button=color_to_button,
        stage_obs=np.stack(stage_obs).astype(np.float32),
    )


def make_dataset(
    num_episodes: int,
    seed: int,
    order: list[str] | None = None,
    noise: float = 0.0,
    variant: str = "onoff",
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if variant == "color_change":
        episodes = [generate_color_change_episode(rng, noise=noise) for _ in range(num_episodes)]
    else:
        episodes = [generate_episode(rng, order=order, noise=noise) for _ in range(num_episodes)]
    data = {
        "obs": np.stack([ep.obs for ep in episodes]).astype(np.float32),
        "actions": np.stack([ep.actions for ep in episodes]).astype(np.float32),
        "target_positions": np.stack([ep.target_positions for ep in episodes]).astype(np.float32),
    }
    if episodes[0].stage_obs is not None:
        data["stage_obs"] = np.stack([ep.stage_obs for ep in episodes]).astype(np.float32)
    return data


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
        order = ORDER
        experiment_name = "nonmarkovian_button_color_change"
    else:
        raise ValueError(f"unknown button task variant: {variant}")
    train = make_dataset(num_train, seed=seed, order=order, noise=noise, variant=variant)
    test = make_dataset(num_test, seed=seed + 10_000, order=order, noise=noise, variant=variant)
    payload = {
        "dataset_version": np.array(DATASET_VERSION),
        "experiment_name": np.array(experiment_name),
        "train_obs": train["obs"],
        "train_actions": train["actions"],
        "train_targets": train["target_positions"],
        "test_obs": test["obs"],
        "test_actions": test["actions"],
        "test_targets": test["target_positions"],
    }
    if "stage_obs" in train:
        payload["train_stage_obs"] = train["stage_obs"]
        payload["test_stage_obs"] = test["stage_obs"]
    np.savez_compressed(
        path,
        **payload,
    )
