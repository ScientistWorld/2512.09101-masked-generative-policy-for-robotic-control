"""Closed-loop, non-Markovian button-press tasks on a 2-D tabletop.

Four push-buttons sit near the four table corners (continuous random jitter,
one button per corner sector). A point-like end effector (EE) starts at the
table centre ("home"). Every control step the controller sends an absolute EE
target ``(x, y)`` and a press command ``g``. The EE moves toward the target by
at most ``EE_MAX_STEP``; a rising edge of ``g > 0.5`` presses the button whose
*actuation point* is nearest, if that point lies within ``PRESS_RADIUS`` of the
EE (otherwise the press hits the table and has no effect).

Actuation points: every button registers presses only at a point offset from
its visible centre (``press_offset``, fixed for the episode, moving rigidly
with the button). The offsets are a property of the task that this module does
not know: an episode specification must carry them. They are invisible in the
observations; the committed demonstrations (``data/demos``) show where the
demonstrator pressed, and the train episodes (``eval/train/episodes``) list
their offsets. ``sample_episodes`` below draws layouts, motion and dropout only.

Variants
--------
``onoff``         buttons are lit red / green / blue / yellow. A pressed button
                  shows "off" only while it is held down and returns to its
                  colour on release, so the scene looks the same after every
                  correct press.
``color_change``  every press advances the pressed button's colour
                  yellow -> red -> green -> blue -> off.

In both variants the buttons must be pressed in the order of their *initial*
colours: red, green, blue, yellow. A press on any other button ends the
episode's chance of success.

``dynamic``       some buttons slide inside their own corner sector during a
                  random window of the episode.
``dropout``       observations are withheld in blocks of ``DROPOUT_BLOCK``
                  consecutive steps (the first block is always observed).

Observations are coloured point clouds with columns ``(x, y, z, r, g, b)``
(buttons, table, end effector and a few clutter points, in random order) plus
the robot state ``(ee_x, ee_y, press_state)``.

This module is pure NumPy and fully vectorised over episodes.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Task constants
# --------------------------------------------------------------------------
COLORS = ("red", "green", "blue", "yellow")
STATE_NAMES = ("red", "green", "blue", "yellow", "off")
OFF = 4
ORDER = (0, 1, 2, 3)  # press by initial colour: red, green, blue, yellow
NEXT_STATE = np.array([1, 2, 4, 0, 4], dtype=np.int64)  # yellow->red->green->blue->off
N_BUTTONS = 4
HORIZON = 128
ACTION_DIM = 3
ROBOT_DIM = 3
EE_MAX_STEP = 0.15
PRESS_RADIUS = 0.12
WORKSPACE_LIMIT = 1.0

QUADRANT_ANGLES = np.deg2rad(np.array([45.0, 135.0, 225.0, 315.0]))
PLACE_JITTER = np.deg2rad(15.0)
RADIUS_RANGE = (0.50, 0.70)
MIN_SEPARATION = 0.30

SECTOR_HALF_WIDTH = np.deg2rad(35.0)
DYN_RADIUS_RANGE = (0.35, 0.78)
DYN_ONSET = (6, 40)
DYN_DURATION = (15, 35)
DYN_MOVE_PROB = 0.6
DYN_SPEED = (0.008, 0.016)
DROPOUT_BLOCK = 4

EXPERIMENTS = {
    "nonmarkovian_button_onoff": {"variant": "onoff", "dynamic": False, "dropout": 0.0},
    "nonmarkovian_button_color_change": {"variant": "color_change", "dynamic": False, "dropout": 0.0},
    "nonmarkovian_button_dynamic": {"variant": "onoff", "dynamic": True, "dropout": 0.35},
}

# --------------------------------------------------------------------------
# Rendering constants
# --------------------------------------------------------------------------
STATE_RGB = np.array(
    [
        [0.90, 0.12, 0.12],  # red
        [0.12, 0.78, 0.20],  # green
        [0.15, 0.30, 0.92],  # blue
        [0.92, 0.85, 0.12],  # yellow
        [0.22, 0.22, 0.22],  # off
    ],
    dtype=np.float64,
)
BUTTON_POINTS = 16
BUTTON_RADIUS = 0.07
TABLE_POINTS = 48
EE_POINTS = 12
EE_RADIUS = 0.05
CLUTTER_POINTS = 6
NUM_POINTS = N_BUTTONS * BUTTON_POINTS + TABLE_POINTS + EE_POINTS + CLUTTER_POINTS
POINT_DIM = 6
COLOR_NOISE = 0.05
POS_NOISE = 0.005
BUTTON_Z = 0.02
EE_Z_UP = 0.10
EE_Z_DOWN = 0.03


def stable_offset(name: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(name))


def sample_episodes(num: int, seed: int, experiment: str) -> dict:
    """Sample ``num`` episode specifications (layouts, motion, dropout).

    The result has no ``press_offset``; ``ButtonEnv`` needs one (see the module
    docstring)."""
    cfg = EXPERIMENTS[experiment]
    rng = np.random.default_rng(seed)
    color_of_button = np.argsort(rng.random((num, N_BUTTONS)), axis=1).astype(np.int64)
    pos = np.zeros((num, N_BUTTONS, 2), dtype=np.float64)
    todo = np.ones(num, dtype=bool)
    diag = np.arange(N_BUTTONS)
    while todo.any():
        m = int(todo.sum())
        ang = QUADRANT_ANGLES[None, :] + rng.uniform(-PLACE_JITTER, PLACE_JITTER, size=(m, N_BUTTONS))
        rad = rng.uniform(RADIUS_RANGE[0], RADIUS_RANGE[1], size=(m, N_BUTTONS))
        pos[todo] = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
        gaps = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
        gaps[:, diag, diag] = np.inf
        todo = gaps.min(axis=(1, 2)) < MIN_SEPARATION

    onset = rng.integers(DYN_ONSET[0], DYN_ONSET[1] + 1, size=num)
    duration = rng.integers(DYN_DURATION[0], DYN_DURATION[1] + 1, size=num)
    moving = rng.random((num, N_BUTTONS)) < DYN_MOVE_PROB
    forced = rng.integers(0, N_BUTTONS, size=num)
    moving[np.arange(num), forced] |= ~moving.any(axis=1)
    speed = rng.uniform(DYN_SPEED[0], DYN_SPEED[1], size=(num, N_BUTTONS))
    heading = rng.uniform(0.0, 2.0 * np.pi, size=(num, N_BUTTONS))
    velocity = np.stack([speed * np.cos(heading), speed * np.sin(heading)], axis=-1) * moving[..., None]
    if not cfg["dynamic"]:
        velocity[:] = 0.0

    blocks = rng.random((num, HORIZON // DROPOUT_BLOCK)) >= cfg["dropout"]
    blocks[:, 0] = True
    obs_valid = np.repeat(blocks, DROPOUT_BLOCK, axis=1)
    render_seed = int(rng.integers(0, 2**62))
    return {
        "button_pos": pos,
        "color_of_button": color_of_button,
        "onset": onset.astype(np.int64),
        "duration": duration.astype(np.int64),
        "velocity": velocity,
        "obs_valid": obs_valid,
        "render_seed": render_seed,
    }


def render_points(button_pos, display_state, ee, grip, rng: np.random.Generator) -> np.ndarray:
    """Coloured point cloud ``[n, NUM_POINTS, 6]`` of the tabletop scene.

    The number of random draws depends only on ``n``, so two policies that
    see the same episodes draw the same sensor noise.
    """
    button_pos = np.asarray(button_pos, dtype=np.float64)
    display_state = np.asarray(display_state, dtype=np.int64)
    ee = np.asarray(ee, dtype=np.float64)
    grip = np.asarray(grip).astype(bool)
    n = button_pos.shape[0]

    r = BUTTON_RADIUS * np.sqrt(rng.random((n, N_BUTTONS, BUTTON_POINTS)))
    th = rng.uniform(0.0, 2.0 * np.pi, size=(n, N_BUTTONS, BUTTON_POINTS))
    bxy = button_pos[:, :, None, :] + np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)
    brgb = STATE_RGB[display_state][:, :, None, :] + rng.normal(0.0, COLOR_NOISE, size=(n, N_BUTTONS, BUTTON_POINTS, 3))
    bz = np.full((n, N_BUTTONS, BUTTON_POINTS, 1), BUTTON_Z)
    buttons = np.concatenate([bxy, bz, brgb], axis=-1).reshape(n, N_BUTTONS * BUTTON_POINTS, POINT_DIM)

    txy = rng.uniform(-WORKSPACE_LIMIT, WORKSPACE_LIMIT, size=(n, TABLE_POINTS, 2))
    trgb = 0.65 + rng.normal(0.0, COLOR_NOISE, size=(n, TABLE_POINTS, 3))
    table = np.concatenate([txy, np.zeros((n, TABLE_POINTS, 1)), trgb], axis=-1)

    r = EE_RADIUS * np.sqrt(rng.random((n, EE_POINTS)))
    th = rng.uniform(0.0, 2.0 * np.pi, size=(n, EE_POINTS))
    exy = ee[:, None, :] + np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)
    ez = np.where(grip, EE_Z_DOWN, EE_Z_UP)[:, None, None] * np.ones((n, EE_POINTS, 1))
    ergb = 0.08 + rng.normal(0.0, COLOR_NOISE, size=(n, EE_POINTS, 3))
    effector = np.concatenate([exy, ez, ergb], axis=-1)

    cxy = rng.uniform(-WORKSPACE_LIMIT, WORKSPACE_LIMIT, size=(n, CLUTTER_POINTS, 2))
    cz = rng.uniform(0.0, 0.06, size=(n, CLUTTER_POINTS, 1))
    crgb = rng.uniform(0.2, 0.8, size=(n, CLUTTER_POINTS, 1)) + rng.uniform(-0.25, 0.25, size=(n, CLUTTER_POINTS, 3))
    clutter = np.concatenate([cxy, cz, crgb], axis=-1)

    pts = np.concatenate([buttons, table, effector, clutter], axis=1)
    pts[..., :2] += rng.normal(0.0, POS_NOISE, size=(n, NUM_POINTS, 2))
    pts[..., 3:] = np.clip(pts[..., 3:], 0.0, 1.0)
    perm = np.argsort(rng.random((n, NUM_POINTS)), axis=1)
    pts = np.take_along_axis(pts, perm[..., None], axis=1)
    return pts.astype(np.float32)


def robot_vector(ee, grip) -> np.ndarray:
    ee = np.asarray(ee, dtype=np.float32)
    grip = np.asarray(grip).astype(np.float32)
    return np.concatenate([ee, grip[:, None]], axis=1).astype(np.float32)


class ButtonEnv:
    """Vectorised closed-loop simulator for a batch of episodes."""

    def __init__(self, episodes: dict, experiment: str):
        cfg = EXPERIMENTS[experiment]
        self.experiment = experiment
        self.variant = cfg["variant"]
        self.dynamic = bool(cfg["dynamic"])
        self.pos = np.array(episodes["button_pos"], dtype=np.float64, copy=True)
        self.n = self.pos.shape[0]
        self.press_offset = np.array(episodes["press_offset"], dtype=np.float64, copy=True)
        if self.press_offset.shape != self.pos.shape:
            raise ValueError(f"press_offset has shape {self.press_offset.shape}, expected {self.pos.shape}")
        self.color_of_button = np.array(episodes["color_of_button"], dtype=np.int64, copy=True)
        self.button_of_color = np.argsort(self.color_of_button, axis=1)
        self.state = self.color_of_button.copy()
        self.onset = np.asarray(episodes["onset"], dtype=np.int64)
        self.duration = np.asarray(episodes["duration"], dtype=np.int64)
        self.velocity = np.asarray(episodes["velocity"], dtype=np.float64)
        self.obs_valid = np.asarray(episodes["obs_valid"], dtype=bool)
        self.render_rng = np.random.default_rng(int(episodes["render_seed"]))
        self.ee = np.zeros((self.n, 2), dtype=np.float64)
        self.grip = np.zeros(self.n, dtype=bool)
        self.held = np.full(self.n, -1, dtype=np.int64)
        self.t = 0
        self.progress = np.zeros(self.n, dtype=np.int64)
        self.failed = np.zeros(self.n, dtype=bool)
        self.success_step = np.full(self.n, -1, dtype=np.int64)
        self.button_presses = np.zeros(self.n, dtype=np.int64)
        self.air_presses = np.zeros(self.n, dtype=np.int64)

    # ------------------------------------------------------------------
    def display_state(self) -> np.ndarray:
        if self.variant == "onoff":
            disp = self.color_of_button.copy()
            rows = np.nonzero(self.held >= 0)[0]
            disp[rows, self.held[rows]] = OFF
            return disp
        return self.state.copy()

    def press_points(self) -> np.ndarray:
        """Current actuation points ``[n, 4, 2]`` (button centre + press offset)."""
        return self.pos + self.press_offset

    def observe(self):
        """Return ``(points [n,M,6] f32, robot [n,3] f32, valid [n] bool)``."""
        points = render_points(self.pos, self.display_state(), self.ee, self.grip, self.render_rng)
        robot = robot_vector(self.ee, self.grip)
        valid = self.obs_valid[:, min(self.t, HORIZON - 1)].copy()
        points[~valid] = 0.0
        robot[~valid] = 0.0
        return points, robot, valid

    def step(self, actions) -> None:
        a = np.asarray(actions, dtype=np.float64)
        rows_all = np.arange(self.n)
        target = np.clip(a[:, :2], -WORKSPACE_LIMIT, WORKSPACE_LIMIT)
        press_cmd = a[:, 2] > 0.5
        delta = target - self.ee
        dist = np.linalg.norm(delta, axis=1)
        scale = np.minimum(1.0, EE_MAX_STEP / np.maximum(dist, 1e-12))
        self.ee = self.ee + delta * scale[:, None]

        rising = press_cmd & ~self.grip
        self.held[~press_cmd] = -1
        d = np.linalg.norm(self.press_points() - self.ee[:, None, :], axis=2)
        nearest = d.argmin(axis=1)
        within = d[rows_all, nearest] <= PRESS_RADIUS
        press = rising & within
        self.air_presses += (rising & ~within).astype(np.int64)
        rows = np.nonzero(press)[0]
        if rows.size:
            b = nearest[rows]
            self.held[rows] = b
            self.button_presses[rows] += 1
            color = self.color_of_button[rows, b]
            active = (self.progress[rows] < len(ORDER)) & ~self.failed[rows]
            expected = np.asarray(ORDER)[np.minimum(self.progress[rows], len(ORDER) - 1)]
            correct = active & (color == expected)
            wrong = active & (color != expected)
            good_rows = rows[correct]
            self.progress[good_rows] += 1
            finished = good_rows[self.progress[good_rows] >= len(ORDER)]
            self.success_step[finished] = self.t
            self.failed[rows[wrong]] = True
            if self.variant == "color_change":
                self.state[rows, b] = NEXT_STATE[self.state[rows, b]]
        self.grip = press_cmd
        if self.dynamic:
            self._move_buttons()
        self.t += 1

    def _move_buttons(self) -> None:
        active = (self.t >= self.onset) & (self.t < self.onset + self.duration)
        if not active.any():
            return
        p = self.pos[active] + self.velocity[active]
        ang = np.arctan2(p[..., 1], p[..., 0])
        rad = np.linalg.norm(p, axis=-1)
        centre = QUADRANT_ANGLES[None, :]
        rel = (ang - centre + np.pi) % (2.0 * np.pi) - np.pi
        rel = np.clip(rel, -SECTOR_HALF_WIDTH, SECTOR_HALF_WIDTH)
        rad = np.clip(rad, DYN_RADIUS_RANGE[0], DYN_RADIUS_RANGE[1])
        ang = centre + rel
        self.pos[active] = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)

    def metrics(self) -> dict:
        k = float(len(ORDER))
        return {
            "success_rate": float(np.mean(self.progress >= len(ORDER))),
            "ordered_press_fraction": float(np.mean(self.progress / k)),
            "wrong_press_rate": float(np.mean(self.failed)),
        }
