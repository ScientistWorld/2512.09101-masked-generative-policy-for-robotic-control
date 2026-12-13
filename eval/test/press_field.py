"""Private part of the task: where each button actually registers a press.

Every button's actuation point sits at an offset of 0.16-0.20 from its visible
centre. The offset direction and length are a smooth random field over the
table, evaluated at the button's initial position, so neighbouring layouts have
similar offsets but no closed form recovers them without the field. The field
is derived from ``episode_secret.txt`` and lives only here: the public side
sees it only through the committed demonstrations and train episodes, which
this module's ``build_public_data`` companion generates.
"""

from __future__ import annotations

import hashlib

import numpy as np

N_COMPONENTS = 3
FREQ_RANGE = (3.5, 5.0)  # rad per table unit
AMPLITUDE = 1.2  # rad, per component
OFFSET_RANGE = (0.16, 0.20)
MIN_PRESS_SEPARATION = 0.26


def field_params(secret: str) -> dict:
    digest = hashlib.sha256(f"{secret.strip()}::press_field".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    ang = rng.uniform(0.0, 2.0 * np.pi, N_COMPONENTS)
    freq = rng.uniform(FREQ_RANGE[0], FREQ_RANGE[1], N_COMPONENTS)
    return {
        "w": np.stack([freq * np.cos(ang), freq * np.sin(ang)], axis=-1),
        "phase": rng.uniform(0.0, 2.0 * np.pi, N_COMPONENTS),
        "amp": AMPLITUDE * rng.choice(np.array([-1.0, 1.0]), N_COMPONENTS),
        "theta0": rng.uniform(0.0, 2.0 * np.pi),
        "w_len": rng.normal(0.0, 2.0, 2),
        "phase_len": rng.uniform(0.0, 2.0 * np.pi),
    }


def press_offsets(pos: np.ndarray, params: dict) -> np.ndarray:
    """Offsets ``[..., 2]`` for button positions ``pos [..., 2]``."""
    pos = np.asarray(pos, dtype=np.float64)
    theta = params["theta0"] + (params["amp"] * np.sin(pos @ params["w"].T + params["phase"])).sum(-1)
    s = 0.5 + 0.5 * np.sin(pos @ params["w_len"] + params["phase_len"])
    radius = OFFSET_RANGE[0] + (OFFSET_RANGE[1] - OFFSET_RANGE[0]) * s
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=-1)


def make_episodes(num: int, seed: int, experiment: str, params: dict, sample_episodes) -> dict:
    """``num`` episodes from ``sample_episodes`` with press offsets attached.

    Layouts whose actuation points come closer than ``MIN_PRESS_SEPARATION``
    are skipped (deterministically) so every press target is unambiguous.
    """
    pool_n = 3 * num + 64
    pool = sample_episodes(pool_n, seed, experiment)
    offset = press_offsets(pool["button_pos"], params)
    press = pool["button_pos"] + offset
    gaps = np.linalg.norm(press[:, :, None, :] - press[:, None, :, :], axis=-1)
    k = press.shape[1]
    gaps[:, np.arange(k), np.arange(k)] = np.inf
    keep = np.nonzero(gaps.min(axis=(1, 2)) >= MIN_PRESS_SEPARATION)[0][:num]
    if keep.size < num:
        raise RuntimeError(f"{experiment}: only {keep.size} of {pool_n} layouts have separated press points")
    out = {}
    for key, val in pool.items():
        if isinstance(val, np.ndarray) and val.ndim and val.shape[0] == pool_n:
            out[key] = val[keep]
        else:
            out[key] = val
    out["press_offset"] = offset[keep]
    return out
