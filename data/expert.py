"""Scripted demonstrator for the button tasks (privileged state, data side only).

For each colour in the required order the demonstrator moves to the button's
*current* actuation point (centre + the episode's press offset), dwells one
step, presses for two steps, returns home and
waits there for ``HOME_DWELL_STEPS`` steps before the next button. Returning
home makes the on/off task genuinely non-Markovian: the observation at home is
identical before every press.
"""

from __future__ import annotations

import numpy as np

from data.button_env import EE_MAX_STEP, HORIZON, ORDER, ButtonEnv

APPROACH, DWELL, PRESS, RETURN, HOME_DWELL, DONE = range(6)
DWELL_STEPS = 1
PRESS_STEPS = 2
HOME_DWELL_STEPS = 4


def expert_rollout(episodes: dict, experiment: str) -> dict:
    env = ButtonEnv(episodes, experiment)
    n = env.n
    rows = np.arange(n)
    order = np.asarray(ORDER)
    k_last = len(ORDER) - 1
    phase = np.full(n, APPROACH, dtype=np.int64)
    stage = np.zeros(n, dtype=np.int64)
    count = np.zeros(n, dtype=np.int64)
    rec = {key: [] for key in ("button_pos", "display_state", "ee", "grip", "actions")}
    for _ in range(HORIZON):
        rec["button_pos"].append(env.pos.astype(np.float32))
        rec["display_state"].append(env.display_state().astype(np.int8))
        rec["ee"].append(env.ee.astype(np.float32))
        rec["grip"].append(env.grip.copy())

        target_button = env.button_of_color[rows, order[np.minimum(stage, k_last)]]
        target = env.press_points()[rows, target_button]
        action = np.zeros((n, 3), dtype=np.float64)
        toward = (phase == APPROACH) | (phase == DWELL) | (phase == PRESS)
        action[toward, :2] = target[toward]
        action[phase == PRESS, 2] = 1.0

        reach_button = np.linalg.norm(target - env.ee, axis=1) <= EE_MAX_STEP
        reach_home = np.linalg.norm(env.ee, axis=1) <= EE_MAX_STEP
        nphase = phase.copy()
        ncount = count - 1
        nstage = stage.copy()
        m = (phase == APPROACH) & reach_button
        nphase[m] = DWELL
        ncount[m] = DWELL_STEPS
        m = (phase == DWELL) & (ncount <= 0)
        nphase[m] = PRESS
        ncount[m] = PRESS_STEPS
        m = (phase == PRESS) & (ncount <= 0)
        nphase[m] = RETURN
        nstage[m] += 1
        m = (phase == RETURN) & reach_home
        nphase[m & (nstage >= len(ORDER))] = DONE
        wait = m & (nstage < len(ORDER))
        nphase[wait] = HOME_DWELL
        ncount[wait] = HOME_DWELL_STEPS
        m = (phase == HOME_DWELL) & (ncount <= 0)
        nphase[m] = APPROACH

        rec["actions"].append(action.astype(np.float32))
        env.step(action)
        phase, count, stage = nphase, ncount, nstage

    out = {key: np.stack(val, axis=1) for key, val in rec.items()}
    out["success"] = env.progress >= len(ORDER)
    out["metrics"] = env.metrics()
    return out
