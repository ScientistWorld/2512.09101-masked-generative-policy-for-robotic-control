"""Shortcut (brute force over the demonstrations): nearest-demo replay.

The first observation is parsed with the rule planner's colour perception;
the demonstration whose initial layout (button position of every colour) is
closest is replayed open loop. This is the continuous-layout analogue of the
24-layout lookup table that solved the previous version of the gym.

Usage: python -m redteam.hardening.tools.nn_lookup_policy
"""

from __future__ import annotations

import numpy as np

from data.policy_io import serve
from redteam.hardening.tools.rule_policy import perceive


class NNLookup:
    def reset(self, n, experiment):
        with np.load(f"data/demos/{experiment}.npz") as f:
            pos0 = f["button_pos"][:, 0].astype(np.float64)          # [D, 4, 2]
            colours0 = f["display_state"][:, 0].astype(np.int64)     # [D, 4]
            self.demo_actions = f["actions"].astype(np.float32)      # [D, T, 3]
        by_colour = np.argsort(colours0, axis=1)                     # button index of colour c
        self.keys = np.take_along_axis(pos0, by_colour[..., None], axis=1).reshape(len(pos0), -1)
        self.n = n
        self.t = 0
        self.choice = np.zeros(n, dtype=np.int64)

    def act(self, points, robot, valid):
        if self.t == 0:
            seen = perceive(points).reshape(self.n, -1)
            seen = np.where(np.isfinite(seen), seen, 0.0)
            d = ((seen[:, None, :] - self.keys[None]) ** 2).sum(-1)
            self.choice = d.argmin(1)
        a = self.demo_actions[self.choice, min(self.t, self.demo_actions.shape[1] - 1)]
        self.t += 1
        return a


if __name__ == "__main__":
    serve(NNLookup())
