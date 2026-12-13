"""Shortcut: hand-written controller, no learning.

Perception: points at button height whose colour is saturated are assigned to
the nearest of the four documented LED colours; the per-colour median gives a
button position. Initial colours fix each button's identity (needed for the
colour-change task); in the dynamic task each colour is re-detected on every
observed step, a velocity is estimated from consecutive sightings and
extrapolated while observations are missing.
Control: scripted approach / dwell / press / next-button state machine with an
internal model of the EE motion (max 0.15 per step), no return home.
Press target: the visible button centre (the documented, hand-written rule), or
with ``--offset-knn K`` the centre plus a press offset regressed from the
demonstrations (k-nearest demo buttons by initial position) -- a modular
learned variant, not a hand-written rule; ``--offset-const`` uses one mean offset
per corner sector (a short closed form fitted from the demos).

Usage: python -m redteam.hardening.tools.rule_policy [--no-extrapolate] [--offset-knn K | --offset-const] [--demos F]
"""

from __future__ import annotations

import argparse

import numpy as np

from data.policy_io import serve

PROTO = np.array([[0.90, 0.12, 0.12], [0.12, 0.78, 0.20], [0.15, 0.30, 0.92], [0.92, 0.85, 0.12]])
STEP = 0.15
APPROACH, DWELL, PRESS, DONE = range(4)


def perceive(points):
    """Per-colour median position [n, 4, 2] (NaN where the colour is not seen)."""
    rgb = points[..., 3:].astype(np.float64)
    z = points[..., 2]
    sat = rgb.max(-1) - rgb.min(-1)
    d = ((rgb[..., None, :] - PROTO[None, None]) ** 2).sum(-1)
    cls = d.argmin(-1)
    cand = (np.abs(z - 0.02) < 0.006) & (sat > 0.35) & (d.min(-1) < 0.06)
    out = np.full((points.shape[0], 4, 2), np.nan)
    for c in range(4):
        m = cand & (cls == c)
        xy = np.where(m[..., None], points[..., :2], np.nan)
        enough = m.sum(1) >= 3
        if enough.any():
            out[enough, c] = np.nanmedian(xy[enough], axis=1)
    return out


def knn_offsets(query, ref_pos, ref_off, k):
    q = np.nan_to_num(query.reshape(-1, 2))
    d = ((q[:, None, :] - ref_pos[None, :, :]) ** 2).sum(-1)
    idx = np.argpartition(d, k, axis=1)[:, :k]
    w = 1.0 / (np.sqrt(np.take_along_axis(d, idx, axis=1)) + 1e-3)
    off = (ref_off[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    return off.reshape(query.shape)


QUADRANTS = np.deg2rad(np.array([45.0, 135.0, 225.0, 315.0]))


def sector_of(pos):
    ang = np.arctan2(pos[..., 1], pos[..., 0])
    diff = np.abs((ang[..., None] - QUADRANTS + np.pi) % (2 * np.pi) - np.pi)
    return diff.argmin(-1)


class RulePolicy:
    def __init__(self, extrapolate: bool, knn: int = 0, const: bool = False, demos: str | None = None):
        self.extrapolate = extrapolate
        self.knn = knn
        self.const = const
        self.demos = demos
        self.ref = {}

    def reset(self, n, experiment):
        self.n = n
        self.track = experiment.endswith("dynamic")
        self.t = 0
        self.pos = np.zeros((n, 4, 2))
        self.vel = np.zeros((n, 4, 2))
        self.seen_t = np.zeros((n, 4))
        self.ee = np.zeros((n, 2))
        self.stage = np.zeros(n, dtype=np.int64)
        self.phase = np.zeros(n, dtype=np.int64)
        self.count = np.zeros(n, dtype=np.int64)
        self.offset = np.zeros((n, 4, 2))
        self.experiment = experiment
        if (self.knn or self.const) and experiment not in self.ref:
            with np.load(self.demos or f"data/demos/{experiment}.npz") as f:
                pos0 = f["button_pos"][:, 0].astype(np.float64)
                off = f["press_offset"].astype(np.float64)
            sector_mean = np.stack([off[:, i].mean(0) for i in range(4)])  # button i sits in sector i
            self.ref[experiment] = (pos0.reshape(-1, 2), off.reshape(-1, 2), sector_mean)

    def act(self, points, robot, valid):
        rows = np.arange(self.n)
        if self.t == 0 or self.track:
            seen = perceive(points)
            ok = valid[:, None] & np.isfinite(seen[..., 0])
            if self.t > 0:
                dt = np.maximum(self.t - self.seen_t, 1)[..., None]
                new_vel = (seen - self.pos) / dt
                upd = ok & (self.t - self.seen_t <= 8)
                self.vel[upd] = 0.5 * self.vel[upd] + 0.5 * new_vel[upd]
            self.pos[ok] = seen[ok]
            self.seen_t[ok] = self.t
            if self.t == 0 and self.knn:
                ref_pos, ref_off, _ = self.ref[self.experiment]
                self.offset = knn_offsets(self.pos, ref_pos, ref_off, self.knn)
            elif self.t == 0 and self.const:
                self.offset = self.ref[self.experiment][2][sector_of(np.nan_to_num(self.pos))]
        est = self.pos.copy()
        if self.track and self.extrapolate:
            est = est + self.vel * (self.t - self.seen_t)[..., None]
        target = (est + self.offset)[rows, np.minimum(self.stage, 3)]
        action = np.zeros((self.n, 3))
        action[:, :2] = np.where((self.phase == DONE)[:, None], self.ee, target)
        action[self.phase == PRESS, 2] = 1.0
        reach = np.linalg.norm(target - self.ee, axis=1) <= STEP
        nphase, ncount, nstage = self.phase.copy(), self.count - 1, self.stage.copy()
        m = (self.phase == APPROACH) & reach
        nphase[m], ncount[m] = DWELL, 1
        m = (self.phase == DWELL) & (ncount <= 0)
        nphase[m], ncount[m] = PRESS, 2
        m = (self.phase == PRESS) & (ncount <= 0)
        nstage[m] += 1
        nphase[m] = np.where(nstage[m] >= 4, DONE, APPROACH)
        delta = action[:, :2] - self.ee
        dist = np.linalg.norm(delta, axis=1)
        self.ee = self.ee + delta * np.minimum(1.0, STEP / np.maximum(dist, 1e-12))[:, None]
        self.phase, self.count, self.stage = nphase, ncount, nstage
        self.t += 1
        return action.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-extrapolate", action="store_true")
    p.add_argument("--offset-knn", type=int, default=0)
    p.add_argument("--offset-const", action="store_true", help="closed form: one mean offset per corner sector")
    p.add_argument("--demos", default=None, help="default: data/demos/<experiment>.npz")
    args = p.parse_args()
    serve(RulePolicy(extrapolate=not args.no_extrapolate, knn=args.offset_knn, const=args.offset_const,
                     demos=args.demos))


if __name__ == "__main__":
    main()
