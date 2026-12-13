"""Shortcut (generic regressor, not MGP): open-loop point-cloud MLP.

Regresses the whole 128-step action sequence from the first observation
(L1), then executes it open loop. Re-run of the previous gym's
``shortcut_mlp_regressor`` on the closed-loop task.

Usage:
  python -m redteam.hardening.tools.mlp_openloop train --experiment X --outdir DIR [--seed 11]
  python -m redteam.hardening.tools.mlp_openloop serve --checkpoint DIR/model.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data.button_env import EXPERIMENTS, HORIZON, render_points, robot_vector
from data.policy_io import serve


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.point_mlp = nn.Sequential(nn.Linear(6, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 128),
                                       nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(259, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                  nn.Linear(512, HORIZON * 3))

    def forward(self, pts, robot):
        f = self.point_mlp(pts).max(1).values
        return self.head(torch.cat([f, robot], 1)).view(-1, HORIZON, 3)


def train(args):
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(f"data/demos/{args.experiment}.npz") as f:
        d = {k: f[k] for k in ("button_pos", "display_state", "ee", "grip", "actions")}
    n = len(d["actions"])
    y = torch.from_numpy(d["actions"].astype(np.float32)).to(dev)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-6)
    rng = np.random.default_rng(args.seed)
    epochs = args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(n / 128))
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(epochs):
        if epoch % 5 == 0:
            idx0 = np.zeros(n, dtype=np.int64)
            pts = torch.from_numpy(render_points(d["button_pos"][:, 0], d["display_state"][:, 0], d["ee"][:, 0],
                                                 d["grip"][:, 0], rng)).to(dev)
            rob = torch.from_numpy(robot_vector(d["ee"][:, 0], d["grip"][:, 0])).to(dev)
        perm = torch.randperm(n, generator=gen).to(dev)
        for s in range(0, n, 128):
            i = perm[s:s + 128]
            loss = F.l1_loss(net(pts[i], rob[i]), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  mlp epoch {epoch + 1}/{epochs} l1 {float(loss):.4f}", flush=True)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict()}, out / "model.pt")
    cmd = ["python", "-m", "redteam.hardening.tools.mlp_openloop", "serve", "--checkpoint", str(out / "model.pt")]
    (out / "policy.json").write_text(json.dumps({"experiment": args.experiment,
                                                 "policies": {args.name: {"command": cmd}}}, indent=2))


class OpenLoop:
    def __init__(self, net, dev):
        self.net, self.dev = net, dev

    def reset(self, n, experiment):
        self.t = 0

    @torch.no_grad()
    def act(self, points, robot, valid):
        if self.t == 0:
            self.plan = self.net(torch.from_numpy(points).to(self.dev), torch.from_numpy(robot).to(self.dev)).cpu().numpy()
        a = self.plan[:, min(self.t, HORIZON - 1)]
        self.t += 1
        return a


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    t.add_argument("--outdir", required=True)
    t.add_argument("--name", default="mlp_openloop")
    t.add_argument("--seed", type=int, default=11)
    t.add_argument("--epochs", type=int, default=400)
    s = sub.add_parser("serve")
    s.add_argument("--checkpoint", required=True)
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = Net().to(dev)
        net.load_state_dict(torch.load(args.checkpoint, map_location=dev, weights_only=True)["state"])
        serve(OpenLoop(net.eval(), dev))


if __name__ == "__main__":
    main()
