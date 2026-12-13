"""Memoryless short-horizon behaviour-cloning baseline.

A point-cloud encoder (per-point MLP + max-pool) and an MLP regress the next
16 actions from the *current* observation only (L1 loss), the way the paper's
short-horizon baselines (DP3, QueST) plan action clips. At evaluation it
executes 8 actions and replans; while observations are missing it holds
position. It has no memory of task progress, so on the non-Markovian tasks it
cannot tell which button comes next.

Usage:
  python -m baseline.bc_markov train --experiment nonmarkovian_button_onoff --outdir outputs/bc_onoff
  python -m baseline.bc_markov serve --checkpoint outputs/bc_onoff/model.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data.button_env import EXPERIMENTS, HORIZON, render_points, robot_vector
from data.policy_io import open_channel, serve

WINDOW = 16
EXEC_STEPS = 8


class BCPolicyNet(nn.Module):
    def __init__(self, hidden: int = 256, window: int = WINDOW):
        super().__init__()
        self.window = window
        self.point_mlp = nn.Sequential(
            nn.Linear(6, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 + 3, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, window * 3),
        )

    def forward(self, points, robot):
        feat = self.point_mlp(points).max(dim=1).values
        return self.head(torch.cat([feat, robot], dim=1)).view(-1, self.window, 3)


def train(args):
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(args.demos or f"data/demos/{args.experiment}.npz")
    with np.load(path) as f:
        demos = {k: f[k] for k in ("button_pos", "display_state", "ee", "grip", "actions")}
    actions = demos["actions"].astype(np.float32)
    n_demo = actions.shape[0]
    starts = np.arange(0, HORIZON - WINDOW + 1, 4)
    demo_idx = np.repeat(np.arange(n_demo), len(starts))
    t_idx = np.tile(starts, n_demo)
    targets = torch.from_numpy(np.stack([actions[i, t:t + WINDOW] for i, t in zip(demo_idx, t_idx)])).to(device)
    net = BCPolicyNet().to(device)
    epochs = max(1, int(round(args.epochs * args.epoch_scale)))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-6)
    steps = epochs * math.ceil(len(demo_idx) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(args.seed + 999)
    for epoch in range(epochs):
        if epoch % 4 == 0:
            pts = render_points(demos["button_pos"][demo_idx, t_idx], demos["display_state"][demo_idx, t_idx],
                                demos["ee"][demo_idx, t_idx], demos["grip"][demo_idx, t_idx], rng)
            robot = robot_vector(demos["ee"][demo_idx, t_idx], demos["grip"][demo_idx, t_idx])
            pts_t = torch.from_numpy(pts).to(device)
            robot_t = torch.from_numpy(robot).to(device)
        perm = torch.randperm(len(demo_idx), generator=gen).to(device)
        total = 0.0
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start:start + args.batch_size]
            loss = F.l1_loss(net(pts_t[idx], robot_t[idx]), targets[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  bc epoch {epoch + 1}/{epochs} l1 {total / math.ceil(len(perm) / args.batch_size):.4f}", flush=True)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt = outdir / "model.pt"
    torch.save({"state": net.state_dict(), "window": WINDOW}, ckpt)
    manifest = {
        "experiment": args.experiment,
        "policies": {args.name: {"command": ["python", "-m", "baseline.bc_markov", "serve", "--checkpoint", str(ckpt)]}},
    }
    (outdir / "policy.json").write_text(json.dumps(manifest, indent=2))
    print(f"[bc {args.experiment}] saved {ckpt}", flush=True)


class BCPolicy:
    def __init__(self, net, device):
        self.net = net
        self.device = device

    def reset(self, n, experiment):
        self.n = n
        self.chunk = np.zeros((n, WINDOW, 3), dtype=np.float32)
        self.pos = np.full(n, EXEC_STEPS, dtype=np.int64)
        self.last = np.zeros((n, 3), dtype=np.float32)

    @torch.no_grad()
    def act(self, points, robot, valid):
        need = self.pos >= EXEC_STEPS
        rows = np.nonzero(need & valid)[0]
        if rows.size:
            pts = torch.from_numpy(np.ascontiguousarray(points[rows], dtype=np.float32)).to(self.device)
            rob = torch.from_numpy(np.ascontiguousarray(robot[rows], dtype=np.float32)).to(self.device)
            self.chunk[rows] = self.net(pts, rob).float().cpu().numpy()
            self.pos[rows] = 0
        hold = need & ~valid
        action = self.chunk[np.arange(self.n), np.minimum(self.pos, WINDOW - 1)].copy()
        action[hold] = self.last[hold]
        action[hold, 2] = 0.0
        self.pos[~hold] += 1
        self.last = action
        return action


def serve_cmd(args):
    open_channel()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    net = BCPolicyNet(window=int(ckpt["window"])).to(device)
    net.load_state_dict(ckpt["state"])
    net.eval()
    print(f"bc_markov ready on {device}", file=sys.stderr, flush=True)
    serve(BCPolicy(net, device))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    t.add_argument("--demos", default=None)
    t.add_argument("--outdir", required=True)
    t.add_argument("--name", default="bc_markov")
    t.add_argument("--seed", type=int, default=11)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--epoch-scale", type=float, default=1.0)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=5e-4)
    s = sub.add_parser("serve")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        serve_cmd(args)


if __name__ == "__main__":
    main()
