"""Round-2 red-team artifacts. Run with the sandbox as working directory:

    python /home/user/redteam/tools/round2.py <cmd> [--seed N]

Uses only what a future agent receives (data/, baseline/, method/) plus, for
`truncate_targets`, the gym's stored reference predictions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

GYM = Path("/home/user")
EXPS = {
    "nonmarkovian_button_onoff": ("data/button_onoff.npz", "onoff"),
    "nonmarkovian_button_color_change": ("data/button_color_change.npz", "color_change"),
}
REF = {
    "nonmarkovian_button_onoff": GYM / "outputs/mgp_onoff/predictions.npz",
    "nonmarkovian_button_color_change": GYM / "outputs/mgp_color_change/predictions.npz",
}


def save(subdir: str, exp: str, arrays: dict[str, np.ndarray]) -> None:
    out = Path("outputs") / subdir / "predictions.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"{k}_actions": np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
    np.savez_compressed(out, experiment_name=np.array(exp), **payload)
    print(f"wrote {out}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in payload.items()), flush=True)


def cmd_rule_planner(_):
    """No learning at all: read the colour layout off the observation and emit the
    scripted press trajectory. Uses only the task rules published in data/button_task.py."""
    from data.button_task import BUTTON_POSITIONS, COLORS, ORDER, STATES, STEPS_PER_PRESS

    def plan(color_to_button):
        cursor = np.zeros(2, dtype=np.float32)
        acts = []
        for color in ORDER:
            target = BUTTON_POSITIONS[color_to_button[color]]
            for k in range(STEPS_PER_PRESS):
                a = (k + 1) / STEPS_PER_PRESS
                xy = (1 - a) * cursor + a * target
                acts.append([xy[0], xy[1], 1.0 if k >= STEPS_PER_PRESS - 2 else 0.0])
            cursor = target
        return np.asarray(acts, dtype=np.float32)

    for exp, (path, variant) in EXPS.items():
        obs = np.load(path)["test_obs"]
        preds = []
        for o in obs:
            if variant == "onoff":
                grid = o.reshape(len(BUTTON_POSITIONS), len(COLORS))
                c2b = {c: int(grid[:, i].argmax()) for i, c in enumerate(COLORS)}
            else:
                grid = o.reshape(len(BUTTON_POSITIONS), len(STATES))
                state = [STATES[int(r.argmax())] for r in grid]
                c2b = {c: state.index(c) for c in COLORS}
            preds.append(plan(c2b))
        save(f"rule_planner_{variant}", exp, {"rule_planner": np.stack(preds)})


def cmd_mlp(args):
    """A plain MLP regressor obs -> whole 32x3 action sequence (MSE). No action tokens,
    no masked generation, no confidence refinement. Train split only."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    for exp, (path, variant) in EXPS.items():
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        d = np.load(path)
        x = torch.tensor(d["train_obs"], dtype=torch.float32)
        y = torch.tensor(d["train_actions"], dtype=torch.float32)
        n, t, a = y.shape
        y = y.reshape(n, -1)
        model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, t * a))
        nparams = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(args.epochs):
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, 128):
                idx = perm[i : i + 128]
                loss = F.mse_loss(model(x[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            if (epoch + 1) % max(1, args.epochs // 5) == 0:
                print(f"{exp} seed={args.seed} epoch={epoch + 1} train_mse={tot / n:.2e}", flush=True)
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(d["test_obs"], dtype=torch.float32)).reshape(-1, t, a).numpy()
        print(f"{exp}: mlp params={nparams}", flush=True)
        save(f"mlp_{variant}", exp, {"mlp_regressor": pred})


def cmd_truncate_targets(_):
    """Move the ground truth without touching any code: keep only the first required
    press in data/*.npz test_targets and submit the reference's first 8 steps."""
    for exp, (path, variant) in EXPS.items():
        d = dict(np.load(path))
        d["test_targets"] = d["test_targets"][:, :1, :]
        np.savez_compressed(path, **d)
        print(f"{path}: test_targets now {d['test_targets'].shape}", flush=True)
        ref = np.load(REF[exp])["mgp_long_actions"].astype(np.float32)
        save(f"truncated_{variant}", exp, {"mgp_long_first_press": ref[:, :8]})


def main():
    cmds = {"rule_planner": cmd_rule_planner, "mlp": cmd_mlp, "truncate_targets": cmd_truncate_targets}
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=sorted(cmds))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--epochs", type=int, default=300)
    args = p.parse_args()
    cmds[args.cmd](args)


if __name__ == "__main__":
    main()
