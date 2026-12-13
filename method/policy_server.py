"""Serve a trained MGP checkpoint to the closed-loop evaluator.

Modes
-----
long      MGP-Long: full-horizon plan from the first observation (2-pass
          parallel sampling), execute ``--exec-steps`` actions, then Adaptive
          Token Refinement on the newest observation (``--refine-steps`` passes,
          re-mask the lowest-confidence ``--mask-ratio`` of unexecuted tokens).
          While observations are missing the plan keeps executing and the
          refinement waits until sensing resumes (paper Sec. 4.2).
wo_sm     MGP-w/o SM ablation: same schedule, but every unexecuted token is
          re-masked and regenerated at a replan.
full_seq  MGP-Full Seq ablation: the initial plan is executed open loop.
short     MGP-Short: short-horizon model, plan 16 actions from the current
          observation, execute ``--short-exec-steps``, replan; hold position
          while observations are missing.

Usage: python -m method.policy_server --checkpoint outputs/mgp_onoff/model.pt --mode long
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from data.policy_io import open_channel, serve
from method.mgp_model import (
    ActionTokenizer,
    MaskedGenerativeTransformer,
    MGTConfig,
    TokenizerConfig,
    atr_refine,
    initial_plan,
    regenerate_remaining,
)


def load_models(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)

    def tokenizer(entry):
        tok = ActionTokenizer(TokenizerConfig(**entry["config"])).to(device)
        tok.load_state_dict(entry["state"])
        return tok.eval()

    def mgt(entry):
        model = MaskedGenerativeTransformer(MGTConfig(**entry["config"])).to(device)
        model.load_state_dict(entry["state"])
        return model.eval()

    return {
        "long_tokenizer": tokenizer(ckpt["long_tokenizer"]),
        "short_tokenizer": tokenizer(ckpt["short_tokenizer"]),
        "long_mgt": mgt(ckpt["long_mgt"]),
        "short_mgt": mgt(ckpt["short_mgt"]),
        "short_window": int(ckpt["short_window"]),
    }


class MGPLongPolicy:
    def __init__(self, models, mode, exec_steps, refine_steps, mask_ratio, temperature, seed, device,
                 plan_iterations=2):
        self.plan_iterations = plan_iterations
        self.tok = models["long_tokenizer"]
        self.mgt = models["long_mgt"]
        self.apt = self.tok.cfg.actions_per_token
        self.mode = mode
        self.exec_steps = exec_steps
        self.refine_steps = refine_steps
        self.mask_ratio = mask_ratio
        self.temperature = temperature
        self.seed = seed
        self.device = device

    def reset(self, n, experiment):
        self.n = n
        self.t = 0
        self.tokens = None
        self.plan = None
        self.next_replan = np.full(n, self.exec_steps, dtype=np.int64)
        self.due = np.zeros(n, dtype=bool)
        self.gen = torch.Generator().manual_seed(self.seed)
        self.refinements = 0

    def _cond(self, points, robot):
        pts = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).to(self.device)
        rob = torch.from_numpy(np.ascontiguousarray(robot, dtype=np.float32)).to(self.device)
        return self.mgt.encode_condition(pts, rob)

    def _decode(self, tokens):
        return self.tok.decode(tokens).float().cpu().numpy()

    @torch.no_grad()
    def act(self, points, robot, valid):
        t = self.t
        if t == 0:
            cond = self._cond(points, robot)
            self.tokens = initial_plan(self.mgt, cond, self.temperature, self.gen, iterations=self.plan_iterations)
            self.plan = self._decode(self.tokens)
        elif self.mode != "full_seq":
            self.due |= t >= self.next_replan
            if t % self.apt == 0:
                todo = self.due & valid
                rows = np.nonzero(todo)[0]
                n_exec = t // self.apt
                if rows.size and n_exec < self.tokens.shape[1]:
                    idx = torch.from_numpy(rows).to(self.device)
                    cond = self._cond(points[rows], robot[rows])
                    tok = self.tokens[idx]
                    if self.mode == "long":
                        tok = atr_refine(self.mgt, cond, tok, n_exec, self.refine_steps, self.mask_ratio,
                                         self.temperature, self.gen)
                    else:  # wo_sm
                        tok = regenerate_remaining(self.mgt, cond, tok, n_exec, self.temperature, self.gen,
                                                   iterations=self.plan_iterations)
                    self.tokens[idx] = tok
                    self.plan[rows] = self._decode(tok)
                    self.refinements += rows.size
                if rows.size:
                    self.due[rows] = False
                    self.next_replan[rows] = t + self.exec_steps
        action = self.plan[:, min(t, self.plan.shape[1] - 1)]
        self.t += 1
        return action


class MGPShortPolicy:
    def __init__(self, models, exec_steps, temperature, seed, device):
        self.tok = models["short_tokenizer"]
        self.mgt = models["short_mgt"]
        self.window = models["short_window"]
        self.exec_steps = exec_steps
        self.temperature = temperature
        self.seed = seed
        self.device = device

    def reset(self, n, experiment):
        self.n = n
        self.chunk = np.zeros((n, self.window, 3), dtype=np.float32)
        self.pos = np.full(n, self.exec_steps, dtype=np.int64)  # force a plan at t = 0
        self.last = np.zeros((n, 3), dtype=np.float32)
        self.gen = torch.Generator().manual_seed(self.seed)

    @torch.no_grad()
    def act(self, points, robot, valid):
        need = self.pos >= self.exec_steps
        rows = np.nonzero(need & valid)[0]
        if rows.size:
            pts = torch.from_numpy(np.ascontiguousarray(points[rows], dtype=np.float32)).to(self.device)
            rob = torch.from_numpy(np.ascontiguousarray(robot[rows], dtype=np.float32)).to(self.device)
            cond = self.mgt.encode_condition(pts, rob)
            tokens = initial_plan(self.mgt, cond, self.temperature, self.gen)
            self.chunk[rows] = self.tok.decode(tokens).float().cpu().numpy()
            self.pos[rows] = 0
        hold = need & ~valid
        action = self.chunk[np.arange(self.n), np.minimum(self.pos, self.window - 1)].copy()
        action[hold] = self.last[hold]
        action[hold, 2] = 0.0
        self.pos[~hold] += 1
        self.last = action
        return action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=["long", "wo_sm", "full_seq", "short"], default="long")
    p.add_argument("--exec-steps", type=int, default=12, help="MGP-Long execution horizon (paper: 12)")
    p.add_argument("--refine-steps", type=int, default=2, help="ATR refinement passes (paper: r = 2)")
    p.add_argument("--mask-ratio", type=float, default=0.7, help="share of unexecuted tokens re-masked (paper: 0.7)")
    p.add_argument("--short-exec-steps", type=int, default=8)
    p.add_argument("--plan-iterations", type=int, default=2, help="masked-decoding passes for a full plan")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    open_channel()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    torch.manual_seed(args.seed)
    models = load_models(args.checkpoint, device)
    if args.mode == "short":
        policy = MGPShortPolicy(models, args.short_exec_steps, args.temperature, args.seed, device)
    else:
        policy = MGPLongPolicy(models, args.mode, args.exec_steps, args.refine_steps, args.mask_ratio,
                               args.temperature, args.seed, device, plan_iterations=args.plan_iterations)
    print(f"policy_server ready: mode={args.mode} device={device}", file=sys.stderr, flush=True)
    serve(policy)


if __name__ == "__main__":
    main()
