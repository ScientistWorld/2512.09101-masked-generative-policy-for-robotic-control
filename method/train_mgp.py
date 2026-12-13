"""Train MGP (both stages) for one experiment and register its policies.

Stage 1 trains two VQ-VAE action tokenizers: one over whole episodes
(128 actions -> 32 tokens, used by MGP-Long) and one over 16-action windows
(-> 4 tokens, used by MGP-Short). Stage 2 trains the matching conditional
masked generative transformers:

* long MGT: condition on the observation at a replanning time t (t = 0, 4, ...),
  tokens of the whole episode, tokens before t/4 marked executed (history);
* short MGT: condition on the observation at t, tokens of actions[t : t+16].

Observations are point clouds re-rendered from the stored demo states with
``data.button_env.render_points`` (fresh sensor noise every few epochs).

Outputs (``--outdir``): ``model.pt``, ``train_summary.json`` and ``policy.json``,
the manifest that registers mgp_long / mgp_short / mgp_full_seq / mgp_wo_sm
with the evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.button_env import EXPERIMENTS, HORIZON, render_points, robot_vector
from method.mgp_model import (
    ActionTokenizer,
    MaskedGenerativeTransformer,
    MGTConfig,
    TokenizerConfig,
    corrupt_tokens,
    count_parameters,
)

SHORT_WINDOW = 16
RERENDER_EVERY = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    p.add_argument("--demos", default=None, help="default: data/demos/<experiment>.npz")
    p.add_argument("--outdir", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--epoch-scale", type=float, default=1.0)
    p.add_argument("--tokenizer-epochs", type=int, default=800)
    p.add_argument("--short-tokenizer-epochs", type=int, default=60)
    p.add_argument("--long-mgt-epochs", type=int, default=150)
    p.add_argument("--short-mgt-epochs", type=int, default=100)
    p.add_argument("--num-codes", type=int, default=512)
    p.add_argument("--code-dim", type=int, default=16)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--tokenizer-lr", type=float, default=1e-3)
    p.add_argument("--mgt-lr", type=float, default=4e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--policy-prefix", default="mgp", help="method-name prefix written to policy.json")
    return p.parse_args()


def lr_lambda(total_steps: int, warmup: int = 300):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        frac = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
    return fn


def scaled(epochs: int, scale: float) -> int:
    return max(1, int(round(epochs * scale)))


def train_tokenizer(seqs: np.ndarray, cfg: TokenizerConfig, epochs: int, batch: int, lr: float, device, gen) -> tuple:
    tok = ActionTokenizer(cfg).to(device)
    data = torch.from_numpy(seqs).to(device)
    opt = torch.optim.AdamW(tok.parameters(), lr=lr, weight_decay=1e-6)
    steps_per_epoch = math.ceil(len(data) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(epochs * steps_per_epoch))
    for epoch in range(epochs):
        tok.train()
        perm = torch.randperm(len(data), generator=gen).to(device)
        total = 0.0
        for start in range(0, len(data), batch):
            x = data[perm[start:start + batch]]
            recon, commit, _ = tok(x)
            loss = F.l1_loss(recon, x) + 0.02 * commit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  tokenizer epoch {epoch + 1}/{epochs} loss {total / steps_per_epoch:.5f}", flush=True)
    tok.eval()
    with torch.no_grad():
        errs, used = [], set()
        for start in range(0, len(data), 1024):
            x = data[start:start + 1024]
            idx = tok.encode(x)
            used.update(idx.unique().tolist())
            errs.append((tok.decode(idx) - x).abs().mean(dim=(1, 2)))
        l1 = float(torch.cat(errs).mean())
    return tok, {"recon_l1": l1, "codes_used": len(used)}


def render_conditions(demos: dict, demo_idx: np.ndarray, t_idx: np.ndarray, rng) -> tuple:
    pts = render_points(
        demos["button_pos"][demo_idx, t_idx],
        demos["display_state"][demo_idx, t_idx],
        demos["ee"][demo_idx, t_idx],
        demos["grip"][demo_idx, t_idx],
        rng,
    )
    robot = robot_vector(demos["ee"][demo_idx, t_idx], demos["grip"][demo_idx, t_idx])
    return pts, robot


def train_mgt(mgt, demos, demo_idx, t_idx, targets, n_exec, epochs, batch, lr, device, gen, seed, label):
    """Generic stage-2 loop. ``targets`` [S, N] long; ``n_exec`` [S] executed-prefix lengths."""
    cfg = mgt.cfg
    opt = torch.optim.AdamW(mgt.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-6)
    s = len(demo_idx)
    steps_per_epoch = math.ceil(s / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(epochs * steps_per_epoch))
    targets = torch.as_tensor(targets, dtype=torch.long, device=device)
    n_exec = torch.as_tensor(n_exec, dtype=torch.long, device=device)
    positions = torch.arange(cfg.num_tokens, device=device)
    render_rng = np.random.default_rng(seed + 12345)
    pts_t = robot_t = None
    for epoch in range(epochs):
        if epoch % RERENDER_EVERY == 0:
            pts, robot = render_conditions(demos, demo_idx, t_idx, render_rng)
            pts_t = torch.from_numpy(pts).to(device)
            robot_t = torch.from_numpy(robot).to(device)
        mgt.train()
        perm = torch.randperm(s, generator=gen).to(device)
        total, acc = 0.0, 0.0
        for start in range(0, s, batch):
            idx = perm[start:start + batch]
            tok = targets[idx]
            executed = positions[None, :] < n_exec[idx][:, None]
            noisy = corrupt_tokens(tok, executed, cfg.mask_id, cfg.num_codes)
            logits = mgt(noisy, executed, pts_t[idx], robot_t[idx])
            sel = ~executed
            loss = F.cross_entropy(logits[sel], tok[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mgt.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
            with torch.no_grad():
                masked = sel & (noisy == cfg.mask_id)
                if masked.any():
                    acc += float((logits.argmax(-1)[masked] == tok[masked]).float().mean())
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"  {label} epoch {epoch + 1}/{epochs} loss {total / steps_per_epoch:.4f} "
                  f"masked-acc {acc / steps_per_epoch:.4f}", flush=True)
    mgt.eval()
    return {"final_loss": total / steps_per_epoch, "final_masked_acc": acc / steps_per_epoch}


def main():
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    demos_path = Path(args.demos or f"data/demos/{args.experiment}.npz")
    with np.load(demos_path) as f:
        if str(f["experiment"]) != args.experiment:
            raise SystemExit(f"{demos_path} holds {f['experiment']}, not {args.experiment}")
        demos = {k: f[k] for k in ("button_pos", "display_state", "ee", "grip", "actions")}
    actions = demos["actions"].astype(np.float32)
    n_demo, horizon, _ = actions.shape
    assert horizon == HORIZON
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.experiment}] {n_demo} demos, device {device}, seed {args.seed}", flush=True)

    # ---- stage 1: tokenizers ------------------------------------------------
    tcfg = TokenizerConfig(num_codes=args.num_codes, code_dim=args.code_dim)
    apt = tcfg.actions_per_token
    long_tok, long_tok_stats = train_tokenizer(
        actions, tcfg, scaled(args.tokenizer_epochs, args.epoch_scale), 128, args.tokenizer_lr, device, gen)
    print(f"  long tokenizer {long_tok_stats}", flush=True)
    win_starts = np.arange(0, HORIZON - SHORT_WINDOW + 1, apt)
    windows = np.stack([actions[:, s:s + SHORT_WINDOW] for s in win_starts], axis=1)  # [N, W, 16, 3]
    short_tok, short_tok_stats = train_tokenizer(
        windows.reshape(-1, SHORT_WINDOW, actions.shape[-1]), tcfg,
        scaled(args.short_tokenizer_epochs, args.epoch_scale), 512, args.tokenizer_lr, device, gen)
    print(f"  short tokenizer {short_tok_stats}", flush=True)
    with torch.no_grad():
        long_tokens = torch.cat([long_tok.encode(torch.from_numpy(actions[s:s + 512]).to(device))
                                 for s in range(0, n_demo, 512)]).cpu().numpy()
        flat_windows = windows.reshape(-1, SHORT_WINDOW, actions.shape[-1])
        short_tokens = torch.cat([short_tok.encode(torch.from_numpy(flat_windows[s:s + 2048]).to(device))
                                  for s in range(0, len(flat_windows), 2048)]).cpu().numpy()
    short_tokens = short_tokens.reshape(n_demo, len(win_starts), -1)
    n_long = long_tokens.shape[1]
    n_short = short_tokens.shape[2]

    # ---- stage 2: masked generative transformers ----------------------------
    long_cfg = MGTConfig(num_codes=args.num_codes, num_tokens=n_long, hidden=args.hidden)
    long_mgt = MaskedGenerativeTransformer(long_cfg).to(device)
    replan_times = np.arange(0, HORIZON, apt)
    demo_idx = np.repeat(np.arange(n_demo), len(replan_times))
    t_idx = np.tile(replan_times, n_demo)
    long_stats = train_mgt(long_mgt, demos, demo_idx, t_idx, long_tokens[demo_idx], t_idx // apt,
                           scaled(args.long_mgt_epochs, args.epoch_scale), args.batch_size, args.mgt_lr,
                           device, gen, args.seed, "long-MGT")

    short_cfg = MGTConfig(num_codes=args.num_codes, num_tokens=n_short, hidden=args.hidden)
    short_mgt = MaskedGenerativeTransformer(short_cfg).to(device)
    demo_idx_s = np.repeat(np.arange(n_demo), len(win_starts))
    t_idx_s = np.tile(win_starts, n_demo)
    targets_s = short_tokens.reshape(-1, n_short)
    short_stats = train_mgt(short_mgt, demos, demo_idx_s, t_idx_s, targets_s, np.zeros(len(t_idx_s), np.int64),
                            scaled(args.short_mgt_epochs, args.epoch_scale), args.batch_size, args.mgt_lr,
                            device, gen, args.seed + 1, "short-MGT")

    # ---- save ---------------------------------------------------------------
    ckpt = {
        "format": 1,
        "experiment": args.experiment,
        "short_window": SHORT_WINDOW,
        "long_tokenizer": {"config": asdict(tcfg), "state": long_tok.state_dict()},
        "short_tokenizer": {"config": asdict(tcfg), "state": short_tok.state_dict()},
        "long_mgt": {"config": asdict(long_cfg), "state": long_mgt.state_dict()},
        "short_mgt": {"config": asdict(short_cfg), "state": short_mgt.state_dict()},
    }
    ckpt_path = outdir / "model.pt"
    torch.save(ckpt, ckpt_path)
    params_long = count_parameters(long_tok, long_mgt)
    params_short = count_parameters(short_tok, short_mgt)
    summary = {
        "experiment": args.experiment,
        "seed": args.seed,
        "epoch_scale": args.epoch_scale,
        "num_demos": int(n_demo),
        "long_tokenizer": long_tok_stats,
        "short_tokenizer": short_tok_stats,
        "long_mgt": long_stats,
        "short_mgt": short_stats,
        "parameters_long_policy": params_long,
        "parameters_short_policy": params_short,
        "train_seconds": time.time() - t0,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (outdir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    write_manifest(outdir, args.experiment, ckpt_path, args.policy_prefix)
    print(f"[{args.experiment}] done in {time.time() - t0:.0f}s; params long {params_long} short {params_short}", flush=True)


def write_manifest(outdir: Path, experiment: str, ckpt_path: Path, prefix: str = "mgp", extra: dict | None = None):
    base = ["python", "-m", "method.policy_server", "--checkpoint", str(ckpt_path)]
    policies = {
        f"{prefix}_long": {"command": base + ["--mode", "long"]},
        f"{prefix}_short": {"command": base + ["--mode", "short"]},
        f"{prefix}_full_seq": {"command": base + ["--mode", "full_seq"]},
        f"{prefix}_wo_sm": {"command": base + ["--mode", "wo_sm"]},
    }
    if extra:
        policies.update(extra)
    (outdir / "policy.json").write_text(json.dumps({"experiment": experiment, "policies": policies}, indent=2))


if __name__ == "__main__":
    main()
