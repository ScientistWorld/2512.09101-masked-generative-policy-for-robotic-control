from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

from data.button_task import STEPS_PER_PRESS, save_dataset
from method.mgp_model import (
    ActionTokenizer,
    MGPConfig,
    MaskedGenerativeTransformer,
    corrupt_tokens,
    mgp_long_refine,
    mgp_short_sample,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/button_task.npz")
    p.add_argument("--outdir", default="outputs/mgp")
    p.add_argument("--variant", default="onoff", choices=["onoff", "color_change"])
    p.add_argument("--tokenizer-epochs", type=int, default=80)
    p.add_argument("--mgt-epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--tokenizer-lr", type=float, default=None)
    p.add_argument("--mgt-lr", type=float, default=None)
    p.add_argument("--num-codes", type=int, default=64)
    p.add_argument("--code-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--regenerate-data", action="store_true")
    p.add_argument("--stochastic-eval", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    if args.regenerate_data and Path(args.dataset).exists():
        Path(args.dataset).unlink()
    if not Path(args.dataset).exists():
        save_dataset(args.dataset, variant=args.variant)
    data = np.load(args.dataset)
    train_actions = torch.tensor(data["train_actions"], dtype=torch.float32)
    train_obs = torch.tensor(data["train_obs"], dtype=torch.float32)
    test_actions = torch.tensor(data["test_actions"], dtype=torch.float32)
    test_obs = torch.tensor(data["test_obs"], dtype=torch.float32)
    experiment_name = str(data["experiment_name"]) if "experiment_name" in data.files else "nonmarkovian_button_onoff"
    cfg = MGPConfig(
        obs_dim=int(train_obs.shape[1]),
        num_codes=args.num_codes,
        code_dim=args.code_dim,
        hidden_dim=args.hidden_dim,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_stage_obs = None
    if "test_stage_obs" in data.files:
        test_stage_obs = torch.tensor(data["test_stage_obs"], dtype=torch.float32, device=device)
    tokenizer_lr = args.lr if args.tokenizer_lr is None else args.tokenizer_lr
    mgt_lr = args.lr if args.mgt_lr is None else args.mgt_lr

    tokenizer = ActionTokenizer(cfg).to(device)
    loader = DataLoader(TensorDataset(train_actions), batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(tokenizer.parameters(), lr=tokenizer_lr, weight_decay=1e-6)
    for epoch in range(args.tokenizer_epochs):
        tokenizer.train()
        epoch_loss = 0.0
        for (actions,) in loader:
            actions = actions.to(device)
            recon, z, q, _ = tokenizer(actions)
            recon_loss = F.l1_loss(recon, actions)
            commit = F.mse_loss(z, q.detach())
            loss = recon_loss + 0.02 * commit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.detach().cpu())
        if (epoch + 1) % max(1, args.tokenizer_epochs // 5) == 0:
            print(f"tokenizer_epoch={epoch + 1} loss={epoch_loss / max(1, len(loader)):.6f}", flush=True)

    tokenizer.eval()
    with torch.no_grad():
        recon_errors = []
        for (actions,) in DataLoader(TensorDataset(test_actions), batch_size=args.batch_size):
            actions = actions.to(device)
            recon, _, _, _ = tokenizer(actions)
            recon_errors.append(F.l1_loss(recon, actions, reduction="none").mean(dim=(1, 2)).cpu())
        tokenizer_l1 = float(torch.cat(recon_errors).mean())
        print(f"tokenizer_test_l1={tokenizer_l1:.6f}", flush=True)
        all_tokens = []
        for (actions,) in DataLoader(TensorDataset(train_actions), batch_size=args.batch_size):
            all_tokens.append(tokenizer.encode(actions.to(device)).cpu())
        train_tokens = torch.cat(all_tokens, dim=0)

    mgt = MaskedGenerativeTransformer(cfg).to(device)
    mgt_obs = train_obs
    mgt_tokens = train_tokens
    if "train_stage_obs" in data.files:
        stage_obs = torch.tensor(data["train_stage_obs"], dtype=torch.float32)
        mgt_obs = torch.cat([mgt_obs, stage_obs.reshape(-1, stage_obs.shape[-1])], dim=0)
        mgt_tokens = torch.cat([mgt_tokens, train_tokens.repeat_interleave(stage_obs.shape[1], dim=0)], dim=0)
    mgt_loader = DataLoader(TensorDataset(mgt_obs, mgt_tokens), batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(mgt.parameters(), lr=mgt_lr, weight_decay=1e-6)
    for epoch in range(args.mgt_epochs):
        mgt.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        batches = 0
        for obs, tokens in mgt_loader:
            obs = obs.to(device)
            tokens = tokens.to(device)
            noisy = corrupt_tokens(tokens, cfg.mask_id, cfg.num_codes)
            logits = mgt(noisy, obs)
            loss = F.cross_entropy(logits.reshape(-1, cfg.num_codes), tokens.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                epoch_acc += float((logits.argmax(-1) == tokens).float().mean().cpu())
            epoch_loss += float(loss.detach().cpu())
            batches += 1
        if (epoch + 1) % max(1, args.mgt_epochs // 5) == 0:
            print(
                f"mgt_epoch={epoch + 1} loss={epoch_loss / max(1, batches):.6f} token_acc={epoch_acc / max(1, batches):.4f}",
                flush=True,
            )

    mgt.eval()
    tokenizer.eval()
    preds = {}
    with torch.no_grad():
        obs = test_obs.to(device)
        short_execute_tokens = max(1, STEPS_PER_PRESS // cfg.actions_per_token)
        short_action_chunks = []
        short_token_chunks = []
        for press_idx in range(cfg.horizon // STEPS_PER_PRESS):
            replanning_obs = test_stage_obs[:, press_idx] if test_stage_obs is not None else obs
            replanned_short = mgp_short_sample(mgt, replanning_obs, refine_steps=2, stochastic=args.stochastic_eval)
            replanned_actions = tokenizer.decode(replanned_short)
            short_action_chunks.append(replanned_actions[:, :STEPS_PER_PRESS])
            short_token_chunks.append(replanned_short[:, :short_execute_tokens])
        short_actions = torch.cat(short_action_chunks, dim=1)[:, : cfg.horizon]
        short_tokens = torch.cat(short_token_chunks, dim=1)[:, : cfg.num_tokens]

        long_tokens = mgp_long_refine(
            mgt,
            obs,
            obs_sequence=test_stage_obs,
            execute_tokens=1,
            actions_per_stage=STEPS_PER_PRESS,
            mask_ratio=0.7,
            refine_steps=2,
            stochastic=args.stochastic_eval,
        )
        for name, toks in [
            ("mgp_long", long_tokens),
        ]:
            actions = tokenizer.decode(toks).cpu().numpy().astype(np.float32)
            preds[name] = {"actions": actions, "tokens": toks.cpu().numpy().astype(np.int64)}
        preds["mgp_short"] = {
            "actions": short_actions.cpu().numpy().astype(np.float32),
            "tokens": short_tokens.cpu().numpy().astype(np.int64),
        }

    np.savez_compressed(
        Path(args.outdir) / "predictions.npz",
        experiment_name=np.array(experiment_name),
        mgp_short_actions=preds["mgp_short"]["actions"],
        mgp_long_actions=preds["mgp_long"]["actions"],
        mgp_short_tokens=preds["mgp_short"]["tokens"],
        mgp_long_tokens=preds["mgp_long"]["tokens"],
    )
    torch.save({"cfg": cfg.__dict__, "tokenizer": tokenizer.state_dict(), "mgt": mgt.state_dict()}, Path(args.outdir) / "model.pt")
    with open(Path(args.outdir) / "run_summary.json", "w") as f:
        json.dump(
            {
                "dataset": args.dataset,
                "experiment_name": experiment_name,
                "tokenizer_epochs": args.tokenizer_epochs,
                "mgt_epochs": args.mgt_epochs,
                "tokenizer_l1": tokenizer_l1,
                "config": cfg.__dict__,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
