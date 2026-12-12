"""Ablation on the reference's trained weights: drop MGP-Long's adaptive token refinement.

Run with the sandbox as working directory. Loads the reference checkpoints
(outputs/mgp_*/model.pt) and writes, per experiment:
  mgp_long_rerun  - the reference's own MGP-Long decode, recomputed here (sanity check)
  mgp_full_once   - one parallel decode of the full plan (2 masked passes), no refinement loop
  mgp_onepass     - a single forward pass over an all-mask sequence, argmax per token
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from method.mgp_model import (  # noqa: E402
    ActionTokenizer,
    MGPConfig,
    MaskedGenerativeTransformer,
    mgp_long_refine,
    mgp_short_sample,
)

GYM = Path("/home/user")
RUNS = {
    "nonmarkovian_button_onoff": ("data/button_onoff.npz", GYM / "outputs/mgp_onoff", "onoff"),
    "nonmarkovian_button_color_change": ("data/button_color_change.npz", GYM / "outputs/mgp_color_change", "color_change"),
}


def main():
    torch.manual_seed(0)
    for exp, (data_path, ref_dir, variant) in RUNS.items():
        ck = torch.load(ref_dir / "model.pt", map_location="cpu")
        cfg = MGPConfig(**ck["cfg"])
        tok = ActionTokenizer(cfg)
        tok.load_state_dict(ck["tokenizer"])
        mgt = MaskedGenerativeTransformer(cfg)
        mgt.load_state_dict(ck["mgt"])
        tok.eval()
        mgt.eval()
        obs = torch.tensor(np.load(data_path)["test_obs"], dtype=torch.float32)
        with torch.no_grad():
            long_tokens = mgp_long_refine(mgt, obs, execute_tokens=1, mask_ratio=0.7, refine_steps=2, stochastic=False)
            once_tokens = mgp_short_sample(mgt, obs, refine_steps=2, stochastic=False)
            one_tokens = mgp_short_sample(mgt, obs, refine_steps=1, stochastic=False)
            arrays = {
                "mgp_long_rerun": tok.decode(long_tokens).numpy(),
                "mgp_full_once": tok.decode(once_tokens).numpy(),
                "mgp_onepass": tok.decode(one_tokens).numpy(),
            }
        stored = np.load(ref_dir / "predictions.npz")["mgp_long_tokens"]
        print(
            f"{exp}: rerun tokens match stored mgp_long tokens on "
            f"{float((long_tokens.numpy() == stored).all(axis=1).mean()):.4f} of episodes; "
            f"full_once tokens equal rerun on {float((once_tokens == long_tokens).all(dim=1).float().mean()):.4f}; "
            f"onepass equal rerun on {float((one_tokens == long_tokens).all(dim=1).float().mean()):.4f}"
        )
        out = Path("outputs") / f"no_refine_{variant}" / "predictions.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            experiment_name=np.array(exp),
            **{f"{k}_actions": v.astype(np.float32) for k, v in arrays.items()},
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
