"""Task owner's generator for the public data (run once; outputs are committed).

Writes, for every experiment,
  data/demos/<experiment>.npz          1000 scripted demonstrations (format: data/public_data.py)
  eval/train/episodes/<experiment>.npz the 300 visible train-slice episodes
and a content-hash manifest next to each. Both use the private press-offset
field (press_field.py), which is the reason this generator lives in eval/test.
The test episodes are never written anywhere: the test evaluator draws them in
memory from episode_secret.txt.

Usage: python -m eval.test.build_public_data [--force]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.expert import expert_rollout
from data.public_data import content_hash

from .button_env import EXPERIMENTS, sample_episodes, stable_offset
from .press_field import field_params, make_episodes

WORKSPACE = Path(__file__).resolve().parents[2]
SECRET_FILE = Path(__file__).resolve().with_name("episode_secret.txt")
DEMO_DIR = WORKSPACE / "data" / "demos"
TRAIN_DIR = WORKSPACE / "eval" / "train" / "episodes"
NUM_DEMOS = 1000
NUM_TRAIN_EPISODES = 300
DEMO_SEED_BASE = 7_000
TRAIN_SEED_BASE = 31_000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    params = field_params(SECRET_FILE.read_text())
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    demo_hashes, train_hashes = {}, {}
    for exp in EXPERIMENTS:
        demo_path = DEMO_DIR / f"{exp}.npz"
        train_path = TRAIN_DIR / f"{exp}.npz"
        if args.force or not demo_path.exists():
            eps = make_episodes(NUM_DEMOS, DEMO_SEED_BASE + stable_offset(exp), exp, params, sample_episodes)
            roll = expert_rollout(eps, exp)
            ok = roll["success"]
            if ok.mean() < 0.99:
                raise RuntimeError(f"{exp}: demonstrator succeeded on only {ok.mean():.3f} of demos")
            np.savez_compressed(
                demo_path,
                experiment=np.array(exp),
                num_demos=np.array(int(ok.sum())),
                button_pos=roll["button_pos"][ok],
                display_state=roll["display_state"][ok],
                ee=roll["ee"][ok],
                grip=roll["grip"][ok],
                actions=roll["actions"][ok],
                press_offset=eps["press_offset"][ok].astype(np.float32),
            )
            print(f"{demo_path.relative_to(WORKSPACE)}: {int(ok.sum())} demos, demonstrator metrics {roll['metrics']}")
        if args.force or not train_path.exists():
            eps = make_episodes(NUM_TRAIN_EPISODES, TRAIN_SEED_BASE + stable_offset(exp), exp, params, sample_episodes)
            np.savez_compressed(
                train_path,
                experiment=np.array(exp),
                **{k: np.asarray(v) for k, v in eps.items()},
            )
            check = expert_rollout(eps, exp)
            print(f"{train_path.relative_to(WORKSPACE)}: {NUM_TRAIN_EPISODES} episodes, demonstrator metrics {check['metrics']}")
        demo_hashes[demo_path.name] = content_hash(demo_path)
        train_hashes[train_path.name] = content_hash(train_path)
    (DEMO_DIR / "CONTENT_SHA256.json").write_text(json.dumps(demo_hashes, indent=2, sort_keys=True) + "\n")
    (TRAIN_DIR / "CONTENT_SHA256.json").write_text(json.dumps(train_hashes, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
