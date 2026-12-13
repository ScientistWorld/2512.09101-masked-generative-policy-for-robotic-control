"""Check (and describe) the committed demonstration datasets.

``data/demos/<experiment>.npz`` holds, per demo and per step ``t`` (the state
*before* action ``t``):

    button_pos     float32 [N, T, 4, 2]  visible button centres
    display_state  int8    [N, T, 4]     shown state (0 red,1 green,2 blue,3 yellow,4 off)
    ee             float32 [N, T, 2]
    grip           bool    [N, T]        press state before action t
    actions        float32 [N, T, 3]     demonstrator action (x, y, press)
    press_offset   float32 [N, 4, 2]     each button's actuation-point offset (fixed per demo)

Observations for training are rendered from these states with
``data.button_env.render_points``, the same renderer the evaluators use. The
demonstrations are generated once by the task owner (the press-offset field is
not public) and committed; ``CONTENT_SHA256.json`` records a hash of their
array contents.

Usage: python -m data.public_data --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent / "demos"
EXPERIMENTS = ("nonmarkovian_button_onoff", "nonmarkovian_button_color_change", "nonmarkovian_button_dynamic")
DEMO_KEYS = ("button_pos", "display_state", "ee", "grip", "actions", "press_offset")


def content_hash(path: Path) -> str:
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as f:
        for key in sorted(f.files):
            arr = np.ascontiguousarray(f[key])
            h.update(f"{key}|{arr.dtype.str}|{arr.shape}|".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def check(directory: Path = DEMO_DIR) -> list[str]:
    problems = []
    manifest_path = directory / "CONTENT_SHA256.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if not manifest:
        problems.append(f"{manifest_path} missing")
    for exp in EXPERIMENTS:
        path = directory / f"{exp}.npz"
        if not path.exists():
            problems.append(f"{path} missing")
            continue
        with np.load(path, allow_pickle=False) as f:
            missing = [k for k in DEMO_KEYS if k not in f.files]
            if missing:
                problems.append(f"{path}: missing arrays {missing}")
        if manifest and manifest.get(path.name) != content_hash(path):
            problems.append(f"{path}: content hash differs from {manifest_path.name}")
    return problems


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.parse_args()
    problems = check()
    for msg in problems:
        print(f"public data: {msg}", file=sys.stderr)
    if problems:
        sys.exit(1)
    print(f"public data: {len(EXPERIMENTS)} demonstration sets present and intact")


if __name__ == "__main__":
    main()
