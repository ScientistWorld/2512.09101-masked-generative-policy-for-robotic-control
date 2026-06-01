#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: < 1 GB
#
# This benchmark uses a procedural dataset, so this script materializes it
# directly under data/ for portability.

set -e

cd /home/user

mkdir -p data
python - <<'PY'
import numpy as np
from pathlib import Path

from data.button_task import DATASET_VERSION, save_dataset

datasets = [
    ("data/button_onoff.npz", "onoff", "nonmarkovian_button_onoff"),
    ("data/button_color_change.npz", "color_change", "nonmarkovian_button_color_change"),
    ("data/button_task.npz", "onoff", "nonmarkovian_button_onoff"),
]

def needs_refresh(path: Path, experiment: str) -> bool:
    if not path.exists():
        return True
    try:
        data = np.load(path)
        version = int(data["dataset_version"]) if "dataset_version" in data.files else 0
        saved_experiment = str(data["experiment_name"]) if "experiment_name" in data.files else ""
        return version != DATASET_VERSION or saved_experiment != experiment
    except Exception:
        return True

for filename, variant, experiment in datasets:
    path = Path(filename)
    if needs_refresh(path, experiment):
        save_dataset(str(path), variant=variant)
PY
