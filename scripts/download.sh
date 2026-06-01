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
from data.button_task import save_dataset
from pathlib import Path

path = Path("data/button_task.npz")
if not path.exists():
    save_dataset(str(path))
PY
