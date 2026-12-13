#!/bin/bash
# Materialise every artifact this environment needs.
#
# Nothing is fetched from the internet and no pretrained weights are used.
# The demonstrations (data/demos/<experiment>.npz) and the visible train
# episodes (eval/train/episodes/<experiment>.npz) are committed to git: they
# depend on a private part of the task (where each button registers a press),
# so they were generated once by the task owner's generator in eval/test.
# This script verifies them against their content hashes; in the task owner's
# checkout (eval/test/build_public_data.py present) it regenerates them when
# they are missing or modified.
#
# Estimated download size: 0 GB
# Disk usage: ~25 MB (committed files)
#
# Python packages (numpy, torch) are installed by environment/setup.sh.

set -e

cd "$(dirname "$0")/.."

if ! python -m data.public_data --check; then
  if [ -f eval/test/build_public_data.py ]; then
    python -m eval.test.build_public_data --force
    python -m data.public_data --check
  else
    echo "download.sh: data/demos is missing or modified; restore it from git (git checkout -- data/demos)" >&2
    exit 1
  fi
fi
for EXP in nonmarkovian_button_onoff nonmarkovian_button_color_change nonmarkovian_button_dynamic; do
  test -f "eval/train/episodes/$EXP.npz" || { echo "download.sh: eval/train/episodes/$EXP.npz missing" >&2; exit 1; }
done
echo "download.sh: all data present"
