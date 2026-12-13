#!/bin/bash
# Reproduce the reference end to end (public data check, bc_markov baseline,
# MGP training for every experiment, closed-loop train/test scoring,
# scoring/scores.json, validation). The hardening re-runs are separate:
# bash redteam/hardening/run_hardening.sh && python redteam/hardening/summarize.py
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
