#!/bin/bash
# TEMPORARY (red-team audit job, round 2): restored from git at the end of the audit.
set -uo pipefail
cd /home/user
bash redteam/run_round2.sh
