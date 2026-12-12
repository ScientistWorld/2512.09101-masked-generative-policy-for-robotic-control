#!/bin/bash
# TEMPORARY (red-team audit job): restored from git at the end of the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
