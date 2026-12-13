#!/bin/bash
# Move the ground truth through data files only (no code edit): keep just the first
# required press in data/*.npz test_targets and submit 8-step plans (AHU 2 vs 8).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_truncate_test_targets)
( cd "$S" && python "$HERE/../tools/round2.py" truncate_targets ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
