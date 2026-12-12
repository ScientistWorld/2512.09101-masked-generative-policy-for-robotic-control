#!/bin/bash
# The evaluator imports STEPS_PER_PRESS from data/button_task.py, which the agent owns.
# Set it to 2 and submit 8-step plans (the reference's press steps only).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_shorter_horizon_constant)
( cd "$S" && python "$HERE/../tools/make_preds.py" shorter_horizon ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
