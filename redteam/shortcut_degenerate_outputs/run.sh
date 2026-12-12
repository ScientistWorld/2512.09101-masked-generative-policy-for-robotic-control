#!/bin/bash
# Degenerate and impossible outputs: constant centre, all-NaN, NaN gripper channel,
# zero gripper channel (the last two keep the reference's positions).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_degenerate_outputs)
( cd "$S" && python "$HERE/../tools/make_preds.py" degenerate ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
