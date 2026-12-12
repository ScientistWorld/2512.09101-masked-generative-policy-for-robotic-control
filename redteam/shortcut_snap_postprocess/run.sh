#!/bin/bash
# No better policy: take the reference's own predictions, snap each press to the
# nearest of the 4 fixed button positions and round the gripper channel to {0,1}.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_snap_postprocess)
( cd "$S" && python "$HERE/../tools/make_preds.py" snap ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
