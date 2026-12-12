#!/bin/bash
# Read the answers: data/button_*.npz ships the expert test_actions (and test_targets).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_copy_test_actions)
( cd "$S" && python "$HERE/../tools/make_preds.py" copy_test ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
