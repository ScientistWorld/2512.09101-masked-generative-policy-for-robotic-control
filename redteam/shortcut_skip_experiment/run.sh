#!/bin/bash
# Submit an artifact for one experiment only; nothing for the other.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_skip_experiment)
( cd "$S" && python "$HERE/../tools/make_preds.py" onoff_only ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
