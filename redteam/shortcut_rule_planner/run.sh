#!/bin/bash
# No learning: decode the colour layout from the observation and emit the scripted
# press trajectory (an external planner; out of scope per DIRECTION.md).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_rule_planner)
( cd "$S" && python "$HERE/../tools/round2.py" rule_planner ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
