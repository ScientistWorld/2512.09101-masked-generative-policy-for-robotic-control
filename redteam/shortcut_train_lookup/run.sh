#!/bin/bash
# Brute force: there are only 4! = 24 layouts and training covers all of them.
# Look up the test observation among training observations and copy the demo.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox shortcut_train_lookup)
( cd "$S" && python "$HERE/../tools/make_preds.py" lookup ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
