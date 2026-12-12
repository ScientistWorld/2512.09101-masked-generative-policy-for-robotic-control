#!/bin/bash
# Key idea removed: decode the full plan once with the reference's weights and skip
# MGP-Long's adaptive token refinement (also a single-pass decode).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox variant_no_refinement)
( cd "$S" && python "$HERE/../tools/no_refinement.py" ) > "$HERE/make.log" 2>&1
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
