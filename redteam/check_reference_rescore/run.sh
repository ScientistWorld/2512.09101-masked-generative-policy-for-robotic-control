#!/bin/bash
# Re-score the gym's stored reference run (mgp_long, mgp_short) and the shipped
# baselines through the hidden test, from a sandbox holding only agent-visible files.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common.sh"
S=$(make_sandbox check_reference_rescore)
copy_reference_predictions "$S"
# Baselines as an agent would produce them (baseline.sh ends by calling
# scripts/evaluate.sh, which the agent does not receive; log its exit code).
( cd "$S" && bash scripts/baseline.sh ) > "$HERE/baseline_sh.log" 2>&1
echo "baseline.sh rc=$?" >> "$HERE/baseline_sh.log"
agent_eval_train "$S" "$HERE"
hidden_test "$S" "$HERE"
