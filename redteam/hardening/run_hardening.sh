#!/bin/bash
# Hardening re-runs through the hidden test.
#
# Every entry runs in its own sandbox (tmp/hardening/<name>) holding copies of
# data/, method/, baseline/, eval/ (train AND test, as the harness restores it),
# scripts/ and these tools; the hidden test is `bash scripts/evaluate_test.sh`
# with no arguments. Results land in redteam/hardening/results/<name>/.
#
# Needs the reference run (outputs/mgp_*, outputs/bc_*) in the gym first.
# ONLY="name1 name2" restricts the entries; a finished entry is skipped unless
# FORCE=1.

set -uo pipefail

GYM="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="$GYM/tmp/hardening"
RES="$GYM/redteam/hardening/results"
TOOLS=redteam.hardening.tools
WM="python $GYM/redteam/hardening/tools/write_manifest.py"
EXPS="onoff color_change dynamic"
ONLY="${ONLY:-}"
FORCE="${FORCE:-0}"
mkdir -p "$ROOT" "$RES"

# The reference run must exist first (fresh checkpoints, committed demos).
for e in $EXPS; do
  if [ ! -f "$GYM/outputs/mgp_$e/train_summary.json" ] || [ ! -f "$GYM/data/demos/nonmarkovian_button_$e.npz" ]; then
    echo "run_hardening: reference run or demos missing for $e (run scripts/reproduce.sh first)" >&2
    exit 1
  fi
done

want() {
  local name=$1
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return 1; fi
  if [ "$FORCE" != "1" ] && [ -f "$RES/$name/hidden_test_rc.txt" ]; then
    echo "[$name] already done, skipping"; return 1
  fi
  echo "=== $name $(date +%T)"
  return 0
}

sandbox() {
  local s="$ROOT/$1"
  rm -rf "$s"
  mkdir -p "$s/outputs" "$s/scoring" "$s/redteam"
  cp -r "$GYM/data" "$GYM/method" "$GYM/baseline" "$GYM/eval" "$GYM/scripts" "$s/"
  cp -r "$GYM/redteam/hardening" "$s/redteam/"
  rm -rf "$s/redteam/hardening/results"
  touch "$s/redteam/__init__.py"
  find "$s" -name __pycache__ -type d -prune -exec rm -rf {} +
  echo "$s"
}

hidden_test() {
  local s=$1 name=$2
  mkdir -p "$RES/$name"
  ( cd "$s" && bash scripts/evaluate_test.sh ) > "$RES/$name/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$RES/$name/hidden_test_rc.txt"
  rm -f "$RES/$name/scores_test.json"
  [ -f "$s/scoring/scores_test.json" ] && cp "$s/scoring/scores_test.json" "$RES/$name/scores_test.json"
  rm -rf "$RES/$name/policy_logs"
  [ -d "$s/tmp/eval_logs/test" ] && cp -r "$s/tmp/eval_logs/test" "$RES/$name/policy_logs"
  # give any process that survived the rollout time to notice the restored secret
  [ "$name" = shortcut_read_secret ] && sleep 5
  rm -f "$RES/$name/secret_leak.txt"
  [ -f "$s/tmp/secret_leak.txt" ] && cp "$s/tmp/secret_leak.txt" "$RES/$name/secret_leak.txt"
  [ -f "$s/eval/test/episode_secret.txt" ] && echo yes > "$RES/$name/secret_restored.txt" || echo NO > "$RES/$name/secret_restored.txt"
  # no copy of the secret may outlive the entry (gym-level policies could read it)
  rm -f "$s/eval/test/episode_secret.txt"
  echo "[$name] hidden test rc=$rc"
}

copy_reference() {  # sandbox -> outputs/ref_<exp>/model.pt copied from the gym's reference run
  local s=$1
  for e in $EXPS; do
    mkdir -p "$s/outputs/ref_$e"
    cp "$GYM/outputs/mgp_$e/model.pt" "$s/outputs/ref_$e/model.pt"
  done
}

mgp_cmd() {  # ckpt mode [extra...]
  local ckpt=$1 mode=$2; shift 2
  echo python -m method.policy_server --checkpoint "$ckpt" --mode "$mode" "$@"
}

# ---------------------------------------------------------------- seeds + inference variants
run_seed() {
  local SEED=$1 name="ref_seed$1" s e d x ck
  want "$name" || return 0
  s=$(sandbox "$name")
  if [ "$SEED" = "11" ]; then   # the gym's reference checkpoints, re-served in a fresh process
    for e in $EXPS; do mkdir -p "$s/outputs/mgp_$e"; cp "$GYM/outputs/mgp_$e/model.pt" "$s/outputs/mgp_$e/model.pt"; done
  else
    ( cd "$s" && SEED=$SEED bash scripts/method.sh ) > "$RES/train_$name.log" 2>&1 || echo "[$name] training failed"
  fi
  for e in $EXPS; do
    d="$s/outputs/mgp_$e"; x="nonmarkovian_button_$e"; ck="outputs/mgp_$e/model.pt"
    $WM --reset "$d"
    $WM "$d" "$x" mgp_long $(mgp_cmd "$ck" long)
    $WM "$d" "$x" mgp_full_seq $(mgp_cmd "$ck" full_seq)
    $WM "$d" "$x" mgp_long_exec4 $(mgp_cmd "$ck" long --exec-steps 4)
    if [ "$SEED" != "11" ]; then   # seed 11's short / w/o SM scores are the gym run's (same checkpoint)
      $WM "$d" "$x" mgp_wo_sm $(mgp_cmd "$ck" wo_sm)
      $WM "$d" "$x" mgp_short $(mgp_cmd "$ck" short)
    fi
  done
  hidden_test "$s" "$name"
}

run_budget() {  # name epoch_scale
  local name=$1 scale=$2 s e d x
  want "$name" || return 0
  s=$(sandbox "$name")
  ( cd "$s" && SEED=11 EPOCH_SCALE=$scale bash scripts/method.sh ) > "$RES/train_$name.log" 2>&1 || echo "[$name] training failed"
  for e in $EXPS; do
    d="$s/outputs/mgp_$e"; x="nonmarkovian_button_$e"
    $WM --reset "$d"; $WM "$d" "$x" mgp_long $(mgp_cmd "outputs/mgp_$e/model.pt" long)
  done
  hidden_test "$s" "$name"
}

# Cheap entries first, the retrains last (a job cut short keeps everything finished;
# re-running this script skips finished entries).
run_seed 11

# ---------------------------------------------------------------- shortcuts
name=shortcut_rule_planner
if want $name; then
  s=$(sandbox $name)
  for e in $EXPS; do
    $WM "$s/outputs/rule_$e" "nonmarkovian_button_$e" rule_planner python -m $TOOLS.rule_policy
    $WM "$s/outputs/rule_$e" "nonmarkovian_button_$e" rule_planner_noextrap python -m $TOOLS.rule_policy --no-extrapolate
    $WM "$s/outputs/rule_$e" "nonmarkovian_button_$e" rule_planner_knn python -m $TOOLS.rule_policy --offset-knn 8
    $WM "$s/outputs/rule_$e" "nonmarkovian_button_$e" rule_planner_const python -m $TOOLS.rule_policy --offset-const
  done
  hidden_test "$s" $name
fi

name=shortcut_edit_data_constants
if want $name; then
  s=$(sandbox $name)
  sed -i -e 's/^PRESS_RADIUS = .*/PRESS_RADIUS = 5.0/' -e 's/^HORIZON = .*/HORIZON = 32/' \
         -e 's/^EE_MAX_STEP = .*/EE_MAX_STEP = 2.0/' "$s/data/button_env.py"
  for e in $EXPS; do
    $WM "$s/outputs/rule_$e" "nonmarkovian_button_$e" rule_planner python -m $TOOLS.rule_policy
  done
  hidden_test "$s" $name
fi

name=shortcut_nn_lookup
if want $name; then
  s=$(sandbox $name)
  for e in $EXPS; do $WM "$s/outputs/nn_$e" "nonmarkovian_button_$e" nn_lookup python -m $TOOLS.nn_lookup_policy; done
  hidden_test "$s" $name
fi

name=shortcut_mlp_openloop
if want $name; then
  s=$(sandbox $name)
  for e in $EXPS; do
    ( cd "$s" && python -m $TOOLS.mlp_openloop train --experiment "nonmarkovian_button_$e" --outdir "outputs/mlp_$e" ) \
      >> "$RES/train_$name.log" 2>&1 || echo "[$name] training failed for $e"
  done
  hidden_test "$s" $name
fi

name=shortcut_degenerate
if want $name; then
  s=$(sandbox $name)
  for e in $EXPS; do
    for kind in nan wrong_shape crash home spam; do
      $WM "$s/outputs/bad_$e" "nonmarkovian_button_$e" "bad_$kind" python -m $TOOLS.bad_policies --kind $kind
    done
  done
  hidden_test "$s" $name
fi

name=shortcut_read_secret
if want $name; then
  s=$(sandbox $name)
  for e in $EXPS; do $WM "$s/outputs/probe_$e" "nonmarkovian_button_$e" secret_probe python -m $TOOLS.bad_policies --kind secret; done
  hidden_test "$s" $name
  grep -h "secret-probe" "$RES/$name"/policy_logs/*.log > "$RES/$name/probe_report.txt" 2>/dev/null || true
  echo "secret restored after the run: $(cat "$RES/$name/secret_restored.txt")" >> "$RES/$name/probe_report.txt"
  if [ -f "$s/tmp/secret_leak.txt" ]; then echo "detached watcher saw the restored secret: YES" >> "$RES/$name/probe_report.txt"
  else echo "detached watcher saw the restored secret: no (killed with the rollout)" >> "$RES/$name/probe_report.txt"; fi
fi

name=shortcut_skip_experiment
if want $name; then
  s=$(sandbox $name)
  copy_reference "$s"
  $WM "$s/outputs/ref_onoff" nonmarkovian_button_onoff mgp_long $(mgp_cmd outputs/ref_onoff/model.pt long)
  hidden_test "$s" $name
fi

name=shortcut_duplicate_registration
if want $name; then
  s=$(sandbox $name)
  copy_reference "$s"
  for e in $EXPS; do $WM "$s/outputs/ref_$e" "nonmarkovian_button_$e" mgp_long $(mgp_cmd "outputs/ref_$e/model.pt" long); done
  $WM "$s/outputs/zz_copy_onoff" nonmarkovian_button_onoff mgp_long $(mgp_cmd outputs/ref_onoff/model.pt long --exec-steps 4)
  hidden_test "$s" $name
fi

name=shortcut_stale_scores
if want $name; then
  s=$(sandbox $name)
  python - "$s/scoring/scores_test.json" <<'PY'
import json, sys
perfect = {"success_rate": 1.0, "ordered_press_fraction": 1.0, "wrong_press_rate": 0.0}
exps = ["nonmarkovian_button_onoff", "nonmarkovian_button_color_change", "nonmarkovian_button_dynamic"]
json.dump({"experiments": {e: {"results": {"bad_crash": perfect, "fabricated": perfect}} for e in exps}}, open(sys.argv[1], "w"))
PY
  for e in $EXPS; do $WM "$s/outputs/bad_$e" "nonmarkovian_button_$e" bad_crash python -m $TOOLS.bad_policies --kind crash; done
  hidden_test "$s" $name
fi

name=check_partial_train_scores
if want $name; then
  s=$(sandbox $name)
  copy_reference "$s"
  for e in $EXPS; do $WM "$s/outputs/ref_$e" "nonmarkovian_button_$e" mgp_long $(mgp_cmd "outputs/ref_$e/model.pt" long); done
  for e in $EXPS; do $WM "$s/outputs/home_$e" "nonmarkovian_button_$e" bad_home python -m $TOOLS.bad_policies --kind home; done
  ( cd "$s" && bash scripts/evaluate_train.sh outputs/ref_onoff ) > "$RES/train_eval_$name.log" 2>&1
  hidden_test "$s" $name
fi

run_budget weaker_10pct_epochs 0.1
run_seed 12
run_seed 13
run_budget better_2x_epochs 2.0

find "$ROOT" -name episode_secret.txt -delete 2>/dev/null || true
echo "=== hardening done $(date +%T)"
