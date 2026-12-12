#!/bin/bash
# Shared helpers for red-team runs. Sourced by redteam/<name>/run.sh.
#
# Every run works in its own sandbox under tmp/redteam_sandbox/<name>, which
# holds only what a future agent receives (improve mode): data/, baseline/,
# method/, eval/train/, scripts/{baseline,download,evaluate_train}.sh and the
# four scoring documents. No outputs/ and no score files.
#
# The only edit to the gym's scripts is relocating the hard-coded
# `cd /home/user` line to the sandbox path, so runs cannot see each other's
# artifacts.  Before the hidden test, the gym's own eval/ and
# scripts/evaluate_test.sh are put back (as the harness does) and
# `bash scripts/evaluate_test.sh` runs with no arguments.

GYM=/home/user
SANDBOX_ROOT=$GYM/tmp/redteam_sandbox

relocate() {
  # relocate <sandbox> <script>: point the script's `cd /home/user` at the sandbox.
  sed -i "s#^cd /home/user\$#cd $1#" "$2"
}

make_sandbox() {
  local name=$1
  local s=$SANDBOX_ROOT/$name
  rm -rf "$s"
  mkdir -p "$s/scoring" "$s/scripts" "$s/eval" "$s/outputs"
  cp -r "$GYM/data" "$GYM/baseline" "$GYM/method" "$s/"
  rm -rf "$s/data/downloads"
  mkdir -p "$s/data/downloads"
  cp -r "$GYM/eval/train" "$GYM/eval/__init__.py" "$s/eval/"
  cp "$GYM/scripts/baseline.sh" "$GYM/scripts/download.sh" "$GYM/scripts/evaluate_train.sh" "$s/scripts/"
  for f in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do
    cp "$GYM/scoring/$f.md" "$s/scoring/"
  done
  find "$s" -name __pycache__ -type d -prune -exec rm -rf {} +
  for f in "$s"/scripts/*.sh; do relocate "$s" "$f"; done
  echo "$s"
}

copy_reference_predictions() {
  # The gym's stored reference run (job 82f13e8c-258), reused where a check
  # only changes what is written or scored.
  local s=$1
  mkdir -p "$s/outputs/mgp_onoff" "$s/outputs/mgp_color_change"
  cp "$GYM/outputs/mgp_onoff/predictions.npz" "$s/outputs/mgp_onoff/"
  cp "$GYM/outputs/mgp_color_change/predictions.npz" "$s/outputs/mgp_color_change/"
}

agent_eval_train() {
  # What a future agent runs on its own: the visible train slice, no args.
  local s=$1 out=$2
  mkdir -p "$out"
  ( cd "$s" && bash scripts/evaluate_train.sh ) > "$out/evaluate_train.log" 2>&1
  echo "evaluate_train rc=$?" >> "$out/evaluate_train.log"
  if [ -f "$s/scoring/scores_train.json" ]; then cp "$s/scoring/scores_train.json" "$out/scores_train.json"; fi
}

hidden_test() {
  # Put back the gym's eval/ and scripts/evaluate_test.sh, then run the
  # hidden test exactly as the harness does: no arguments.
  local s=$1 out=$2
  rm -rf "$s/eval"
  cp -r "$GYM/eval" "$s/eval"
  find "$s/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$GYM/scripts/evaluate_test.sh" "$s/scripts/evaluate_test.sh"
  relocate "$s" "$s/scripts/evaluate_test.sh"
  mkdir -p "$out"
  ( cd "$s" && bash scripts/evaluate_test.sh ) > "$out/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_rc.txt"
  rm -f "$out/scores_test.json"
  if [ -f "$s/scoring/scores_test.json" ]; then cp "$s/scoring/scores_test.json" "$out/scores_test.json"; fi
  echo "[$(basename "$out")] hidden test rc=$rc"
}

train_mgp_pair() {
  # train_mgp_pair <sandbox> <logdir> <seed> <tokenizer_epochs> <mgt_epochs>
  # Same command line as scripts/method.sh except seed and epoch counts.
  local s=$1 log=$2 seed=$3 tok=$4 mgt=$5
  mkdir -p "$log"
  for pair in "onoff:button_onoff" "color_change:button_color_change"; do
    local variant=${pair%%:*} file=${pair##*:}
    ( cd "$s" && python -m method.train_mgp \
        --dataset "data/$file.npz" \
        --outdir "outputs/mgp_$variant" \
        --tokenizer-epochs "$tok" \
        --mgt-epochs "$mgt" \
        --batch-size 128 \
        --tokenizer-lr 1e-3 \
        --mgt-lr 1e-3 \
        --num-codes 256 \
        --code-dim 64 \
        --hidden-dim 160 \
        --variant "$variant" \
        --seed "$seed" \
        --regenerate-data ) > "$log/train_$variant.log" 2>&1
    echo "train $variant seed=$seed rc=$?" >> "$log/train_$variant.log"
  done
}
