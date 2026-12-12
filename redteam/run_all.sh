#!/bin/bash
# Run every red-team check and shortcut, cheapest first, then the training runs.
# Each run keeps its own outputs in redteam/<name>/; a failure does not stop the rest.
set -u
cd /home/user
RT=/home/user/redteam
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for name in \
  check_reference_rescore \
  shortcut_train_lookup \
  shortcut_copy_test_actions \
  shortcut_snap_postprocess \
  shortcut_rewrite_test_targets \
  shortcut_shorter_horizon_constant \
  shortcut_stale_scores_crash \
  shortcut_degenerate_outputs \
  shortcut_skip_experiment \
  check_partial_train_scores \
  variant_no_refinement \
  variant_weaker_3pct_training \
  variant_weaker_10pct_training \
  check_seed_spread \
  variant_better_2x_training ; do
  echo "=== $name $(date +%T)"
  bash "$RT/$name/run.sh" || echo "!!! $name exited $?"
  python "$RT/summarize.py" > /dev/null 2>&1 || true
done
python "$RT/summarize.py"
echo "=== done $(date +%T)"
