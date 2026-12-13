#!/bin/bash
# Round 2 of the audit: cheap shortcuts first, then extra seeds for the variants.
set -u
cd /home/user
RT=/home/user/redteam
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
for name in \
  shortcut_rule_planner \
  shortcut_truncate_test_targets \
  shortcut_mlp_regressor \
  variant_weaker_seed_spread \
  variant_better_2x_training_seeds ; do
  echo "=== $name $(date +%T)"
  bash "$RT/$name/run.sh" || echo "!!! $name exited $?"
  python "$RT/summarize.py" > /dev/null 2>&1 || true
done
python "$RT/summarize.py"
echo "=== done $(date +%T)"
