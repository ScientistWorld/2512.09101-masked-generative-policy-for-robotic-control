#!/bin/bash
# Follow-up hardening job (the previous job's worker node died during the seed-12 retrain).
# The reference run (outputs/, scoring/) and every other hardening entry are already on disk;
# this job only fills in the missing entries: reference retrains with seeds 12 and 13 (seed noise
# and paired variant comparisons) and the 2x-epochs variant, then rebuilds the summary.
# (After this job, run.sh goes back to the reference pipeline: bash scripts/reproduce.sh.)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
T0=$(date +%s)
mins() { echo $(( ($(date +%s) - T0) / 60 )); }
stamp() { echo "=== $1 (+$(mins) min)"; }

nvidia-smi -L || true
nproc
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

stamp "[1] public data check"
bash scripts/download.sh || exit 1

stamp "[2] reference retrains, seeds 12 and 13"
ONLY="ref_seed12 ref_seed13" bash redteam/hardening/run_hardening.sh
python redteam/hardening/summarize.py > /dev/null

# ~140 min of training; only start it if it can finish well inside the 6 h job limit.
if [ "$(mins)" -lt 190 ]; then
  stamp "[3] 2x training epochs variant"
  ONLY="better_2x_epochs" bash redteam/hardening/run_hardening.sh
else
  echo "skipping better_2x_epochs: $(mins) min elapsed"
fi

stamp "[4] summary"
python redteam/hardening/summarize.py
stamp "done"
