#!/bin/bash
# Design-sweep job (task owner): how well does the reference MGP learn the button
# task under different press-field strengths, layout variability and demo counts,
# compared with short closed-form rules? Results: tmp/sweep/sweep.json.
# (After hardening, run.sh goes back to the reference pipeline: bash scripts/reproduce.sh.)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
nvidia-smi -L || true
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m redteam.hardening.tools.design_sweep --out tmp/sweep
mkdir -p redteam/hardening/results/design_sweep
cp tmp/sweep/sweep.json redteam/hardening/results/design_sweep/sweep.json
for f in tmp/sweep/*/*/train.log; do echo "--- $f"; grep -E "tokenizer \{|long-MGT epoch|done in" "$f" | tail -4; done
