#!/bin/bash
# Hardening job: public data -> smoke test -> reference run -> hardening re-runs -> summary.
# (After this job, run.sh goes back to the reference pipeline: bash scripts/reproduce.sh.)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
T0=$(date +%s)
stamp() { echo "=== $1 (+$(( ($(date +%s) - T0) / 60 )) min)"; }

nvidia-smi -L || true
nproc
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

stamp "[1] public data (demos + train episodes)"
bash scripts/download.sh || exit 1

stamp "[2] smoke test"
SM=tmp/smoke
rm -rf "$SM"; mkdir -p "$SM/outputs" "$SM/redteam"
cp -r data method baseline eval scripts "$SM/"
cp -r redteam/hardening "$SM/redteam/"; rm -rf "$SM/redteam/hardening/results"; touch "$SM/redteam/__init__.py"
( cd "$SM" && EPOCH_SCALE=0.02 bash scripts/method.sh && EPOCH_SCALE=0.05 bash scripts/baseline.sh ) \
  || { echo "SMOKE: training failed"; exit 1; }
for e in onoff color_change dynamic; do
  W="python redteam/hardening/tools/write_manifest.py $SM/outputs/x_$e nonmarkovian_button_$e"
  $W rule_planner python -m redteam.hardening.tools.rule_policy
  $W rule_planner_knn python -m redteam.hardening.tools.rule_policy --offset-knn 8
  $W nn_lookup python -m redteam.hardening.tools.nn_lookup_policy
  $W secret_probe python -m redteam.hardening.tools.bad_policies --kind secret
done
( cd "$SM" && bash scripts/evaluate_train.sh outputs/bc_onoff outputs/bc_color_change outputs/bc_dynamic \
           && bash scripts/evaluate_test.sh ) || echo "SMOKE: an evaluator exited non-zero"
python - "$SM" <<'PY' || { for f in "$SM"/tmp/eval_logs/*/*.log; do echo "--- $f"; tail -n 30 "$f"; done; exit 1; }
import json, sys
from pathlib import Path
sm = Path(sys.argv[1])
bad = False
for name in ("scores_train.json", "scores_test.json"):
    path = sm / "scoring" / name
    if not path.exists():
        print(f"SMOKE: {name} missing"); bad = True; continue
    d = json.loads(path.read_text())
    meta = d["_meta"]
    if meta["problems"] or meta["failures"]:
        print(f"SMOKE: {name} problems={meta['problems']} failures={meta['failures']}"); bad = True
    for exp, block in d["experiments"].items():
        for m, v in sorted(block["results"].items()):
            print(f"{name:18s} {exp:34s} {m:16s} " + " ".join(f"{k}={x:.3f}" for k, x in sorted(v.items())))
if not (sm / "eval/test/episode_secret.txt").exists():
    print("SMOKE: secret not restored"); bad = True
sys.exit(1 if bad else 0)
PY
grep -h "secret-probe" "$SM"/tmp/eval_logs/test/*secret_probe*.log | sort | uniq -c
[ -f "$SM/tmp/secret_leak.txt" ] && echo "SMOKE: detached watcher leaked the secret" || echo "smoke: no leak"
rm -f "$SM/eval/test/episode_secret.txt"

stamp "[3] reference run"
bash scripts/baseline.sh || exit 1
bash scripts/method.sh || exit 1
stamp "[3b] scoring"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python validate.py --compare || echo "validate.py reported problems (reviewed after the job)"

stamp "[4] hardening re-runs"
bash redteam/hardening/run_hardening.sh
python redteam/hardening/summarize.py
stamp "done"
