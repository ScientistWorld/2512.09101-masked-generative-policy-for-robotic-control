"""Task-design sweep (task owner's tool, not part of the gym).

For several task variants -- press-field strength, layout variability, number
of demonstrations -- generate demos and a 300-episode evaluation set, train the
reference MGP (paper settings, fixed number of optimisation steps) and score:

  mgp_long, mgp_full_seq      the reference and its no-refinement ablation
  mgp_long@seen               mgp_long on 300 of its own training layouts (memorisation check)
  rule_center                 hand-written planner aiming at the visible centre
  rule_const                  hand-written planner + one mean press offset per corner (closed form)
  rule_knn                    hand-written planner + k-NN press offsets from the demos (learned)

Usage: python -m redteam.hardening.tools.design_sweep [--configs C0 C1 ...] [--out tmp/sweep]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import data.button_env as be
import eval.test.press_field as pf
from data.expert import expert_rollout
from eval.train.evaluate import rollout

GYM = Path(__file__).resolve().parents[3]
SECRET = (GYM / "eval/test/episode_secret.txt").read_text()
WEAK, MEDIUM = ((2.5, 3.5), 1.0), ((3.5, 5.0), 1.2)
CONFIGS = {
    # name: field, jitter (deg), radius range, demos, experiments
    "C0": (None, 30, (0.40, 0.75), 1000, ["nonmarkovian_button_onoff"]),
    "C1": (WEAK, 30, (0.40, 0.75), 1000, ["nonmarkovian_button_onoff"]),
    "C2": (WEAK, 30, (0.40, 0.75), 3000, ["nonmarkovian_button_onoff"]),
    "C3": (MEDIUM, 30, (0.40, 0.75), 3000, ["nonmarkovian_button_onoff"]),
    "C4": (WEAK, 15, (0.50, 0.70), 1000, ["nonmarkovian_button_onoff"]),
    "C5": (MEDIUM, 15, (0.50, 0.70), 3000, ["nonmarkovian_button_onoff"]),
    "C6": (None, 30, (0.40, 0.75), 3000, ["nonmarkovian_button_onoff"]),
    "C7": (WEAK, 30, (0.40, 0.75), 5000, ["nonmarkovian_button_onoff"]),
    "D2": (WEAK, 30, (0.40, 0.75), 3000, ["nonmarkovian_button_dynamic"]),
    "D4": (WEAK, 15, (0.50, 0.70), 3000, ["nonmarkovian_button_dynamic"]),
}


def configure(field, jitter, radius):
    be.PLACE_JITTER = np.deg2rad(float(jitter))
    be.RADIUS_RANGE = tuple(radius)
    if field is None:
        pf.OFFSET_RANGE = (0.0, 0.0)
    else:
        pf.OFFSET_RANGE = (0.16, 0.20)
        pf.FREQ_RANGE, pf.AMPLITUDE = field


def save_demos(path, exp, eps, roll):
    ok = roll["success"]
    np.savez_compressed(path, experiment=np.array(exp), num_demos=np.array(int(ok.sum())),
                        button_pos=roll["button_pos"][ok], display_state=roll["display_state"][ok],
                        ee=roll["ee"][ok], grip=roll["grip"][ok], actions=roll["actions"][ok],
                        press_offset=eps["press_offset"][ok].astype(np.float32))
    return float(ok.mean())


def subset(eps, n):
    return {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] >= n else v) for k, v in eps.items()}


def run_config(name, out_root):
    field, jitter, radius, n_demos, exps = CONFIGS[name]
    configure(field, jitter, radius)
    params = pf.field_params(SECRET)
    rows = []
    for exp in exps:
        d = out_root / name / exp
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        demo_eps = pf.make_episodes(n_demos, 5_017 + be.stable_offset(exp), exp, params, be.sample_episodes)
        roll = expert_rollout(demo_eps, exp)
        expert_sr = save_demos(d / "demos.npz", exp, demo_eps, roll)
        eval_eps = pf.make_episodes(300, 9_029 + be.stable_offset(exp), exp, params, be.sample_episodes)
        scale = 1000.0 / n_demos
        cmd = [sys.executable, "-m", "method.train_mgp", "--experiment", exp, "--demos", str(d / "demos.npz"),
               "--outdir", str(d / "mgp"), "--tokenizer-epochs", str(max(1, round(800 * scale))),
               "--long-mgt-epochs", str(max(1, round(150 * scale))),
               "--short-tokenizer-epochs", "1", "--short-mgt-epochs", "1"]
        with open(d / "train.log", "w") as log:
            rc = subprocess.run(cmd, cwd=GYM, stdout=log, stderr=subprocess.STDOUT).returncode
        ck = str(d / "mgp" / "model.pt")
        rule = ["python", "-m", "redteam.hardening.tools.rule_policy", "--demos", str(d / "demos.npz")]
        policies = {
            "mgp_long": (["python", "-m", "method.policy_server", "--checkpoint", ck, "--mode", "long"], eval_eps),
            "mgp_full_seq": (["python", "-m", "method.policy_server", "--checkpoint", ck, "--mode", "full_seq"], eval_eps),
            "mgp_long_it8": (["python", "-m", "method.policy_server", "--checkpoint", ck, "--mode", "long",
                              "--plan-iterations", "8"], eval_eps),
            "mgp_long_greedy": (["python", "-m", "method.policy_server", "--checkpoint", ck, "--mode", "long",
                                 "--temperature", "0"], eval_eps),
            "mgp_long@seen": (["python", "-m", "method.policy_server", "--checkpoint", ck, "--mode", "long"],
                              subset(demo_eps, 300)),
            "rule_center": (rule, eval_eps),
            "rule_const": (rule + ["--offset-const"], eval_eps),
            "rule_knn": (rule + ["--offset-knn", "8"], eval_eps),
        }
        res = {"config": name, "experiment": exp, "field": field, "jitter": jitter, "radius": radius,
               "demos": n_demos, "expert_sr": expert_sr, "train_rc": rc}
        for pname, (pcmd, eps) in policies.items():
            metrics, err = rollout(pcmd, exp, eps, d / f"{pname}.log")
            res[pname] = metrics if err is None else {"error": err}
        res["seconds"] = round(time.time() - t0)
        rows.append(res)
        (d / "result.json").write_text(json.dumps(res, indent=2, default=str))
        line = " ".join(f"{k}={v['success_rate']:.3f}/{v['wrong_press_rate']:.2f}" if "success_rate" in v else f"{k}=ERR"
                        for k, v in res.items() if isinstance(v, dict))
        print(f"[{name} {exp[20:]} field={field} jit={jitter} r={radius} N={n_demos} {res['seconds']}s] {line}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    p.add_argument("--out", default="tmp/sweep")
    args = p.parse_args()
    out_root = GYM / args.out
    allrows = []
    for name in args.configs:
        allrows += run_config(name, out_root)
        (out_root / "sweep.json").write_text(json.dumps(allrows, indent=2, default=str))


if __name__ == "__main__":
    main()
