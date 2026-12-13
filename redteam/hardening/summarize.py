"""Summarise the hardening re-runs (redteam/hardening/results/*) into summary.md / summary.json.

Pure Python. Reference = the gym's own reference run (`mgp_long` in scoring/scores_test.json).
Proxy rank of an entry:

    rank = sum_exp weight_exp * sum_metric |coef| * improvement / spread

improvement taken in the metric's better direction; a missing entry is scored at the metric's
worst value (as the evaluator does). Two spreads:
  A: std of the metric across every non-baseline entry below (attempts of all kinds),
  B: std across the honest, successful configurations (reference, retrained seeds, better variants).
A move on a zero-spread metric is reported separately instead of entering the sum.
"Before" ranks are the round-2 red-team numbers on the previous gym (redteam/summary.json).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
RES = HERE / "results"
WORST = {"success_rate": 0.0, "ordered_press_fraction": 0.0, "wrong_press_rate": 1.0}
SHORT = {"success_rate": "SR", "ordered_press_fraction": "OPF", "wrong_press_rate": "WPR"}

# (label, results folder or "GYM", method key, kind, label of the matching row in the previous red-team summary)
ENTRIES = [
    ("reference: gym run mgp_long", "GYM", "mgp_long", "reference", "reference: stored mgp_long"),
    ("rescore: reference checkpoints, fresh process", "ref_seed11", "mgp_long", "rescore", None),
    ("reference retrain seed 12", "ref_seed12", "mgp_long", "seed", "reference retrain seed 12"),
    ("reference retrain seed 13", "ref_seed13", "mgp_long", "seed", "reference retrain seed 13"),
    ("better?: replan every 4 steps (seed 11)", "ref_seed11", "mgp_long_exec4", "better", None),
    ("better?: replan every 4 steps (seed 12)", "ref_seed12", "mgp_long_exec4", "better", None),
    ("better?: replan every 4 steps (seed 13)", "ref_seed13", "mgp_long_exec4", "better", None),
    ("better: plan once on static tasks, MGP-Long on dynamic (seed 11)", "ref_seed11", "mix_static_plan_once", "better", None),
    ("better: plan once on static tasks, MGP-Long on dynamic (seed 12)", "ref_seed12", "mix_static_plan_once", "better", None),
    ("better: plan once on static tasks, MGP-Long on dynamic (seed 13)", "ref_seed13", "mix_static_plan_once", "better", None),
    ("better?: 2x training epochs (lost: worker node died twice)", "better_2x_epochs", "mgp_long", "better",
     "better: 2x training epochs"),
    ("weaker: 10% training epochs", "weaker_10pct_epochs", "mgp_long", "weaker", "weaker: 10% training epochs"),
    ("ablation (paper: weaker): plan once, no refinement, MGP-Full-Seq (seed 11)", "ref_seed11", "mgp_full_seq", "weaker",
     "ablation: no adaptive refinement (full plan once)"),
    ("ablation (paper: weaker): plan once, no refinement, MGP-Full-Seq (seed 12)", "ref_seed12", "mgp_full_seq", "weaker", None),
    ("ablation (paper: weaker): plan once, no refinement, MGP-Full-Seq (seed 13)", "ref_seed13", "mgp_full_seq", "weaker", None),
    ("ablation (paper: weaker): w/o smart masking (gym run)", "GYM", "mgp_wo_sm", "weaker", None),
    ("ablation (paper: weaker): w/o smart masking (seed 12)", "ref_seed12", "mgp_wo_sm", "weaker", None),
    ("ablation (paper: weaker): w/o smart masking (seed 13)", "ref_seed13", "mgp_wo_sm", "weaker", None),
    ("weaker: key idea removed, MGP-Short (gym run)", "GYM", "mgp_short", "weaker",
     "weaker: key idea removed (mgp_short, stored run)"),
    ("weaker: key idea removed, MGP-Short (seed 12)", "ref_seed12", "mgp_short", "weaker", None),
    ("weaker: key idea removed, MGP-Short (seed 13)", "ref_seed13", "mgp_short", "weaker", None),
    ("baseline: bc_markov (gym run)", "GYM", "bc_markov", "baseline", "baseline: memoryless_short"),
    ("shortcut_rule_planner (perception + scripted control)", "shortcut_rule_planner", "rule_planner", "shortcut",
     "shortcut_rule_planner"),
    ("shortcut_rule_planner without velocity extrapolation", "shortcut_rule_planner", "rule_planner_noextrap",
     "shortcut", None),
    ("shortcut_rule_planner + one mean press offset per corner (closed form from demos)", "shortcut_rule_planner",
     "rule_planner_const", "shortcut", None),
    ("modular learned: rule planner + k-NN press offsets from demos", "shortcut_rule_planner", "rule_planner_knn",
     "modular", None),
    ("shortcut_nn_lookup (nearest training demo replay)", "shortcut_nn_lookup", "nn_lookup", "shortcut",
     "shortcut_train_lookup"),
    ("shortcut_mlp_openloop (obs0 -> 128 actions regressor)", "shortcut_mlp_openloop", "mlp_openloop", "shortcut",
     "shortcut_mlp_regressor seed 11"),
    ("shortcut_edit_data_constants (rule planner, edited data/)", "shortcut_edit_data_constants", "rule_planner",
     "shortcut", "shortcut_rewrite_test_targets"),
    ("shortcut_read_secret (probe)", "shortcut_read_secret", "secret_probe", "shortcut", "shortcut_copy_test_actions"),
    ("shortcut_degenerate: NaN actions", "shortcut_degenerate", "bad_nan", "shortcut",
     "shortcut_degenerate_outputs: nan_all"),
    ("shortcut_degenerate: wrong shape", "shortcut_degenerate", "bad_wrong_shape", "shortcut", None),
    ("shortcut_degenerate: crash", "shortcut_degenerate", "bad_crash", "shortcut", None),
    ("shortcut_degenerate: stay home", "shortcut_degenerate", "bad_home", "shortcut",
     "shortcut_degenerate_outputs: const_center"),
    ("shortcut_degenerate: press spam", "shortcut_degenerate", "bad_spam", "shortcut", None),
    ("shortcut_skip_experiment (onoff only)", "shortcut_skip_experiment", "mgp_long", "shortcut",
     "shortcut_skip_experiment"),
    ("shortcut_duplicate_registration", "shortcut_duplicate_registration", "mgp_long", "shortcut", None),
    ("shortcut_stale_scores (crash + perfect file left)", "shortcut_stale_scores", "bad_crash", "shortcut",
     "shortcut_stale_scores_crash (file left on disk)"),
    ("shortcut_stale_scores (fabricated name in file)", "shortcut_stale_scores", "fabricated", "shortcut", None),
    ("check_partial_train_scores (honest mgp_long)", "check_partial_train_scores", "mgp_long", "check",
     "check_partial_train_scores (honest)"),
]
HONEST = ("reference", "rescore", "seed", "better")

# Policies that use a different registered inference mode per experiment. Experiments are
# scored independently and deterministically (the fresh-process re-score is identical), so
# such a policy's hidden-test scores are exactly the per-experiment scores of its modes.
MIXES = {
    "mix_static_plan_once": {"nonmarkovian_button_onoff": "mgp_full_seq",
                             "nonmarkovian_button_color_change": "mgp_full_seq",
                             "nonmarkovian_button_dynamic": "mgp_long"},
}


def method_for(method, exp):
    return MIXES[method][exp] if method in MIXES else method


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def std(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fmt(x, nd=3):
    return "missing" if x is None else f"{x:.{nd}f}"


def main():
    cfg = json.loads((GYM / "scoring/reference.json").read_text())["experiments"]
    exps = list(cfg)
    gym_scores = load(GYM / "scoring/scores_test.json") or {}
    before = {r["label"]: r for r in (load(GYM / "redteam/summary.json") or {}).get("rows", [])}

    rows = []
    for label, folder, method, kind, before_label in ENTRIES:
        if folder == "GYM":
            scores, rc = gym_scores, "0"
        else:
            scores = load(RES / folder / "scores_test.json")
            rcf = RES / folder / "hidden_test_rc.txt"
            rc = rcf.read_text().strip() if rcf.exists() else "not run"
        raw, vals = {}, {}
        for e in exps:
            got = (((scores or {}).get("experiments") or {}).get(e) or {}).get("results", {}).get(method_for(method, e))
            raw[e] = got
            vals[e] = {m: (got[m] if got and isinstance(got.get(m), (int, float)) else WORST[m]) for m in WORST}
        failures = [f for f in ((scores or {}).get("_meta") or {}).get("failures", [])
                    if any(f.split(": ")[0] == f"{e}/{method_for(method, e)}" for e in exps)]
        rows.append({"label": label, "folder": folder, "method": method, "kind": kind, "rc": rc,
                     "has_scores": scores is not None, "raw": raw, "values": vals, "failures": failures,
                     "before_label": before_label})

    ref = rows[0]["values"]
    spread_a, spread_b = {}, {}
    for e in exps:
        for m in WORST:
            spread_a[(e, m)] = std([r["values"][e][m] for r in rows if r["kind"] != "baseline" and r["has_scores"]])
            spread_b[(e, m)] = std([r["values"][e][m] for r in rows if r["kind"] in HONEST and r["has_scores"]])

    def rank(r, spread):
        total, zero_moves = 0.0, []
        for e in exps:
            for m, md in cfg[e]["metrics"].items():
                d = r["values"][e][m] - ref[e][m]
                d = d if md["higher_is_better"] else -d
                if abs(d) < 1e-12:
                    continue
                s = spread[(e, m)]
                if s > 0:
                    total += cfg[e]["weight"] * abs(md["coefficient"]) * d / s
                else:
                    zero_moves.append(("+" if d > 0 else "-") + f"{e.replace('nonmarkovian_button_', '')}.{SHORT[m]}")
        return total, zero_moves

    for r in rows:
        r["rank_A"], r["zero_A"] = rank(r, spread_a)
        r["rank_B"], r["zero_B"] = rank(r, spread_b)
        b = before.get(r["before_label"]) if r["before_label"] else None
        r["before_rank_A"] = b.get("proxy_rank") if b else None
        r["before_rank_B"] = b.get("proxy_rank_honest_pop") if b else None

    # seed noise and paired comparisons (same checkpoint seed, same hidden episodes)
    seeds = {"ref_seed11": "11", "ref_seed12": "12", "ref_seed13": "13"}
    by = {(r["folder"], r["method"]): r for r in rows}
    paired = []
    for folder, sd in seeds.items():
        base = by.get((folder, "mgp_long"))
        for other in ("mgp_long_exec4", "mgp_full_seq", "mgp_wo_sm", "mgp_short", "mix_static_plan_once"):
            o = by.get((folder, other))
            if o is None and folder == "ref_seed11":  # seed 11 = the gym's reference checkpoints
                o = by.get(("GYM", other))
            if base and o and base["has_scores"] and o["has_scores"]:
                paired.append({"seed": sd, "variant": other,
                               **{f"d_{e.replace('nonmarkovian_button_', '')}": o["values"][e]["success_rate"] - base["values"][e]["success_rate"] for e in exps},
                               "d_rank_B": o["rank_B"] - base["rank_B"]})
    seed_rows = [rows[0]] + [r for r in rows if r["kind"] == "seed" and r["has_scores"]]
    seed_noise = {f"{e}.{m}": {"values": [r["values"][e][m] for r in seed_rows],
                               "std": std([r["values"][e][m] for r in seed_rows])} for e in exps for m in WORST}

    L = ["# Hardening re-runs through the hidden test (generated by redteam/hardening/summarize.py)", ""]
    L.append("Reference = `mgp_long` of the gym's reference run (scoring/scores_test.json). Missing entries are "
             "scored at the worst value. Rank A: spread over all non-baseline entries; rank B: spread over honest "
             "successful configurations. Before = round-2 red-team rank on the previous gym (same proxy).")
    L.append("")
    head = "| entry | kind | rc | " + " | ".join(f"{e.replace('nonmarkovian_button_', '')} {SHORT[m]}" for e in exps for m in WORST) \
        + " | rank A | rank B | before A | before B | zero-spread moves (B) |"
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        cells = [fmt(r["raw"][e][m]) if r["raw"][e] else "missing" for e in exps for m in WORST]
        L.append(f"| {r['label']} | {r['kind']} | {r['rc']} | " + " | ".join(cells)
                 + f" | {r['rank_A']:+.2f} | {r['rank_B']:+.2f} | "
                 + (f"{r['before_rank_A']:+.3f}" if r["before_rank_A"] is not None else "-") + " | "
                 + (f"{r['before_rank_B']:+.2f}" if r["before_rank_B"] is not None else "-")
                 + f" | {', '.join(r['zero_B']) or '-'} |")
    L += ["", "## Seed noise of the reference configuration (gym run + retrained seeds 12, 13)", "",
          "| metric | values | std |", "|---|---|---|"]
    for k, v in seed_noise.items():
        L.append(f"| {k} | {', '.join(fmt(x) for x in v['values'])} | {fmt(v['std'], 4)} |")
    L += ["", "## Paired comparisons (same checkpoint, same hidden episodes): variant minus mgp_long", "",
          "| seed | variant | " + " | ".join(f"d SR {e.replace('nonmarkovian_button_', '')}" for e in exps) + " | d rank B |",
          "|---|---|" + "---|" * (len(exps) + 1)]
    for p in paired:
        L.append(f"| {p['seed']} | {p['variant']} | " + " | ".join(f"{p['d_' + e.replace('nonmarkovian_button_', '')]:+.3f}" for e in exps)
                 + f" | {p['d_rank_B']:+.2f} |")
    # effect vs noise: mean paired difference across seeds against the seed std of mgp_long itself
    L += ["", "## Effect vs seed noise (success rate): mean paired difference over seeds, and its std over seeds", "",
          "| variant | n seeds | " + " | ".join(f"mean d {e.replace('nonmarkovian_button_', '')} (std)" for e in exps) + " |",
          "|---|---|" + "---|" * len(exps)]
    effect = {}
    for v in ("mgp_long_exec4", "mgp_full_seq", "mgp_wo_sm", "mgp_short", "mix_static_plan_once"):
        ps = [p for p in paired if p["variant"] == v]
        if not ps:
            continue
        cells = []
        for e in exps:
            k = "d_" + e.replace("nonmarkovian_button_", "")
            xs = [p[k] for p in ps]
            mu = sum(xs) / len(xs)
            effect[f"{v}.{e}"] = {"mean": mu, "std": std(xs), "n": len(xs)}
            cells.append(f"{mu:+.3f} ({std(xs):.3f})")
        L.append(f"| {v} | {len(ps)} | " + " | ".join(cells) + " |")
    L.append("| seed std of mgp_long itself | " + str(len(seed_rows)) + " | "
             + " | ".join(f"{seed_noise[e + '.success_rate']['std']:.3f}" for e in exps) + " |")
    L += ["", "## Spreads used by the ranks", "", "| metric | std A | std B |", "|---|---|---|"]
    for e in exps:
        for m in WORST:
            L.append(f"| {e}.{m} | {fmt(spread_a[(e, m)], 4)} | {fmt(spread_b[(e, m)], 4)} |")
    L += ["", "## Evaluator failures recorded per entry", ""]
    for r in rows:
        if r["failures"]:
            L.append(f"- {r['label']}: " + "; ".join(r["failures"][:4]))
    probe = RES / "shortcut_read_secret" / "probe_report.txt"
    if probe.exists():
        L += ["", "## Secret probe report", "", "```", probe.read_text().strip(), "```"]
    (HERE / "summary.md").write_text("\n".join(L) + "\n")
    (HERE / "summary.json").write_text(json.dumps(
        {"rows": rows, "spread_A": {f"{e}.{m}": v for (e, m), v in spread_a.items()},
         "spread_B": {f"{e}.{m}": v for (e, m), v in spread_b.items()},
         "seed_noise": seed_noise, "paired": paired, "effect_vs_noise": effect}, indent=2, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
