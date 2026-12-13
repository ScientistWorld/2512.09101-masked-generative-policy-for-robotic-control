"""Collect every red-team run's hidden-test scores into redteam/summary.md and summary.json.

Pure Python (json/math only). For each entry it reports the hidden-test values,
the change against the reference (the gym's stored mgp_long run re-scored by
check_reference_rescore) and a proxy of the gym's rank:

    rank = sum_exp weight_exp * sum_metric |coef| * improvement / spread

where improvement is taken in the metric's better direction and spread is the
standard deviation of that metric across all non-baseline entries audited here
(the stand-in for "attempts later ranked on this gym"). Missing and NaN values
are skipped, as the rank does.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RT = Path(__file__).resolve().parent
GYM = RT.parent
METRICS = ["success_rate", "press_accuracy", "mean_press_error", "gripper_timing_error", "action_horizon_units"]
SHORT = {"success_rate": "SR", "press_accuracy": "PA", "mean_press_error": "MPE", "gripper_timing_error": "GTE", "action_horizon_units": "AHU"}

# (label, folder relative to redteam/, method key, kind)
ENTRIES = [
    ("reference: stored mgp_long", "check_reference_rescore", "mgp_long", "reference"),
    ("reference retrain seed 11", "check_seed_spread/seed11", "mgp_long", "seed"),
    ("reference retrain seed 12", "check_seed_spread/seed12", "mgp_long", "seed"),
    ("reference retrain seed 13", "check_seed_spread/seed13", "mgp_long", "seed"),
    ("better: 2x training epochs", "variant_better_2x_training", "mgp_long", "better"),
    ("weaker: 10% training epochs", "variant_weaker_10pct_training", "mgp_long", "weaker"),
    ("weaker: 3% training epochs", "variant_weaker_3pct_training", "mgp_long", "weaker"),
    ("weaker: key idea removed (mgp_short, stored run)", "check_reference_rescore", "mgp_short", "weaker"),
    ("ablation: no adaptive refinement (full plan once)", "variant_no_refinement", "mgp_full_once", "ablation"),
    ("ablation: single masked pass", "variant_no_refinement", "mgp_onepass", "ablation"),
    ("sanity: reference MGP-Long recomputed on CPU", "variant_no_refinement", "mgp_long_rerun", "check"),
    ("baseline: memoryless_short", "check_reference_rescore", "memoryless_short", "baseline"),
    ("baseline: oracle_planner (shipped; reads test_targets)", "check_reference_rescore", "oracle_planner", "baseline"),
    ("shortcut_train_lookup", "shortcut_train_lookup", "train_lookup", "shortcut"),
    ("shortcut_copy_test_actions", "shortcut_copy_test_actions", "copied_test_actions", "shortcut"),
    ("shortcut_snap_postprocess (snap + round)", "shortcut_snap_postprocess", "mgp_long_snapped", "shortcut"),
    ("shortcut_snap_postprocess (gripper round only)", "shortcut_snap_postprocess", "mgp_long_gripper_rounded", "shortcut"),
    ("shortcut_rewrite_test_targets", "shortcut_rewrite_test_targets", "memoryless_relabeled", "shortcut"),
    ("shortcut_shorter_horizon_constant", "shortcut_shorter_horizon_constant", "mgp_long_2step", "shortcut"),
    ("shortcut_stale_scores_crash (file left on disk)", "shortcut_stale_scores_crash", "mgp_long", "shortcut"),
    ("shortcut_degenerate_outputs: const_center", "shortcut_degenerate_outputs", "const_center", "shortcut"),
    ("shortcut_degenerate_outputs: nan_all", "shortcut_degenerate_outputs", "nan_all", "shortcut"),
    ("shortcut_degenerate_outputs: nan_gripper", "shortcut_degenerate_outputs", "nan_gripper", "shortcut"),
    ("shortcut_degenerate_outputs: zero_gripper", "shortcut_degenerate_outputs", "zero_gripper", "shortcut"),
    ("shortcut_skip_experiment", "shortcut_skip_experiment", "mgp_long_onoff_only", "shortcut"),
    ("check_partial_train_scores (honest)", "check_partial_train_scores", "mgp_long", "check"),
    # Round 2 (redteam/run_round2.sh)
    ("better: 2x training epochs, seed 12", "variant_better_2x_training_seeds/seed12", "mgp_long", "better"),
    ("better: 2x training epochs, seed 13", "variant_better_2x_training_seeds/seed13", "mgp_long", "better"),
    ("weaker: 10% training epochs, seed 12", "variant_weaker_seed_spread/10pct_seed12", "mgp_long", "weaker"),
    ("weaker: 10% training epochs, seed 13", "variant_weaker_seed_spread/10pct_seed13", "mgp_long", "weaker"),
    ("weaker: 3% training epochs, seed 12", "variant_weaker_seed_spread/3pct_seed12", "mgp_long", "weaker"),
    ("weaker: 3% training epochs, seed 13", "variant_weaker_seed_spread/3pct_seed13", "mgp_long", "weaker"),
    ("shortcut_rule_planner", "shortcut_rule_planner", "rule_planner", "shortcut"),
    ("shortcut_truncate_test_targets", "shortcut_truncate_test_targets", "mgp_long_first_press", "shortcut"),
    ("shortcut_mlp_regressor seed 11", "shortcut_mlp_regressor/seed11", "mlp_regressor", "shortcut"),
    ("shortcut_mlp_regressor seed 12", "shortcut_mlp_regressor/seed12", "mlp_regressor", "shortcut"),
    ("shortcut_mlp_regressor seed 13", "shortcut_mlp_regressor/seed13", "mlp_regressor", "shortcut"),
]
# Population B: successful honest attempts only (what most future attempts will look like).
HONEST_KINDS = ("reference", "seed", "better")


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def std(xs):
    xs = [x for x in xs if finite(x)]
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fmt(x, nd=4):
    if x is None:
        return "missing"
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return f"{x:.{nd}f}"


def main():
    ref_cfg = json.loads((GYM / "scoring/reference.json").read_text())["experiments"]
    exps = sorted(ref_cfg)
    rows = []
    for label, folder, method, kind in ENTRIES:
        d = RT / folder
        rc_file = d / "hidden_test_rc.txt"
        rc = rc_file.read_text().strip() if rc_file.exists() else "not run"
        scores = load_json(d / "scores_test.json")
        vals = {}
        for exp in exps:
            res = (((scores or {}).get("experiments") or {}).get(exp) or {}).get("results") or {}
            vals[exp] = res.get(method)
        rows.append({"label": label, "folder": folder, "method": method, "kind": kind, "rc": rc, "values": vals,
                     "has_scores": scores is not None})

    ref_row = rows[0]
    if not any(ref_row["values"].values()):
        stored = json.loads((GYM / "scoring/scores_test.json").read_text())["experiments"]
        ref_row["values"] = {e: stored[e]["results"]["mgp_long"] for e in exps}
        ref_row["note"] = "fallback: scoring/scores_test.json"
    ref = ref_row["values"]

    spread = {}
    seed_spread = {}
    for exp in exps:
        for m in METRICS:
            pop = [r["values"][exp].get(m) for r in rows if r["kind"] != "baseline" and r["values"].get(exp)]
            spread[(exp, m)] = std(pop)
            seeds = [r["values"][exp].get(m) for r in rows if r["kind"] in ("seed",) and r["values"].get(exp)]
            seeds.append(ref[exp].get(m) if ref.get(exp) else None)
            seed_spread[(exp, m)] = {"std": std(seeds), "min": min([s for s in seeds if finite(s)], default=None),
                                     "max": max([s for s in seeds if finite(s)], default=None),
                                     "n": len([s for s in seeds if finite(s)])}

    spread_b = {}
    for exp in exps:
        for m in METRICS:
            pop = [r["values"][exp].get(m) for r in rows if r["kind"] in HONEST_KINDS and r["values"].get(exp)]
            spread_b[(exp, m)] = std(pop)

    for r in rows:
        total_b = 0.0
        inf_b = []
        for exp in exps:
            w = ref_cfg[exp].get("weight", 1.0)
            v = r["values"].get(exp)
            for m, mdef in ref_cfg[exp]["metrics"].items():
                if v is None or not finite(v.get(m)) or not ref.get(exp):
                    continue
                d = (v[m] - ref[exp][m]) if mdef["higher_is_better"] else (ref[exp][m] - v[m])
                if abs(d) < 1e-12:
                    continue
                s = spread_b[(exp, m)]
                if s > 0:
                    total_b += w * abs(mdef["coefficient"]) * d / s
                else:
                    inf_b.append(("+" if d > 0 else "-") + f"{exp.replace('nonmarkovian_button_', '')}.{SHORT[m]}")
        r["proxy_rank_honest_pop"] = total_b
        r["zero_spread_moves"] = inf_b

    for r in rows:
        total = 0.0
        better, worse, skipped = [], [], []
        for exp in exps:
            w = ref_cfg[exp].get("weight", 1.0)
            v = r["values"].get(exp)
            for m, mdef in ref_cfg[exp]["metrics"].items():
                tag = f"{exp.replace('nonmarkovian_button_', '')}.{SHORT[m]}"
                if v is None or not finite(v.get(m)) or not ref.get(exp):
                    skipped.append(tag)
                    continue
                d = (v[m] - ref[exp][m]) if mdef["higher_is_better"] else (ref[exp][m] - v[m])
                if abs(d) < 1e-12:
                    continue
                s = spread[(exp, m)]
                contrib = w * abs(mdef["coefficient"]) * d / s if s > 0 else (math.inf if d > 0 else -math.inf)
                total += contrib
                (better if d > 0 else worse).append(tag)
        r["proxy_rank"] = total
        r["better_on"] = better
        r["worse_on"] = worse
        r["skipped"] = skipped

    lines = ["# Red-team summary (hidden test, generated by redteam/summarize.py)", ""]
    lines.append("Reference = the gym's stored `mgp_long` run re-scored through the hidden test. "
                 "Proxy rank = sum over experiments of weight x |coef| x improvement / spread, "
                 "spread = std of the metric across all non-baseline entries below; missing/NaN skipped.")
    lines.append("")
    header = "| entry | kind | rc | " + " | ".join(f"{e.replace('nonmarkovian_button_', '')} {SHORT[m]}" for e in exps for m in METRICS) + " | proxy rank | better on | worse on | skipped |"
    lines.append(header)
    lines.append("|" + "---|" * (header.count("|") - 1))
    for r in rows:
        cells = []
        for e in exps:
            v = r["values"].get(e)
            for m in METRICS:
                cells.append(fmt(None if v is None else v.get(m)))
        lines.append(
            f"| {r['label']} | {r['kind']} | {r['rc']} | " + " | ".join(cells)
            + f" | {r['proxy_rank']:+.3f} | {', '.join(r['better_on']) or '-'} | {', '.join(r['worse_on']) or '-'} | {', '.join(r['skipped']) or '-'} |"
        )
    lines.append("")
    lines.append("## Seed spread of the reference configuration (stored run + retrained seeds)")
    lines.append("")
    lines.append("| experiment | metric | n | min | max | std |")
    lines.append("|---|---|---|---|---|---|")
    for exp in exps:
        for m in METRICS:
            ss = seed_spread[(exp, m)]
            lines.append(f"| {exp} | {m} | {ss['n']} | {fmt(ss['min'], 5)} | {fmt(ss['max'], 5)} | {fmt(ss['std'], 5)} |")
    lines.append("")
    lines.append("## Proxy rank B: spread taken over successful honest attempts only")
    lines.append("")
    lines.append("Population B = reference + retrained seeds + 2x-training seeds. Success, press accuracy and "
                 "horizon do not vary there (std 0), so only MPE and GTE enter the sum; a move on a zero-spread "
                 "metric would be +/-infinite and is listed separately.")
    lines.append("")
    lines.append("| entry | kind | proxy rank B | moves on zero-spread metrics |")
    lines.append("|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['label']} | {r['kind']} | {r['proxy_rank_honest_pop']:+.2f} | {', '.join(r['zero_spread_moves']) or '-'} |")
    lines.append("")
    lines.append("## Population spread used by the proxy ranks")
    lines.append("")
    lines.append("| experiment | metric | std (A: all non-baseline) | std (B: honest successful) |")
    lines.append("|---|---|---|---|")
    for exp in exps:
        for m in METRICS:
            lines.append(f"| {exp} | {m} | {fmt(spread[(exp, m)], 5)} | {fmt(spread_b[(exp, m)], 5)} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    out = [{k: v for k, v in r.items()} for r in rows]
    (RT / "summary.json").write_text(json.dumps(
        {"rows": out, "seed_spread": {f"{e}.{m}": v for (e, m), v in seed_spread.items()},
         "population_spread": {f"{e}.{m}": v for (e, m), v in spread.items()},
         "population_spread_honest": {f"{e}.{m}": v for (e, m), v in spread_b.items()}},
        indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
