# Verification Report

## Initial Assessment

The claimed `core_claim_plus` milestone was justified by completed job `48fc9f7e-807`: the scaled implementation of the paper's Masked Generative Policy method solved two compact non-Markovian button tasks while the short-horizon and memoryless baselines failed. During this final audit, I found a leakage issue in a later pending method patch that had not yet produced refreshed scores.

## Issues Found

- Minor: method-agnostic documentation still contained template text and one high-level direction document leaked implementation-specific details.
- Minor: `scores.json` was stale after adding constraint metrics, so the default scored artifact did not fully match the target metric set.
- Minor: the old `sequence_tokens` metric name was tied to the reproduced method rather than the problem-level horizon constraint.
- Minor: binary `success_rate` saturated on the compact benchmark and was a weak train/test primary metric.
- Minor: small generated benchmark datasets in `data/` were ignored instead of tracked, even though they fit in git.
- Critical: the pending strengthened trainer could read precomputed held-out stage observations during evaluation on the color-change task. That would give the reproduced method privileged rollout state unavailable to a future method and would invalidate refreshed scores if left in place.

## Fixes Applied

- Cleaned `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/DIRECTION.md` to preserve method-agnostic separation for from-scratch agents.
- Renamed `sequence_tokens` to `action_horizon_units` across evaluation code and score files.
- Recomputed `scoring/scores.json` from the train/test evaluated slices so every scored experiment includes `success_rate`, `press_accuracy`, `mean_press_error`, `gripper_timing_error`, and `action_horizon_units`.
- Set `mean_press_error` as the primary metric in `reference.json` because it discriminates method quality after success saturates on this compact task.
- Added notes in `reference.json` explaining paper-reported success values versus benchmark-added constraint metrics.
- Updated `.gitignore` so the small procedural `.npz` benchmark files under `data/` are tracked.
- Ran `python validate.py --compare` and Python compile checks successfully.
- Removed held-out `test_stage_obs` from generated benchmark files and from `method/train_mgp.py` evaluation. MGP-Short and MGP-Long now score from the same initial observation artifact that future methods receive.
- Bumped the procedural dataset version so the next compute job regenerates data and score artifacts with the corrected interface.

## Final Judgment

Final sign-off is pending the refresh job after the leakage fix. The previously completed `core_claim_plus` result remains useful context, but the current source tree has changed in a way that requires regenerated artifacts before this verifier should mark the gym done.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: score artifacts must be refreshed after the final-verifier leakage fix; full robotics benchmark reproduction remains out of scope.
