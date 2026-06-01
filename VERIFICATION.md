# Verification Report

## Initial Assessment

The claimed `core_claim_plus` milestone was justified. The workspace contains a scaled implementation of the paper's Masked Generative Policy method, and completed results show the long-horizon variant solving two compact non-Markovian button tasks while the short-horizon and memoryless baselines fail. Evaluation is artifact-based and independent of `method/`.

## Issues Found

- Minor: method-agnostic documentation still contained template text and one high-level direction document leaked implementation-specific details.
- Minor: `scores.json` was stale after adding constraint metrics, so the default scored artifact did not fully match the target metric set.
- Minor: the old `sequence_tokens` metric name was tied to the reproduced method rather than the problem-level horizon constraint.
- Minor: binary `success_rate` saturated on the compact benchmark and was a weak train/test primary metric.
- Minor: small generated benchmark datasets in `data/` were ignored instead of tracked, even though they fit in git.

## Fixes Applied

- Cleaned `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/DIRECTION.md` to preserve method-agnostic separation for from-scratch agents.
- Renamed `sequence_tokens` to `action_horizon_units` across evaluation code and score files.
- Recomputed `scoring/scores.json` from the train/test evaluated slices so every scored experiment includes `success_rate`, `press_accuracy`, `mean_press_error`, `gripper_timing_error`, and `action_horizon_units`.
- Set `mean_press_error` as the primary metric in `reference.json` because it discriminates method quality after success saturates on this compact task.
- Added notes in `reference.json` explaining paper-reported success values versus benchmark-added constraint metrics.
- Updated `.gitignore` so the small procedural `.npz` benchmark files under `data/` are tracked.
- Ran `python validate.py --compare` and Python compile checks successfully.

## Final Judgment

This workspace is ready to serve as a research gym in both improve and from-scratch modes. The main limitation is scale: it reproduces the central non-Markovian long-horizon claim on compact procedural substitutes, not the full Meta-World, LIBERO, or real-robot benchmarks.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact procedural data only; full robotics benchmark reproduction remains out of scope.
