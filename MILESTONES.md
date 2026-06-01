# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 16:58] - method_runs
- Existing MGP implementation trains and evaluates end-to-end on the scaled non-Markovian button task.
- Previous artifact scores showed MGP-Long solving the sequence task while memoryless and short-horizon controllers failed.

### [2026-06-01 17:05] - method_runs
- Updated the masked generative transformer to use explicit observation cross-attention followed by action-token self-attention, matching the paper's MGT structure more closely.
- Submitted a retraining job before claiming `core_claim` for the revised implementation.

### [2026-06-01 17:24] - core_claim
- Fresh compute job `02770381-bdd` completed successfully with the revised cross-attention MGT.
- MGP-Long achieved 0.705 success on the scaled non-Markovian Button Press On/Off task, while `mgp_short` and `memoryless_short` remained at 0.0.
- The result supports the core claim that long-horizon masked generative refinement preserves hidden sequence progress where short-horizon replanning fails.

### [2026-06-01 17:45] - core_claim
- Added a second compact non-Markovian button setting corresponding to the paper's Button Press Color Change task family.
- Updated scripts and scoring so the next job evaluates both non-Markovian settings from prediction artifacts.

### [2026-06-01 17:11] - core_claim
- Continuation audit confirmed the implementation still contains the paper's scaled MGP computation: VQ action tokenization, conditional masked token modeling, parallel masked sampling, and confidence-based long-horizon token refinement.
- `eval/` remains artifact-based and independent of `method/`; `python validate.py --compare`, shell syntax checks, and Python compile checks passed.
- Existing job `02770381-bdd` is sufficient to restore `core_claim`; the pending submit will try to extend coverage to the second non-Markovian button setting.

### [2026-06-01 17:16] - core_claim
- Fixed audit issues before submission: evaluation now loads fixed targets from benchmark data instead of trusting prediction artifacts, and prediction artifacts no longer include labels.
- Replaced the placeholder color-change variant with a stateful color-cycle task matching the paper's Button Press Color Change rule.
- Kept the milestone at `core_claim` until the expanded two-setting job produces fresh `scores.json` entries for both experiments.

### [2026-06-01 17:21] - core_claim_plus
- Compute job `48fc9f7e-807` completed successfully and passed `python validate.py --compare`.
- Reproduced the non-Markovian Button Press On/Off pattern: `mgp_long` reached 1.0 success, while `mgp_short` and `memoryless_short` stayed at 0.0.
- Reproduced the non-Markovian Button Press Color Change pattern: `mgp_long` reached 1.0 success, while `mgp_short` and `memoryless_short` stayed at 0.0.

### [2026-06-01 17:55] - core_claim_plus
- Packaging audit found that the default evaluator omitted two declared constraint metrics from `scores.json`.
- Added artifact-derived `press_accuracy` and `gripper_timing_error` metrics and submitted a CPU refresh job to regenerate score files inside the container.

### [2026-06-01 18:12] - core_claim_plus
- Final verification repaired the scoring contract: score files now include the added constraint metrics, the action-horizon metric is method-neutral, and `mean_press_error` is the primary ranking metric for train/test discrimination.
- `python validate.py --compare` and Python compile checks pass after the scoring and documentation cleanup.
- The workspace is ready as a compact synthetic MGP research gym, with the limitation that full robotics benchmarks remain unreproduced.

### [2026-06-01 18:20] - core_claim_plus
- Tightened the method implementation before final sign-off: EMA action-token codebook updates with inactive-code reset, 2 cross-attention plus 2 self-attention MGT structure, and updated-observation conditioning during MGP-Long refinement.
- Restored `scripts/run.sh` to run download, baselines, MGP training, artifact evaluation, train/test scoring, and validation end-to-end.
- Submitting a refresh job so scores come from the strengthened implementation rather than stale artifacts.
