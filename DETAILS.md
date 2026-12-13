# Overview

- **Paper ID:** 2512.09101
- **Title:** Masked Generative Policy for Robotic Control
- **Domain:** Visuomotor imitation learning / robotic manipulation
- **TL;DR:** The paper studies fast and robust generative policies for robot manipulation, aiming to improve task success while reducing inference latency and preserving long-horizon adaptability.

## Short Summary

The paper addresses visuomotor imitation learning from expert demonstrations, where a robot must generate continuous control actions from sensory observations and robot state. Existing diffusion and autoregressive policies can be accurate, but diffusion sampling is slow and autoregressive decoding scales poorly with sequence length. The proposed method uses a discrete action representation and a conditional masked generative policy to generate and refine action sequences efficiently. Reported results cover 150 simulated tasks across Meta-World, LIBERO-90, and LIBERO-Long, plus challenging missing-observation, dynamic, non-Markovian, and real-world settings.

## Key Results

- On 50 single-task Meta-World tasks, the reported average success rate is 0.637 with 3 ms per-step inference and 135 ms per-sequence inference.
- On LIBERO-90 multi-task training, the reported average success rate is 0.889 with lower per-step latency than autoregressive baselines.
- On long-horizon and robustness settings, the paper reports improved success on LIBERO-Long, missing-observation Meta-World, dynamic Meta-World, and two non-Markovian button-press tasks.
- This gym reproduces the paper's non-Markovian button-press claim (Table 5) in a closed-loop 2-D tabletop simulator with coloured point-cloud observations and random continuous layouts, plus a third experiment that transfers the paper's dynamic-object and missing-observation robustness setting (Table 4) to the same task. On the hidden test (600 episodes per experiment), the reproduced MGP-Long reaches about 0.84 success on On/Off and Color Change against 0.0 and about 0.41 for MGP-Short and 0.0 for a Markovian behaviour-cloning baseline; the dynamic experiment is far from solved (about 0.15). See HARDENING.md for seed noise and the shortcut checks.

---

# Problem Definition

## Research Question

Can a visuomotor imitation-learning policy generate robot action sequences that are both successful and fast enough for closed-loop control, while remaining robust when observations are missing, environments change during execution, or task progress is not fully observable from the current frame?

## Why It Matters

Robots executing manipulation tasks need low-latency decisions, high success rates, and enough temporal consistency to handle long-horizon behavior. A good solution would make learned policies more practical for real-time manipulation than slow iterative samplers or short-context controllers.

## Success Criteria

A successful solution should achieve high task success on standard simulated manipulation benchmarks, keep inference latency low per control step and per planned sequence, and maintain performance under partial observability, dynamic scene changes, and non-Markovian task structure.

## In This Gym

The gym asks the non-Markovian part of this question in a compact closed-loop simulator: a policy sees a coloured point cloud and the robot state each step and must press four buttons in a fixed colour order, although the scene does not show how far the sequence has progressed. A third experiment adds sliding buttons and blocks of missing observations. Latency is not scored (hardware differs between runs); success and the press-error constraints are.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces Masked Generative Policy (MGP), a visuomotor imitation-learning framework that represents action sequences as discrete tokens and uses conditional masked generation to produce and refine robot actions efficiently.

## Approach

The method trains in two stages. First, a VQ-VAE action tokenizer maps continuous action sequences into discrete latent tokens and decodes them back into actions. Second, a conditional masked generative transformer learns to reconstruct corrupted action-token sequences from observations and robot state.

For short-horizon control, the policy predicts action tokens in parallel from the current conditioning context, estimates token confidence from the output probabilities, masks low-confidence tokens, and refines them in a small number of passes. For long-horizon control, the policy first predicts a full future token sequence, executes a prefix, then uses new observations to estimate confidence over unexecuted tokens and selectively refine uncertain future tokens while retaining executed history and high-confidence future segments.

## Main Claims

Primary claims:

- The masked generative formulation improves success while reducing inference latency relative to diffusion and autoregressive visuomotor policies on standard manipulation benchmarks.
- The long-horizon variant improves robustness in missing-observation, dynamic, and non-Markovian settings by maintaining a coherent future plan while allowing targeted online updates.

Secondary claims:

- The method is lightweight compared with DP3, with roughly 7M parameters reported versus roughly 262M for DP3.
- Two-stage tokenization introduces negligible action reconstruction error in the reported setting.
- The confidence scores used for refinement are meaningful: low-confidence tokens change more often when resampled and correspond to difficult or changing parts of the trajectory.

---

# Evaluation

## Metrics (scored by this gym)

Every policy is rolled out closed loop in the button simulator; the evaluator records every press and computes, per experiment:

- **success_rate** (higher is better, primary): fraction of episodes in which all four buttons were pressed in the required order within the horizon (128 steps), with no wrong press. This is the paper's metric.
- **ordered_press_fraction** (higher is better, constraint): mean fraction of the four required presses completed in order before the episode ended or failed.
- **wrong_press_rate** (lower is better, constraint): fraction of episodes with a press on a button that was not the next required one (this ends the episode's chance of success).

A policy that crashes, hangs, returns a wrong shape or non-finite actions, is registered twice or is missing from an experiment receives the worst value of every metric of that experiment (0, 0, 1). Latency is reported by the paper but not scored here, because hardware differs across runs.

Experiment weights in the overall ranking: On/Off 0.3, Color Change 0.3, Dynamic 0.4.

## Baselines and Targets

Paper targets (Table 5, non-Markovian button press, 20 rollouts): MGP-Long 1.00 on both tasks; DP3, QueST and MGP-Short 0.00. Paper Table 4 (Meta-World): dynamic objects MGP-Long 0.436, MGP w/o SM 0.396, MGP-Full-Seq 0.10; observation missing (p = 0.35) MGP-Long 0.525, w/o SM 0.477, Full-Seq 0.34. The paper's other benchmarks (Meta-World 50 tasks, LIBERO-90, LIBERO-Long, real robot) are not part of this gym.

Gym reference (hidden test, seed 11): `mgp_long` 0.843 / 0.838 / 0.148 success on On/Off / Color Change / Dynamic; `mgp_short` 0.0 / 0.41 / 0.0; `bc_markov` (Markovian point-cloud behaviour cloning, the gym's stand-in for DP3) 0.0 on all three.

## Evaluation Protocol

- Train data: 5000 expert demonstrations per experiment (`data/demos/<experiment>.npz`: per-step states, actions, button layouts and where each button actually registers a press). Nothing else may be used for training.
- Visible train slice: 300 fixed episodes per experiment (`eval/train/episodes/`), scored by `bash scripts/evaluate_train.sh` into `scoring/scores_train.json`.
- Hidden test: 600 episodes per experiment drawn from a private distribution of layouts and press points; `bash scripts/evaluate_test.sh` (no arguments) scores every policy registered under `outputs/` or `checkpoints/` and writes `scoring/scores_test.json`. It never retrains anything.
- Submission interface: a `policy.json` next to the checkpoint registers one or more policy commands for one experiment; the evaluator starts each command as a subprocess and drives it step by step (reset / step / close messages; see `eval/train/evaluate.py` and `data/policy_io.py`). All episodes of an experiment run as one batch. Each step the policy receives the point cloud, the robot state and an `obs_valid` flag (False when the observation is withheld) and returns an absolute end-effector target and a press command for every episode.
- Policies must not read files under `eval/test/`; the hidden-test evaluator hides its private data while policies run.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

- 2026-06-01: Filled placeholder briefing and scoring guidance from `paper/2512.09101.md`. No method or evaluation code has been implemented yet.
- 2026-06-01: Implemented a scaled MGP pipeline with VQ action tokenizer, masked generative transformer, MGP-Short, MGP-Long adaptive refinement, baseline artifacts, and artifact-based evaluator. Submitting a smoke job before claiming `method_runs`.
- 2026-06-01: GPU smoke job `cf413aa0-0f5` completed successfully. The actual MGP pipeline ran end to end and wrote `scoring/scores.json`, but learned policies scored 0.0 success, so this is `method_runs` rather than `core_claim`.
- 2026-06-01: Longer deterministic training job `d33d9d65-4d6` completed successfully. MGP variants reached 0.561 success versus 0.0 for the memoryless baseline and 1.0 for the oracle planner on the non-Markovian sequence task, supporting the core claim at scaled benchmark size.
- 2026-06-01: Higher-capacity tokenizer job `b59d78d5-c7c` completed successfully. MGP variants reached 1.0 success with mean press error 0.011 while preserving the 8-token horizon; the memoryless baseline stayed at 0.0 success and the oracle was 1.0.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-01 16:58] - method_runs
- Existing MGP implementation trains and evaluates end-to-end on the scaled non-Markovian button task.
- Previous artifact scores showed MGP-Long solving the sequence task while memoryless and short-horizon controllers failed.

### [2026-06-01 17:05] - method_runs
- Updated the masked generative transformer to use explicit observation cross-attention followed by action-token self-attention, matching the paper's MGT structure more closely.
- Submitting a retraining job before claiming `core_claim` for this revised implementation.

### [2026-06-01 17:20] - method_runs
- Audited method, data, baseline, evaluation, scripts, scoring, and environment files.
- The reproduction is algorithmically recognizable as scaled MGP, and evaluation remains artifact-based and separated from `method/`.
- Keeping milestone at `method_runs` until a fresh compute job confirms scores from the revised cross-attention implementation.

### [2026-06-01 17:24] - core_claim
- Fresh compute job `02770381-bdd` completed successfully with the revised cross-attention MGT.
- MGP-Long achieved 0.705 success on the non-Markovian button sequence, while `mgp_short` and `memoryless_short` remained at 0.0.
- The result supports the core claim that long-horizon masked generative refinement preserves hidden sequence progress where short-horizon replanning fails.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.1h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 18:25] - core_claim_plus
- Packaging audit found that the default evaluator omitted two declared constraint metrics from `scores.json`.
- Added artifact-derived `press_accuracy` and `gripper_timing_error` metrics and submitted a CPU refresh job to regenerate score files inside the container.

### [2026-06-01 18:12] - core_claim_plus
- Final verification repaired the scoring contract: score files now include the added constraint metrics, the action-horizon metric is method-neutral, and `mean_press_error` is the primary ranking metric for train/test discrimination.
- `python validate.py --compare` and Python compile checks pass after the scoring and documentation cleanup.
- The workspace is ready as a compact synthetic MGP research gym, with the limitation that full robotics benchmarks remain unreproduced.

### [2026-06-01 18:20] - core_claim_plus
- Tightened the method implementation before final sign-off: EMA action-token codebook updates with inactive-code reset and 2 cross-attention plus 2 self-attention MGT structure.
- Restored `scripts/run.sh` to run download, baselines, MGP training, artifact evaluation, train/test scoring, and validation end-to-end.
- Submitting a refresh job so scores come from the strengthened implementation rather than stale artifacts.

### [2026-06-01 17:55] - core_claim_plus
- Final verification found that the pending strengthened trainer could use precomputed held-out stage observations during evaluation.
- Removed that privileged evaluation signal and bumped the procedural dataset version so compute regenerates data without held-out stage observations.
- Submitting a refresh job before final sign-off so score files are regenerated by the corrected method interface.

### [2026-06-01 18:40] - core_claim_plus
- Refresh job `82f13e8c-258` completed successfully after the leakage fix and passed `python validate.py --compare`.
- Regenerated data archives no longer contain held-out `test_stage_obs`; evaluation uses artifact predictions and fixed benchmark labels only.
- Corrected scores still support the reproduced claim on both compact settings: `mgp_long` reached 1.0 success, while `mgp_short` and `memoryless_short` remained at 0.0.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.5h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 18:25] - core_claim_plus
- Packaging audit found that the default evaluator omitted two declared constraint metrics from `scores.json`.
- Added artifact-derived `press_accuracy` and `gripper_timing_error` metrics and submitted a CPU refresh job to regenerate score files inside the container.

### [2026-06-01 18:12] - core_claim_plus
- Final verification repaired the scoring contract: score files now include the added constraint metrics, the action-horizon metric is method-neutral, and `mean_press_error` is the primary ranking metric for train/test discrimination.
- `python validate.py --compare` and Python compile checks pass after the scoring and documentation cleanup.
- The workspace is ready as a compact synthetic MGP research gym, with the limitation that full robotics benchmarks remain unreproduced.

### [2026-06-01 18:20] - core_claim_plus
- Tightened the method implementation before final sign-off: EMA action-token codebook updates with inactive-code reset and 2 cross-attention plus 2 self-attention MGT structure.
- Restored `scripts/run.sh` to run download, baselines, MGP training, artifact evaluation, train/test scoring, and validation end-to-end.
- Submitting a refresh job so scores come from the strengthened implementation rather than stale artifacts.

### [2026-06-01 17:55] - core_claim_plus
- Final verification found that the pending strengthened trainer could use precomputed held-out stage observations during evaluation.
- Removed that privileged evaluation signal and bumped the procedural dataset version so compute regenerates data without held-out stage observations.
- Submitting a refresh job before final sign-off so score files are regenerated by the corrected method interface.

### [2026-06-01 18:40] - core_claim_plus
- Refresh job `82f13e8c-258` completed successfully after the leakage fix and passed `python validate.py --compare`.
- Regenerated data archives no longer contain held-out `test_stage_obs`; evaluation uses artifact predictions and fixed benchmark labels only.
- Corrected scores still support the reproduced claim on both compact settings: `mgp_long` reached 1.0 success, while `mgp_short` and `memoryless_short` remained at 0.0.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1.2h | **GPU**: 0.9h
- **Jobs**: 14 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-01 18:25] - core_claim_plus
- Packaging audit found that the default evaluator omitted two declared constraint metrics from `scores.json`.
- Added artifact-derived `press_accuracy` and `gripper_timing_error` metrics and submitted a CPU refresh job to regenerate score files inside the container.

### [2026-06-01 18:12] - core_claim_plus
- Final verification repaired the scoring contract: score files now include the added constraint metrics, the action-horizon metric is method-neutral, and `mean_press_error` is the primary ranking metric for train/test discrimination.
- `python validate.py --compare` and Python compile checks pass after the scoring and documentation cleanup.
- The workspace is ready as a compact synthetic MGP research gym, with the limitation that full robotics benchmarks remain unreproduced.

### [2026-06-01 18:20] - core_claim_plus
- Tightened the method implementation before final sign-off: EMA action-token codebook updates with inactive-code reset and 2 cross-attention plus 2 self-attention MGT structure.
- Restored `scripts/run.sh` to run download, baselines, MGP training, artifact evaluation, train/test scoring, and validation end-to-end.
- Submitting a refresh job so scores come from the strengthened implementation rather than stale artifacts.

### [2026-06-01 17:55] - core_claim_plus
- Final verification found that the pending strengthened trainer could use precomputed held-out stage observations during evaluation.
- Removed that privileged evaluation signal and bumped the procedural dataset version so compute regenerates data without held-out stage observations.
- Submitting a refresh job before final sign-off so score files are regenerated by the corrected method interface.

### [2026-06-01 18:40] - core_claim_plus
- Refresh job `82f13e8c-258` completed successfully after the leakage fix and passed `python validate.py --compare`.
- Regenerated data archives no longer contain held-out `test_stage_obs`; evaluation uses artifact predictions and fixed benchmark labels only.
- Corrected scores still support the reproduced claim on both compact settings: `mgp_long` reached 1.0 success, while `mgp_short` and `memoryless_short` remained at 0.0.

### [2026-12-13] - core_claim_plus
- Final hardening iteration rebuilt the gym as a closed-loop button simulator with coloured point-cloud observations, random continuous layouts, private actuation points learnable only from the 5000 committed demonstrations per experiment, and a third experiment (sliding buttons + observation dropout) transferring the paper's Table 4 setting. See `HARDENING.md`.
- The paper's MGP algorithm is unchanged (VQ action tokenizers, masked generative transformer, MGP-Long confidence-based re-masking and refinement, MGP-Short). Hidden-test success: `mgp_long` 0.843 / 0.838 / 0.148 vs `mgp_short` 0.000 / 0.412 / 0.000 and `bc_markov` 0 on On/Off / Color Change / Dynamic: the paper's Table 5 direction holds (MGP-Short on Color Change is above the paper's 0.00; documented).

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
