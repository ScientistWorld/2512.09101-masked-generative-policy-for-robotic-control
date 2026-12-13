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
