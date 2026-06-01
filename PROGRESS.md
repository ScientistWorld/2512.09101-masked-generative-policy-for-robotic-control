# Progress

## What Works

- Initial paper briefing and scoring scaffold have been filled from `paper/2512.09101.md`.
- Implemented a scaled MGP reproduction: VQ-VAE action tokenizer, masked token transformer, two-pass MGP-Short sampling, MGP-Long adaptive low-confidence token refinement, and a memoryless baseline on a non-Markovian button-sequence benchmark.
- `scripts/run.sh` now runs dataset generation, baseline generation, MGP training, artifact-based evaluation, and validation.

## Results

- GPU smoke job `cf413aa0-0f5` completed with exit code 0.
- `memoryless_short`: success_rate 0.0, mean_press_error 1.2803.
- `oracle_planner`: success_rate 1.0, mean_press_error 0.0, confirming the evaluator and task labels are meaningful.
- `mgp_short`, `mgp_long`, and `mgp_full_once`: success_rate 0.0 after the short smoke training. Their mean press errors around 0.52 show partial geometric learning but not enough sequence accuracy for the core claim.
- Longer deterministic training job `d33d9d65-4d6` completed with exit code 0 and passed `validate.py --compare`.
- `mgp_short`, `mgp_long`, and `mgp_full_once`: success_rate 0.5605, mean_press_error 0.0752, sequence_tokens 8.0. This beats the memoryless baseline while preserving the same compressed action horizon, so the reproduction has reached `core_claim`.

## Remaining

- Improve the tokenizer reconstruction bottleneck. The transformer token accuracy was about 0.998, so the next run increases codebook/code dimensions and logs tokenizer test L1 before evaluation.
- Add another task setting only after the single-setting success is closer to the oracle.

## Issues

- Login-node Python does not have NumPy installed, so local artifact smoke tests cannot run without violating the dependency policy. The compute container installs NumPy and PyTorch through `environment/setup.sh`.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

- The paper evaluates on Meta-World, LIBERO, and custom robot tasks with visual/point-cloud observations. This reproduction uses a procedural non-Markovian button-press task with compact layout observations because the original robotics simulators, demonstrations, and visual encoders are too large to stand up before the first smoke job. The method itself is preserved: action VQ tokenization, conditional masked token modeling, Gumbel parallel sampling, confidence-based re-masking, and long-horizon executed-token refinement.
- The paper uses larger hyperparameters such as 1024-code tokenizers and 256-dimensional transformers. The smoke job uses 64 codes and 128 hidden units to verify the pipeline within a short test run. Scaling these back up is the next step after `method_runs`.
