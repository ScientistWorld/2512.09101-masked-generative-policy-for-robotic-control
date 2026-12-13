# Progress

## Current State (final hardening iteration, 2026-12)

The gym was rebuilt in the final iteration so that the hidden test rewards science (details, numbers and every shortcut check in `HARDENING.md`):

- **Task.** Closed-loop 2-D button simulator (`data/button_env.py`, byte-identical copies in `eval/train/` and `eval/test/`) with coloured point-cloud observations, random continuous layouts and three experiments: On/Off, Color Change (paper Table 5) and Dynamic (sliding buttons + blocked observation dropout, transfer of Table 4). Buttons register presses only at private actuation points (a smooth random field keyed by a secret in `eval/test/`), which the 5000 committed demonstrations per experiment reveal but observations do not.
- **Method.** Unchanged paper algorithm: VQ-VAE action tokenizers (long 128->32 tokens, short 16-step windows), masked generative transformer with point encoder, MGP-Long (2-iteration initial plan, posterior-confidence re-masking of 70% of unexecuted tokens, r = 2, execute 12) and MGP-Short (16-step chunks, execute 8), ablations `mgp_full_seq` and `mgp_wo_sm`; baseline `bc_markov`. Policies are served as subprocesses through `policy.json`.
- **Evaluators.** `eval/train` (300 committed episodes) and `eval/test` (600 private episodes per experiment) recompute every metric from the simulator's press log; failures and missing entries score the worst value.
- **Reference (hidden test, seed 11).** `mgp_long` success 0.843 / 0.838 / 0.148 (On/Off / Color Change / Dynamic); `mgp_short` 0.0 / 0.412 / 0.0; `bc_markov` 0.0 / 0.0 / 0.0.
- **Seed noise and variants (hidden test, seeds 11-13).** Seed std of `mgp_long` success 0.021 / 0.008 / 0.009. MGP-Short minus MGP-Long (paired) -0.852 / -0.441 / -0.155; Full-Seq minus Long on Dynamic -0.042 (every seed). Planning once on the static tasks while keeping MGP-Long on Dynamic is a better variant (+0.079 rank A, paired std 0.015). Smart masking does not help in this gym (w/o SM +0.006 on Dynamic, within noise), unlike the paper.
- **Known deviation.** In the closed-loop Color Change task MGP-Short succeeds about 41% of the time (paper: 0.00), because every stage has a distinct colour multiset and only which of two same-coloured buttons is the original is ambiguous; the paper's 0.00 for it is kept in `reference.json` under `_paper_table5` (not comparable with this variant) instead of `results`. The direction of the paper's claim (Long >> Short) holds.

Everything below is the history of earlier iterations on the previous open-loop gym.

## What Works

- Initial paper briefing and scoring scaffold have been filled from `paper/2512.09101.md`.
- Implemented a scaled MGP reproduction: VQ-VAE action tokenizer, masked token transformer, two-pass MGP-Short sampling, MGP-Long adaptive low-confidence token refinement, and a memoryless baseline on a non-Markovian button-sequence benchmark.
- `scripts/run.sh` now runs dataset generation, baseline generation, MGP training, artifact-based evaluation, and validation.
- The MGT implementation has been tightened to match the paper's computation: action tokens cross-attend to observation embeddings before self-attention over the token sequence.
- Added a second scaled non-Markovian button variant so the next job can test the core effect on both the paper's Button Press On/Off and Button Press Color Change task families.

## Results

- GPU smoke job `cf413aa0-0f5` completed with exit code 0.
- `memoryless_short`: success_rate 0.0, mean_press_error 1.2803.
- `oracle_planner`: success_rate 1.0, mean_press_error 0.0, confirming the evaluator and task labels are meaningful.
- `mgp_short`, `mgp_long`, and `mgp_full_once`: success_rate 0.0 after the short smoke training. Their mean press errors around 0.52 show partial geometric learning but not enough sequence accuracy for the core claim.
- Longer deterministic training job `d33d9d65-4d6` completed with exit code 0 and passed `validate.py --compare`.
- `mgp_short`, `mgp_long`, and `mgp_full_once`: success_rate 0.5605, mean_press_error 0.0752, action_horizon_units 8.0. This beats the memoryless baseline while preserving the same compressed action horizon, so the reproduction has reached `core_claim`.
- Higher-capacity tokenizer job `b59d78d5-c7c` completed with exit code 0 and passed `validate.py --compare`.
- Initial higher-capacity scoring incorrectly treated `mgp_short` as a full-horizon plan, which conflicts with the paper's non-Markovian protocol. The method code now evaluates `mgp_short` as a short-horizon closed-loop policy that repeatedly replans from the same aliased observation and executes only the first short clip.
- Corrected expected outcome for the scaled benchmark: `mgp_long` should match the oracle on success, while `memoryless_short` and corrected `mgp_short` should fail on the hidden-progress sequence.
- Tokenizer test L1 was 0.0335 and masked-transformer token accuracy reached 1.0 in the final run.
- Fresh cross-attention job `02770381-bdd` completed with exit code 0 and passed `validate.py --compare`.
- Revised MGP-Long: success_rate 0.7051, mean_press_error 0.0068, action_horizon_units 8.0.
- Revised MGP-Short: success_rate 0.0, mean_press_error 1.2816, action_horizon_units 8.0.
- The reproduced core effect holds after the MGT architecture correction: long-horizon masked refinement succeeds substantially more often than short-horizon replanning on the hidden-progress task.
- Continuation audit on 2026-06-01 restored `core_claim`: method code implements the scaled MGP algorithm, evaluation reads artifacts independently from `method/`, and lightweight validation checks passed.
- A follow-up audit found two issues in the pending expansion, both fixed before submission: `eval/` no longer trusts `test_targets` stored in prediction artifacts, and the Color Change procedural task now implements per-button color cycling with targets based on initial colors.
- Expanded compute job `48fc9f7e-807` completed with exit code 0 and passed `validate.py --compare`.
- Final non-Markovian Button Press On/Off scores: `mgp_long` success_rate 1.0, mean_press_error 0.0114; `mgp_short` success_rate 0.0; `memoryless_short` success_rate 0.0; `oracle_planner` success_rate 1.0.
- Final non-Markovian Button Press Color Change scores: `mgp_long` success_rate 1.0, mean_press_error 0.0083; `mgp_short` success_rate 0.0; `memoryless_short` success_rate 0.0; `oracle_planner` success_rate 1.0.
- The reproduction has reached `core_claim_plus`: the paper's long-horizon non-Markovian claim holds on two compact task variants adapted from Table 5.
- Final verification added missing artifact-derived constraint metrics (`press_accuracy`, `gripper_timing_error`, and `action_horizon_units`) to the default evaluator, renamed the horizon metric to be method-neutral, and set `mean_press_error` as the primary ranking metric because binary success saturates on the compact benchmark.
- Paper-fidelity patch prepared for the next compute job: the tokenizer now uses EMA codebook updates with inactive-code resets, the MGT default is 2 cross-attention plus 2 self-attention layers, and `scripts/run.sh` now retrains baselines and MGP end-to-end before evaluation.
- Final verification found one important issue in the pending patch before it was run: the trainer could consume precomputed held-out stage observations during evaluation. That privileged signal has been removed; held-out evaluation now uses only the initial observation artifact available to every method.
- Corrected refresh job `82f13e8c-258` completed with exit code 0. It regenerated data, retrained the EMA/2+2 MGP configuration, produced train/test scores, and passed `python validate.py --compare`.
- Post-fix scores: On/Off `mgp_long` success_rate 1.0 and mean_press_error 0.0063 versus `mgp_short` success_rate 0.0; Color Change `mgp_long` success_rate 1.0 and mean_press_error 0.0084 versus `mgp_short` success_rate 0.0.

## Remaining

- Additional paper settings remain unreproduced: Meta-World, LIBERO-90, LIBERO-Long, missing-observation, dynamic-task, and real-robot experiments.
- Further milestone progress would require standing up substantially larger robotics simulators/datasets or new compact substitutes for the robustness and ablation sections.

## Issues

- Login-node Python does not have NumPy installed, so local artifact smoke tests cannot run without violating the dependency policy. The compute container installs NumPy and PyTorch through `environment/setup.sh`.
- Continuation audit on 2026-06-01 found the implementation and evaluation structure sound, but no completed job artifact after the cross-attention MGT update. Existing `scoring/scores.json` is therefore treated as stale until the submitted job retrains and rewrites outputs.
- Job `02770381-bdd` resolved the stale-artifact issue by retraining and rewriting `outputs/mgp/predictions.npz` and `scoring/scores.json`.
- On 2026-06-01 the scoring keys were split from one aggregate non-Markovian experiment into two explicit experiments. The old score was retained under `nonmarkovian_button_onoff`; `nonmarkovian_button_color_change` will be populated by the next compute job.
- The previous expanded `action.yaml` did not correspond to a new completed job directory, so this turn leaves the expanded two-setting run as the next submitted job.
- The bare login-node Python still lacks NumPy, so local data-generation smoke tests cannot execute here. The compute container installs NumPy through `environment/setup.sh`, and the small generated benchmark datasets are now tracked under `data/` so fresh clones can evaluate immediately.
- Job `48fc9f7e-807` resolved the two-experiment scoring gap and produced complete scores for every experiment listed in `scoring/TARGETS.md`.
- Final verification recomputed `scoring/scores.json` from the evaluated train/test slices after adding constraint metrics; `python validate.py --compare` passes.
- Job `82f13e8c-258` resolved the stale-score issue after the EMA tokenizer and final-verifier leakage fix. The regenerated color-change data archive contains `train_stage_obs` for training augmentation but no held-out `test_stage_obs`.

## Deviations from Paper

- The paper evaluates on Meta-World, LIBERO, and custom robot tasks with visual/point-cloud observations. This reproduction uses a procedural non-Markovian button-press task with compact layout observations because the original robotics simulators, demonstrations, and visual encoders are too large to stand up before the first smoke job. The method itself is preserved: action VQ tokenization, conditional masked token modeling, Gumbel parallel sampling, confidence-based re-masking, and long-horizon executed-token refinement.
- The paper uses larger hyperparameters such as 1024-code tokenizers and 256-dimensional transformers. The final scaled run uses 256 codes, 64-dimensional action codes, and a 160-dimensional transformer hidden size to fit the available budget while preserving the tokenizer-plus-masked-generation computation.
- The compact Color Change task preserves the paper's stateful rule with four distinct initial colors and the yellow -> red -> green -> blue -> off cycle, but it represents observations as button-state one-hot vectors rather than camera or point-cloud observations.
