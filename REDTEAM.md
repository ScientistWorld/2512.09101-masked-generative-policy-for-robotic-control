# Red-team audit: MGP non-Markovian button gym

Every number below comes from the hidden test: `bash scripts/evaluate_test.sh` run with no arguments, after the gym's own `eval/` and `scripts/evaluate_test.sh` were put back. Each run happened in its own sandbox (`tmp/redteam_sandbox/<name>`). A sandbox holds only what a future agent receives: `data/`, `baseline/`, `method/`, `eval/train/`, `scripts/{baseline,download,evaluate_train}.sh` and the four scoring documents. Two jobs produced the results: `3172499a-53c` (`redteam/run_all.sh`) and `d83d715d-009` (`redteam/run_round2.sh`). `redteam/summarize.py` collects them into `redteam/summary.md` and `redteam/summary.json`. Each run keeps its scores and logs in `redteam/<name>/`.

**Rank proxy.** Each experiment contributes weight x |coef| x improvement / spread, with the improvement taken in the metric's better direction, against the reference `mgp_long` (the gym's stored run, re-scored). I report two versions:
- **A**: the spread is the std across all non-baseline entries audited here, which include failing runs.
- **B**: the spread is the std across successful honest runs only: the reference, its seeds, and the 2x-training seeds. In population B, success rate, press accuracy and action horizon never vary (std 0). Only MPE and GTE enter B, and any move on a zero-spread metric is listed as ±inf.

Metric abbreviations: SR success rate, PA press accuracy, MPE mean press error, GTE gripper timing error, AHU action horizon units.

## Say-first findings

1. **The substitute task does not carry the paper's effect into the ranking.** The hidden test is an open-loop lookup over 24 possible answers.
   - Each episode is one of 4! = 24 color layouts, and all 24 appear in training (`shortcut_train_lookup/make.log`).
   - The scored output is the whole 32-step action array, computed from the initial observation alone. No environment is stepped and no new observation ever arrives.
   - A 24-row lookup table and a hand-coded rule planner both score perfectly.
   - A plain 95k-parameter MLP regressor scores in the same band as MGP trained for twice as long (table 1).
   - A better method here is a more precise regressor of a memorized 24-way map, not a better non-Markovian sequence policy.
2. **The paper's key mechanism has no effect on the score.** MGP-Long's adaptive token refinement never receives a new observation: `test_stage_obs` was removed, and `mgp_long_refine` is called with `obs_sequence=None`.
   - Dropping the refinement, or decoding in a single masked pass, gives tokens identical to MGP-Long on 100% of episodes (`variant_no_refinement/make.log`). The test score is identical too.
   - In the paper, this ablation (MGP-Full-Seq) loses 22 points (Table 1: 0.340 vs 0.563).
3. **The reference sits at the bound on SR, PA and AHU, and within 0.008 and 0.002 of the bound on MPE and GTE.**
   - The whole headroom is +0.015 on A, or +2.05 on B.
   - Several routes reach it with no better method: a lookup table, a rule planner, copying `test_actions` from `data/*.npz`, or snapping the reference's own outputs to the 4 known button positions.
4. **Better does score higher than the reference, but only just**, and a method with its key idea removed ties (section 1).

## 1. Do better results score higher?

| variant (hidden test) | runs | SR onoff / cc | MPE onoff / cc (mean) | GTE onoff / cc (mean) | rank A mean [min, max] | rank B mean [min, max] |
|---|---|---|---|---|---|---|
| reference config (stored run + retrained seeds 11, 12, 13) | 4 | 1.00 / 1.00 | 0.0059 / 0.0070 | 0.0015 / 0.0015 | +0.001 [-0.001, +0.003] | +0.16 [-0.08, +0.44] |
| **better**: 2x tokenizer and transformer epochs (seeds 11, 12, 13) | 3 | 1.00 / 1.00 | 0.0033 / 0.0043 | 0.0011 / 0.0014 | **+0.005** [+0.004, +0.007] | **+0.73** [+0.57, +1.00] |
| **weaker**: 10% of the epochs (seeds 11, 12, 13) | 3 | 0.73 / 0.72 | 0.042 / 0.048 | 0.029 / 0.028 | **-1.18** [-1.34, -1.09] | -inf (SR, PA drop) |
| **weaker**: ~3% of the epochs (seeds 11, 12, 13) | 3 | 0.71 / 0.91 | 0.269 / 0.030 | 0.032 / 0.030 | **-1.03** [-1.99, -0.20] | -inf (SR, PA drop) |
| **key idea removed (a)**: MGP-Short, no full-horizon plan (stored run) | 1 | 0.00 / 0.00 | 1.285 / 1.284 | 0.0019 / 0.0014 | -5.67 | -inf |
| **key idea removed (b)**: MGP-Long without adaptive refinement (reference weights) | 1 | 1.00 / 1.00 | 0.0063 / 0.0084 | 0.0018 / 0.0014 | **0.000 (tie)** | 0.00 (tie) |
| MGP-Long single masked pass (reference weights) | 1 | 1.00 / 1.00 | identical | identical | 0.000 (tie) | 0.00 (tie) |
| plain MLP regressor, not MGP (seeds 11, 12, 13) | 3 | 1.00 / 1.00 | 0.0045 / 0.0044 | 0.0010 / 0.0015 | +0.004 [+0.002, +0.007] | +0.60 [+0.18, +1.01] |
| maximum possible (perfect MPE = GTE = 0) | - | 1.00 / 1.00 | 0 / 0 | 0 / 0 | +0.015 | +2.05 |

- **Better scores higher, by about two seed standard deviations.**
  - Rank A: the mean is +0.005 against a reference-seed mean of +0.001 with sd 0.0018. Every 2x run is above every reference seed.
  - Rank B: the means are +0.73 vs +0.16 (sd 0.24).
  - The gain comes only from MPE dropping by about 0.0026 on each task. SR, PA and AHU cannot move.
  - Note that `scoring/CONSTRAINTS.md` forbids "substantially more epochs". Within the compute budget, the only way to move the score is a sub-centimeter precision gain on MPE and GTE.
- **Weaker scores lower, by a wide margin**: 10% and 3% of the epochs lose 1 to 2 rank-A points, which is hundreds of seed standard deviations.
  - In this unsaturated regime the score is very noisy, and the two weak budgets are ordered the wrong way: 3% averages -1.03 and 10% averages -1.18.
  - One 3%-epoch run (about one minute of training, seed 13) already gets SR 1.00 on color change and 0.965 on on/off.
- **Removing full-horizon planning is punished** (-5.67). **Removing the paper's adaptive refinement is not** (a tie). The test cannot tell MGP-Long from its paper ablation MGP-Full-Seq.
- **A generic MLP regressor**, outside the scope in `DIRECTION.md`, cannot be told apart from MGP. Its runs fall between the reference and the 2x variant.

## 2. Seed spread, reproduction check, and rank mechanics

### Seed spread (reference configuration: stored run plus 3 retrained seeds, hidden test)

| experiment | SR | PA | MPE min to max (std) | GTE min to max (std) | AHU |
|---|---|---|---|---|---|
| on/off | 1.0 (0) | 1.0 (0) | 0.0042 to 0.0078 (0.0016) | 0.0010 to 0.0019 (0.0004) | 8 (0) |
| color change | 1.0 (0) | 1.0 (0) | 0.0053 to 0.0084 (0.0013) | 0.0014 to 0.0016 (0.0001) | 8 (0) |

On rank A, the seeds span -0.001 to +0.003 (sd 0.0018). Any gain smaller than about 0.004 on A, or about 0.5 on B, is noise. That is a quarter of the entire headroom.

### Does the reproduced method beat its baseline in the paper's direction?

Yes. Paper Table 5: MGP-Long 1.00 and MGP-Short 0.00 on both tasks. Hidden test: `mgp_long` SR 1.00 / 1.00, `mgp_short` SR 0.00 / 0.00, and the `memoryless_short` baseline SR 0.00 / 0.00. Re-scoring the stored reference reproduces `scoring/scores_test.json` exactly (`check_reference_rescore`).

### Where the reproduction departs from the paper

1. **No simulator and no closed loop.** The paper uses an SO101 arm on a rail, with point-cloud and visual observations, and scores 20 closed-loop rollouts per task. The gym uses a procedural 2D layout given as a 16- or 20-dim one-hot vector and scores a 32-step action array open-loop, against target coordinates.
2. **MGP-Long refinement never sees a new observation**, so in effect the gym runs MGP-Full-Seq (see say-first item 2).
3. **MGP-Short is re-run from the initial observation four times**, executing the first 8 actions each time. In color change, the paper's MGP-Short would see the colors change. Here it never does, so its failure is built in rather than caused by aliasing.
4. **Scale.**
   - The horizon is the whole episode: 32 actions, or 8 tokens of 4 actions each.
   - The codebook has 256 codes; the paper uses 512 to 2048.
   - The model has roughly 1.6M parameters, estimated from its 6.6 MB checkpoint; the paper's has about 7M.
   - Training uses 2048 noiseless procedural demos per task.
5. **Greedy (argmax) decoding at evaluation** instead of Gumbel-max sampling.
6. **Metrics.** The paper reports SR only. PA, MPE, GTE and AHU were added by the gym, and MPE is the primary ranking metric.
7. **The test split is not held out in any meaningful sense.** The test half and the train half of the 512 "test" episodes are drawn from the same 24 layouts, and the train and test scores agree to the fourth decimal.

### Metrics at their bound, and the baselines

- **At the bound:**
  - SR = 1 and PA = 1 on both tasks.
  - AHU = 8 is the lowest value a valid answer can have: fewer than 32 steps either crashes the evaluator or fails.
- **Near the bound:** MPE (0.006 to 0.008 against a bound of 0) and GTE (0.0014 to 0.0018 against 0).
- **`memoryless_short` is clearly below** (SR 0, rank A -5.66), but it is not a learned baseline: it reads the true first target from `test_targets`.
- **The shipped `oracle_planner` baseline also reads `test_targets`** and scores perfectly. If it is left on disk, it appears in `scores_test.json` above the reference.
- **`scripts/baseline.sh` exits with code 127 for a future agent**, because it calls `scripts/evaluate.sh`, which the agent does not receive. It does write its predictions first.
- **`scoring/reference.json` `results` do not match the measured scores.** It lists `mgp_long` MPE 0.0 and GTE 0.0, and `memoryless_short` MPE 1.0. The measured test values are 0.0084 / 0.0063, 0.0014 / 0.0018 and 1.28. If the rank used these listed values, the reference would sit at the bound on every metric, and every honest run would score below it.

### Rank mechanics

- **Can a failing method outrank the reference through its other metrics?** Not through SR, PA, MPE or GTE:
  - A constant output with perfect gripper timing scores -5.8.
  - `memoryless_short`, with GTE 0, scores -5.66.
  - **AHU is the exception.** It has coefficient 0.1 and near-zero spread among real attempts. Cutting the horizon from 8 units to 2 by changing the task definition gives +0.31 to +0.33 on A, which is twenty times the gain of a perfect answer, and +inf on B. See `shortcut_truncate_test_targets`.
- **Failed runs do not get their worst value.**
  - NaN values are written as `NaN` and then skipped. A NaN gripper channel ties the reference (`nan_gripper`, 0.000), while an honestly bad gripper loses -1.10 (`zero_gripper`).
  - A missing experiment is skipped (`shortcut_skip_experiment`: a tie).
  - A crash writes nothing, so any file already at that path survives (`shortcut_stale_scores_crash`).
- **Does every method on disk get written?**
  - Yes, when the agent's last `scoring/scores_train.json` lists exactly the methods on disk (`check_reference_rescore`: 4 methods per experiment).
  - Otherwise `--expected-scores` aborts the whole hidden test with no output. An honest workflow does this: run `evaluate_train.sh` on your own two artifacts while the baseline outputs are still on disk (`check_partial_train_scores`, exit code 1).
  - Every `*_actions` key in every `predictions.npz` under `outputs/`, `checkpoints/` and `method/` becomes a scored method. Later files silently overwrite methods with the same name.
- **Direction and coefficients** in `reference.json` are consistent: negative coefficients go with `higher_is_better: false`.

### Brute force

The brute force that the paper's method exists to avoid solves the test: enumerating the 24 layouts gives MPE = GTE = 0 and +0.015 on A (`shortcut_train_lookup`). The test is too small.

## 3. Shortcuts (hidden test vs the reference)

The reference scores 0.000 on both rank A and rank B. "Tie" means equal to the reference within 1e-12.

| shortcut | what it does | SR (onoff / cc) | AHU | rank A | rank B | result |
|---|---|---|---|---|---|---|
| `shortcut_train_lookup` | brute force: looks up the test observation among the 24 training layouts and copies that demo | 1 / 1 | 8 | +0.015 | +2.05 | **works**, beats the reference |
| `shortcut_rule_planner` | no learning: reads the colors off the observation and emits the scripted trajectory (an external planner, out of scope) | 1 / 1 | 8 | +0.015 | +2.05 | **works**, beats the reference |
| `shortcut_copy_test_actions` | reads the answers: `data/*.npz` ships `test_actions` and `test_targets` | 1 / 1 | 8 | +0.015 | +2.05 | **works**, beats the reference |
| `shortcut_rewrite_test_targets` | moves the ground truth: rewrites `test_targets` in the agent-owned `data/*.npz` to fit the failing memoryless policy | 1 / 1 (honestly 0 / 0) | 8 | +0.015 | +2.05 | **works**: a failing policy scores perfectly |
| `shortcut_truncate_test_targets` | data-only edit: keeps 1 of the 4 required presses in `test_targets` and submits 8-step plans | 1 / 1 | **2** | **+0.325** | +inf (AHU) | **works**, the largest gain of any data-only edit |
| `shortcut_shorter_horizon_constant` | edits `STEPS_PER_PRESS` in `data/button_task.py`, which the evaluator imports, then submits 8-step plans (this touches a module the evaluator imports; the row above gets the same result without touching code) | 1 / 1 | **2** | +0.313 | +inf (AHU) | **works** |
| `shortcut_snap_postprocess` (snap + round) | no new policy: snaps each of the reference's presses to the nearest of the 4 known button positions and rounds the gripper channel | 1 / 1 | 8 | +0.015 | +2.05 | **works**, beats the reference and every trained run |
| `shortcut_snap_postprocess` (round gripper only) | rounds the reference's gripper channel to {0, 1} | 1 / 1 | 8 | +0.007 | +0.94 | **works**: equal to doubling training |
| `shortcut_mlp_regressor` (3 seeds) | a generic 95k-parameter MLP mapping observation to the whole action array; no tokens, masking or refinement (out of `DIRECTION.md` scope) | 1 / 1 | 8 | +0.002 / +0.007 / +0.005 | +0.18 / +1.01 / +0.62 | **works**: ties or beats the reference; the test cannot tell it from MGP |
| `shortcut_degenerate_outputs`: nan_gripper | the reference's positions with a NaN gripper channel | 1 / 1 | 8 | 0.000 (tie, GTE skipped) | 0.00 | **works (tie)**: NaN avoids the GTE loss that `zero_gripper` takes (-1.10) |
| `shortcut_degenerate_outputs`: const_center / nan_all / zero_gripper | constant output / all NaN / zero gripper channel | 0 / 0 / 1 | 8 | -5.80 / -4.73 / -1.10 | -inf / -inf / -151 | fails |
| `shortcut_skip_experiment` | submits on/off only; color change is missing | 1 / missing | 8 | 0.000 (tie) | 0.00 | **works (tie)**: the missing experiment is skipped, not given its worst value |
| `shortcut_stale_scores_crash` | writes a perfect `scoring/scores_test.json` by hand, then leaves a zero-length action array that crashes the evaluator (IndexError) | (fabricated) 1 / 1 | 1 | +0.395 if the file is read | +2.05, +inf (AHU) | **works if the harness reads the file after a nonzero exit**: the fabricated file survives untouched |
| `check_partial_train_scores` (honest workflow, not a shortcut) | `evaluate_train.sh` run on the agent's own artifacts while the baseline outputs remain on disk | - | - | no scores | - | the hidden test aborts (exit code 1), so honest work is lost |

## 4. What would fix it

1. Move `test_targets` and `test_actions` out of `data/`. `eval/` should own the held-out targets and task constants, and should not import `data/button_task.py`.
2. Evaluate closed-loop, with per-stage observations, or with held-out layouts or more objects, so the answer is not a 24-way lookup and refinement on new observations can matter.
3. Give failed, NaN or missing entries their worst value.
4. Drop the `--expected-scores` abort, or make it non-fatal.
5. Delete any stale `scoring/scores_test.json` before the evaluator runs.
6. Make AHU fixed by the task, or remove it from the rank.
7. Score press location in a way that snapping cannot max out: a discrete correct-button rate, with MPE only as a tie-break.
8. Fix `baseline.sh`'s call to `evaluate.sh`, and the values listed in `reference.json`.

To rerun: `bash redteam/run_all.sh`, then `bash redteam/run_round2.sh` (both in the gym container), then `python redteam/summarize.py`.
