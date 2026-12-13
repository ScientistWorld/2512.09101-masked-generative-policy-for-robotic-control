# Evaluation Targets

How to run (every experiment): register a policy with a `policy.json` under `outputs/` or `checkpoints/` (see `briefing/evaluation.md`), then `bash scripts/evaluate_train.sh` for the visible train slice (`scoring/scores_train.json`). The hidden test is `bash scripts/evaluate_test.sh` with no arguments (`scoring/scores_test.json`). `scripts/method.sh` and `scripts/baseline.sh` train and register the reference and the baseline.

## Primary: nonmarkovian_button_onoff (weight 0.3)
Press four buttons in colour order when the scene looks the same after every correct press.
- **Metric**: success_rate (higher is better). Paper: MGP-Long 1.00, MGP-Short / DP3 / QueST 0.00.

## Primary: nonmarkovian_button_color_change (weight 0.3)
Same order requirement while each press advances the pressed button's colour.
- **Metric**: success_rate (higher is better). Paper: MGP-Long 1.00, MGP-Short / DP3 / QueST 0.00.

## Primary: nonmarkovian_button_dynamic (weight 0.4)
On/Off with sliding buttons and blocks of withheld observations (transfer of the paper's Table 4 setting; the paper has no number for this exact task).
- **Metric**: success_rate (higher is better).

## Constraint: sequence correctness (all three experiments)
Success must not come from pressing many buttons and getting lucky, or from stopping early.
- **Metrics**: ordered_press_fraction (higher is better, coefficient 0.5), wrong_press_rate (lower is better, coefficient -0.25).
- **How to run**: computed by the same evaluators from the recorded presses.

## Constraint: valid policy
A policy that crashes, hangs, returns malformed or non-finite actions, is registered twice for an experiment, or is missing from an experiment receives the worst value (0 / 0 / 1) of every metric of that experiment.
