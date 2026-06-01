# Evaluation Targets

## Primary: nonmarkovian_button_onoff
Tests whether a policy completes a fixed color-order button sequence when the current observation alone does not reveal task progress.
- **Metric**: success_rate (higher is better)
- **How to run**: generate prediction artifacts with `scripts/baseline.sh` or `scripts/method.sh`, then run `scripts/evaluate.sh` on those artifacts.

## Primary: nonmarkovian_button_color_change
Tests the same hidden-progress capability under the paper's second non-Markovian button-task family: buttons start with distinct colors, each press advances that button through the color cycle, and success requires pressing buttons in the order of their initial colors.
- **Metric**: success_rate (higher is better)
- **How to run**: generate prediction artifacts with `scripts/baseline.sh` or `scripts/method.sh`, then run `scripts/evaluate.sh` on those artifacts.

## Constraint: sequence length
Tests whether the score is achieved without using a longer generated sequence than the benchmark action horizon.
- **Metric**: sequence_tokens (lower is better)
- **Applies to**: `nonmarkovian_button_onoff`, `nonmarkovian_button_color_change`
- **How to run**: `scripts/evaluate.sh` computes the number of compressed action tokens represented by each submitted action artifact.

## Constraint: press accuracy
Tests whether successful policies actually press the intended button locations rather than only matching the final binary success threshold.
- **Metric**: mean_press_error (lower is better)
- **Applies to**: `nonmarkovian_button_onoff`, `nonmarkovian_button_color_change`
- **How to run**: `scripts/evaluate.sh` measures average distance between predicted press locations and the required target buttons.
