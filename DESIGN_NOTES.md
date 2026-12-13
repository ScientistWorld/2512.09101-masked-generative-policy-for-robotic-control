> **Superseded.** These notes describe the earlier open-loop gym (prediction artifacts, `data/button_task.py`). The final closed-loop gym, its evaluators and the hardening checks are documented in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Train/Test Evaluation Design Notes

## Checked
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked that both scripts enumerate prediction artifacts from disk instead of using a hardcoded method name.
- Checked `eval/train/` and `eval/test/` for cross-imports; neither slice imports the other.
- Checked that both slices read submitted `*_actions` arrays from prediction artifacts rather than recomputing the method inline.
- Checked `scoring/reference.json` for paper-agreement metrics; the active metrics measure task success, action accuracy, gripper timing, and sequence length rather than distance from published numbers.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stub exists.

## Changed
- Added `gripper_timing_error` to both train and test evaluators. This closes a metric-gaming gap where a method could place the end-effector at the right button coordinates but ignore the gripper channel and still pass the existing position-only metrics.
- Added shape validation for submitted action arrays and a failure path for prediction artifacts that contain no `*_actions` arrays.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`, and added the new gripper-timing constraint to both button-task experiments.

## Runtime Concerns For Runner Iteration
- The split relies on full-test prediction artifacts: each artifact must contain actions for all 512 generated test episodes before train/test slicing. A method that only emits the visible train half should fail shape validation.
- `gripper_timing_error` should be near zero for the procedural demonstrations and should not saturate legitimate methods unless their decoded gripper channel is poorly calibrated. If many reasonable methods get high gripper error while succeeding on position, consider converting it to a thresholded valid-press-rate metric in a later design pass.
- The evaluator regenerates small deterministic datasets through `data.button_task.save_dataset` if missing or stale. This is lightweight, but the runner should verify the generated dataset version matches the method artifacts.
