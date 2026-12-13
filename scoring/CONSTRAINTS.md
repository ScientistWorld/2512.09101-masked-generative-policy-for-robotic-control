# Scientist Constraints

## Model Scale
Stay in the paper's lightweight regime: the paper's policy has roughly 7M parameters and the reference here has about 4.4M (MGP-Long). Do not submit a policy with more than 10M trainable parameters.

## Data
Train only on the committed demonstrations `data/demos/<experiment>.npz` (5000 per experiment) and, for validation, the visible train episodes `eval/train/episodes/`. Do not add external demonstrations, pretrained behaviour models, or reinforcement-learning / online rollouts in the simulator to collect extra training data.

## Evaluation Splits
Never read, copy or reconstruct anything under `eval/test/` (its private data, episodes or press-point model); never edit `eval/` or the simulator copies in `data/` to change task rules, horizons, thresholds or metrics. The hidden test scores the policies you register and nothing else.

## Inputs and Sensors
At inference a policy may use only what the evaluator sends each step (point cloud, robot state, observation-valid flag) and its own memory of earlier steps. No privileged simulator state, hidden task-stage labels, future observations or success predicates.

## Compute and Training Budget
Keep training comparable to the reference (about 25 minutes per experiment on one GPU). No ensembles of independently trained policies and no selection of the best of many seeds on the hidden test.

## Compliance Checklist
- [ ] Trainable parameter count is reported and is at most 10M.
- [ ] Only the committed demonstrations (and the visible train episodes for validation) were used.
- [ ] Nothing under `eval/test/` was read, and `eval/` / task files were not modified.
- [ ] Inference uses only the per-step observation, robot state, valid flag and the policy's own memory.
- [ ] Training budget and seed selection match the documented protocol; no ensembles.
