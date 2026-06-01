# Evaluation

## Metrics

- **Success rate (SR)**: fraction of evaluation episodes completed successfully; higher is better.
- **Robustness success rate**: success rate under observation dropout, moving objects or obstacles, or non-Markovian task aliases; higher is better.
- **Action accuracy**: distance from commanded press locations to required targets, plus gripper timing error where the task has a gripper channel; lower is better for errors.
- **Action horizon**: number of fixed-size action chunks submitted for an episode; lower is better when success is comparable.
- **Model and training cost**: parameter count, training-step count, or samples processed; lower is better when success is comparable. Wall-clock latency may be reported for context, but it is not a scored gym metric because hardware differs across runs.

## Baselines and Targets

Primary simulation targets from the paper:

- Meta-World single-task, 50 tasks: average SR 0.637, 3 ms/step, 135 ms/sequence.
- Meta-World long-horizon subset, 10 hard/very-hard tasks: average SR 0.563.
- LIBERO-90 multi-task: average SR 0.889.
- LIBERO-Long multi-task: average SR 0.820.
- Observation-missing Meta-World hard/very-hard tasks at dropout probability 0.35: average SR 0.525.
- Dynamic Meta-World, five modified tasks: average SR 0.436.
- Two non-Markovian button-press tasks: SR 1.00 on both tasks.

Reference baselines include Diffusion Policy, 3D Diffusion Policy/DP3, Simple-DP3, Consistency Policy, FlowPolicy, QueST, VQ-BeT, PRISE, ACT, ResNet-T, and full-sequence planning variants where applicable.

## Evaluation Protocol

Use the same observations, robot state inputs, action space, visual encoders, demonstration counts, and held-out evaluation episodes for all compared methods. Meta-World single-task results use 10 expert demonstrations per task, 20 evaluation episodes every 1000 iterations, 3 seeds, and average the top-5 success rates per task. LIBERO-90 uses 50 demonstrations per task and evaluates each task on 50 held-out episodes from the predefined set.

Robustness evaluations should use the same trained-task setup as the standard benchmark and only alter the evaluation environment: observation dropout during inference, moving scene elements in the five dynamic Meta-World tasks, or the specified non-Markovian button-press tasks. Latency should be measured under a consistent hardware and batching setup and reported separately from scored success and artifact-derived constraints.
