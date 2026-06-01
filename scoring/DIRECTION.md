# Research Direction

## Research Problem
This benchmark focuses on fast, robust generative visuomotor imitation learning. The central question is whether a policy can generate useful action sequences for manipulation with low inference latency while retaining enough temporal structure to handle long-horizon, dynamic, and partially observable tasks.

## Core Contribution
Scientist improvements should stay within sequence-level generative imitation policies for robot control. The intended research direction is to improve how a policy represents, generates, maintains, and updates multi-step action plans while remaining lightweight enough for closed-loop use.

## Approach Scope
Work may focus on action representation, sequence generation, uncertainty or confidence estimation, update cadence, observation conditioning, or training objectives for this family of policies. Architectural changes are in scope when the submitted policy remains a single lightweight generative visuomotor policy that outputs complete action sequences or sequence segments.

## Out of Bounds
- Replacing the core policy with a substantially different paradigm whose performance comes from slow iterative sampling, purely step-by-step next-action generation, or an external planner rather than compact sequence generation.
- Using a classical planner, model-predictive controller, reinforcement-learning fine-tuning loop, or privileged simulator state as the main source of performance.
- Using ensembles or test-time selection among multiple independently trained policies.
- Changing the benchmark task definitions to make long-horizon, dynamic, missing-observation, or non-Markovian settings easier.
