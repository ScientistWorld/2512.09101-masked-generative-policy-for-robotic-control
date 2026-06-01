# Research Direction

## Research Problem
This benchmark focuses on fast, robust generative visuomotor imitation learning. The central question is whether a policy can generate useful action sequences for manipulation with low inference latency while retaining enough temporal structure to handle long-horizon, dynamic, and partially observable tasks.

## Core Contribution
The paper's contribution is a masked generative action-sequence policy: continuous robot actions are modeled through a compact discrete action space, and a conditional masked sequence model generates and selectively refines future actions. Scientist improvements should remain in this research direction: better discrete action generative policies and better confidence-aware refinement or replanning for robotic control.

## Approach Scope
Work should focus on the action representation, conditional masked sequence modeling, confidence estimation, refinement schedule, replanning cadence, conditioning, or training objective for this family of policies. Architectural changes around the perception encoder, token model, action tokenizer, or refinement loop are in scope when the submitted policy remains a single lightweight masked/discrete generative visuomotor policy.

## Out of Bounds
- Replacing the core policy with a diffusion, flow-matching, consistency-distilled diffusion, or autoregressive next-token policy. Those are comparison paradigms in the paper, not the research direction being improved.
- Using a classical planner, model-predictive controller, reinforcement-learning fine-tuning loop, or privileged simulator state as the main source of performance.
- Using ensembles or test-time selection among multiple independently trained policies.
- Changing the benchmark task definitions to make long-horizon, dynamic, missing-observation, or non-Markovian settings easier.
