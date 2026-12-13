# Research Direction

## Research Problem
This benchmark focuses on generative visuomotor imitation policies that must keep a coherent multi-step plan while reacting closed loop: the task's progress is not visible in the current frame, buttons may move, and observations may drop out. The question is how a learned policy should represent, generate, maintain and revise sequence-level action plans from demonstrations.

## Core Contribution
Improvements should come from the learned policy: how it represents action sequences, how it generates and revises its plan from new observations, how it uses its own history, and how it is trained from the demonstrations.

## Approach Scope
In scope: action representation and tokenisation, sequence generation and refinement, confidence or uncertainty estimation, replanning cadence, memory of executed actions or past observations, observation encoders, training objectives and data augmentation of the given demonstrations. The policy must remain a single lightweight learned visuomotor policy.

## Out of Bounds
- Hand-written controllers or task scripts as the main source of performance: hard-coding the colour order, the progress logic or the press geometry, with learning confined to a small side component (for example a scripted perception-and-sequencing pipeline that only looks up press offsets in the demonstrations). Such a pipeline beats the reference on the hidden test (see HARDENING.md) but bypasses the research question.
- Classical planners, model-predictive control, reinforcement-learning fine-tuning in the simulator, or privileged simulator state.
- Ensembles or test-time selection among independently trained policies.
- Changing task definitions, evaluators or the private test data.
