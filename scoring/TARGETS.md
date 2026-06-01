# Evaluation Targets

## Primary: standard_manipulation_success
Evaluate whether a policy solves standard simulated manipulation tasks from demonstrations.
- **Metric**: success_rate (higher is better)
- **How to run**: train and evaluate on the standard benchmark task set and held-out episodes.

## Constraint: inference_latency
Evaluate whether the policy remains suitable for closed-loop robotic control.
- **Metric**: inference_time_ms (lower is better)
- **How to run**: measure policy inference time during evaluation under a fixed hardware and batching setup.

## Primary: long_horizon_success
Evaluate whether a policy can complete long-duration or difficult manipulation tasks.
- **Metric**: success_rate (higher is better)
- **How to run**: evaluate on the long-horizon benchmark tasks and the hard/very-hard manipulation subset.

## Constraint: partial_observability_robustness
Evaluate whether a policy preserves task performance when current observations are intermittently unavailable.
- **Metric**: success_rate_under_dropout (higher is better)
- **How to run**: evaluate trained policies with observation dropout during inference.

## Constraint: dynamic_environment_robustness
Evaluate whether a policy can adapt when goals, obstacles, or relevant scene objects move during execution.
- **Metric**: success_rate_dynamic (higher is better)
- **How to run**: evaluate on the dynamic variants of the manipulation tasks.

## Constraint: non_markovian_success
Evaluate whether a policy can act correctly when the current observation alone does not reveal task progress.
- **Metric**: success_rate_non_markovian (higher is better)
- **How to run**: evaluate on tasks where visually identical states can require different next actions depending on history.

## Constraint: model_efficiency
Evaluate whether performance is achieved without relying on a much larger policy.
- **Metric**: parameter_count (lower is better)
- **How to run**: count trainable policy parameters for the submitted method.
