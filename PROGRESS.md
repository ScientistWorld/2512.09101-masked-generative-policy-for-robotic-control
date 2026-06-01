# Progress

## What Works

- Initial paper briefing and scoring scaffold have been filled from `paper/2512.09101.md`.
- No method or evaluation implementation has been inspected or modified for this documentation pass.

## Results

- No reproduced experiment results yet.
- Paper targets captured include Meta-World, LIBERO-90, LIBERO-Long, observation-missing, dynamic, and non-Markovian success/latency settings.

## Remaining

- Implement the paper's method in `method/`.
- Implement method-agnostic evaluation in `eval/`.
- Populate `scoring/reference.json`, `scoring/scores.json`, and `scoring/EXPERIMENTS.md` with matching experiment structure.
- Validate the workspace and submit compute jobs only after `scripts/run.sh` is updated.

## Issues

- None identified in the documentation scaffold.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->
