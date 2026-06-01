# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 16:58] - method_runs
- Existing MGP implementation trains and evaluates end-to-end on the scaled non-Markovian button task.
- Previous artifact scores showed MGP-Long solving the sequence task while memoryless and short-horizon controllers failed.

### [2026-06-01 17:05] - method_runs
- Updated the masked generative transformer to use explicit observation cross-attention followed by action-token self-attention, matching the paper's MGT structure more closely.
- Submitting a retraining job before claiming `core_claim` for this revised implementation.

### [2026-06-01 17:20] - method_runs
- Audited method, data, baseline, evaluation, scripts, scoring, and environment files.
- The reproduction is algorithmically recognizable as scaled MGP, and evaluation remains artifact-based and separated from `method/`.
- Keeping milestone at `method_runs` until a fresh compute job confirms scores from the revised cross-attention implementation.

### [2026-06-01 17:24] - core_claim
- Fresh compute job `02770381-bdd` completed successfully with the revised cross-attention MGT.
- MGP-Long achieved 0.705 success on the non-Markovian button sequence, while `mgp_short` and `memoryless_short` remained at 0.0.
- The result supports the core claim that long-horizon masked generative refinement preserves hidden sequence progress where short-horizon replanning fails.
