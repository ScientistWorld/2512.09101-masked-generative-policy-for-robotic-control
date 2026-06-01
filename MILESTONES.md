# Reproduction Milestones

**Current: method_runs**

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
