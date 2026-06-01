# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

- 2026-06-01: Filled placeholder briefing and scoring guidance from `paper/2512.09101.md`. No method or evaluation code has been implemented yet.
- 2026-06-01: Implemented a scaled MGP pipeline with VQ action tokenizer, masked generative transformer, MGP-Short, MGP-Long adaptive refinement, baseline artifacts, and artifact-based evaluator. Submitting a smoke job before claiming `method_runs`.
- 2026-06-01: GPU smoke job `cf413aa0-0f5` completed successfully. The actual MGP pipeline ran end to end and wrote `scoring/scores.json`, but learned policies scored 0.0 success, so this is `method_runs` rather than `core_claim`.

## Stop Justification
- Not stopped.
