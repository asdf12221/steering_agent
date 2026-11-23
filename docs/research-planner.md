# Research Planner v2

This branch upgrades the planner used by the 12-trial research agent. It is
intentionally based on the 12-round agent baseline, not on the separate
vector-candidate-pipeline branch.

## Decision loop

1. **Exploration**: cover every registered estimator at every allowed decoder
   layer, then run bounded one-factor sweeps for strength, negative-answer
   strategy, and activation pooling.
2. **Local refinement**: after a positive Selection result, recover the
   winning method, layer, and strength from the selected fold result. Generate
   neighbouring configurations that change one factor at a time. Strength
   neighbours are anchored to the strength that actually won, not to a
   hard-coded default.
3. **Factorial expansion**: only after the one-factor candidate space is
   exhausted, expand to bounded combinations of registered methods, layers,
   negative strategies, pooling rules, and strengths.

The planner continues until the explicit trial budget or an existing
infrastructure/user stop condition. A small positive result does not stop the
campaign.

## Evidence and safety

- All experiment history remains scoped to the current task's ExperimentMemory.
- Ranking uses Selection MRA, fold-level selected candidates, estimator/layer/
  strength coverage, and injection-preflight eligibility.
- Final-validation metrics are not used for ranking, seed selection, or factor
  evidence. The optional LLM receives a whitelist of Selection-only fields.
- LLM mode can only choose one proposal ID from the deterministic shortlist.
  It cannot invent configurations, methods, code, or shell commands. If the
  request fails or returns an unknown ID, deterministic ranking is used.
- The runner's existing allow-listed command construction and explicit
  finalization boundary remain unchanged.

## How to use

The existing run_iterative_adaptation entry point already calls ResearchPlanner.
Use preview mode first to inspect the proposed next experiment. For an
execution that should not interfere with another running campaign, use a new
output directory. When evaluating a promising candidate, crossfit-rounds 2
provides the complementary 50/50 development-fold check before finalization.
