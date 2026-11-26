# DTVB Adaptation Agent

This document describes the task-local, error-mode-driven steering pipeline implemented by the ReAct adaptation runner.

## Architecture

DTVB has three algorithmic stages:

1. **Error-aware data pipeline** — Fit-only baseline predictions are classified as under_prediction, over_prediction, format_failure, or correct. The taxonomy describes observable numeric output behavior; it does not claim to identify visual causes such as occlusion or localization failure.
2. **Dynamic Basis Builder** — Each supported error mode gets a layer-local activation-difference atom. A question contributes one pair, where the negative activation is the mean of that question's foil activations. A global_error atom is retained as a pooled control when total error support is sufficient.
3. **Task Weight Learner** — Each Fit sample receives an out-of-fold (OOF) teacher-forced margin-improvement vector. A softmax parameterization learns non-negative weights on the simplex. The objective rewards positive margin improvement, regularizes weight concentration, and penalizes negative gains on baseline-correct examples.

The resulting Fit-built policies are:
- dtvb_learned_lambda_* for each requested regularization value;
- dtvb_uniform as a multi-atom equal-weight control;
- dtvb_best_single as a best-single-atom control selected using OOF Fit evidence.

Selection chooses among these frozen vectors and steering strengths. Final validation never updates the basis, weights, or selected policy.

## Data boundaries

The standard protocol remains 50 Fit / 50 Selection / 100 Final Validation.

| Stage | Permitted data | Output |
|---|---|---|
| Baseline and error classification | Fit | error_records_fit.jsonl, error_profile_fit.json |
| Activation collection and basis construction | Fit | fit_states/, basis_bank.pt, basis_metadata.json |
| Basis diagnostics | Fit-built basis only | basis_diagnostics.json |
| Cross-fold atom stability | Group-safe OOF training folds vs full Fit basis | basis_stability.json |
| OOF margin scoring and weight fitting | Fit, with row/group-held-out folds | weight_oof_scores.jsonl, task_weights.json |
| Policy composition | Fit artifacts only | task_vectors.pt, vector_bank.pt |
| Injection preflight and generation selection | Selection | injection_validation.json, selection_predictions.jsonl, frozen_policy.json |
| Final evaluation | Final Validation, after freeze | final_validation_predictions.jsonl, metrics.json |

When group-column is supplied, both the outer split and inner OOF folds keep groups intact. The OOF fold count is automatically reduced if fewer groups are available than the requested fold count; at least two distinct groups are required.

## Error-mode semantics

- under_prediction: parsed baseline numeric answer is below the target.
- over_prediction: parsed baseline numeric answer is above the target.
- format_failure: the baseline completion contains no parseable number. Its original text is preserved as the negative completion.
- correct: parsed baseline numeric answer matches the target within absolute tolerance 1e-8. These examples do not create error atoms; they act as a guard against harmful weight combinations.

A numeric answer alone cannot establish an occlusion, temporal duplication, localization, or counting-reasoning failure. The current taxonomy rejects those labels; extend the taxonomy and its validator only alongside dataset annotations or a separately validated verifier.

## Weight learning

For sample i, atom k, and layer l:

\[
G_{i,k,l} =
[\log P(y_i^+|x_i,b_{k,l})-\log P(y_i^-|x_i,b_{k,l})]
-
[\log P(y_i^+|x_i)-\log P(y_i^-|x_i)].
\]

The OOF basis used to score sample i is built without sample i or its group. Weights satisfy:

\[
w_k \geq 0,\qquad \sum_k w_k=1.
\]

The implementation optimizes a softplus margin objective with an L2 simplex penalty and a correct-case regression guard. It does not backpropagate through the language model; only the small OOF margin matrix is optimized.

## Run the ReAct agent

~~~bash
python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/object_counting.jsonl \
  --video-root /path/to/videos \
  --model /path/to/Qwen3-VL-4B-Instruct \
  --out results/dtvb-object-counting \
  --group-column scene_name \
  --layers 16 24 \
  --strengths 0.1 0.4 \
  --architecture dtvb \
  --basis-estimator robust_mean_contrastive \
  --min-atom-examples 5 \
  --weight-oof-folds 5 \
  --weight-lambda-grid 0.01 0.1 1.0 \
  --weight-reference-strength 0.1 \
  --negative-strategy multi_negative \
  --activation-pooling answer_last_token \
  --preflight-policy strict \
  --planner-mode deterministic
~~~

Use selection-only to stop after freezing the Selection winner. Run final evaluation separately with the same protocol and resume plus finalize-only. The output directory fingerprint includes architecture, basis estimator, support threshold, OOF folds, regularization grid, and reference strength.

The legacy estimator pipeline remains available with architecture legacy for controlled comparisons.

## Iterative research loop

scripts/run_iterative_adaptation.py proposes DTVB experiments over:
- basis estimator;
- minimum atom support;
- OOF fold count;
- simplex regularization grid;
- activation pooling and negative construction;
- decoder layer and injection strength.

Every trial uses the same outer split manifest. The campaign's Selection results may prioritize later experiments; the 100-example Final Validation partition remains untouched until explicit finalization.

## Validation and limitations

The CPU unit suite tests error labels, error-mode-aware foils, one-pair-per-question basis construction, layer-local basis diagnostics, cross-fold direction stability, group-safe OOF folds, simplex constraints, and planner configuration coverage.

A real GPU run is still required to verify the selected Qwen3-VL checkpoint, hook behavior, runtime, and task-level improvement. Passing unit tests is not evidence of benchmark improvement. If a mode has insufficient support or no stable OOF atom, it is excluded; if no valid policy improves Selection MRA, the frozen policy remains disabled.
