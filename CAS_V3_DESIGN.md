# CAS v3: intervention-benefit-conditioned steering

CAS v3 changes the controller's target. CAS v2 estimates whether the baseline
will be correct; CAS v3 estimates whether a specified intervention will improve
the task metric over the baseline for this input.

## Method

For each candidate decoder layer and steering strength:

1. Run the baseline on the 50 fit examples and capture each pre-answer prompt
   state.
2. For fit example *i*, fit the correctness-conditioned steering direction on
   the other fit examples only. Generate the intervention for *i* with this
   leave-one-fit-example-out (LOO) direction. If the direction cannot be fit
   without *i*, that example is excluded from that candidate's treatment data.
3. Compute the paired treatment target
   \`benefit_i = metric(intervention_i) - metric(baseline_i)\`. Numeric counting
   uses VSI-style MRA; multiple-choice tasks use exact option accuracy.
4. Fit a dual-ridge regression from the pre-answer prompt state to the observed
   paired benefit. Obtain LOO predictions from this benefit regressor. Their
   AUC for identifying positive-benefit examples is a fit-only eligibility
   diagnostic; their non-negative quantiles define the candidate gate thresholds.
5. On the 100 validation examples, generate baseline and candidate outputs,
   predict benefit from the prompt state, and use the gate to choose candidate
   versus baseline. Select layer, strength and threshold using validation only.
   The deployment gate requires the minimum validation gain, a positive
   Bonferroni-adjusted paired-bootstrap lower confidence bound, and the minimum
   LOO benefit-ranking AUC.
6. Freeze the selected policy. On held-out examples, run the intervention only
   when predicted benefit exceeds the frozen threshold. If the validation gate
   fails, deploy the baseline.

The intervention direction and treatment-effect predictor are deliberately
separate: the first proposes an intervention; the second predicts whether that
intervention is useful for a particular prompt.

## Leakage controls

- A fit example's intervention direction is fit without that example's
  correctness label.
- A fit example's benefit score used to set the gate is predicted without that
  example's treatment outcome.
- Validation outcomes may select the candidate policy but do not fit either
  model or set the fit-derived score thresholds.
- Held-out labels are not used for direction fitting, benefit-model fitting,
  threshold setting, or policy selection.
- Entire \`source_group\` units are kept within one split by the shared splitter.

This is cross-fitting, not a substitute for an untouched external test set.
When fitting and validating from a benchmark's published test partition, the
result remains a test-adapted research evaluation even though the internal
held-out groups are disjoint. A paper-quality official benchmark claim needs
an independent development/test protocol or an untouched external test set.

## Run

\`\`\`bash
python scripts/run_cas_v3.py \\
  --dataset vsi --data-root /path/to/datasets \\
  --model /path/to/Qwen3-VL-4B-Instruct \\
  --out results/cas-v3-20261122/vsi

python scripts/run_cas_v3.py \\
  --dataset cv --data-root /path/to/datasets \\
  --model /path/to/Qwen3-VL-4B-Instruct \\
  --out results/cas-v3-20261122/cv
\`\`\`

The same engine is exposed for the task loaders already used by v2:

\`\`\`bash
python scripts/run_spatial_cas_v3.py --dataset 3dsr --data-root /path/to/datasets --model /path/to/Qwen3-VL-4B-Instruct --out results/cas-v3-20261122/3dsr
python scripts/run_transfer_cas_v3.py --dataset flow --data-root /path/to/datasets --model /path/to/Qwen3-VL-4B-Instruct --out results/cas-v3-20261122/flow
python scripts/run_additional_cas_v3.py --dataset multihop --data-root /path/to/datasets --model /path/to/Qwen3-VL-4B-Instruct --out results/cas-v3-20261122/multihop
\`\`\`

Default candidates are layers 16/24, strengths 0.05/0.1, and fit-OOF
benefit-score quantiles 0.5/0.75. The run can override these with
\`--layers\`, \`--strengths\`, and \`--gate-quantiles\`. The default benefit
ranking AUC floor is 0.55; the default minimum validation gain is 1 MRA point.

Each run uses a fresh output directory. The immutable \`protocol.json\` and
\`split.json\` prevent accidental resume with changed settings. Intermediate
fit caches are resumable. Main artifacts are:

- \`fit_interventions.jsonl\`: cross-fitted paired fit outputs and observed gains.
- \`models.pt\`: final correctness directions and benefit regressors.
- \`validation.jsonl\`: validation predictions, benefit estimates and gate decisions.
- \`policy.json\`: selected policy and fit/validation diagnostics.
- \`heldout.jsonl\`: frozen-policy held-out predictions.
- \`metrics.json\`: paired candidate and deployed-agent results.

The fit stage requires one cross-fitted intervention per fit example and
candidate layer/strength. Validation evaluates every eligible candidate on
every validation example. This is more compute-intensive than v2; start with
one dataset, one seed, and the default two-layer/two-strength grid before
launching a multi-seed campaign.

## Tests

\`\`\`bash
pytest tests/test_cas_v2.py tests/test_cas_v3.py
\`\`\`
