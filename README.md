# AutoSteer: 50-shot Contrastive Activation Steering

A no-SAE first prototype for task-adapted steering with Qwen3-VL-4B-Instruct on VSI-Bench numeric tasks.

## Fixed 150-example protocol
- Randomly sample exactly **150** examples from the selected task JSONL using a fixed seed.
- Use exactly **50** as the steering-construction/calibration pool.
- Use exactly **100** as the held-out evaluation pool.
- Internally divide the 50 calibration examples into 40 direction-fit examples and 10 calibration-validation examples for layer/strength selection.
- After selecting the layer and strength, refit the contrastive direction on all 50 calibration examples.
- The 100 held-out examples are never used for direction construction, layer selection, strength selection, or any other tuning.
- Run both baseline and selected CAS policy on the same 100 examples.
- Since the 150 examples are sampled from the supplied benchmark test split, report this as **test-adapted / calibration-on-test-split evaluation**, not an untouched official benchmark score.

If several questions share a video/scene, prefer the --group-column scene_name option to keep a selected scene entirely in either calibration or held-out evaluation. The script searches for an exact 50-row whole-scene calibration subset; if no exact subset exists in the sampled 150 rows, it stops rather than silently leaking scenes. Without --group-column, the split is row-level and scene overlap is reported in split.json.

## Method
1. Sample 150 task examples with a reproducible seed.
2. Run the baseline model on the 50 calibration examples.
3. For each example, create a positive completion from ground truth and a negative completion from the model's wrong answer. If the baseline is already correct, use a deterministic adjacent numeric foil.
4. Teacher-force both completions on the same video-question prompt and capture the final assistant-turn hidden state from selected Qwen3-VL language decoder layers.
5. Compute a CAA-style direction per layer: mean(positive_state - negative_state) over the 40 direction-fit examples.
6. Search candidate layers and strengths on the internal 10-example calibration-validation subset.
7. Refit the selected direction using all 50 calibration examples.
8. Compare baseline and steered performance on the 100 held-out examples.

This MVP uses the final assistant-turn token state because the benchmark's object-counting answer is often a single number. It is a pragmatic contrastive representation, not a claim that the direction isolates reasoning alone; the held-out evaluation is essential.

## Input JSONL
One record per question:
    {"id":"q1","video":"videos/scene_001.mp4","question":"How many chairs are visible?","answer":"4","question_type":"object_counting","scene_name":"scene_001"}

Accepted answer field: answer or ground_truth. Accepted video field: video or video_path. Video paths may be absolute or relative to --video-root.
For the original VSI-Bench `test.jsonl`, rows without a video field use
`<dataset>/<scene_name>.mp4` relative to `--video-root`. Point `--video-root`
at the directory containing the extracted `arkitscenes`, `scannet`, and
`scannetpp` folders.

## Install
    pip install -r requirements.txt

The script uses Decord to sample frames and Qwen3-VL's multimodal processor to build video inputs.

## Run
    python scripts/run_vsi.py \
      --data-jsonl /path/to/object_counting.jsonl \
      --video-root /path/to/vsi/videos \
      --out runs/vsi_cas \
      --model Qwen/Qwen3-VL-4B-Instruct \
      --question-type object_counting \
      --total-samples 150 \
      --calibration-size 50 \
      --search-validation-size 10 \
      --num-frames 16 \
      --layers 8 16 24 30 \
      --strengths 0.05 0.1 0.2 0.4

For scene-disjoint splitting, add:
    --group-column scene_name

For a local smoke test that exercises all stages on four real examples, run:

```bash
VSI=/home/jingyue/icml2027/datasets/VSI-Bench
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_vsi.py \
  --data-jsonl "$VSI/test.jsonl" --video-root "$VSI/videos" --model "$MODEL" \
  --out results/vsi-cas-smoke-20261122 --group-column scene_name \
  --total-samples 4 --calibration-size 2 --search-validation-size 1 \
  --num-frames 2 --layers 16 --strengths 0.1 --max-new-tokens 2
```

These four examples only verify execution. To run the 150-example protocol,
keep the same data and model paths and use the settings from the main run
command above.

## Cross-dataset counting pilot

`scripts/run_counting_pilot.py` runs the same static CAS policy on VSI-Bench
object counting, CV-Bench 2D Count, and BLINK Counting validation. It decodes
the image benchmarks' answer labels to numeric targets and asks for a number
without showing the options. For each dataset it samples distinct scenes or
images, using 4 examples to fit, 4 to select a layer and strength, and 8
for paired evaluation. Each split contains equal numbers of low-count
(1–2 objects) and high-count (4+) examples. These bands are a difficulty
proxy, and the scores are from small, test-adapted subsets.

```bash
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_counting_pilot.py \
  --data-root /home/jingyue/icml2027/datasets --model "$MODEL" \
  --out results/counting-pilot-20261122
```

The pilot also requires PyArrow and Pillow. Its paired output records the
baseline, the agent's gated prediction, and the prediction with steering
forced on for the best validation candidate. See the campaign's
`protocol.json`, `summary.json`, and `heldout.jsonl`.

## Full counting comparison

`scripts/run_counting_full.py` fits directions on 50 examples, selects the
layer and steering strength on another 100, and compares baseline and agent
predictions on every remaining labeled example. The data is not filtered or
reported by count band. Each video scene or source image stays within a
single split. The final GPU campaign covers VSI-Bench Object Counting and
CV-Bench 2D Count; local BLINK Counting only has 120 labeled rows.
See the [GPU report and per-question predictions](results/counting-full-gpu-20261122/README.md).

```bash
MODEL=/home/jingyue/icml2027/projects/image-token-selector/models/Qwen3-VL-4B-Instruct
DATASET=vsi  # or cv
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  /home/jingyue/icml2027/.venv-vsibench/bin/python scripts/run_counting_full.py \
  --data-root /home/jingyue/icml2027/datasets --model "$MODEL" \
  --dataset "$DATASET" --out "results/counting-full-20261122/$DATASET"
```

After an interrupted run, rerun the same command once the previous process
has stopped to reuse its checkpoints. The final `metrics.json` reports exact
match and MRA. `policy.json` records how validation selected the agent's
policy, and `heldout.jsonl` retains both predictions for each test question.

## Outputs
- split.json (sample IDs, 50/100 counts, scene overlap)
- calibration_baseline.jsonl
- contrastive_pairs.jsonl
- search_results.jsonl
- contrastive_directions.pt
- selected_steering.pt
- policy.json
- heldout_baseline.jsonl (100 predictions)
- heldout_steered.jsonl (100 predictions)
- metrics.json

## Scope and next steps
This is the first static task-level CAS baseline, not yet an instance-level dynamic controller. The next milestone is a lightweight probe/bandit that selects whether to steer and which candidate layer/direction to use based on each input's hidden state. No SAE training or SAE checkpoint is required.


## ReAct few-shot adaptation agent (50 / 50 / 100)

The Adaptation Expert is a bounded ReAct controller for Qwen3-VL
decoder-block-output steering. Base model weights remain unchanged.
Attention and MLP are *inspected only*; steering operates on decoder block
output. The current runner supports numeric-answer video tasks.

### Strict experiment protocol

- **50 Fit**: baseline inference, positive/negative completion pairs, answer
  token activation extraction, construction and vector diagnostics.
- **50 Selection**: small injection preflight, followed by selection only
  among preflight-passing method/layer/strength candidates.
- **100 Final Validation**: frozen-policy read-only evaluation, never used
  for vector construction, hyperparameter selection, or retries.

A reproducible random split is the default. For exact replacements,
supply --split-manifest with fit_ids (50), selection_ids (50), validation_ids
(100), all distinct. Use --group-column scene_name to avoid scene leakage,
provided an exact split of whole groups is possible.

If benchmark test-split examples are used in adaptation, results are
*test-adapted evaluation*, not untouched official benchmark scores.

### Vector construction toolkit

| Estimator | Implementation |
| --- | --- |
| actadd_single_pair | Single positive-minus-negative pair; ActAdd-style task-completion contrast, not an exact prompt-pair reproduction |
| mean_contrastive | CAA-style mean paired activation differences |
| mass_mean_shift | Positive centroid minus negative centroid; handles multiple negative completions |
| normalized_contrastive | Mean of normalized pair differences, re-scaled to baseline vector norm |
| robust_mean_contrastive | Huber-style sample reweighted pair differences |
| probe_direction | L2-regularized logistic probe weight direction |
| regularized_lda | Ridge-regularized pooled-covariance LDA, solved in the sample dimension |
| pca_direction | Experimental top principal direction of centered pair differences |

These are engineering alternatives with different statistical assumptions.
They are not guaranteed to improve the task.

Contrast negative generation supports model_hard, near_miss, plausible, and
multi_negative (up to three foils per fit row). A completion's answer-content
token interval replaces the older hidden[0,-1] extraction; choose either
answer_last_token or answer_mean_pool pooling.

Vector diagnostics include norms, projection gaps, sample agreement,
bootstrap stability and outlier influence. A separate injection validator
runs basic hook-contract tests (zero-strength no-op, sign symmetry, target
position, cleanup) and teacher-forced positive-versus-negative log-probability
margin preflight using **selection** rows, not final-validation rows.
Only candidates that pass quality and the preflight enter generation-based
parameter selection. If no candidate passes, the agent freezes a disabled
steering policy and evaluates the baseline unchanged.

The injection preflight is a screening heuristic, not a proof that the
method improves generalization or that a real Qwen3-VL GPU checkpoint has
already passed testing.

### Run on the GPU server

Use the following command with your real paths:

    python scripts/run_react_adaptation.py \
      --data-jsonl /path/to/object_counting.jsonl \
      --video-root /path/to/videos \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --out results/steering-construction-v2 \
      --seed 42 --group-column scene_name \
      --layers 16 24 --strengths 0.1 0.4 \
      --vector-methods mean_contrastive mass_mean_shift probe_direction \
          robust_mean_contrastive normalized_contrastive \
      --negative-strategy multi_negative \
      --activation-pooling answer_last_token \
      --injection-validation-samples 4 \
      --max-candidates 32 --planner-mode deterministic

The --group-column argument is optional and requires a possible exact
scene-disjoint 50/50/100 split. As a first real-model smoke test, use
one decoder layer, --negative-strategy model_hard, and two methods
before running the full default grid.

Use --prepare-only to write the split and protocol without loading the model;
run with identical configuration and --resume to reuse fit checkpoints.
All data, model and construction settings enter the run fingerprint.
--planner-mode auto uses an OpenAI-compatible LLM if OPENAI_API_KEY is set,
or a deterministic planner otherwise.

### Real-model injection smoke before the 200-question experiment

The separate one-row smoke test does not touch the formal 100-question final
evaluation and does not claim benchmark improvement. It verifies the target
answer-token span, vector dimensions, hook cleanup, and teacher-forced margin
under positive and negative steering on the actual Qwen3-VL checkpoint:

    python scripts/smoke_steering_injection.py \
      --data-jsonl /path/to/object_counting.jsonl \
      --video-root /path/to/videos \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --layer 16 --strength 0.1 \
      --method mean_contrastive \
      --activation-pooling answer_last_token \
      --out results/steering-smoke.json

This smoke exits with status 2 if the checks fail. Try a different layer,
pooling method or vector estimator before launching the formal 200-question
adaptation. Because a single example is used to build and verify the vector,
the smoke is only a technical preflight, not an unbiased effectiveness estimate.

### Agent tool flow

    inspect_model
      -> analyze_task
      -> configure_search_space
      -> run_fit_baseline (fit)
      -> collect_activations (fit)
      -> build_steering_vectors (fit)
      -> analyze_vectors
      -> [optional] compose_vectors (same layer only)
      -> validate_injection (selection subset)
      -> select_parameters (selection, passing candidates)
      -> freeze_policy
      -> final_validation (100 independent questions)
      -> export_adapter

The default search has five methods, two layers and two strengths (20
candidate settings; up to 24 when weighted composition is allowed).
--max-candidates bounds the full grid. The LLM only chooses registered
tools and JSON arguments, not arbitrary shell or Python execution.

### Output files

The run emits split.json, protocol.json, model_profile.json,
search_space.json, fit_baseline.jsonl, fit_diagnostics.json,
pair_manifest.jsonl, activation_metadata.json, fit_states/*.pt,
vector_bank.pt, directions.pt, vector_bank_metadata.json,
vector_analysis.json, vector_diagnostics.json, injection_validation.json,
selection_predictions.jsonl, policy.json, frozen_policy.json,
final_validation_predictions.jsonl, metrics.json, adapted_model.pt
and react_trajectory.jsonl.

Unit tests on artificial tensors and fake runners do not constitute
a GPU end-to-end validation. Verify answer-token alignment and injection
effects on your actual Qwen3-VL checkpoint before the full 200-question
campaign. Do not tune on final validation.


## Task-local iterative adaptation (no cross-task memory)

The iterative agent is a **single-task research loop**: each new campaign
starts from the 50 fit questions of *its own* task, proposes a steering
construction experiment, runs 50-question development selection, writes a
persistent experiment event, and continues to the next proposal. It does not
stop because a small gain was discovered or because a few trials failed.
Only the cumulative trial budget, exhausted candidate space, infrastructure
errors, or an explicit user stop end the campaign.

### Memory and planning boundaries

- **Task profile:** `<out>/task_profile_fit_only.json` contains the current
  task's question-type distribution, model family, numeric/video backend,
  optional task tags and question-length statistics. No held-out labels or
  historical benchmark results are used.
- **Task-local memory:** `<out>/memory/experiment_events.jsonl` records
  proposals, settings, completed results and failure causes; its derived
  `memory_summary.json` tracks method coverage and the best development
  result. There is no global or shared memory store.
- **Research planner:** `agent/research_planner.py` uses this task's profile
  and *only this task's* development history to balance exploration and
  one-factor follow-ups. Its default is a neutral CAA/mean-difference
  reference, not a previously successful VSI-Bench recipe. A registered
  library of vector constructors supplies the candidate strategies.
- **Isolation:** another task must use a different `--out` directory.
  The session signature binds dataset hash, task descriptor, model, frame
  configuration and split. It rejects accidental reuse of a directory with
  mismatched settings. No automatic import of older experiment comparisons
  or other tasks is possible.

The archived VSI example under `research/history/` is left as a standalone
reference file; **the research agent never loads it**. There is no
`--history-context` or `--experience-store` option.

### What tasks does the implementation actually support?

The memory and planning logic can characterize different tasks separately.
The current execution backend remains Qwen3-VL on videos with **numeric
answers**, such as new counting or numerical spatial/temporal datasets.
A free-text, categorical, audio, or image-only task needs its own evaluator,
model-input adapter and positive/negative example builder first; the runner
rejects unsupported modalities/answer formats instead of claiming that they
work. Existing MRA scoring is most meaningful for numeric tasks where a
relative-error score makes sense.

A campaign maintains the original 200-question protocol: 50 fit,
50 selection and 100 final. With `--crossfit-rounds 2` it repeats the
experiment with the 50/50 roles exchanged and records whether gains persist.
The 100 final questions remain unused throughout iterative experimentation;
they can be scored only once, on an explicitly frozen policy.

### Server usage for a new numeric-video task

Preview the first proposal without running GPU inference:

```bash
python scripts/run_iterative_adaptation.py \
  --data-jsonl /datasets/new_task.jsonl \
  --video-root /datasets/videos \
  --model /models/Qwen3-VL-4B-Instruct \
  --out results/my_new_task \
  --task-id my_new_task \
  --task-family numeric_reasoning \
  --question-type all \
  --seed 42 --max-trials 20 --crossfit-rounds 2 \
  --research-planner-mode deterministic
```

The planner infers candidate decoder layers from the *current* model config.
You can override them with `--layers` if model config introspection is
unavailable.

To run exactly one trial, add `--execute --one-trial`. Remove
`--one-trial` for autonomous experimentation until the trial budget.
To continue later, increase `--max-trials` using the same `--out`
and input settings. Existing trial artifacts and event logs are resumed
without starting the search again from zero.

To adapt **another new task**, choose a new dataset and a *different*
`--out` path. No results, scores or vectors from the previous task are
loaded. It begins with its own neutral baseline and learns from its own
failures and improvements.

The optional `--research-planner-mode auto` enables an OpenAI-compatible
LLM to choose among validated experiment proposals, when
`OPENAI_API_KEY` is provided. Otherwise the deterministic planner is
used. Both consult only the current task.

After research is complete, `--finalize-trial best` evaluates the
frozen fold-0 winner on the reserved 100 examples **once**, and the
campaign is then locked from further tuning. If those questions were
previously studied, they are not an untouched final evaluation.

### Injection screening

The iterative research runner uses `--preflight-policy diagnostic`.
Broken hooks, non-finite directions and invalid dimensions fail; a noisy
four-question answer-margin screen is recorded but alone cannot reject
a structurally valid vector from the 50-question development selection.
The lower-level adapter defaults to strict screening. This does not
justify using the reserved 100 questions during the research loop.

These changes are engineering support for new numeric-video tasks; new-task
GPU improvements still require direct validation.


## Vector candidate research pipeline

The iterative adaptation agent now uses a **Generate → Analyze → Select →
Validate → Refine** workflow. It does not spend the full 50-question
Selection inference budget on every registered estimator.

### 1. Broad Fit-only vector generation

The first research trial builds a batch of all registered, task-compatible
vector estimators over three representative layers inferred from the current
model depth (or supplied with \`--layers\`). A single reference strength is
used in this scout pass. The current registry includes paired mean contrast,
robust mean, class-centroid shift, normalized contrast, logistic probe,
regularized LDA, PCA, single-pair ActAdd-style contrast and the optional
pre-answer correctness probe.

\`agent/vector_factory.py\` isolates every method/layer build. If one estimator
fails (for example, the Fit set does not contain enough correct/incorrect
examples for the correctness probe), the error is recorded in
\`vector_build_report.json\` and the other candidates continue to build.

### 2. Fit-only vector analysis and candidate management

\`strategies/vector_analyzer.py\` and
\`agent/candidate_manager.py\` analyze and rank candidates using:

- Bootstrap direction cosine mean / lower quantile.
- Leave-one-out direction stability.
- Positive/negative projection gap and standardized separation.
- Outlier residual sensitivity.
- Same-layer pairwise cosine redundancy.

The quality score is norm-invariant and its component weights are saved in
\`candidate_pool.json\`. The manager first preserves coverage across layers,
then fills the candidate budget with high-quality non-redundant directions.
It retains a reserve pool instead of discarding every candidate that does
not make the first cut. Structurally invalid vectors are rejected; uncertain
or low-scoring vectors remain inspectable. Vector quality is a diagnostic
prior, not a substitute for task performance.

The default initial scan uses up to 8 selected vectors. Set
\`--candidate-top-k\` on the lower-level runner to change this budget.
Only selected candidates proceed to injection preflight and generation-based
Selection, which controls inference cost.

### 3. Multi-round candidate validation and targeted refinement

\`agent/multi_round_validator.py\` compares every method/layer/strength
candidate across complementary Fit/Selection rotations. It distinguishes
crossfit-consistent positive results, provisional one-fold results, mixed
results requiring revalidation, and non-promoted candidates. It does not
promote any candidate to a final result based on development data alone.

After the broad scan, \`ResearchPlanner\` prioritizes candidates using both
Fit-only vector quality and their multi-round Selection evidence. It then
runs focused experiments: local strength refinement first, followed by
one-factor negative-construction or activation-pooling changes. If no
candidate has a Selection gain, high-quality reserve candidates can still
receive further testing. The planner continues within the explicit trial
budget; a small first gain does not stop research.

### Artifacts

Each trial fold contains:

- \`vector_build_report.json\`: every generated method/layer and isolated build failure.
- \`vector_bank.pt\`: full candidate tensor bank.
- \`vector_diagnostics.json\`: per-vector quality metrics.
- \`vector_analysis.json\`: candidate counts and analysis summary.
- \`candidate_pool.json\`: selected candidates, reserves, rejected vectors and redundancy.
- \`injection_validation.json\`: hook and injection preflight on selected candidates.
- \`frozen_policy.json\`: generation-based Selection results.
- The trial root's \`trial_summary.json\`: aggregated multi-round candidate evidence.

Run the iterative command with \`--crossfit-rounds 2\` to use both complementary
50/50 development rotations. The 100-question Final partition remains
untouched until an explicit one-time \`--finalize-trial best\` operation.
All memory and candidate artifacts remain local to the current task's
\`--out\` directory; there is no cross-task experience store.
