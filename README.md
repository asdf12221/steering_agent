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


## Long-horizon VSI-Bench research agent: history, planning and repeated trials

The new scripts/run_iterative_adaptation.py runs multiple development-only
adaptation experiments, remembering both failures and successes. It **does not
stop** when a small gain is found or after a few unproductive trials.
The stopping boundary is an explicit cumulative max-trials budget, exhaustion
of supported configurations, a persistent infrastructure blocker, or the user.
Increase max-trials on a later invocation to continue from disk.

A versioned hypothesis seed in research/history/vsi_count_comparison_20261123.json
records the historical CAS v2 versus Adaptation Expert comparison: a
pre-answer correctness ridge-probe steering experiment showed +6.92 pp
held-out MRA on its 415 questions, whereas an answer-contrastive robust mean
experiment reported +0.41 pp on a different 365-question split. Those
experiments also changed activation position, injected norm and per-question
gating, so the scores are confounded **hypothesis context, not comparable
selection rewards**.

Agent modules:
- agent/research_memory.py: fsync-backed append-only trial events, recovery,
  duplicate-signature avoidance, failure taxonomy, strategy coverage, grouped
  development evidence, best selection trial, and a regenerable summary.
- agent/research_planner.py: proposes untried controlled experiments from
  history. It explores alternative estimators, layers, negative sampling,
  activation pooling, calibrated direction norms, strength, and per-question
  correctness gating; exploits neighboring configurations if development
  results justify it. An optional LLM can select only from an allow-listed
  proposal library, never execute arbitrary Python or shell.
- strategies/prompt_correctness.py: CAS-v2-style correctness ridge probe
  trained on pre-answer prompt states labelled by baseline correctness,
  calibrated with fit leave-one-out scores.
- scripts/run_react_adaptation.py: new selection-only and finalize-only stages
  so the 100 final questions are not used during iterative search.

The same 200 unique questions are partitioned into a 100-question
development pool and a reserved 100-question final pool. Each trial uses
50 fit / 50 selection. With crossfit-rounds=2, a second complementary
50/50 rotation checks whether gains replicate. Both development rotations
never touch the final 100. Repeated experimentation on the development pool
still induces model-selection bias. Previously inspected benchmark test
questions cannot count as untouched final evaluation.

Preview the next experiment without GPU execution:

    python scripts/run_iterative_adaptation.py \
      --data-jsonl /path/to/object_counting.jsonl \
      --video-root /path/to/videos \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --out results/vsi-iterative-research \
      --seed 42 --group-column scene_name \
      --max-trials 12 --crossfit-rounds 2 \
      --research-planner-mode deterministic

Execute just the first experiment as a complete smoke test by adding
--execute --one-trial to the command. Remove --one-trial to continue until
the explicit budget. Increase --max-trials to 24 or 40 on a later call with
the same output directory to continue, without discarding historical memory.

The memory files are memory/experiment_events.jsonl and
memory/memory_summary.json. Trial artifacts live under
trials/trial-NNNN/fold-0 and optionally fold-1. A stopped process with an
incomplete trial resumes that same trial, rather than falsely counting it
as completed.

Only once the campaign is intentionally finished, explicitly run the same
command with --finalize-trial best instead of --execute. This evaluates the
frozen winner (fold-0) on the reserved 100 exactly once; it never chooses a
fold post hoc by its selection score, and it locks the session thereafter.
Use truly fresh data if prior experiments have already examined any of
those final questions.

The lower-level adaptation runner additionally accepts
--selection-only, --finalize-only --resume,
--vector-methods prompt_correctness_probe, --prompt-gate and
--target-vector-norm. These are research treatments, not guaranteed
performance improvements. The pre-answer correctness approach is motivated
by CAS v2 but has **not** yet been validated as an exact reproduction on the
same checkpoint and same questions.


### Exploratory injection screening versus strict deployment screening

The lower-level adapter defaults to --preflight-policy strict: candidates
must pass tensor/hook checks, vector diagnostics, and a positive
teacher-forced margin screen. A four-example margin screen can be noisy.
The **long-horizon research runner** therefore explicitly uses
--preflight-policy diagnostic: non-finite and invalid-hook vectors still fail,
but structurally valid directions can enter development selection even if
their four-example margin effect is negative. The full selection metrics
decide whether steering stays enabled. This prevents prematurely abandoning
promising directions on the basis of a very small preflight, while preserving
the safety and experiment-audit record in injection_validation.json.
It does not weaken the one-time 100-question final-validation boundary.
