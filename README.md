# AutoSteer: 50-shot Contrastive Activation Steering

> **Current development direction — Auto Steering Agent v1:** the active agent workflow uses 50 direction-fit / 50 parameter-selection / 100 independent-validation / all remaining rows for final test. The older 150-example commands and historical CAS results below are retained as experiment history; use the new [Auto Steering Agent quickstart](docs/AUTO_STEERING_AGENT_V1.md) for new agent runs.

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


## CAS v2: correctness-conditioned dynamic steering

See the [completed GPU evaluation](results/counting-cas-v2-20261122/README.md)
for the v2 metrics, policy decisions, and paired predictions on all 1,053
held-out questions.
See the [four additional calibration splits](results/counting-cas-v2-stability-20261122/README.md)
for the seed-by-seed results and the comparison on questions held out in all
four runs. Reproduce with `bash scripts/launch_counting_cas_v2_stability.sh`
followed by four distinct GPU IDs, then run `scripts/summarize_cas_v2_stability.py`
with the stability campaign and original v2 campaign directories.

The [spatial reasoning transfer evaluation](results/spatial-cas-v2-20261122/README.md)
uses the local 3DSRBench and SpaceCast-Bench datasets. It fits on 50 questions,
validates on 100, and scores the remaining selected single-answer questions using
option accuracy. Reproduce with `bash scripts/launch_spatial_cas_v2.sh 0 1 4 5`
(replace the IDs with four free GPUs), then run
`python scripts/summarize_spatial_cas_v2.py results/spatial-cas-v2-20261122`.

The [additional transfer evaluation](results/transfer-cas-v2-20261122/README.md)
covers FlowBench motion prediction, CV-Bench depth and distance as separate tasks,
and MMSI-Bench multiview reasoning. Each uses two 50/100 calibration splits and
evaluates the full remainder. FlowBench keeps its official test entirely held out.
Reproduce with `bash scripts/launch_transfer_cas_v2.sh 0 1 4 5` (four free GPU
IDs), then run `python scripts/summarize_transfer_cas_v2.py results/transfer-cas-v2-20261122`.

The [next transfer evaluation](results/additional-cas-v2-20261122/README.md)
covers SSI-Bench structure ordering, MMVP paired visual distinctions,
PerceptionBench lettered choices, and MultihopSpatial three-hop choice prediction.
Run `bash scripts/launch_additional_cas_v2.sh 0 1 4 5` with four free GPU IDs,
then `python scripts/summarize_additional_cas_v2.py results/additional-cas-v2-20261122`.

The full GPU v1 results show no reliable held-out gain: VSI-Bench is unchanged, while CV-Bench is down 0.34 MRA points. The paired analysis and limitations are documented in the GPU report at results/counting-full-gpu-20261122/README.md.

The v1 direction contrasts two answer-completion states and may encode the numeric answer token. The v2 experiment instead captures the last user-prompt hidden state before any answer token is supplied. It labels the 50 fit examples by baseline exact correctness, fits a dual ridge probe, and steers only inputs whose correctness score falls below a threshold derived from leave-one-out fit scores. Direction magnitude is normalized to the median fit activation norm. A probe must reach LOO AUC 0.55; the selected policy must show at least 1 pp validation MRA gain and a positive Bonferroni-adjusted paired-bootstrap lower bound. Otherwise deployment falls back to baseline.

Run each dataset into a **new** output directory so the v1 artifacts remain unchanged:

    python scripts/run_counting_cas_v2.py \
      --dataset vsi --data-root /path/to/datasets \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --out results/counting-cas-v2-20261122/vsi

    python scripts/run_counting_cas_v2.py \
      --dataset cv --data-root /path/to/datasets \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --out results/counting-cas-v2-20261122/cv

Run paired analysis of the saved v1 predictions without loading the model:

    python scripts/analyze_counting_results.py results/counting-full-gpu-20261122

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
The immediate milestone is a stable task-level Frozen Steering Policy Builder: construct directions offline, select one fixed layer/strength on validation, refit on the full calibration pool, and evaluate once on held-out data. Per-example method selection and the Dynamic Steering Controller are explicitly deferred. No SAE training or SAE checkpoint is required.

## CAS v3: intervention-benefit-conditioned steering

CAS v3 learns whether a candidate intervention is likely to improve an
individual input, rather than only estimating baseline correctness. It uses
leave-one-fit-example-out directions and leave-one-out benefit predictions,
then selects a gated policy on validation data with a paired, multiplicity-
adjusted confidence bound. Held-out labels are reserved for final reporting.

See [CAS_V3_DESIGN.md](CAS_V3_DESIGN.md) for the algorithm, leakage controls,
run commands, outputs, and limitations. The shared engine supports counting,
spatial, transfer, and additional task loaders through the v3 entry points.

See the [completed CAS v3 replication results](results/cas-v3-20261122/README.md)
for paired v2/v3 comparisons across all 30 runs.

## Steering Toolbox (LLM + VLM)

The repository now includes a reusable, research-oriented steering toolkit. Start with:

- [Steering method landscape and backend comparison](STEERING_LANDSCAPE.md)
- [Toolbox quickstart and CAS-v3 artifact reuse](docs/TOOLBOX_QUICKSTART.md)
- [Machine-readable method catalog](steering_toolbox/catalog.json)

Install and inspect the catalog:

    pip install -e .
    python -m steering_toolbox list
    python -m steering_toolbox list --modality VLM
    python -m steering_toolbox backends

The active no-SAE milestone includes CAA / ActAdd / ridge probes, CAST-style conditional steering, ITI-style per-head probes and pre-projection hooks, low-rank paired-state transforms, token-adaptive steering, norm-preserving rotation, CAS-v3 benefit gates, portable artifacts, and request-scoped Hugging Face hooks. SAE is deferred and is not required. PyVene, NNsight, TransformerLens, SAELens and vLLM-Lens are documented as optional external backends rather than silently vendored.

The native VLM adapter requires explicit module paths and does not yet infer image/video token masks or implement head/KV-cache surgery. Check candidate_modules() and validate every intervention on the target model.


## Stable task-level frozen Steering Policy

This milestone is an offline Policy Builder, not a Dynamic Steering Controller. It constructs one fixed policy per task and applies it unchanged at inference time.

The full input file is split into four disjoint subsets:

| Split | Default size | Purpose |
|---|---:|---|
| Direction construction | 50 | Build CAA directions from contrastive activations |
| Parameter selection | 50 | Select one layer and strength using paired scores |
| Independent validation | 100 | Evaluate the frozen policy once; do not tune from these results |
| Final test | All remaining rows | Final paired evaluation only |

The CAA direction is constructed using only the first 50 examples. The 50 parameter-selection examples choose only the layer and strength; they are never used to refit the direction. The selected policy is saved before independent validation. The 100 validation examples and remaining final-test examples are never used to modify the policy.

Implemented components:

- JSONL / JSON / CSV task adapter with explicit field schema and optional source-group-disjoint splitting.
- Deterministic four-way splitter that assigns every source row exactly once and reserves all remaining rows for final test.
- Batched activation capture and CAA direction fitting on the 50-example fit split.
- Layer/strength grid search on a separate 50-example parameter-selection split with paired, Bonferroni-adjusted bootstrap confidence intervals.
- Frozen policy artifact with model provenance, SHA-256-protected direction tensor, and AlwaysOn runtime.
- Separate 100-example independent-validation and remaining final-test paired reports.
- End-to-end Qwen3-VL-4B VSI object-counting entry point.

This milestone deliberately excludes per-example benefit prediction, runtime method switching, token-adaptive gates and SAE.

See [Frozen Policy Agent design and quickstart](docs/FROZEN_POLICY_AGENT.md).

Create the four-way split from the entire input file:

    python -m steering_toolbox dataset split --path /path/to/task.jsonl --out runs/task-split --direction-fit-size 50 --parameter-selection-size 50 --independent-validation-size 100

Run the Qwen3-VL VSI example:

    python scripts/run_frozen_vsi.py --data-jsonl /path/to/VSI-Bench/test.jsonl --video-root /path/to/VSI-Bench/videos --model Qwen/Qwen3-VL-4B-Instruct --out results/frozen-vsi-caa

Run the multi-task Frozen CAA experiment through the shared Steering Toolbox
(runtime capture, frozen-policy construction, and request-scoped generation):

    python scripts/run_frozen_multitask.py \
      --dataset vsi --data-root /path/to/datasets \
      --model /path/to/Qwen3-VL-4B-Instruct \
      --out results/frozen-toolbox/vsi

Use `--smoke` for a small execution check before a full GPU run. The runner
supports `vsi`, `cv`, `3dsr`, `spacecast`, `flow`, `depth`,
`distance`, `mmsi`, `ssi`, `mmvp`, `perception`, and `multihop`.
Each task writes a protocol manifest with the toolbox version and exact split
IDs. A disabled policy intentionally evaluates as baseline fallback.

