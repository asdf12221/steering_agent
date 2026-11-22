# Steering Toolbox quickstart

## Install

From the repository root:

```bash
pip install -e ".[hf]"
# Optional integrations can be installed separately, for example:
# pip install -e ".[trace]" or pip install -e ".[reft]"
python -m steering_toolbox list
python -m steering_toolbox list --modality VLM
python -m steering_toolbox backends
```

The native path only requires the repository's PyTorch dependency. Optional backends are installed separately.

## Build a CAA vector

Capture positive and negative activations from the same model revision, layer and token-pooling convention. The estimator does not run the model or choose a capture point for you.

```python
import torch
from steering_toolbox import CAAEstimator

# [n_pairs, hidden_size], each row is a matched positive/negative activation.
direction = CAAEstimator(pooling="last").fit(positive_acts, negative_acts)
torch.save(direction.cpu(), "caa_layer24.pt")
```

For a single prompt pair with position-wise activations [sequence, hidden], use ActAddEstimator.

## Apply a static direction with Hugging Face

```python
import torch
from steering_toolbox import AdditiveTransform, SteeringPipeline, SteeringRule
from steering_toolbox.adapters import HuggingFaceHookAdapter

# model is a loaded Hugging Face PyTorch model.
adapter = HuggingFaceHookAdapter(model)
print(adapter.candidate_modules())  # inspect exact paths; do not guess them

direction = torch.load("caa_layer24.pt", map_location="cpu", weights_only=True)
rule = SteeringRule(
    name="caa-l24",
    target="model.layers.24",  # replace with a path from candidate_modules()
    vector=direction,
    strength=0.1,
    transform=AdditiveTransform(norm_match=False),
    positions="last",
    gate_scope="request",
)
pipeline = SteeringPipeline([rule], name="counting-caa")

with adapter.session(pipeline, request_id="example-001"):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

The first model forward is treated as prompt prefill; later forwards are treated as decode steps. Use adapter.capture(["model.language_model.layers.24"], positions="last") to collect the final prompt-token activation from the first forward. A request-scoped gate is evaluated on the last prompt position once and cached for subsequent decode calls. The default positions=last modifies only the final sequence position on each forward, matching the simple generation-time residual hook used in the repository's CAS experiments.

## Load and call a frozen policy through the toolbox

For a saved task-level policy, use the public generation helper instead of
registering hooks in application code:

~~~python
import torch
from steering_toolbox import FrozenSteeringPolicy, generate_with_frozen_policy
from steering_toolbox.adapters import HuggingFaceHookAdapter

# model and processor are already loaded for the exact policy model.
adapter = HuggingFaceHookAdapter(model)
policy = FrozenSteeringPolicy.load("runs/counting/frozen_policy/policy")

with torch.inference_mode():
    output = generate_with_frozen_policy(
        model,
        adapter,
        policy,
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        request_id="question-001",
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        use_cache=True,
    )
~~~

The helper validates that the adapter wraps the model being called and checks
the policy's model ID and pinned revision. If the saved policy is disabled, it
runs the baseline without installing hooks. The caller remains responsible for
loading the correct model/processor and supplying model-specific inputs. Wrap
the call in torch.inference_mode() (and the desired autocast context).

## Reuse a CAS-v3 benefit predictor

CAS-v3 writes models.pt with benefit_models and correctness_directions, and policy.json with the selected gate_threshold. The benefit model is trained on the activation at the selected decoder layer's final prompt position.

```python
import json
import torch
from steering_toolbox import BenefitPredictorGate, SteeringPipeline, SteeringRule
from steering_toolbox.adapters import HuggingFaceHookAdapter

models = torch.load("results/cas-v3-20261122/seed-42/vsi/models.pt",
                    map_location="cpu", weights_only=True)
policy = json.load(open("results/cas-v3-20261122/seed-42/vsi/policy.json"))
if not policy.get("enabled", False):
    raise RuntimeError("CAS-v3 policy is disabled; use the baseline for this run.")
candidate = policy["best_candidate"]
layer = int(candidate["layer"])
strength = float(candidate["strength"])
threshold = float(candidate["gate_threshold"])
field = f"INTERVENTION_L{layer}_A{strength:g}"

gate = BenefitPredictorGate.from_cas_v3(models["benefit_models"][field], threshold)
direction = models["correctness_directions"][layer]
rule = SteeringRule(
    name="cas-v3-benefit",
    target=f"model.language_model.layers.{layer}",  # confirm using candidate_modules()
    vector=direction,
    strength=strength,
    gate=gate,
    positions="last",
    gate_scope="request",
)
adapter = HuggingFaceHookAdapter(model)
with adapter.session(SteeringPipeline([rule], name="cas-v3"), request_id="sample"):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

Only deploy this rule when the saved policy says enabled: true. If disabled, run the baseline. This snippet demonstrates artifact reuse; it does not imply that the current CAS-v3 checkpoint transfers to another model or task.

## VLM caution

For Qwen3-VL, model.language_model.layers.<n> may be the appropriate decoder path in a given Transformers version, but always confirm the exact loaded model's named_modules() output. The adapter does not infer visual-token masks or distinguish image/video token spans. You can pass a selector callback to SteeringRule that reads a precomputed visual-token mask from the session metadata; the processor/model-specific code must create that mask. Do not steer the vision encoder, projector and language decoder with one vector unless the experiment explicitly validates that choice.

## Runtime limits

- One active session per model instance; do not register concurrent sessions on the same model object.
- Basic eager PyTorch forward hooks only; no guarantee for beam reordering, speculative decoding, compiled graphs, tensor parallelism or vLLM.
- Module output must be a tensor or tuple/list with a tensor first.
- Request-scoped gates require a prefill forward in the same session.
- For high-throughput serving, prefer a backend designed for serving such as vLLM-Lens and benchmark hook overhead.


## CAST-style conditional steering (no SAE required)

Fit the condition detector and behavior direction from separate activation sets. Keep a disjoint validation set for the condition probe.

```python
from steering_toolbox import CASTEstimator, SteeringPipeline
from steering_toolbox.adapters import HuggingFaceHookAdapter

cast = CASTEstimator(ridge=1.0).fit(
    condition_states, condition_labels,       # [n, hidden], labels 0/1
    behavior_positive, behavior_negative,     # matched behavior examples
    validation_states=condition_valid_states,
    validation_labels=condition_valid_labels,
)
rule = cast.to_rule(
    name="cast-condition",
    target="model.layers.18",
    strength=0.08,
    positions="last",
    gate_scope="request",
)
adapter = HuggingFaceHookAdapter(model)
with adapter.session(SteeringPipeline([rule]), request_id="cast-example"):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

This implements the reusable CAST-style core: a linear condition probe gates a separately estimated CAA behavior direction. It does not claim exact reproduction of every published CAST variant.

## ITI-style head steering

Capture the input to the attention output projection. For common decoder architectures this is the concatenated per-head context before the output projection; verify the target module and shape for the loaded model.

```python
with adapter.capture(
    "model.layers.18.self_attn.o_proj",
    source="input",
    positions="all",
) as captured:
    model(**prompt_inputs)

# Convert captured [batch, sequence, heads * head_dim] states into
# [examples, heads, head_dim], using your chosen prompt token pooling.
train_heads = ...
valid_heads = ...

from steering_toolbox import ITIHeadEstimator, SteeringPipeline
iti = ITIHeadEstimator(ridge=1.0).fit(
    train_heads, train_labels, valid_heads, valid_labels, top_k=8
)
rule = iti.to_rule(
    name="iti-heads",
    target="model.layers.18.self_attn.o_proj",
    strength=0.05,
)
with adapter.session(SteeringPipeline([rule])):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

The ITI estimator requires a disjoint validation split to rank heads. The generated rule uses an input pre-hook on the output projection; this is not interchangeable with steering the already-projected attention output.

## Token-adaptive VLM steering

The runtime can apply different steering strengths at each token. Supply the visual-token mask and sensitivity scores from model-specific preprocessing or a validated sensitivity estimator.

```python
from steering_toolbox import TokenAdaptiveAdditiveTransform, SteeringPipeline, SteeringRule

rule = SteeringRule(
    name="visual-token-adaptive",
    target="model.language_model.layers.24",
    vector=visual_direction,
    strength=0.1,
    transform=TokenAdaptiveAdditiveTransform(
        sensitivity_key="token_sensitivity",
        min_scale=0.0,
        max_scale=1.0,
    ),
    selector=lambda hidden, ctx: ctx.metadata["visual_mask"],
    positions="all",
    gate_scope="token",
)
metadata = {
    "visual_mask": visual_token_mask,        # [batch, sequence]
    "token_sensitivity": sensitivity_scores, # [batch, sequence], scaled to [0, 1]
}
with adapter.session(SteeringPipeline([rule]), metadata=metadata):
    output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

This is a TLVS-style runtime primitive, not an implementation of TLVS's sensitivity estimator. Do not treat all multimodal token IDs as visual tokens without checking the model processor and attention mask.

## Low-rank paired-state intervention

For a lightweight learned representation map, fit a low-rank residual transform from paired source/target activations. This is a ReFT-style building block, not canonical LoReFT training.

```python
from steering_toolbox import PairedStateMapEstimator, SteeringPipeline, SteeringRule

transform = PairedStateMapEstimator(ridge=1.0).fit(
    source_states, target_states, rank=4
)
rule = SteeringRule(
    name="paired-low-rank",
    target="model.layers.20",
    vector=None,
    transform=transform,
    strength=0.2,
    positions="last",
)
```

## Geometry-aware steering

```python
from steering_toolbox import NormPreservingRotationTransform, SteeringPipeline, SteeringRule

rule = SteeringRule(
    name="norm-preserving",
    target="model.layers.20",
    vector=direction,
    transform=NormPreservingRotationTransform(),
    strength=0.25,  # fraction of the angle toward the target direction, in [0, 1]
)
```

The rotation preserves each activation's L2 norm. It is a reusable geometric primitive, not the full layer-selection algorithm from Selective Steering.


## Stable task-level frozen policy (no Dynamic Controller)

This milestone builds one fixed task-level policy offline and applies it unchanged at inference time. It does not perform per-example benefit prediction, method switching, token-adaptive control or SAE.

The entire input file is assigned to four disjoint splits:

- 50 direction-fit examples: construct the CAA direction.
- 50 parameter-selection examples: select one layer and strength; do not refit the direction.
- 100 independent-validation examples: evaluate the frozen policy once, without tuning.
- All remaining examples: final test, untouched until independent validation has been reported.

Create the split from the entire JSONL/JSON/CSV file:

~~~bash
python -m steering_toolbox dataset split \
  --path /path/to/task.jsonl \
  --out runs/task-split \
  --input-field question \
  --target-field answer \
  --id-field id \
  --direction-fit-size 50 \
  --parameter-selection-size 50 \
  --independent-validation-size 100 \
  --seed 42
~~~

Add --group-field scene_name to keep complete scenes/videos in one split. Exact-size group splitting fails closed if it cannot satisfy all three requested sizes. The remaining groups are assigned to final test. The split manifest records all IDs and group-overlap checks.

For the Qwen3-VL-4B VSI object-counting run:

~~~bash
python scripts/run_frozen_vsi.py \
  --data-jsonl /path/to/VSI-Bench/test.jsonl \
  --video-root /path/to/VSI-Bench/videos \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --out results/frozen-vsi-caa \
  --question-type object_counting \
  --direction-fit-size 50 \
  --parameter-selection-size 50 \
  --independent-validation-size 100 \
  --layers 8 16 24 30 \
  --strengths 0.05 0.1 0.2 0.4
~~~

The run writes separate direction-fit, parameter-selection, independent-validation and final-test manifests/predictions, a frozen policy, search results, direction stability diagnostics and separate metrics for validation and final test.

Important: if the source JSONL is the official VSI-Bench test partition, using 200 examples for construction, selection and validation makes the remaining subset an internally held-out final test, not an untouched official benchmark test score. For a publishable official-test result, build and select the policy on a separate training/validation partition.
