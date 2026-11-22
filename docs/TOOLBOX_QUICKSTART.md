# Steering Toolbox quickstart

## Install

From the repository root:

```bash
pip install -e ".[hf]"
# Optional integrations can be installed separately, for example:
# pip install -e ".[sae]" or pip install -e ".[trace]"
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
