# Steering landscape and implementation map

**Research snapshot: 22 November 2026.** This is a curated engineering map, not a claim that every paper has been independently reproduced. Method records in `steering_toolbox/catalog.json` carry a maturity label and source URL. Re-check upstream repositories, licenses, model support and paper versions before adopting a method.

## 1. The right abstraction: control surface × estimator × selector × transform × gate

Do not organize the library only by paper names. A reusable steering method can be described by:

1. **Control surface** — input/prompt, structure/weights, state/activations/attention, or output/logits/decoding.
2. **Estimator** — learns or extracts a direction, subspace, SAE feature, head score, token sensitivity or other artifact.
3. **Selector** — chooses layer, module, head, token, decoding step or expert.
4. **Transform** — adds, removes, rotates, projects, patches, rescales, edits QK weights or biases logits.
5. **Gate** — determines whether and when the transform fires.
6. **Runtime backend** — Hugging Face hooks, PyVene, NNsight, TransformerLens, vLLM-Lens or a model-specific VLM adapter.
7. **Evaluator** — measures target behavior, task performance, fluency, capability retention, safety, latency and generalization.

This follows the useful component decomposition in AI Steerability 360 (estimator, selector, transform, gate) and extends it with control surface, runtime and evaluation so state, output and structural methods can coexist. See the [ACL 2026 demo paper](https://aclanthology.org/2026.acl-demo.43/) and [IBM AISteer360 repository](https://github.com/IBM/AISteer360).

## 2. Method families

| Family | Representative methods | Typical artifact | Control granularity | Training/calibration |
|---|---|---|---|---|
| Contrastive residual vectors | ActAdd, CAA | One vector or positional vector per layer | Layer / token position | Contrastive examples; no gradient training |
| Probe / head steering | ITI, ridge probe | Linear probe and selected heads/directions | Head / layer | Labeled activation probes |
| Conditional steering | CAST, threshold gates, CAS v2/v3 | Condition detector + behavior vector | Request / token | Small calibration set |
| Distribution-aware steering | IDS and norm-/subspace-aware variants | Scale or projection rule | Input / layer | Activation statistics |
| Sparse feature steering (deferred) | SAE feature addition, suppression or clamping | SAE checkpoint + feature IDs | Feature / token | Compatible pretrained SAE or SAE training |
| Learned representation intervention | ReFT, LoReFT, DAS, RePS | Learned intervention parameters | Subspace / token / layer | Optimization or task calibration |
| Attention / KV / decoding-site | ITI, QK-product edits, KV interventions | Head scores, QK update, cache operation | Head / token / step | Method-dependent |
| VLM visual grounding | VISTA, SteerVLM | Vision-sensitive activations and/or logits | Modality path / layer / token | Some are training-free; others calibrate data |
| Fine-grained VLM control | TLVS | Token-level visual sensitivity and directions | Each decode step | Lightweight calibration |
| Output-space control | Logit bias, constrained decoding | Token biases / decoding rules | Token / step | Usually none |

### Important method notes

- **ActAdd** is a single-pair, positional activation difference. It is not identical to CAA's average over multiple contrastive pairs.
- **CAA** averages positive-minus-negative activations. The activation capture position matters: answer-completion states can accidentally encode answer-token identity. For reasoning tasks, pre-answer or carefully matched states are safer hypotheses to test.
- **ITI** steers selected attention heads using truthfulness-related probes. The toolbox now includes a per-head ridge-probe estimator with disjoint validation ranking and an input pre-hook for the attention output projection. Verify that the chosen module receives concatenated pre-projection head states; a residual-stream hook alone does not reproduce ITI.
- **CAST** separates a condition signal from a behavior direction and gates the behavior vector. The toolbox includes a CAST-style linear condition probe plus an independent CAA behavior direction. A detector with high AUC is not evidence that the intervention helps.
- **SAE feature steering** is catalogued but deferred from the current milestone. No SAE checkpoint or SAELens dependency is required for the active methods.
- **ReFT / LoReFT / DAS** are learned representation interventions. The toolbox includes a generic low-rank paired-state map primitive, but does not claim canonical ReFT/LoReFT task-loss optimization.
- **VISTA** combines activation-space visual information reinforcement with early-layer token-logit information. It is not a generic single-vector recipe. The paper reports training-free inference-time intervention and evaluates hallucination benchmarks: [PMLR 2025](https://proceedings.mlr.press/v267/li25ca.html).
- **SteerVLM** studies lightweight activation steering for VLM control and hallucination mitigation, and introduces the VNIA dataset: [Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1285/).
- **TLVS** argues visual conditioning is sparse and local across decoding steps, and uses token-level visual-sensitivity-adaptive steering: [ICML 2026 / PMLR](https://proceedings.mlr.press/v306/zhang26cg.html). The toolbox provides a token-adaptive transform and selector interface, but the sensitivity estimator remains model-specific.
- **QK Product Steering** is a structural QK-weight edit, not a reversible per-request residual hook. Keep it in a separate model copy and evaluate weight-edit side effects: [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.742/).
- **Selective Steering** is a geometry-aware, norm-preserving layer-selection method; treat the 2026 paper/code as a separate transform family rather than ordinary vector addition: [arXiv:2601.19375](https://arxiv.org/abs/2601.19375).
- **KV-cache interventions** such as Memory Inception manipulate cache state rather than the residual stream. They require cache-layout and position-aware runtime support, which the native hook adapter does not provide: [arXiv:2605.06225](https://arxiv.org/abs/2605.06225).
- **CAS v3** predicts paired intervention benefit rather than baseline correctness. The repository's completed replication campaign reports deployed gains only on VSI-Bench counting (4/5 seeds; average +4.67 MRA points including the fallback seed); 25 other task/seed runs fell back to baseline. It is a useful benchmark-specific result, not evidence of general VLM transfer. See `results/cas-v3-20261122/README.md`.



## 2.1 Choose a method by the problem

| Goal | First methods to compare | Why / caution |
|---|---|---|
| Simple behavior or style control | ActAdd, CAA | Fast baseline; monitor coherence and unrelated capability drift |
| Conditional refusal / behavior policy | CAST, probe gate + CAA | Separate condition-detection errors from intervention failures |
| Truthfulness / factuality | ITI, SAE feature steering, CAA | ITI needs head-level access; a truthfulness probe is not a causal guarantee |
| VLM object hallucination | VISTA, SteerVLM, TLVS | Prefer visual-evidence-aware and decode-step methods; validate image-token handling |
| Task-specific visual reasoning | CAA/CAS v3, ReFT/LoReFT | Current CAS v3 positive evidence is concentrated on VSI counting; do not assume transfer |
| Feature-level interpretability | SAE feature steering | Requires a compatible SAE and feature validation |
| Causal localization | Activation patching with NNsight / PyVene | Analysis first; causal importance does not guarantee a useful control direction |
| High-throughput inference | vLLM-Lens or AISteer360 integrations | Benchmark per-request hook overhead and serving compatibility |

## 3. Engineering backend map

| Backend | Best use | LLM | VLM | Status in this repository |
|---|---|---:|---:|---|
| Native Hugging Face hooks | Minimal request-scoped residual hooks and custom gates | Yes | Yes, with explicit module paths | Included; basic adapter |
| [PyVene](https://github.com/stanfordnlp/pyvene) | Composable, serializable PyTorch interventions | Yes | Architecture-dependent | Optional backend; not vendored |
| [NNsight](https://github.com/ndif-team/nnsight) | Activation tracing, intervention and remote model access | Yes | Model-dependent | Optional backend; not vendored |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | Decoder-only mechanistic interpretability and activation cache | Strong | Limited / model-dependent | Optional backend |
| [SAELens](https://github.com/decoderesearch/SAELens) | Load, train and analyse sparse autoencoders | Strong | Any compatible PyTorch layer, checkpoint-dependent | Optional backend |
| [vLLM-Lens](https://github.com/UKGovernmentBEIS/vllm-lens) | Per-request activation capture and steering in vLLM serving | Strong | Depends on vLLM model support | Optional backend |
| [AI Steerability 360](https://github.com/IBM/AISteer360) | Composable steering pipelines and Inspect-based evaluation | Strong | Verify model support | External toolkit to compare / bridge |
| [EasyEdit2](https://github.com/zjunlp/EasyEdit) | Unified inference-time steering workflows and editing ecosystem | Strong | Expanded multimodal support; verify each method | External toolkit to compare / bridge |
| [VLM-Lens](https://github.com/compling-wat/vlm-lens) | Extract and inspect VLM internal representations | — | Strong focus | External research tool |

The library intentionally does not vendor these projects. Their release cadence, licenses, dependencies and model support are independent. The `backends` CLI only detects selected optional Python packages; it does not certify compatibility.

## 4. What this repository implements now

The first toolbox slice is deliberately small and testable:

- **Estimators:** CAA mean-difference, ActAdd positional difference, dual-ridge discriminative direction, binary ridge probes, CAST-style condition/behavior decomposition, ITI-style per-head probe ranking, paired-state low-rank map fitting.
- **Gates:** always-on, linear threshold, binary linear-probe gate, CAS-v3 benefit predictor, callable, AND/OR composition.
- **Transforms:** additive residual update, projection removal, per-head additive steering, token-adaptive strength, norm-preserving rotation, low-rank paired-state map, logit bias helper. SAE is deferred.
- **Pipeline:** compose rules by module path; choose token/request gate scope, phase and positions.
- **Runtime:** request-scoped Hugging Face/PyTorch output hooks and input pre-hooks, including capture of pre-output-projection attention head activations.
- **Discovery:** JSON method catalog and optional backend availability check.

The native adapter is intentionally not a universal hook engine. ITI-style input hooks only work when the selected module input is actually the concatenated pre-output-projection head tensor. It does not promise beam reordering, speculative decoding, tensor-parallel serving, arbitrary attention-head layouts, every VLM architecture, or concurrent sessions sharing one model object. For those cases, use a supported serving backend or write a model-specific adapter.

## 5. VLM design: target the modality path deliberately

A VLM can expose distinct module paths for:

- vision encoder blocks;
- multimodal projector / merger;
- language decoder blocks;
- cross-attention or fusion modules;
- attention heads and KV-cache state.

Do not assume the same vector can be applied at all these sites. Record the module path, tensor shape, token positions, modality mask, image/video preprocessing, model revision and processor revision in every artifact manifest.

For Qwen3-VL, inspect `model.named_modules()` and identify the exact language decoder or vision module path from the loaded checkpoint. The current adapter can target a decoder block output, but does not automatically map image-token spans or split visual/text tokens. A VLM-specific adapter should add modality masks before claiming token-selective visual steering.

## 6. Evaluation protocol

Every method run should record:

- model and processor identifiers/revisions, dtype, device, attention backend;
- dataset version, split IDs, group-disjointness and whether the benchmark split is official test data;
- estimator data and label definition;
- capture module, layer, token pooling and prompt/completion boundary;
- gate score calibration, threshold, gate rate and fallback rate;
- transform, vector norm, strength and maximum perturbation ratio;
- paired baseline/intervention outcomes, confidence intervals and multiple-comparison correction;
- target metric plus general capability, answer quality, hallucination, latency and memory side effects.

Do not select and report a method on the same held-out labels. A high probe AUC only measures prediction of the probe's label; it does not measure treatment benefit. CAS v3 results in this repository illustrate why these should be separate.

## 7. Research sources and reading list

- [Inference-Time Model Steering via Predictive-State Intervention: A Survey (2026 preprint)](https://assets-eu.researchsquare.com/files/rs-9849186/v1_covered_8d39d555-1d20-43af-856b-1c4ea1d5f662.pdf) — organizes inference-time steering by intervention location and compares latent, logit and distribution-level controls. Treat as a recent preprint, not a peer-reviewed consensus.
- [AI Steerability 360 (ACL 2026 demo)](https://aclanthology.org/2026.acl-demo.43/) — reusable estimator/selector/transform/gate abstractions.
- [SteerScope](https://yht0511.github.io/SteerScope/) — multi-dimensional steering evaluation including efficacy, language quality, capabilities, safety, generalization and sample sensitivity.
- [Steerability Challenge](https://steerability.github.io/competition/) — evaluation framing for reducing dishonesty while preserving general capability.
- [vLLM-Lens](https://github.com/UKGovernmentBEIS/vllm-lens) — serving-time activation capture and per-request steering hooks.
- [PyVene](https://github.com/stanfordnlp/pyvene), [SAELens](https://github.com/decoderesearch/SAELens), [EasyEdit2](https://github.com/zjunlp/EasyEdit).

A third-party curated index, [Awesome LLM Steering](https://dlmastery.github.io/steeringresearch/awesome-steering.html), is useful for discovery but should not be treated as an authoritative source. Verify each paper and code release independently.


## 8. Stable task-level Frozen Policy Builder

The active implementation is a fixed task-level policy, not a Dynamic Steering Controller. The full source file is split into 50 direction-fit examples, 50 parameter-selection examples, 100 independent-validation examples, and every remaining row as final test.

CAA directions are computed only from the first 50 examples. The second 50 select a layer and strength without refitting the direction. The policy is saved before the 100-example independent validation. The final test split is not touched until after validation reporting and is never used for policy decisions.

The splitter optionally keeps whole source groups together, fails closed when exact group sizes cannot be formed, and records every split ID in a manifest. If the source is an official benchmark test partition, the development subsets are test-adapted and the remaining rows must not be described as the benchmark's untouched official score.

See [docs/FROZEN_POLICY_AGENT.md](docs/FROZEN_POLICY_AGENT.md). This milestone excludes per-example method selection, benefit prediction, runtime gating and SAE.
