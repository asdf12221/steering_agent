# Task-Conditioned AgentSteer

## Goal

The adaptation agent constructs candidate steering vectors from the current task.
It does **not** retrieve vectors from a fixed Reasoning/Planning/Tool-Use bank.

For each task, the planner proposes a small set of behavioral hypotheses. The
runtime turns each hypothesis into a matched prompt contrast, extracts fresh
activations from the fit partition, and constructs a task-specific candidate
vector. The planner then inspects evidence and may compose compatible
same-layer candidates before the selection stage.

## Architecture

1. **Task profiling** — summarize the fit partition and model metadata. No
   selection or final-validation examples are used to propose features.
2. **Feature hypothesis generation** — the LLM planner proposes 2–6 task-specific features.
   Each feature has a name, rationale, positive instruction, control instruction,
   and optional expected signal. The deterministic planner uses task-aware
   fallback hypotheses when no API key is configured.
3. **Search-space configuration** — choose inspected decoder layers, registered
   base estimators, activation pooling, and a bounded strength grid.
4. **Fit-only activation extraction** — collect the existing correct/foil answer
   contrasts and a matched feature/control instruction contrast for every
   proposed feature and fit example.
5. **Candidate construction** — build the registered estimator candidates plus
   one fresh mean-contrastive vector per task feature.
6. **Evidence analysis** — measure vector structure, projection gap, pair
   consistency, bootstrap stability, and same-layer cosine similarity.
7. **Agent composition** — optionally compose 2–4 non-redundant candidates.
   Composition is constrained to the same decoder layer and hidden-state space.
8. **Selection and freeze** — validate injection and compare candidate
   generations on the selection partition, then freeze the policy.
9. **Finalization** — evaluate the frozen policy on the final-validation
   partition and export the runtime adapter. Final metrics never feed back into
   feature generation or candidate selection.

## Feature contrast construction

For a proposed feature, the runner keeps the video, question, and correct
completion fixed, while changing only the task-specific instruction:

- positive condition: the feature's operational instruction;
- control condition: a matched instruction that omits that explicit behavior.

At each configured decoder layer, the candidate is:

\[
v_{f,\ell}=\frac{1}{N}\sum_{i=1}^{N}
\left(h_{i,\ell}^{\text{positive feature}}-
h_{i,\ell}^{\text{control}}
\right)
\]

This is a **task-conditioned instruction-contrast direction**. It is a
testable feature hypothesis, not proof that the model contains a clean,
disentangled latent capability with that name. The injection preflight and
held-out selection evaluation are therefore essential. The task feature prompts
and extracted activations are saved with the run for reproducibility.

## Safety and reproducibility constraints

- The planner returns structured JSON and can only call registered tools.
- Planner text is treated as data; no generated code or shell commands execute.
- Between two and six task features are accepted per run.
- All activation/vector construction is restricted to the fit partition.
- Injection preflight and candidate selection are restricted to the selection
  partition.
- Final validation is available only after policy freeze.
- Vector composition requires matching layer and tensor dimensions.
- Feature definitions are fingerprinted. Resuming with a different proposal
  requires a fresh output directory.

## Run

The current extraction backend is **Qwen3-VL video + numeric-answer tasks**.
The task-feature mechanism is designed to be reusable, but other modalities,
answer formats, and model families need an explicit extraction/evaluation
backend before they are supported.

With an OpenAI-compatible planner:

```bash
export OPENAI_API_KEY=...
# Optional for OpenAI-compatible gateways:
# export OPENAI_BASE_URL=https://your-gateway/v1
# export OPENAI_MODEL=your-model

python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/task.jsonl \
  --video-root /path/to/videos \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --out results/task-conditioned-agentsteer \
  --planner-mode llm \
  --max-candidates 48 \
  --selection-only
```

Finalize only after inspecting the frozen selection policy:

```bash
python scripts/run_react_adaptation.py \
  --data-jsonl /path/to/task.jsonl \
  --video-root /path/to/videos \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --out results/task-conditioned-agentsteer \
  --planner-mode llm \
  --max-candidates 48 \
  --resume --finalize-only
```

For offline operation, use `--planner-mode deterministic`; it generates
task-aware fallback hypotheses and still extracts new vectors from the current
fit data. Set `--planner-mode auto` to prefer the LLM when
`OPENAI_API_KEY` is present and otherwise fall back to deterministic planning.

The long-horizon runner propagates its planner choice to the per-trial
adaptation agent. Use `--research-planner-mode auto` (default) or
`--research-planner-mode llm` with `scripts/run_iterative_adaptation.py` to
let the inner agent generate task features with the LLM as well. With
`--research-planner-mode deterministic`, both planning stages use the
task-aware deterministic fallback.

## Artifacts

- `task_features.json`: task-specific hypotheses and paired instructions.
- `feature_states.pt`: fit-only positive/control activations.
- `feature_activation_metadata.json`: feature hash, layer set, and contrast
  protocol.
- `vector_bank.pt`: base estimator vectors and fresh task-feature vectors.
- `vector_diagnostics.json` and `vector_analysis.json`: fit-only diagnostics
  and composition recommendation.
- `injection_validation.json`: selection-only preflight.
- `policy.json` / `frozen_policy.json`: selected and frozen policy.
- `adapted_model.pt`: exported runtime steering adapter.
- `react_trajectory.jsonl`: planner decisions, tool calls, and observations.
