"""History-conditioned, budget-driven experiment planning for the steering expert.

The planner is intentionally conservative about evidence: it never ranks new
configurations directly by historical held-out scores from different splits.
A bounded deterministic candidate library ensures repeatability. An optional
LLM can choose an ID from this library; it cannot issue arbitrary operations.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from agent.research_memory import ExperimentMemory, canonical_hash


DEFAULT_CONFIG: dict[str, Any] = {
    "vector_methods": ["robust_mean_contrastive"],
    "negative_strategy": "multi_negative",
    "activation_pooling": "answer_last_token",
    "layers": [24],
    "strengths": [0.1, 0.4],
    "prompt_gate": False,
    "target_vector_norm": None,
    "injection_validation_samples": 4,
}


def _recipe(method: str, **changes: Any) -> dict[str, Any]:
    value = {**DEFAULT_CONFIG, "vector_methods": [method]}
    value.update(changes)
    return value


def candidate_library(
    layers: list[int] | None = None,
    include_prompt_probe: bool = True,
) -> list[dict[str, Any]]:
    """A planned, non-cartesian search with focused follow-up hypotheses."""
    models = []
    preferred = [24, 16] if layers is None else list(layers)
    primary = preferred[0]
    alternate = preferred[1] if len(preferred) > 1 else primary

    def add(hypothesis: str, method: str, **changes: Any) -> None:
        config = _recipe(method, **{"layers": [primary], **changes})
        models.append({
            "proposal_id": f"candidate-{len(models) + 1:03d}",
            "hypothesis": hypothesis,
            "config": config,
            "variable_changed": list(changes) or ["vector_method"],
        })

    if include_prompt_probe:
        add(
            "Reproduce the historically promising pre-answer correctness direction without instance gating.",
            "prompt_correctness_probe",
        )
        add(
            "Test whether per-example low-correctness gating explains additional gains.",
            "prompt_correctness_probe", prompt_gate=True,
        )
    add(
        "Reproduce the current robust contrastive direction as a controlled starting point.",
        "robust_mean_contrastive",
    )
    add(
        "Equalize the robust direction magnitude to the historical CAS-v2 reference norm.",
        "robust_mean_contrastive", target_vector_norm=106.155,
    )
    add(
        "Separate the effect of mean aggregation from robust aggregation at a matched norm.",
        "mean_contrastive", target_vector_norm=106.155,
    )
    if include_prompt_probe:
        add(
            "Check sensitivity of the pre-answer correctness direction to steering strength.",
            "prompt_correctness_probe", strengths=[0.05, 0.2], prompt_gate=True,
        )
        add(
            "Test whether the pre-answer correctness direction transfers to another decoder layer.",
            "prompt_correctness_probe", layers=[alternate], prompt_gate=True,
        )
    add(
        "Check whether answer-token mean pooling reduces end-token sensitivity.",
        "robust_mean_contrastive", activation_pooling="answer_mean_pool",
    )
    add(
        "Test if hard model negatives yield a cleaner robust contrastive direction.",
        "robust_mean_contrastive", negative_strategy="model_hard",
    )
    add(
        "Check whether near-miss foils better isolate count discrimination.",
        "mean_contrastive", negative_strategy="near_miss",
    )
    add(
        "Compare class centroid shift with paired mean under multiple negative completions.",
        "mass_mean_shift",
    )
    add(
        "Evaluate probe weights learned from teacher-forced answer activations.",
        "probe_direction",
    )
    add(
        "Regularized covariance correction may improve noisy small-sample directions.",
        "regularized_lda",
    )
    add(
        "Check whether normalized pair differences stabilize the direction.",
        "normalized_contrastive",
    )
    add(
        "Explore a different source layer without changing the estimator.",
        "robust_mean_contrastive", layers=[alternate],
    )
    add(
        "Test whether a stronger raw contrastive injection was needed.",
        "robust_mean_contrastive", strengths=[0.4, 0.8],
    )
    if include_prompt_probe:
        add(
            "Probe the effect of sample-level gating with an alternate pooling configuration (the probe still uses prompt states).",
            "prompt_correctness_probe", activation_pooling="answer_mean_pool", prompt_gate=True,
        )
    add(
        "Test robustness to plausible instead of model-generated negative answers.",
        "robust_mean_contrastive", negative_strategy="plausible",
    )
    add(
        "Evaluate answer mean-pooling together with class-centroid estimation.",
        "mass_mean_shift", activation_pooling="answer_mean_pool",
    )
    add(
        "Test covariance-corrected direction at a matched intervention norm.",
        "regularized_lda", target_vector_norm=106.155,
    )
    add(
        "Test probe-derived answer direction under larger intervention magnitude.",
        "probe_direction", target_vector_norm=106.155,
    )
    add(
        "Check the smaller steering regime to reduce harmful intervention.",
        "mean_contrastive", strengths=[0.02, 0.08],
    )
    add(
        "A single contrastive pair provides a low-data control condition.",
        "actadd_single_pair",
    )
    add(
        "PCA is a diagnostic control: variance may not align with correctness.",
        "pca_direction",
    )
    add(
        "Try class-mean shift with model hard negatives.",
        "mass_mean_shift", negative_strategy="model_hard",
    )
    add(
        "Test stronger robust direction on alternate layer.",
        "robust_mean_contrastive", layers=[alternate], strengths=[0.2, 0.4],
    )
    return models


def config_distance(first: dict[str, Any], second: dict[str, Any]) -> int:
    return sum(first.get(k) != second.get(k) for k in DEFAULT_CONFIG)


class ResearchPlanner:
    """Choose the next *new* experiment using coverage, results and failure causes."""

    def __init__(self, mode: str = "deterministic", model: str | None = None, base_url: str | None = None):
        self.mode = mode
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if mode not in {"deterministic", "auto", "llm"}:
            raise ValueError("Research planner mode must be deterministic, auto, or llm.")
        if mode == "llm" and not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Research LLM planner needs OPENAI_API_KEY.")

    def _llm_choice(
        self, summary: dict[str, Any], options: list[dict[str, Any]]
    ) -> str | None:
        if self.mode == "deterministic" or (self.mode == "auto" and not os.getenv("OPENAI_API_KEY")):
            return None
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        prompt = {
            "goal": (
                "Continue iterative steering experiments until the explicit budget. "
                "A small improvement or several failures must not cause stopping. "
                "Historical held-out comparisons are confounded and only motivate "
                "hypotheses; rank next experiments by development-set evidence."
            ),
            "memory": summary,
            "available_proposals": options[:15],
            "output_schema": {"proposal_id": "one exact available proposal ID"},
        }
        payload = {
            "model": self.model, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Select one listed experimental proposal ID. Output JSON only. Never create code or choose an unavailable experiment."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                answer = json.loads(response.read().decode("utf-8"))
            content = json.loads(answer["choices"][0]["message"]["content"])
            proposal_id = content.get("proposal_id")
            if proposal_id in {item["proposal_id"] for item in options[:15]}:
                return proposal_id
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            # A planner transport error is not a reason to end the experiment campaign.
            pass
        return None

    def propose(
        self,
        memory: ExperimentMemory,
        layers: list[int] | None = None,
        include_prompt_probe: bool = True,
    ) -> dict[str, Any] | None:
        tried = memory.used_signatures()
        trials = list(memory.trial_events().values())
        last = trials[-1] if trials else None
        best = memory.summary()["best_selection_trial"]
        candidates = [
            item for item in candidate_library(layers, include_prompt_probe)
            if canonical_hash(item["config"]) not in tried
        ]
        if not candidates:
            # Continue exploring beyond the initial 25 curated experiments.
            # Expand only supported settings; avoid previously tried signatures.
            methods = [
                "prompt_correctness_probe", "mean_contrastive",
                "robust_mean_contrastive", "mass_mean_shift",
                "normalized_contrastive", "probe_direction", "regularized_lda",
            ] if include_prompt_probe else [
                "mean_contrastive", "robust_mean_contrastive", "mass_mean_shift",
                "normalized_contrastive", "probe_direction", "regularized_lda",
            ]
            preferred_layers = list(layers or [24, 16])
            generated: list[dict[str, Any]] = []
            for method in methods:
                for negative in ["model_hard", "multi_negative", "near_miss", "plausible"]:
                    for pooling in ["answer_last_token", "answer_mean_pool"]:
                        for layer in preferred_layers:
                            for strength in [[0.05, 0.1], [0.15, 0.3], [0.3, 0.6]]:
                                config = _recipe(
                                    method, layers=[layer], negative_strategy=negative,
                                    activation_pooling=pooling, strengths=strength,
                                    prompt_gate=False,
                                )
                                signature = canonical_hash(config)
                                if signature not in tried:
                                    generated.append({
                                        "proposal_id": f"extended-{len(generated) + 1:04d}",
                                        "hypothesis": (
                                            "Expand unexplored estimator/negative/pooling/layer/strength "
                                            "settings after curated hypotheses were exhausted."
                                        ),
                                        "config": config,
                                        "variable_changed": [
                                            "method", "negative_strategy", "activation_pooling",
                                            "layers", "strengths",
                                        ],
                                    })
            candidates = generated
        if not candidates:
            return None

        # The strongest prior clue is the previously successful pre-answer
        # correctness direction, but it is *not* scored as a comparable trial.
        # Once new selection evidence exists, favor nearby causal ablations.
        best_config = best["config"] if best and best["selection_mean_delta_mra"] > 0 else None
        def priority(item: dict[str, Any]) -> tuple[float, int]:
            cfg = item["config"]
            index = int(item["proposal_id"].split("-")[-1])
            score = -0.01 * index  # broad, reproducible exploration across the library
            if cfg["vector_methods"] == ["prompt_correctness_probe"]:
                score += 0.65
            if cfg["target_vector_norm"] is not None:
                score += 0.15
            if best_config is not None:
                distance = config_distance(cfg, best_config)
                if distance == 1:
                    score += 0.95  # exploit via controlled one-factor changes
                elif distance >= 3:
                    score += 0.10  # preserve some exploratory diversity
            if last is not None and last["status"] == "failed":
                reason = (last.get("result") or {}).get("category")
                if reason == "no_eligible_vectors" and cfg["vector_methods"] == last["proposal"]["config"]["vector_methods"]:
                    score -= 0.3
            return score, -index

        candidates.sort(key=priority, reverse=True)
        selected_id = self._llm_choice(memory.summary(), candidates)
        selected = next(
            (item for item in candidates if item["proposal_id"] == selected_id),
            candidates[0],
        )
        selected = dict(selected)
        prior_count = memory.summary()["completed"]
        if prior_count:
            last_result = last.get("result") or {}
            delta = last_result.get("selection_mean_delta_mra")
            selected["reason"] = (
                f"Use {prior_count} completed development trials and {memory.summary()['failed']} "
                f"failures; last selection delta={delta}. Keep exploring despite small/zero "
                f"gains, and test the stated new hypothesis without reusing past configuration."
            )
        else:
            selected["reason"] = (
                "Historical VSI comparison suggests a promising correctness-conditioned prompt "
                "direction, but direction/norm/gating/split were confounded; start controlled "
                "development-only experiments."
            )
        return selected
