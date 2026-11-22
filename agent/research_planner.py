"""Single-task research planner over registered steering estimators.

Each campaign builds proposals using only its current task profile and its own
persisted development experiments. No cross-task memory, benchmark defaults,
or external experiment results are consulted. A small gain or several failures
never end a campaign.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from agent.research_memory import ExperimentMemory, canonical_hash
from strategies.vector_strategies import strategy_catalog


DEFAULT_CONFIG: dict[str, Any] = {
    "vector_methods": ["mean_contrastive"],
    "negative_strategy": "multi_negative",
    "activation_pooling": "answer_last_token",
    "layers": [16],
    "strengths": [0.1, 0.4],
    "prompt_gate": False,
    "target_vector_norm": None,
    "injection_validation_samples": 4,
}


METHOD_HYPOTHESES = {
    "mean_contrastive": "Establish the paired mean activation-difference reference.",
    "robust_mean_contrastive": "Test if reducing outlier influence yields a more stable steering direction.",
    "mass_mean_shift": "Compare class centroid separation with paired differences.",
    "normalized_contrastive": "Test whether unequal activation-difference magnitudes explain instability.",
    "probe_direction": "Fit a regularized discriminative probe on answer activations.",
    "regularized_lda": "Test covariance-adjusted class separation with small-sample ridge regularization.",
    "prompt_correctness_probe": "Test whether pre-answer correctness signals offer a usable steering direction.",
    "actadd_single_pair": "Use a single positive-negative contrast as a low-sample control.",
    "pca_direction": "Use the principal-variance direction as an experimental diagnostic control.",
}


def _recipe(method: str, primary: int = 16, **changes: Any) -> dict[str, Any]:
    config = {**DEFAULT_CONFIG, "vector_methods": [method], "layers": [primary]}
    config.update(changes)
    return config


def candidate_library(
    layers: list[int] | None = None,
    include_prompt_probe: bool = True,
    task_profile: dict[str, Any] | None = None,
    allowed_methods: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate bounded, comparable research treatments for the *current* task."""
    available = {item["name"] for item in strategy_catalog()}
    if allowed_methods is not None:
        unknown = set(allowed_methods) - available
        if unknown:
            raise ValueError(f"Unknown registered steering methods: {sorted(unknown)}")
        available.intersection_update(allowed_methods)
    if not include_prompt_probe:
        available.discard("prompt_correctness_probe")
    if task_profile and task_profile.get("answer_format") != "numeric":
        available.discard("prompt_correctness_probe")
    if not available:
        raise ValueError("No compatible registered vector estimators.")

    chosen_layers = list(dict.fromkeys(layers or [16, 24]))
    if any(not isinstance(layer, int) or layer < 0 for layer in chosen_layers):
        raise ValueError("Candidate layers must be non-negative integers.")
    primary = chosen_layers[0]
    alternate = chosen_layers[1] if len(chosen_layers) > 1 else primary
    proposals: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(method: str, hypothesis: str, **changes: Any) -> None:
        if method not in available:
            return
        config = _recipe(method, primary=primary, **changes)
        if config["prompt_gate"] and method != "prompt_correctness_probe":
            raise ValueError("Prompt gating is only available for prompt correctness probes.")
        signature = canonical_hash(config)
        if signature in seen:
            return
        seen.add(signature)
        proposals.append({
            "proposal_id": f"candidate-{len(proposals) + 1:03d}",
            "hypothesis": hypothesis,
            "config": config,
            "variable_changed": list(changes) or ["estimator"],
        })

    # Establish a fair, neutral method sweep. No historical winner goes first.
    for method in [
        "mean_contrastive", "robust_mean_contrastive", "mass_mean_shift",
        "normalized_contrastive", "probe_direction", "regularized_lda",
        "prompt_correctness_probe", "actadd_single_pair", "pca_direction",
    ]:
        add(method, METHOD_HYPOTHESES[method])

    for method in list(METHOD_HYPOTHESES):
        if method not in available:
            continue
        add(method, "Check sensitivity to lower injection strength.",
            strengths=[0.02, 0.08])
        add(method, "Test a larger but bounded injection range.",
            strengths=[0.2, 0.4])
        if alternate != primary:
            add(method, "Test a different decoder representation layer.",
                layers=[alternate])
        if method != "prompt_correctness_probe":
            add(method, "Test answer-span mean pooling for token alignment robustness.",
                activation_pooling="answer_mean_pool")
            add(method, "Test hard model-error negative answers.",
                negative_strategy="model_hard")
            add(method, "Test near-miss numerical contrast pairs.",
                negative_strategy="near_miss")
            add(method, "Test alternative plausible negative answers.",
                negative_strategy="plausible")
    add("prompt_correctness_probe", "Test whether fit-calibrated per-example gating reduces harmful interventions.",
        prompt_gate=True)
    if alternate != primary:
        add("prompt_correctness_probe", "Test the alternative prompt layer with the same correctness gate.",
            prompt_gate=True, layers=[alternate])
    return proposals


def config_distance(first: dict[str, Any], second: dict[str, Any]) -> int:
    return sum(first.get(key) != second.get(key) for key in DEFAULT_CONFIG)


class ResearchPlanner:
    def __init__(
        self, mode: str = "deterministic", model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.mode = mode
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if mode not in {"deterministic", "auto", "llm"}:
            raise ValueError("Research planner mode must be deterministic, auto, or llm.")
        if mode == "llm" and not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Research LLM planner needs OPENAI_API_KEY.")

    def _llm_choice(
        self, summary: dict[str, Any],
        options: list[dict[str, Any]],
        task_profile: dict[str, Any] | None,
    ) -> str | None:
        if self.mode == "deterministic" or (
            self.mode == "auto" and not os.getenv("OPENAI_API_KEY")
        ):
            return None
        payload = {
            "model": self.model, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a task-adaptive research planner. Choose ONE proposal_id "
                        "from available_proposals. Output JSON only; no executable code. "
                        "Use only the current task's fit profile and development results. "
                        "Do not stop on a small gain "
                        "or several failures. Never consult the reserved final-test labels."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "task_profile_fit_only": task_profile,
                        "current_task_memory": summary,
                        "available_proposals": options[:15],
                        "required_output": {"proposal_id": "exact available ID"},
                    }, ensure_ascii=False),
                },
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + str(os.getenv("OPENAI_API_KEY")),
                "Content-Type": "application/json",
            }, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = json.loads(result["choices"][0]["message"]["content"])
            proposal_id = answer.get("proposal_id")
            if proposal_id in {item["proposal_id"] for item in options[:15]}:
                return proposal_id
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
        return None

    def propose(
        self, memory: ExperimentMemory,
        layers: list[int] | None = None,
        include_prompt_probe: bool = True,
        task_profile: dict[str, Any] | None = None,
        allowed_methods: list[str] | None = None,
    ) -> dict[str, Any] | None:
        """Balance current-task method coverage, failures and development results."""
        tried = memory.used_signatures()
        summary = memory.summary()
        trials = list(memory.trial_events().values())
        last = trials[-1] if trials else None
        best = summary.get("best_selection_trial")
        options = [
            item for item in candidate_library(
                layers, include_prompt_probe, task_profile, allowed_methods
            ) if canonical_hash(item["config"]) not in tried
        ]

        if not options:
            # Long-horizon expansion: only supported methods and settings,
            # generated from the current model layer set, never a VSI constant.
            available = sorted(
                set(allowed_methods) if allowed_methods else {
                    item["name"] for item in strategy_catalog()
                }
            )
            if not include_prompt_probe:
                available = [m for m in available if m != "prompt_correctness_probe"]
            for method in available:
                for layer in list(dict.fromkeys(layers or [16, 24])):
                    for negative in ("multi_negative", "model_hard", "near_miss", "plausible"):
                        for pooling in ("answer_last_token", "answer_mean_pool"):
                            for strengths in ([0.05, 0.1], [0.1, 0.2], [0.2, 0.4]):
                                config = _recipe(
                                    method, primary=layer, negative_strategy=negative,
                                    activation_pooling=pooling, strengths=strengths,
                                )
                                if canonical_hash(config) in tried:
                                    continue
                                options.append({
                                    "proposal_id": f"extended-{len(options) + 1:04d}",
                                    "hypothesis": (
                                        "Continue unexplored estimator/negative/pooling/layer/"
                                        "strength combinations after the initial controlled sweep."
                                    ),
                                    "config": config,
                                    "variable_changed": [
                                        "estimator", "negative_strategy", "activation_pooling",
                                        "layers", "strengths",
                                    ],
                                })
                                if len(options) >= 100:
                                    break
                            if len(options) >= 100:
                                break
                        if len(options) >= 100:
                            break
                    if len(options) >= 100:
                        break
                if len(options) >= 100:
                    break
        if not options:
            return None

        best_config = (
            best["config"] if best and best["selection_mean_delta_mra"] > 0 else None
        )
        method_counts = summary.get("coverage", {}).get("methods", {})
        candidate_count = len(trials)

        def priority(option: dict[str, Any]) -> tuple[float, int]:
            cfg = option["config"]
            method = cfg["vector_methods"][0]
            index = int(option["proposal_id"].split("-")[-1])
            # A fresh task starts with neutral CAA-style baselines, not the
            # winner of a benchmark the user never asked to reproduce.
            score = 0.15 if method == "mean_contrastive" else 0.0
            score -= 0.012 * index
            score -= 0.045 * method_counts.get(method, 0)
            if best_config is not None:
                distance = config_distance(cfg, best_config)
                if distance == 1:
                    score += 0.70
                elif distance == 0:
                    score += 0.22
            if last and last["status"] == "failed":
                failure = (last.get("result") or {}).get("category")
                if failure == "method_not_applicable" and method in last["proposal"]["config"]["vector_methods"]:
                    score -= 0.45
            # Every fourth proposal emphasizes exploration despite local gains.
            if candidate_count % 4 == 3:
                score -= 0.55 * method_counts.get(method, 0)
            return score, -index

        options.sort(key=priority, reverse=True)
        chosen = self._llm_choice(summary, options, task_profile)
        selected = next(
            (option for option in options if option["proposal_id"] == chosen),
            options[0],
        )
        selected = dict(selected)
        selected["reason"] = (
            f"Current-task planning: {summary['completed']} completed trials, "
            f"{summary['failed']} failures; controlled exploration continues "
            "until the explicit trial budget."
        )
        selected["planning_context"] = {
            "task_id": (task_profile or {}).get("task_id"),
            "task_family": (task_profile or {}).get("task_family"),
            "used_final_validation": False,
        }
        return selected
