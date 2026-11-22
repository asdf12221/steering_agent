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
    "candidate_top_k": 8,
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
        """Scout a diverse vector bank first, then refine evidence-backed candidates."""
        tried = memory.used_signatures()
        summary = memory.summary()
        trials = list(memory.trial_events().values())
        completed = [trial for trial in trials if trial["status"] == "completed"]
        available = {item["name"] for item in strategy_catalog()}
        if allowed_methods is not None:
            unknown = set(allowed_methods) - available
            if unknown:
                raise ValueError(f"Unknown registered methods: {sorted(unknown)}")
            available.intersection_update(allowed_methods)
        if not include_prompt_probe or (
            task_profile and task_profile.get("answer_format") != "numeric"
        ):
            available.discard("prompt_correctness_probe")
        selected_layers = list(dict.fromkeys(layers or [16, 24]))
        if not available:
            raise ValueError("No registered vector methods are compatible with this task.")

        options: list[dict[str, Any]] = []
        stage = "broad_vector_scan"
        if not trials:
            config = {
                **DEFAULT_CONFIG,
                "vector_methods": sorted(available),
                "layers": selected_layers,
                "strengths": [0.1],
                "candidate_top_k": min(8, max(1, len(available) * len(selected_layers))),
            }
            options.append({
                "proposal_id": "vector-scout-001",
                "hypothesis": (
                    "Construct a diverse bank of all registered compatible estimators "
                    "across representative decoder layers, analyze Fit-only quality, "
                    "and pass only the most stable non-redundant candidates to injection."
                ),
                "config": config,
                "variable_changed": ["vector_estimators", "layers"],
                "research_stage": stage,
            })
        else:
            evidence_rows: list[dict[str, Any]] = []
            for trial in completed:
                result = trial.get("result", {})
                source_config = trial["proposal"]["config"]
                validation = result.get("multi_round_validation", {})
                for candidate in validation.get("candidates", []):
                    evidence_rows.append({
                        **candidate,
                        "source_config": source_config,
                        "source_trial": trial["trial_id"],
                    })
                if not validation.get("candidates"):
                    for candidate in result.get("candidate_quality_pool", []):
                        evidence_rows.append({
                            "method": candidate["method"],
                            "layer": candidate["layer"],
                            "strength": 0.1,
                            "mean_delta_mra": None,
                            "positive_folds": 0,
                            "quality_score": candidate.get("quality_score"),
                            "status": "quality_only",
                            "source_config": source_config,
                            "source_trial": trial["trial_id"],
                        })

            unique: dict[tuple[str, int], dict[str, Any]] = {}
            for candidate in evidence_rows:
                key = (str(candidate["method"]), int(candidate["layer"]))
                current = unique.get(key)
                rank = (
                    candidate.get("status") == "crossfit_consistent",
                    candidate.get("status") in {
                        "provisional_positive", "promising_needs_revalidation"
                    },
                    float(candidate.get("mean_delta_mra") or -1.0),
                    float(candidate.get("quality_score") or 0.0),
                )
                current_rank = (
                    current.get("status") == "crossfit_consistent",
                    current.get("status") in {
                        "provisional_positive", "promising_needs_revalidation"
                    },
                    float(current.get("mean_delta_mra") or -1.0),
                    float(current.get("quality_score") or 0.0),
                ) if current else None
                if current is None or rank > current_rank:
                    unique[key] = candidate
            ranked = sorted(
                unique.values(),
                key=lambda item: (
                    item.get("status") == "crossfit_consistent",
                    item.get("status") in {
                        "provisional_positive", "promising_needs_revalidation"
                    },
                    float(item.get("mean_delta_mra") or -1.0),
                    float(item.get("quality_score") or 0.0),
                ),
                reverse=True,
            )

            for rank, candidate in enumerate(ranked[:4]):
                method_name = str(candidate["method"])
                layer = int(candidate["layer"])
                if method_name not in available or layer not in selected_layers:
                    continue
                source = candidate.get("source_config") or DEFAULT_CONFIG
                base = {
                    **DEFAULT_CONFIG,
                    "vector_methods": [method_name],
                    "layers": [layer],
                    "negative_strategy": source.get("negative_strategy", "multi_negative"),
                    "activation_pooling": source.get("activation_pooling", "answer_last_token"),
                    "prompt_gate": bool(
                        source.get("prompt_gate", False)
                        and method_name == "prompt_correctness_probe"
                    ),
                    "candidate_top_k": 1,
                }
                options.append({
                    "proposal_id": f"refine-strength-{rank + 1:02d}",
                    "hypothesis": (
                        f"Refine injection strength for {method_name} at layer {layer}; "
                        f"prior status={candidate.get('status')}, "
                        f"selection delta={candidate.get('mean_delta_mra')}, "
                        f"Fit-only quality={candidate.get('quality_score')}."
                    ),
                    "config": {
                        **base,
                        "strengths": [0.05, 0.1, 0.2, 0.4],
                    },
                    "variable_changed": ["strengths"],
                    "research_stage": "candidate_strength_refinement",
                    "candidate_evidence": {
                        "method": method_name, "layer": layer,
                        "status": candidate.get("status"),
                        "mean_delta_mra": candidate.get("mean_delta_mra"),
                        "quality_score": candidate.get("quality_score"),
                    },
                })
                if base["negative_strategy"] != "model_hard":
                    options.append({
                        "proposal_id": f"refine-negative-{rank + 1:02d}",
                        "hypothesis": (
                            f"Keep {method_name} at layer {layer} fixed and test "
                            "model-hard negatives as a single construction change."
                        ),
                        "config": {
                            **base, "negative_strategy": "model_hard",
                            "strengths": [0.1, 0.2],
                        },
                        "variable_changed": ["negative_strategy"],
                        "research_stage": "candidate_negative_refinement",
                    })
                if base["activation_pooling"] != "answer_mean_pool":
                    options.append({
                        "proposal_id": f"refine-pooling-{rank + 1:02d}",
                        "hypothesis": (
                            f"Keep {method_name} at layer {layer} fixed and test "
                            "answer-span mean pooling as a single construction change."
                        ),
                        "config": {
                            **base, "activation_pooling": "answer_mean_pool",
                            "strengths": [0.1, 0.2],
                        },
                        "variable_changed": ["activation_pooling"],
                        "research_stage": "candidate_pooling_refinement",
                    })

            stage = "candidate_refinement"
            options = [
                item for item in options
                if canonical_hash(item["config"]) not in tried
            ]
            if not options:
                stage = "new_hypothesis_scan"
                for item in candidate_library(
                    selected_layers, include_prompt_probe, task_profile,
                    allowed_methods=sorted(available),
                ):
                    if canonical_hash(item["config"]) not in tried:
                        item["research_stage"] = stage
                        options.append(item)
                        if len(options) >= 24:
                            break

        options = [
            item for item in options
            if canonical_hash(item["config"]) not in tried
        ]
        if not options:
            return None

        def priority(option: dict[str, Any]) -> tuple[float, int]:
            evidence = option.get("candidate_evidence", {})
            status = evidence.get("status")
            score = float(evidence.get("mean_delta_mra") or 0.0) * 2.0
            score += float(evidence.get("quality_score") or 0.0)
            if status == "crossfit_consistent":
                score += 1.0
            elif status == "promising_needs_revalidation":
                score += 0.5
            suffix = option["proposal_id"].split("-")[-1]
            return score, -int(suffix) if suffix.isdigit() else 0

        options.sort(key=priority, reverse=True)
        chosen = self._llm_choice(summary, options, task_profile)
        selected = next(
            (option for option in options if option["proposal_id"] == chosen),
            options[0],
        )
        selected = dict(selected)
        selected["reason"] = (
            f"Current-task {stage}: {summary['completed']} completed trials, "
            f"{summary['failed']} failures; broad generation precedes diagnostic "
            "screening, then candidate-level multi-round refinement."
        )
        selected["planning_context"] = {
            "task_id": (task_profile or {}).get("task_id"),
            "task_family": (task_profile or {}).get("task_family"),
            "research_stage": selected.get("research_stage", stage),
            "used_final_validation": False,
        }
        return selected
