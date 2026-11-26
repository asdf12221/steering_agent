"""Evidence-driven task-local planner for long-horizon steering research.

Explore registered estimators and permitted layers first. Once a development
(Selection) result is positive, refine the actual winning method/layer/strength
with one-factor neighbours. Final-validation data is never a planning input.
"""
from __future__ import annotations

import copy
import json
import math
import os
import urllib.error
import urllib.request
from typing import Any

from agent.research_memory import ExperimentMemory, canonical_hash
from strategies.vector_strategies import strategy_catalog

DEFAULT_CONFIG: dict[str, Any] = {
    "architecture": "dtvb",
    "vector_methods": ["robust_mean_contrastive"],
    "basis_estimator": "robust_mean_contrastive",
    "preferred_basis_estimator": "robust_mean_contrastive",
    "min_atom_examples": 5,
    "weight_oof_folds": 5,
    "weight_lambda_grid": [0.01, 0.1, 1.0],
    "weight_reference_strength": 0.1,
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
    "robust_mean_contrastive": "Test whether reducing outlier influence stabilizes the steering direction.",
    "mass_mean_shift": "Compare class-centroid separation with paired differences.",
    "normalized_contrastive": "Test whether unequal pair magnitudes explain direction instability.",
    "probe_direction": "Fit a regularized discriminative probe on answer activations.",
    "regularized_lda": "Test covariance-adjusted class separation with ridge regularization.",
    "prompt_correctness_probe": "Test whether pre-answer correctness signals provide a usable direction.",
    "actadd_single_pair": "Use a single positive-negative contrast as a low-sample control.",
    "pca_direction": "Use the principal-variance direction as an experimental control.",
}
NEGATIVE_HYPOTHESES = {
    "multi_negative": "Keep multi-negative contrast as the reference foil strategy.",
    "model_hard": "Test whether model-generated hard errors create a more useful contrast.",
    "near_miss": "Test whether near-miss answers isolate the task-relevant distinction.",
    "plausible": "Test whether plausible incorrect answers improve contrast quality.",
}
POOLING_HYPOTHESES = {
    "answer_last_token": "Use the final answer-token activation as the reference pooling rule.",
    "answer_mean_pool": "Test whether pooling across answer tokens improves alignment robustness.",
}


def _recipe(method: str, layer: int, **changes: Any) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update({
        "architecture": "dtvb",
        "vector_methods": [method],
        "basis_estimator": method,
        "layers": [layer],
    })
    config.update(changes)
    return config


def _changed(config: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    return [key for key in DEFAULT_CONFIG if config.get(key) != reference.get(key)]


def _add(
    proposals: list[dict[str, Any]], seen: set[str], config: dict[str, Any],
    hypothesis: str, source: str, reference: dict[str, Any],
) -> None:
    signature = canonical_hash(config)
    if signature in seen:
        return
    seen.add(signature)
    proposals.append({
        "proposal_id": f"candidate-{len(proposals) + 1:03d}",
        "hypothesis": hypothesis,
        "config": config,
        "variable_changed": _changed(config, reference),
        "proposal_source": source,
    })


def _strength_neighbours(best: float) -> list[list[float]]:
    best = min(1.0, max(0.01, float(best)))
    grids = ([best * 0.5, best], [best * 0.75, best],
             [best, best * 1.25], [best, best * 1.5])
    output, seen = [], set()
    for grid in grids:
        values = tuple(sorted({round(min(1.0, max(0.01, x)), 4) for x in grid}))
        if len(values) >= 2 and values not in seen:
            seen.add(values)
            output.append(list(values))
    return output


def _add_local_neighbours(
    proposals: list[dict[str, Any]], seen: set[str], seed: dict[str, Any],
    best_strength: float | None, layers: list[int], methods: set[str],
) -> None:
    reference = copy.deepcopy(DEFAULT_CONFIG)
    reference.update(copy.deepcopy(seed))
    method, layer = reference["basis_estimator"], int(reference["layers"][0])

    for alternative in sorted(methods - {method}):
        config = copy.deepcopy(reference)
        config["vector_methods"] = [alternative]
        config["basis_estimator"] = alternative
        if alternative != "prompt_correctness_probe":
            config["prompt_gate"] = False
        _add(proposals, seen, config, METHOD_HYPOTHESES[alternative],
             "local_refinement", reference)

    for alternative_layer in layers:
        if alternative_layer == layer:
            continue
        config = copy.deepcopy(reference)
        config["layers"] = [alternative_layer]
        _add(proposals, seen, config,
             "Test the winning estimator at a neighbouring decoder layer.",
             "local_refinement", reference)

    if best_strength is None:
        best_strength = max(float(x) for x in reference.get("strengths", DEFAULT_CONFIG["strengths"]))
    for grid in _strength_neighbours(best_strength):
        config = copy.deepcopy(reference)
        config["strengths"] = grid
        _add(proposals, seen, config,
             f"Refine injection strength around the Selection winner ({best_strength:g}).",
             "local_refinement", reference)

    for negative, hypothesis in NEGATIVE_HYPOTHESES.items():
        if negative == reference["negative_strategy"]:
            continue
        config = copy.deepcopy(reference)
        config["negative_strategy"] = negative
        _add(proposals, seen, config, hypothesis, "local_refinement", reference)

    for pooling, hypothesis in POOLING_HYPOTHESES.items():
        if pooling == reference["activation_pooling"]:
            continue
        config = copy.deepcopy(reference)
        config["activation_pooling"] = pooling
        _add(proposals, seen, config, hypothesis, "local_refinement", reference)

    for support in (3, 5, 8):
        if support == int(reference["min_atom_examples"]):
            continue
        config = copy.deepcopy(reference)
        config["min_atom_examples"] = support
        _add(proposals, seen, config,
             f"Refine minimum error-atom support to {support} Fit examples.",
             "local_refinement", reference)

    for lambda_grid in ([0.01], [0.1], [1.0], [0.01, 0.1, 1.0]):
        if list(lambda_grid) == list(reference["weight_lambda_grid"]):
            continue
        config = copy.deepcopy(reference)
        config["weight_lambda_grid"] = list(lambda_grid)
        _add(proposals, seen, config,
             f"Refine simplex regularization using lambda grid {list(lambda_grid)}.",
             "local_refinement", reference)

    alternative_folds = 3 if int(reference["weight_oof_folds"]) != 3 else 5
    config = copy.deepcopy(reference)
    config["weight_oof_folds"] = alternative_folds
    _add(proposals, seen, config,
         f"Refine cross-fitting with {alternative_folds} OOF folds.",
         "local_refinement", reference)

    if method == "prompt_correctness_probe":
        config = copy.deepcopy(reference)
        config["prompt_gate"] = not bool(reference.get("prompt_gate"))
        _add(proposals, seen, config,
             "Test whether the fit-calibrated correctness gate changes intervention selectivity.",
             "local_refinement", reference)


def candidate_library(
    layers: list[int] | None = None,
    include_prompt_probe: bool = True,
    task_profile: dict[str, Any] | None = None,
    allowed_methods: list[str] | None = None,
    *,
    seed_config: dict[str, Any] | None = None,
    best_strength: float | None = None,
    base_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build estimator×layer coverage, orthogonal factor sweeps and local neighbours."""
    available = {item["name"] for item in strategy_catalog()}
    if allowed_methods is not None:
        unknown = set(allowed_methods) - available
        if unknown:
            raise ValueError(f"Unknown registered steering methods: {sorted(unknown)}")
        available.intersection_update(allowed_methods)
    # The correctness probe is a prompt-state classifier, not an error-mode
    # completion-difference atom, so it is not a DTVB basis estimator.
    available.discard("prompt_correctness_probe")
    if not available:
        raise ValueError("No compatible registered vector estimators.")

    chosen_layers = list(dict.fromkeys(layers or [16, 24]))
    if not chosen_layers or any(not isinstance(x, int) or x < 0 for x in chosen_layers):
        raise ValueError("Candidate layers must be non-negative integers.")
    method_order = [name for name in METHOD_HYPOTHESES if name in available]

    def make_recipe(method: str, layer: int, **changes: Any) -> dict[str, Any]:
        config = copy.deepcopy(DEFAULT_CONFIG)
        config.update(copy.deepcopy(base_config or {}))
        config.update({
            "architecture": "dtvb",
            "vector_methods": [method],
            "basis_estimator": method,
            "layers": [layer],
        })
        config.update(changes)
        return config

    reference = make_recipe("mean_contrastive", chosen_layers[0])
    proposals: list[dict[str, Any]] = []
    seen: set[str] = set()

    # First cover every registered estimator at every permitted layer.
    for layer in chosen_layers:
        for method in method_order:
            config = make_recipe(method, layer)
            if method != "prompt_correctness_probe":
                config["prompt_gate"] = False
            _add(proposals, seen, config, METHOD_HYPOTHESES[method],
                 "coverage_sweep", reference)

    # Then change one factor at a time for each method/layer pair.
    for layer in chosen_layers:
        for method in method_order:
            base = make_recipe(method, layer)
            if method != "prompt_correctness_probe":
                base["prompt_gate"] = False
            for strengths, hypothesis in (
                ([0.02, 0.08], "Check sensitivity to lower injection strength."),
                ([0.2, 0.4], "Test a larger but bounded injection range."),
            ):
                config = copy.deepcopy(base)
                config["strengths"] = strengths
                _add(proposals, seen, config, hypothesis, "factor_sweep", reference)
            if method == "prompt_correctness_probe":
                config = copy.deepcopy(base)
                config["prompt_gate"] = True
                _add(proposals, seen, config,
                     "Test whether fit-calibrated per-example gating reduces harmful interventions.",
                     "factor_sweep", reference)
                continue
            config = copy.deepcopy(base)
            config["activation_pooling"] = "answer_mean_pool"
            _add(proposals, seen, config, POOLING_HYPOTHESES["answer_mean_pool"],
                 "factor_sweep", reference)
            for negative in ("model_hard", "near_miss", "plausible"):
                config = copy.deepcopy(base)
                config["negative_strategy"] = negative
                _add(proposals, seen, config, NEGATIVE_HYPOTHESES[negative],
                     "factor_sweep", reference)

            for support in (3, 8):
                config = copy.deepcopy(base)
                config["min_atom_examples"] = support
                _add(proposals, seen, config,
                     f"Test the minimum error-atom support threshold ({support} Fit examples).",
                     "factor_sweep", reference)
            for lambda_grid in ([0.01], [0.1], [1.0]):
                config = copy.deepcopy(base)
                config["weight_lambda_grid"] = list(lambda_grid)
                _add(proposals, seen, config,
                     f"Test the data-learned simplex regularization grid {list(lambda_grid)}.",
                     "factor_sweep", reference)
            config = copy.deepcopy(base)
            config["weight_oof_folds"] = 3 if base["weight_oof_folds"] != 3 else 5
            _add(proposals, seen, config,
                 f"Test {config['weight_oof_folds']}-fold out-of-fold weight fitting.",
                 "factor_sweep", reference)

    if seed_config is not None:
        _add_local_neighbours(
            proposals, seen, seed_config, best_strength, chosen_layers, available
        )
    return proposals


def config_distance(first: dict[str, Any], second: dict[str, Any]) -> int:
    return sum(first.get(key) != second.get(key) for key in DEFAULT_CONFIG)


def _best_seed(summary: dict[str, Any]) -> tuple[dict[str, Any] | None, float | None, dict[str, Any] | None]:
    best = summary.get("best_selection_trial")
    if not best or float(best.get("selection_mean_delta_mra", 0.0)) <= 0:
        return None, None, None
    config = copy.deepcopy(best.get("config") or {})
    folds = [x for x in best.get("fold_results", []) if isinstance(x, dict) and isinstance(x.get("best_candidate"), dict)]
    winner_fold = max(folds, key=lambda x: float(x.get("delta_mra", float("-inf")))) if folds else None
    winner = winner_fold.get("best_candidate") if winner_fold else None
    if winner:
        if winner.get("method") and not str(winner["method"]).startswith("dtvb_"):
            config["vector_methods"] = [winner["method"]]
            config["basis_estimator"] = winner["method"]
        if winner.get("layer") is not None:
            config["layers"] = [int(winner["layer"])]
    strength = float(winner["strength"]) if winner and winner.get("strength") is not None else None
    if not config.get("vector_methods") or not config.get("layers"):
        return None, None, None
    return config, strength, best


def _factor_evidence(trials: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    evidence = {key: {} for key in (
        "methods", "basis_estimators", "min_atom_examples", "weight_lambda_grids",
        "weight_oof_folds", "layers", "strengths", "negative_strategies", "activation_pooling"
    )}

    def add(factor: str, value: Any, delta: float | None, eligible: bool) -> None:
        if value is None:
            return
        item = evidence[factor].setdefault(str(value), {
            "trials": 0, "observations": 0, "positive": 0,
            "total_delta": 0.0, "eligible_trials": 0,
        })
        item["trials"] += 1
        item["eligible_trials"] += int(eligible)
        if delta is not None and math.isfinite(delta):
            item["observations"] += 1
            item["positive"] += int(delta > 0)
            item["total_delta"] += delta

    for trial in trials:
        config = (trial.get("proposal") or {}).get("config") or {}
        result = trial.get("result") or {}
        try:
            delta = float(result["selection_mean_delta_mra"]) if result.get("selection_mean_delta_mra") is not None else None
        except (TypeError, ValueError):
            delta = None
        folds = [x for x in result.get("fold_results", []) if isinstance(x, dict)]
        eligible = any(int(x.get("injection_passed_pairs", 0) or 0) > 0 for x in folds)
        for method in config.get("vector_methods", []):
            add("methods", method, delta, eligible)
        add("basis_estimators", config.get("basis_estimator"), delta, eligible)
        add("min_atom_examples", config.get("min_atom_examples"), delta, eligible)
        add("weight_oof_folds", config.get("weight_oof_folds"), delta, eligible)
        add("weight_lambda_grids", config.get("weight_lambda_grid"), delta, eligible)
        add("negative_strategies", config.get("negative_strategy"), delta, eligible)
        add("activation_pooling", config.get("activation_pooling"), delta, eligible)
        winners = [x.get("best_candidate") for x in folds if isinstance(x.get("best_candidate"), dict)]
        if winners:
            for winner in winners:
                add("layers", winner.get("layer"), delta, eligible)
                add("strengths", winner.get("strength"), delta, eligible)
        else:
            for layer in config.get("layers", []):
                add("layers", layer, delta, eligible)
            for strength in config.get("strengths", []):
                add("strengths", strength, delta, eligible)

    for values in evidence.values():
        for item in values.values():
            observations = item.pop("observations")
            total = item.pop("total_delta")
            item["mean_selection_delta_mra"] = total / observations if observations else None
            item["positive_rate"] = item["positive"] / observations if observations else None
            item.pop("positive")
    return evidence


def _compact_evidence(evidence: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        factor: {
            key: {field: value[field] for field in (
                "trials", "mean_selection_delta_mra", "positive_rate", "eligible_trials"
            )}
            for key, value in sorted(values.items(), key=lambda pair: (-pair[1]["trials"], pair[0]))[:12]
        }
        for factor, values in evidence.items()
    }


def _selection_only_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Whitelist development fields before sending memory to the optional LLM."""
    fold_fields = (
        "fold", "n", "baseline_mra", "candidate_mra", "delta_mra", "policy_enabled",
        "best_candidate", "injection_passed_pairs", "status",
    )
    result_fields = (
        "selection_mean_delta_mra", "selection_min_delta_mra", "positive_folds",
        "fit_selection_rotations", "interpretation",
    )

    def safe_result(result: dict[str, Any]) -> dict[str, Any]:
        safe = {key: result[key] for key in result_fields if key in result}
        if isinstance(result.get("fold_results"), list):
            safe["fold_results"] = [
                {key: fold[key] for key in fold_fields if key in fold}
                for fold in result["fold_results"] if isinstance(fold, dict)
            ]
        return safe

    best = summary.get("best_selection_trial")
    safe_best = None
    if isinstance(best, dict):
        safe_best = {key: best[key] for key in (
            "trial_id", "config", "selection_mean_delta_mra"
        ) if key in best}
        if isinstance(best.get("fold_results"), list):
            safe_best["fold_results"] = [
                {key: fold[key] for key in fold_fields if key in fold}
                for fold in best["fold_results"] if isinstance(fold, dict)
            ]
    recent = []
    for trial in summary.get("recent_trials", []):
        if not isinstance(trial, dict):
            continue
        item = {key: trial[key] for key in ("trial_id", "status", "hypothesis", "config") if key in trial}
        if isinstance(trial.get("result"), dict):
            item["result"] = safe_result(trial["result"])
        recent.append(item)
    safe = {key: summary[key] for key in (
        "schema_version", "total_attempts", "completed", "failed", "running",
        "positive_selection_trials", "negative_or_tied_selection_trials", "coverage",
        "method_development_evidence", "failure_causes", "no_improvement_streak",
        "research_inference", "stopping_rule", "final_validation_used_for_search",
    ) if key in summary}
    safe.update({"best_selection_trial": safe_best, "recent_trials": recent})
    return safe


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
        self, summary: dict[str, Any], options: list[dict[str, Any]],
        task_profile: dict[str, Any] | None, stage: str, evidence: dict[str, Any],
    ) -> str | None:
        if self.mode == "deterministic" or (self.mode == "auto" and not os.getenv("OPENAI_API_KEY")):
            return None
        shortlist = options[:15]
        payload = {
            "model": self.model, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": (
                    "You are a scientific experiment planner. Choose exactly one proposal_id "
                    "from the shortlist; do not invent configs or code. During local_refinement, "
                    "prefer a one-factor neighbour of the best Selection result. During exploration, "
                    "prefer under-tested registered methods/factors. Use only fit-only task metadata "
                    "and development/Selection evidence. Never use final-validation/test metrics. "
                    "A small gain is not proof of convergence. Output JSON only."
                )},
                {"role": "user", "content": json.dumps({
                    "planning_stage": stage, "task_profile_fit_only": task_profile,
                    "current_task_memory": summary, "factor_evidence": evidence,
                    "available_proposals": shortlist,
                    "required_output": {"proposal_id": "exact available ID"},
                }, ensure_ascii=False)},
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + str(os.getenv("OPENAI_API_KEY")),
                     "Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                result = json.loads(response.read().decode("utf-8"))
            proposal_id = json.loads(result["choices"][0]["message"]["content"]).get("proposal_id")
            if proposal_id in {item["proposal_id"] for item in shortlist}:
                return proposal_id
        except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError):
            pass
        return None

    @staticmethod
    def _priority(
        option: dict[str, Any], stage: str,
        evidence: dict[str, dict[str, dict[str, Any]]],
        seed: dict[str, Any] | None, best_strength: float | None,
    ) -> tuple[float, int]:
        config = option["config"]
        method = config["vector_methods"][0]
        index = int(option["proposal_id"].split("-")[-1])
        score = -0.001 * index

        def stat(factor: str, value: Any) -> dict[str, Any]:
            return evidence.get(factor, {}).get(str(value), {})

        if stage == "local_refinement" and seed is not None:
            changed = _changed(config, seed)
            weights = {"strengths": 2.2, "layers": 1.7, "negative_strategy": 1.25,
                       "activation_pooling": 1.15, "basis_estimator": 0.95,
                       "vector_methods": 0.85, "min_atom_examples": 0.7,
                       "weight_lambda_grid": 0.7, "weight_oof_folds": 0.45,
                       "prompt_gate": 0.45, "target_vector_norm": 0.2,
                       "injection_validation_samples": 0.1}
            score += 2.0 + weights.get(changed[0], 0.0) if len(changed) == 1 else -0.5 * max(0, len(changed) - 1)
            if method == seed["vector_methods"][0]:
                score += 0.35
            if "strengths" in changed and best_strength is not None:
                values = [float(x) for x in config.get("strengths", [])]
                if any(math.isclose(x, best_strength, abs_tol=1e-6) for x in values):
                    score += 0.9
                else:
                    score -= min(1.0, min((abs(x - best_strength) for x in values), default=1.0) * 4.0)
            for factor, value in (
                ("methods", method), ("basis_estimators", config.get("basis_estimator")),
                ("min_atom_examples", config.get("min_atom_examples")),
                ("weight_lambda_grids", config.get("weight_lambda_grid")),
                ("weight_oof_folds", config.get("weight_oof_folds")),
                ("layers", config.get("layers", [None])[0]),
                ("negative_strategies", config.get("negative_strategy")),
                ("activation_pooling", config.get("activation_pooling")),
            ):
                item = stat(factor, value)
                if not item:
                    score += 0.25
                elif item.get("mean_selection_delta_mra") is not None:
                    score += max(-0.2, min(0.2, item["mean_selection_delta_mra"] * 4.0))
        else:
            method_stats = stat("methods", method)
            count = int(method_stats.get("trials", 0))
            score += 2.0 / (1 + count) + (1.0 if count == 0 else 0.0)
            if config.get("basis_estimator") == config.get("preferred_basis_estimator"):
                score += 0.2
            if method == "mean_contrastive":
                score += 0.05
            layer_stats = stat("layers", config.get("layers", [None])[0])
            score += 0.45 if not layer_stats else (0.15 if layer_stats.get("trials", 0) < 2 else 0.0)
            for factor, value in (
                ("basis_estimators", config.get("basis_estimator")),
                ("min_atom_examples", config.get("min_atom_examples")),
                ("weight_lambda_grids", config.get("weight_lambda_grid")),
                ("weight_oof_folds", config.get("weight_oof_folds")),
            ):
                item = stat(factor, value)
                if not item:
                    score += 0.25
                elif item.get("mean_selection_delta_mra") is not None:
                    score += max(-0.2, min(0.2, item["mean_selection_delta_mra"] * 4.0))
            if config.get("strengths") == DEFAULT_CONFIG["strengths"]:
                score += 0.2
            if config.get("negative_strategy") == DEFAULT_CONFIG["negative_strategy"]:
                score += 0.1
            if config.get("activation_pooling") == DEFAULT_CONFIG["activation_pooling"]:
                score += 0.1
        if option.get("proposal_source") == "local_refinement" and stage != "local_refinement":
            score -= 0.5
        return score, -index

    def propose(
        self, memory: ExperimentMemory, layers: list[int] | None = None,
        include_prompt_probe: bool = True, task_profile: dict[str, Any] | None = None,
        allowed_methods: list[str] | None = None,
        base_config: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Choose the next safe experiment from task-local development evidence."""
        tried = memory.used_signatures()
        summary = memory.summary()
        trials = list(memory.trial_events().values())
        available = {item["name"] for item in strategy_catalog()}
        if allowed_methods is not None:
            unknown = set(allowed_methods) - available
            if unknown:
                raise ValueError(f"Unknown registered steering methods: {sorted(unknown)}")
            available.intersection_update(allowed_methods)
        # Prompt-correctness probes are not completion-difference error atoms.
        available.discard("prompt_correctness_probe")
        if not available:
            raise ValueError("No compatible registered vector estimators.")

        seed, best_strength, best_trial = _best_seed(summary)
        if seed is not None and seed["vector_methods"][0] not in available:
            seed, best_strength, best_trial = None, None, None
        stage = "local_refinement" if seed is not None else "exploration"
        evidence = _factor_evidence(trials)
        options = [x for x in candidate_library(
            layers, include_prompt_probe, task_profile, allowed_methods,
            seed_config=seed, best_strength=best_strength,
            base_config=base_config,
        ) if canonical_hash(x["config"]) not in tried]

        if not options:
            # Deterministic bounded factorial expansion after the one-factor design.
            expanded, seen = [], set(tried)
            grid = ([0.05, 0.1], [0.1, 0.2], [0.2, 0.4], [0.3, 0.5], [0.4, 0.6])
            reference = _recipe("mean_contrastive", (layers or [16])[0])
            reference.update(copy.deepcopy(base_config or {}))
            for method in sorted(available):
                for layer in list(dict.fromkeys(layers or [16, 24])):
                    for negative in NEGATIVE_HYPOTHESES:
                        for pooling in POOLING_HYPOTHESES:
                            for strengths in grid:
                                config = _recipe(method, layer, negative_strategy=negative,
                                                 activation_pooling=pooling, strengths=list(strengths))
                                config.update(copy.deepcopy(base_config or {}))
                                config.update({
                                    "architecture": "dtvb",
                                    "vector_methods": [method],
                                    "basis_estimator": method,
                                    "layers": [layer],
                                })
                                if method != "prompt_correctness_probe":
                                    config["prompt_gate"] = False
                                signature = canonical_hash(config)
                                if signature in seen:
                                    continue
                                seen.add(signature)
                                _add(expanded, set(), config,
                                     "Test an unexplored registered estimator/factor combination.",
                                     "factorial_expansion", reference)
                                if len(expanded) >= 200:
                                    break
                            if len(expanded) >= 200: break
                        if len(expanded) >= 200: break
                    if len(expanded) >= 200: break
                if len(expanded) >= 200: break
            options, stage = expanded, "factorial_expansion"
        if not options:
            return None

        options.sort(key=lambda x: self._priority(x, stage, evidence, seed, best_strength), reverse=True)
        chosen = self._llm_choice(
            _selection_only_summary(summary), options, task_profile, stage,
            _compact_evidence(evidence),
        )
        selected = copy.deepcopy(next(
            (x for x in options[:15] if x["proposal_id"] == chosen), options[0]
        ))
        if seed is not None:
            selected["variable_changed"] = _changed(selected["config"], seed)
        selected["reason"] = (
            f"{stage}: {summary['completed']} completed trials and {summary['failed']} failed trials; "
            "task-local trials; research continues within the explicit trial budget."
        )
        selected["planning_context"] = {
            "planner_version": 2, "stage": stage,
            "task_id": (task_profile or {}).get("task_id"),
            "task_family": (task_profile or {}).get("task_family"),
            "best_trial_id": best_trial.get("trial_id") if best_trial else None,
            "best_selection_delta_mra": best_trial.get("selection_mean_delta_mra") if best_trial else None,
            "candidate_pool_size": len(options), "shortlist_size": min(15, len(options)),
            "factor_evidence": _compact_evidence(evidence),
            "used_final_validation": False,
        }
        return selected
