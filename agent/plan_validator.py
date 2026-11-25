"""Fail-closed validation for expert plans and data-split boundaries."""
from __future__ import annotations

import math
from typing import Any


class PlanValidationError(ValueError):
    pass


class PlanValidator:
    def validate(
        self,
        plan: dict[str, Any],
        state: Any,
        available_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not isinstance(plan, dict):
            raise PlanValidationError("Planner output must be a JSON object.")
        action = plan.get("action")
        if not isinstance(action, str) or not action:
            raise PlanValidationError("Plan must contain a non-empty action.")
        allowed = {item["name"]: item for item in available_tools}
        if action not in allowed:
            raise PlanValidationError(
                f"Action {action!r} is not currently available. Allowed: {sorted(allowed)}"
            )
        arguments = plan.get("arguments", {})
        if not isinstance(arguments, dict):
            raise PlanValidationError("Plan arguments must be a JSON object.")
        schema = allowed[action]
        keys = set(arguments)
        permitted = set(schema["required_arguments"]) | set(schema["optional_arguments"])
        missing = set(schema["required_arguments"]) - keys
        unknown = keys - permitted
        if missing or unknown:
            raise PlanValidationError(
                f"Invalid arguments for {action}: missing={sorted(missing)}, "
                f"unsupported={sorted(unknown)}"
            )

        # Dataset-role boundaries are hard constraints, not planner suggestions.
        if action in {"run_fit_baseline", "collect_activations", "collect_feature_activations", "build_steering_vectors", "construct_vectors"}:
            if arguments.get("source_split", "fit") != "fit":
                raise PlanValidationError("Baseline and all vector construction may only use the fit split.")
        if action == "propose_task_features":
            if getattr(state, "task_profile", None) is None:
                raise PlanValidationError("Task features can only be proposed after task analysis.")
            features = arguments.get("features")
            if not isinstance(features, list) or not 1 <= len(features) <= 4:
                raise PlanValidationError("propose_task_features requires 1-4 task-conditioned feature hypotheses.")
            required = {"name", "rationale", "positive_instruction", "control_instruction"}
            for index, feature in enumerate(features):
                if not isinstance(feature, dict) or not required.issubset(feature):
                    raise PlanValidationError(
                        f"Feature {index} must include {sorted(required)}."
                    )
        if action == "collect_feature_activations" and getattr(state, "task_feature_observation", None) is None:
            raise PlanValidationError("Feature activation extraction requires task-proposed features.")
        if action == "build_steering_vectors" and getattr(state, "feature_activation_observation", None) is None:
            raise PlanValidationError("Vector construction requires both base and task-feature activations.")
        if action in {"select_parameters", "validate_injection"}:
            if arguments.get("source_split", "selection") != "selection":
                raise PlanValidationError("Injection preflight and parameter selection may only use the selection split.")
        if action == "select_parameters" and getattr(state, "injection_validation_observation", None) is None:
            raise PlanValidationError("Parameter selection requires a completed injection preflight.")
        if action == "configure_search_space":
            layer_count = (state.model_profile or {}).get("num_decoder_layers")
            layers = arguments.get("layers")
            if layers is not None:
                if (
                    not isinstance(layers, list)
                    or not layers
                    or any(type(value) is not int for value in layers)
                    or len(layers) != len(set(layers))
                ):
                    raise PlanValidationError("layers must be a non-empty list of unique integer indices.")
                if layer_count is not None and any(value < 0 or value >= layer_count for value in layers):
                    raise PlanValidationError(f"layers must be within [0, {layer_count - 1}].")
            strengths = arguments.get("strengths")
            if strengths is not None and (
                not isinstance(strengths, list)
                or not strengths
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in strengths)
                or len(strengths) != len(set(strengths))
            ):
                raise PlanValidationError("strengths must be unique finite non-negative numbers.")
            methods = arguments.get("vector_methods")
            if methods is not None:
                catalog = (state.task_profile or {}).get("strategy_catalog", [])
                known = {item.get("name") for item in catalog}
                if (
                    not isinstance(methods, list)
                    or not methods
                    or any(not isinstance(value, str) for value in methods)
                    or len(methods) != len(set(methods))
                ):
                    raise PlanValidationError("vector_methods must be a non-empty unique list of names.")
                if set(methods) - known:
                    raise PlanValidationError(f"Unsupported vector methods: {sorted(set(methods) - known)}")
        if action == "configure_search_space":
            negative_strategy = arguments.get("negative_strategy")
            if negative_strategy is not None:
                known_negative = {
                    item.get("name")
                    for item in (state.task_profile or {}).get("negative_strategy_catalog", [])
                }
                if negative_strategy not in known_negative:
                    raise PlanValidationError(f"Unsupported negative strategy: {negative_strategy}")
            pooling = arguments.get("activation_pooling")
            if pooling is not None and pooling not in (state.task_profile or {}).get("activation_pooling_modes", []):
                raise PlanValidationError(f"Unsupported activation pooling mode: {pooling}")
        if action == "validate_injection" and getattr(state, "vector_analysis", None) is None:
            raise PlanValidationError("Injection validation requires vector diagnostics first.")
        if action == "compose_vectors":
            if arguments.get("method", "weighted_sum") != "weighted_sum":
                raise PlanValidationError("Only weighted_sum composition is currently registered.")
            sources = arguments.get("source_methods")
            if (
                not isinstance(sources, list)
                or not 2 <= len(sources) <= 4
                or any(not isinstance(value, str) for value in sources)
                or len(sources) != len(set(sources))
            ):
                raise PlanValidationError("Composition requires 2-4 unique source_methods.")
            known = set((getattr(state, "vector_analysis", None) or {}).get("methods", []))
            if set(sources) - known:
                raise PlanValidationError(f"Unknown composition sources: {sorted(set(sources) - known)}")
            weights = arguments.get("weights")
            if weights is None:
                weights = [1.0 / len(sources)] * len(sources)
                arguments["weights"] = weights
            if (
                not isinstance(weights, list)
                or len(weights) != len(sources)
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in weights)
                or sum(weights) <= 0
            ):
                raise PlanValidationError("Composition weights must match source_methods and have a positive sum.")
        if action == "final_validation" and not state.policy_frozen:
            raise PlanValidationError("Final validation requires a frozen policy.")
        if action == "freeze_policy" and state.selection_observation is None:
            raise PlanValidationError("A policy cannot be frozen before selection completes.")
        if action == "export_adapter" and state.validation_observation is None:
            raise PlanValidationError("Adapter export requires completed final validation.")

        reason = plan.get("reason", "No planner rationale supplied.")
        if not isinstance(reason, str):
            raise PlanValidationError("Plan reason must be a string.")
        return {"action": action, "arguments": arguments, "reason": reason}
