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
        if action in {"run_fit_baseline", "collect_activations", "build_steering_vectors", "construct_vectors"}:
            if arguments.get("source_split", "fit") != "fit":
                raise PlanValidationError("Baseline and activation construction may only use the fit split.")
        if action == "select_parameters":
            if arguments.get("source_split", "selection") != "selection":
                raise PlanValidationError("Parameter selection may only use the selection split.")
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
        if action == "compose_vectors":
            if arguments.get("method", "weighted_sum") != "weighted_sum":
                raise PlanValidationError("Only weighted_sum composition is currently registered.")
            weights = arguments.get("weights", [0.5, 0.5])
            if (
                not isinstance(weights, list)
                or len(weights) != 2
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in weights)
                or sum(weights) <= 0
            ):
                raise PlanValidationError("Composition requires two non-negative weights with a positive sum.")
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
