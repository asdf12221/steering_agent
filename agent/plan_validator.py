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
        if action in {"run_fit_baseline", "analyze_fit_errors", "collect_activations", "build_error_basis", "fit_task_weights", "build_steering_vectors", "construct_vectors"}:
            if arguments.get("source_split", "fit") != "fit":
                raise PlanValidationError("Baseline and activation construction may only use the fit split.")
        if action in {"select_parameters", "validate_injection"}:
            if arguments.get("source_split", "selection") != "selection":
                raise PlanValidationError("Injection preflight and parameter selection may only use the selection split.")
        if action == "analyze_fit_errors" and getattr(state, "baseline_observation", None) is None:
            raise PlanValidationError("Error-mode classification requires Fit baseline predictions.")
        if action == "build_error_basis" and getattr(state, "activation_observation", None) is None:
            raise PlanValidationError("Error-mode basis construction requires Fit activations.")
        if action == "analyze_basis" and getattr(state, "basis_observation", None) is None:
            raise PlanValidationError("Basis diagnostics require a constructed basis.")
        if action == "fit_task_weights" and getattr(state, "basis_analysis", None) is None:
            raise PlanValidationError("Task-weight fitting requires basis diagnostics.")
        if action == "compose_task_vectors" and getattr(state, "weight_observation", None) is None:
            raise PlanValidationError("Task-vector composition requires learned Fit weights.")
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
            basis_estimator = arguments.get("basis_estimator")
            if basis_estimator is not None and basis_estimator not in (state.task_profile or {}).get("basis_estimators", []):
                raise PlanValidationError(f"Unsupported DTVB basis estimator: {basis_estimator}")
            min_support = arguments.get("min_atom_examples")
            if min_support is not None and (type(min_support) is not int or min_support < 2):
                raise PlanValidationError("min_atom_examples must be an integer >= 2.")
            folds = arguments.get("weight_oof_folds")
            if folds is not None and (type(folds) is not int or folds < 2):
                raise PlanValidationError("weight_oof_folds must be an integer >= 2.")
            lambda_grid = arguments.get("weight_lambda_grid")
            if lambda_grid is not None and (
                not isinstance(lambda_grid, list) or not lambda_grid
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in lambda_grid)
                or len(lambda_grid) != len(set(lambda_grid))
            ):
                raise PlanValidationError("weight_lambda_grid must be unique finite non-negative numbers.")
        if action == "validate_injection" and (
            getattr(state, "vector_analysis", None) is None
            and getattr(state, "composition_observation", None) is None
        ):
            raise PlanValidationError("Injection validation requires a constructed vector policy and diagnostics.")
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
