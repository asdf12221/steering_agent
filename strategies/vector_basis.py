"""Task-local error-mode steering basis construction."""
from __future__ import annotations

from typing import Any

import torch

from strategies.vector_strategies import build_direction


def _mean_negative(state: Any) -> torch.Tensor:
    if isinstance(state, dict):
        negatives = list(state.get("negatives", []))
        if not negatives and state.get("negative") is not None:
            negatives = [state["negative"]]
        if not negatives:
            raise ValueError("Activation state has no negative completions.")
        return torch.stack([value.detach().float().reshape(-1) for value in negatives]).mean(0)
    if isinstance(state, (tuple, list)) and len(state) == 2:
        return state[1].detach().float().reshape(-1)
    raise ValueError("Unsupported activation-state record.")


def _positive(state: Any) -> torch.Tensor:
    if isinstance(state, dict):
        value = state.get("positive")
        if value is None:
            raise ValueError("Activation state has no positive completion.")
        return value.detach().float().reshape(-1)
    if isinstance(state, (tuple, list)) and len(state) == 2:
        return state[0].detach().float().reshape(-1)
    raise ValueError("Unsupported activation-state record.")


def build_error_basis(
    error_records: list[dict[str, Any]],
    activation_records: dict[str, dict[str, Any]],
    layers: list[int],
    estimator: str = "robust_mean_contrastive",
    min_examples: int = 5,
    include_global_fallback: bool = True,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, Any]]:
    """Build one atom per sufficiently supported error mode and layer.

    Each source question contributes exactly one pair: its positive activation
    and the mean of all its foil activations. Multiple foils therefore do not
    multiply a question's statistical weight.
    """
    if min_examples < 2:
        raise ValueError("min_examples must be at least 2.")
    if not layers or len(layers) != len(set(layers)):
        raise ValueError("layers must be non-empty and unique.")
    if estimator == "prompt_correctness_probe":
        raise ValueError("prompt_correctness_probe is not an error-mode basis estimator.")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in error_records:
        mode = str(record.get("error_mode", ""))
        if not mode:
            raise ValueError("Every error record must contain error_mode.")
        if mode == "correct":
            continue
        grouped.setdefault(mode, []).append(record)

    support: dict[str, int] = {mode: len(rows) for mode, rows in grouped.items()}
    supported = {
        mode: rows for mode, rows in grouped.items()
        if len(rows) >= min_examples
    }
    global_control_added = False
    global_fallback_only = False
    if include_global_fallback:
        all_errors = [row for rows in grouped.values() for row in rows]
        if len(all_errors) >= min_examples:
            global_fallback_only = not bool(supported)
            supported["global_error"] = all_errors
            support["global_error"] = len(all_errors)
            global_control_added = True

    basis_bank: dict[str, dict[int, torch.Tensor]] = {}
    insufficient: dict[str, int] = {}
    for mode, rows in grouped.items():
        support[mode] = len(rows)
        if mode not in supported:
            insufficient[mode] = len(rows)

    for mode, rows in supported.items():
        basis_bank[mode] = {}
        for layer in layers:
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            positives: list[torch.Tensor] = []
            negatives: list[torch.Tensor] = []
            for row in rows:
                example_id = str(row.get("example_id", row.get("id", "")))
                if example_id not in activation_records:
                    raise KeyError(f"Missing activation record for example {example_id}.")
                states = activation_records[example_id].get("states", {})
                state = states.get(layer, states.get(str(layer)))
                if state is None:
                    raise KeyError(f"Missing layer {layer} activations for example {example_id}.")
                positive = _positive(state)
                negative = _mean_negative(state)
                if positive.shape != negative.shape:
                    raise ValueError(f"Positive/negative dimensions differ for {example_id}.")
                positives.append(positive)
                negatives.append(negative)
                pairs.append((positive, negative))
            direction = build_direction(
                estimator,
                pairs,
                positive_activations=positives,
                negative_activations=negatives,
            ).detach().float().reshape(-1)
            if not torch.isfinite(direction).all() or float(torch.linalg.vector_norm(direction)) <= 1e-8:
                raise ValueError(f"Estimator produced an invalid atom for {mode}, layer {layer}.")
            basis_bank[mode][int(layer)] = direction

    metadata = {
        "schema_version": 1,
        "estimator": estimator,
        "min_examples": int(min_examples),
        "layers": [int(layer) for layer in layers],
        "support": support,
        "insufficient_support": insufficient,
        "atoms": sorted(basis_bank),
        "global_control_added": global_control_added,
        "global_fallback_only": global_fallback_only,
        "sample_weighting": "one positive-minus-mean-negative pair per example",
    }
    return basis_bank, metadata


def normalize_atom(vector: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    value = vector.detach().float().reshape(-1)
    norm = torch.linalg.vector_norm(value)
    if not torch.isfinite(value).all() or float(norm) <= eps:
        raise ValueError("Cannot normalize a non-finite or near-zero basis atom.")
    return value / norm
