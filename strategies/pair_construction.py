"""Deterministic, auditable negative-answer construction for numeric tasks."""
from __future__ import annotations

import math
import random
from typing import Any, Callable


def _format_number(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _is_wrong(value: float | None, target: float) -> bool:
    return value is not None and not math.isclose(float(value), target, abs_tol=1e-8)


def _near_miss(target: float, seed: int) -> float:
    delta = 1.0 if seed % 2 == 0 or target <= 0 else -1.0
    candidate = target + delta
    if candidate < 0 or math.isclose(candidate, target):
        candidate = target + 1.0
    return candidate


def build_negative_answers(
    ground_truth: float,
    baseline_prediction: float | None,
    strategy: str = "multi_negative",
    seed: int = 0,
    max_negatives: int = 3,
) -> list[str]:
    """Return one or more distinct plausible foils, never equal to the target."""
    target = float(ground_truth)
    if not math.isfinite(target) or max_negatives < 1:
        raise ValueError("ground_truth must be finite and max_negatives positive.")
    if strategy not in {"model_hard", "near_miss", "plausible", "multi_negative"}:
        raise ValueError(f"Unknown negative strategy: {strategy}")
    candidates: list[float] = []
    if strategy in {"model_hard", "multi_negative"} and _is_wrong(baseline_prediction, target):
        candidates.append(float(baseline_prediction))
    if strategy in {"near_miss", "model_hard"}:
        candidates.append(_near_miss(target, seed))
    elif strategy == "plausible":
        offsets = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0]
        random.Random(seed).shuffle(offsets)
        candidates.extend(target + offset for offset in offsets)
    else:
        offsets = [1.0, -1.0, 2.0, -2.0, 3.0, -3.0]
        random.Random(seed).shuffle(offsets)
        candidates.extend(target + offset for offset in offsets)

    unique: list[str] = []
    seen = {_format_number(target)}
    for candidate in candidates:
        if candidate < 0 or not math.isfinite(candidate):
            continue
        text = _format_number(candidate)
        if text in seen:
            continue
        seen.add(text)
        unique.append(text)
        if len(unique) >= max_negatives:
            break
    if not unique:
        unique.append(_format_number(target + 1.0))
    return unique


def build_error_mode_foils(
    target: float,
    baseline_completion: str | float | int | None,
    error_mode: str,
    strategy: str = "multi_negative",
    seed: int = 42,
    max_negatives: int = 3,
) -> list[str]:
    """Build foils without erasing the observed baseline error mode.

    For format failures, preserve the original unparsable completion as the
    foil. For numeric errors, keep the actual baseline answer first and add
    strategy-generated alternatives. Correct examples receive synthetic foils.
    """
    from strategies.error_modes import ERROR_MODES, parse_numeric_prediction

    if error_mode not in ERROR_MODES:
        raise ValueError(f"Unsupported error mode: {error_mode!r}")
    if error_mode == "format_failure":
        raw = str(baseline_completion or "").strip()
        if raw:
            return [raw]
        parsed_baseline = None
    else:
        parsed_baseline = parse_numeric_prediction(baseline_completion)
    return build_negative_answers(
        float(target),
        parsed_baseline,
        strategy=strategy,
        seed=seed,
        max_negatives=max_negatives,
    )


def negative_strategy_catalog() -> list[dict[str, str]]:
    return [
        {"name": "model_hard", "description": "Use the model's wrong answer; otherwise use a deterministic near-miss foil."},
        {"name": "near_miss", "description": "Use one deterministic adjacent numeric answer."},
        {"name": "plausible", "description": "Sample one plausible numeric foil from nearby offsets."},
        {"name": "multi_negative", "description": "Use the model's wrong answer when available plus several nearby foils."},
    ]
