"""Task-conditioned feature hypotheses for dynamic steering-vector construction.

Features are proposed per task by the planner. The deterministic templates are a
fallback for offline runs, not a persistent capability/vector taxonomy.
"""
from __future__ import annotations

import re
from typing import Any


_REQUIRED_FIELDS = ("name", "rationale", "positive_instruction", "control_instruction")
_MIN_FEATURES = 2
_MAX_FEATURES = 6


def feature_vector_key(name: str) -> str:
    """Return a stable, filesystem-safe key for one planner-proposed feature."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).casefold()).strip("_")
    if not slug:
        raise ValueError("Feature names must contain at least one alphanumeric character.")
    return f"task_feature__{slug[:48]}"


def normalize_task_features(features: Any, max_features: int = _MAX_FEATURES) -> list[dict[str, str]]:
    """Validate and normalize planner-proposed task features; never execute their text."""
    if not _MIN_FEATURES <= max_features <= _MAX_FEATURES:
        raise ValueError(
            f"max_features must be between {_MIN_FEATURES} and {_MAX_FEATURES}."
        )
    if not isinstance(features, list) or not _MIN_FEATURES <= len(features) <= max_features:
        raise ValueError(
            f"The planner must propose between {_MIN_FEATURES} and {max_features} task-specific features."
        )
    normalized: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            raise ValueError(f"Feature {index} must be a JSON object.")
        item: dict[str, str] = {}
        for field in _REQUIRED_FIELDS:
            value = feature.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Feature {index} requires a non-empty string field {field!r}.")
            item[field] = value.strip()
        key = feature_vector_key(item["name"])
        if key in seen_keys:
            raise ValueError(f"Feature names must be unique after normalization: {item['name']!r}.")
        seen_keys.add(key)
        if len(item["name"]) > 80 or len(item["rationale"]) > 800:
            raise ValueError("Feature name or rationale exceeds the supported length.")
        if len(item["positive_instruction"]) > 1200 or len(item["control_instruction"]) > 1200:
            raise ValueError("Feature instructions must be at most 1200 characters each.")
        if item["positive_instruction"].casefold() == item["control_instruction"].casefold():
            raise ValueError(f"Feature {item['name']!r} needs distinct positive and control instructions.")
        signal = feature.get("expected_signal", "")
        if signal is not None and not isinstance(signal, str):
            raise ValueError("expected_signal must be a string when supplied.")
        item["expected_signal"] = str(signal or "").strip()[:500]
        item["vector_key"] = key
        item["source"] = "task_conditioned_planner_hypothesis"
        normalized.append(item)
    return normalized


def infer_default_task_features(task_profile: dict[str, Any]) -> list[dict[str, str]]:
    """Create task-aware fallback hypotheses when no LLM planner is configured.

    These are prompt contrasts generated from task metadata, not precomputed
    steering vectors. Every run still extracts fresh activations from its fit set.
    """
    type_counts = task_profile.get("task_type_counts", {})
    type_text = " ".join(str(key).casefold() for key in type_counts)
    examples = " ".join(str(value).casefold() for value in task_profile.get("question_examples", []))
    task_text = f"{type_text} {examples}"
    if any(token in task_text for token in ("count", "how many", "object", "video", "frame")):
        candidates = [
            {
                "name": "temporal_instance_tracking",
                "rationale": "The task appears to require maintaining object identity across multiple video frames rather than counting repeated appearances.",
                "positive_instruction": "Track distinct target instances across the video. Maintain identity across frames and count each physical instance only once, even when it appears repeatedly.",
                "control_instruction": "Inspect the video as a whole and answer directly, without an explicit cross-frame identity-tracking procedure.",
                "expected_signal": "Reduced duplicate counting across frames.",
            },
            {
                "name": "spatial_instance_disambiguation",
                "rationale": "Visual counting can fail when similar objects overlap or appear close together; spatial evidence may help separate instances.",
                "positive_instruction": "Use spatial relationships, object boundaries, and local visual evidence to distinguish separate instances from overlapping or partially occluded appearances.",
                "control_instruction": "Use the overall visual impression to answer, without an explicit spatial disambiguation step.",
                "expected_signal": "More reliable separation of nearby or overlapping instances.",
            },
            {
                "name": "count_verification",
                "rationale": "A final independent recount may reduce off-by-one errors and improve answer calibration.",
                "positive_instruction": "Before answering, perform a separate verification pass: recount distinct instances, compare the recount with the initial estimate, and output only the verified number.",
                "control_instruction": "Give the best immediate estimate without a separate verification or recount pass.",
                "expected_signal": "Fewer off-by-one errors and more stable numeric answers.",
            },
        ]
    else:
        candidates = [
            {
                "name": "evidence_grounding",
                "rationale": "The task likely benefits from grounding each answer in directly observed input evidence.",
                "positive_instruction": "Identify the concrete evidence in the input that supports the answer, and avoid claims that are not supported by that evidence.",
                "control_instruction": "Answer directly without an explicit evidence-grounding pass.",
                "expected_signal": "Improved agreement between the answer and observable evidence.",
            },
            {
                "name": "structured_decomposition",
                "rationale": "The task may contain multiple sub-requirements that are easier to solve separately.",
                "positive_instruction": "Decompose the task into its necessary sub-questions, solve each one, and combine the results before answering.",
                "control_instruction": "Solve the task in one pass without an explicit decomposition step.",
                "expected_signal": "Improved coverage of multi-part requirements.",
            },
            {
                "name": "answer_verification",
                "rationale": "A final consistency check may reduce avoidable mistakes.",
                "positive_instruction": "Check the proposed answer against the original task constraints and input evidence before finalizing it.",
                "control_instruction": "Return the first plausible answer without an explicit consistency check.",
                "expected_signal": "Improved answer consistency and fewer avoidable errors.",
            },
        ]
    return normalize_task_features(candidates)
