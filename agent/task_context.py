"""Fit-only task characterization for one independent adaptation campaign.

The task description is scoped to the current session. No cross-task history
is imported, matched, or shared.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any


def _normalize_tag(text: Any) -> str:
    value = re.sub(r"[^a-z0-9_]+", "_", str(text).casefold().strip())
    return value.strip("_")[:64]


def _model_family(name: str) -> str:
    value = str(name).casefold().replace("_", "-")
    for family in ("qwen3-vl", "qwen3.5", "qwen2.5-vl", "qwen2-vl", "llava", "internvl"):
        if family in value:
            return family
    return _normalize_tag(value.split("/")[-1].split("-")[0]) or "unknown"


def build_task_profile(
    fit_rows: list[dict[str, Any]],
    *,
    task_id: str | None,
    task_family: str | None,
    model: str,
    modality: str = "video",
    answer_format: str = "numeric",
    metric: str = "mra",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Create a compact task fingerprint without exposing question texts or labels."""
    if not fit_rows:
        raise ValueError("Task profiling requires fit examples only.")
    if modality != "video" or answer_format != "numeric" or metric != "mra":
        raise ValueError(
            "Currently registered execution backend is video+numeric+mra. "
            "Other modalities/answer formats require an explicit task backend."
        )
    types = Counter(
        _normalize_tag(row.get("question_type") or row.get("task_type") or "unknown")
        for row in fit_rows
    )
    inferred_family = (
        next(iter(types)) if len(types) == 1 else "mixed_numeric_video"
    )
    family = _normalize_tag(task_family) if task_family and task_family != "auto" else inferred_family
    identifier = _normalize_tag(task_id) if task_id and task_id != "auto" else family
    explicit_tags = {_normalize_tag(item) for item in (tags or []) if item}
    type_tags = {type_name for type_name in types if type_name != "unknown"}
    all_tags = sorted(explicit_tags | type_tags)
    questions = [str(row.get("question", "")) for row in fit_rows]
    return {
        "schema_version": 1,
        "task_id": identifier,
        "task_family": family,
        "modality": modality,
        "answer_format": answer_format,
        "metric": metric,
        "model_family": _model_family(model),
        "fit_size": len(fit_rows),
        "question_type_counts": dict(sorted(types.items())),
        "mean_question_length_chars": round(sum(len(q) for q in questions) / len(questions), 2),
        "tags": all_tags,
        "source": "fit_only",
        "supported_backend": "qwen_vsi_numeric_video",
    }
