"""Auditable error-mode labels for numeric task adaptation."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
ERROR_MODES = ("under_prediction", "over_prediction", "format_failure", "correct")


def parse_numeric_prediction(value: Any) -> float | None:
    """Match the numeric parsing contract used by scripts.run_vsi.parse_number."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    match = _NUMBER_RE.search(str(value).replace(",", ""))
    if match is None:
        return None
    number = float(match.group(0))
    return number if math.isfinite(number) else None


def classify_error_mode(
    prediction: Any,
    target: float,
    tolerance: float = 1e-8,
) -> str:
    """Classify a baseline output without inferring unobservable visual causes."""
    target = float(target)
    if not math.isfinite(target) or tolerance < 0:
        raise ValueError("target must be finite and tolerance non-negative.")
    parsed = parse_numeric_prediction(prediction)
    if parsed is None:
        return "format_failure"
    if math.isclose(parsed, target, rel_tol=0.0, abs_tol=tolerance):
        return "correct"
    return "under_prediction" if parsed < target else "over_prediction"


@dataclass(frozen=True)
class ErrorRecord:
    example_id: str
    error_mode: str
    target: float
    prediction: float | None
    signed_error: float | None
    label_source: str = "baseline_numeric"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_error_record(
    example_id: str,
    prediction: Any,
    target: float,
    tolerance: float = 1e-8,
) -> ErrorRecord:
    parsed = parse_numeric_prediction(prediction)
    mode = classify_error_mode(prediction, target, tolerance=tolerance)
    return ErrorRecord(
        example_id=str(example_id),
        error_mode=mode,
        target=float(target),
        prediction=parsed,
        signed_error=(parsed - float(target)) if parsed is not None else None,
    )


def build_error_profile(records: Iterable[ErrorRecord | dict[str, Any]]) -> dict[str, Any]:
    counts = {mode: 0 for mode in ERROR_MODES}
    total = 0
    for record in records:
        value = record.to_dict() if isinstance(record, ErrorRecord) else record
        mode = str(value.get("error_mode", ""))
        if mode not in counts:
            raise ValueError(f"Unsupported error mode: {mode!r}")
        counts[mode] += 1
        total += 1
    return {
        "schema_version": 1,
        "total_examples": total,
        "counts": counts,
        "fractions": {
            mode: (count / total if total else 0.0)
            for mode, count in counts.items()
        },
        "error_examples": total - counts["correct"],
        "taxonomy": list(ERROR_MODES),
        "limitations": (
            "Numeric baseline outputs identify under/over prediction and format failure. "
            "Occlusion, localization, temporal duplication, and other visual causes require "
            "independent annotations or a validated task-specific verifier."
        ),
    }


def validate_error_records(
    expected_ids: Iterable[str],
    records: Iterable[ErrorRecord | dict[str, Any]],
) -> dict[str, Any]:
    expected = [str(value) for value in expected_ids]
    actual = []
    for record in records:
        value = record.to_dict() if isinstance(record, ErrorRecord) else record
        if value.get("error_mode") not in ERROR_MODES:
            raise ValueError(f"Invalid error mode in record {value!r}")
        actual.append(str(value.get("example_id", value.get("id", ""))))
    if len(actual) != len(set(actual)):
        raise ValueError("Error records contain duplicate example IDs.")
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"Error-record coverage mismatch: missing={missing}, extra={extra}")
    return {"passed": True, "count": len(actual), "unique_ids": len(set(actual))}
