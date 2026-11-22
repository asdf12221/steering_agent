"""Small explicit JSON/JSONL/CSV adapter and leakage-aware experiment splitter."""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .profile import DatasetSchema

@dataclass
class DatasetSplits:
    fit: list[dict[str, Any]]
    search_validation: list[dict[str, Any]]
    heldout: list[dict[str, Any]]
    manifest: dict[str, Any]

    @property
    def calibration(self) -> list[dict[str, Any]]:
        return [*self.fit, *self.search_validation]

def _extract_json_rows(payload: Any, records_key: str | None) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        if records_key:
            rows = payload.get(records_key)
        else:
            rows = payload.get("records", payload.get("data"))
            if rows is None:
                rows = [payload]
    else:
        raise ValueError("JSON dataset must be a list or an object containing records/data.")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Dataset records must be a list of JSON objects.")
    return rows

def load_records(
    path: str | Path,
    *,
    schema: DatasetSchema | None = None,
    format: str | None = None,
    records_key: str | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL, JSON or CSV rows and normalize id/input/target fields.

    Multimodal payloads such as image/video paths are preserved. A
    task-specific processor/collator remains responsible for decoding them.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    schema = schema or DatasetSchema()
    file_format = (format or path.suffix.lstrip(".")).lower()
    if file_format in {"jsonl", "ndjson"}:
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")
            rows.append(row)
    elif file_format == "json":
        rows = _extract_json_rows(json.loads(path.read_text(encoding="utf-8")), records_key)
    elif file_format == "csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Supported dataset formats are jsonl, json and csv.")

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, source_row in enumerate(rows):
        row = dict(source_row)
        missing = [field for field in (schema.input_field, schema.target_field) if field not in row]
        if missing:
            raise ValueError(f"Row {index} is missing required field(s): {missing}.")
        row_id = str(row.get(schema.id_field, f"row-{index:06d}"))
        if row_id in seen_ids:
            raise ValueError(f"Duplicate dataset id: {row_id!r}.")
        seen_ids.add(row_id)
        record = dict(row)
        record["id"] = row_id
        record["input"] = row[schema.input_field]
        record["target"] = row[schema.target_field]
        if schema.group_field:
            if schema.group_field not in row or row[schema.group_field] is None:
                raise ValueError(
                    f"Row {row_id!r} is missing group field {schema.group_field!r}."
                )
            record["source_group"] = str(row[schema.group_field])
        normalized.append(record)
    if not normalized:
        raise ValueError(f"No records were loaded from {path}.")
    return normalized

def _group_rows(rows: list[dict[str, Any]], group_field: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if group_field not in row or row[group_field] is None:
            raise ValueError(f"Every row must contain group field {group_field!r}.")
        groups.setdefault(str(row[group_field]), []).append(row)
    return groups

def _choose_exact_groups(
    groups: dict[str, list[dict[str, Any]]],
    target_size: int,
    rng: random.Random,
) -> set[str]:
    """Subset-sum over group sizes, with seeded tie-breaking."""
    if target_size == 0:
        return set()
    keys = list(groups)
    rng.shuffle(keys)
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for key in keys:
        group_size = len(groups[key])
        for current, chosen in list(reachable.items()):
            new_size = current + group_size
            if new_size <= target_size and new_size not in reachable:
                reachable[new_size] = (*chosen, key)
        if target_size in reachable:
            return set(reachable[target_size])
    raise ValueError(
        f"Cannot create an exact {target_size}-row split using whole groups. "
        "Choose another seed/size or omit group_field."
    )

def _ids(rows: Iterable[dict[str, Any]]) -> list[str]:
    return sorted(str(row["id"]) for row in rows)

def split_experiment_records(
    records: list[dict[str, Any]],
    *,
    total_samples: int = 150,
    calibration_size: int = 50,
    search_validation_size: int = 10,
    seed: int = 42,
    group_field: str | None = None,
) -> DatasetSplits:
    """Create 150 = 50 calibration + 100 held-out; split calibration 40/10.

    The held-out records are never exposed to direction fitting or parameter
    selection. When group_field is set, complete groups stay within one split.
    """
    if total_samples < 3 or calibration_size < 2:
        raise ValueError("total_samples and calibration_size are too small.")
    if not 0 < search_validation_size < calibration_size:
        raise ValueError("search_validation_size must be between 1 and calibration_size-1.")
    if calibration_size >= total_samples:
        raise ValueError("total_samples must leave a non-empty held-out split.")
    ids = [str(row.get("id", "")) for row in records]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Records must have unique, non-empty ids.")
    if len(records) < total_samples:
        raise ValueError(f"Need {total_samples} records, found {len(records)}.")

    rng = random.Random(seed)
    if group_field:
        groups = _group_rows(records, group_field)
        sampled_keys = _choose_exact_groups(groups, total_samples, rng)
        sampled_groups = {key: groups[key] for key in sorted(sampled_keys)}
        heldout_size = total_samples - calibration_size
        heldout_keys = _choose_exact_groups(sampled_groups, heldout_size, rng)
        calibration_keys = set(sampled_groups) - heldout_keys
        calibration_groups = {key: sampled_groups[key] for key in calibration_keys}
        validation_keys = _choose_exact_groups(calibration_groups, search_validation_size, rng)
        fit_keys = calibration_keys - validation_keys
        fit = [row for key in sorted(fit_keys) for row in calibration_groups[key]]
        search_validation = [row for key in sorted(validation_keys) for row in calibration_groups[key]]
        heldout = [row for key in sorted(heldout_keys) for row in sampled_groups[key]]
    else:
        sampled = list(records)
        rng.shuffle(sampled)
        sampled = sampled[:total_samples]
        calibration = sampled[:calibration_size]
        heldout = sampled[calibration_size:]
        rng.shuffle(calibration)
        search_validation = calibration[:search_validation_size]
        fit = calibration[search_validation_size:]

    expected = (
        calibration_size - search_validation_size,
        search_validation_size,
        total_samples - calibration_size,
    )
    if (len(fit), len(search_validation), len(heldout)) != expected:
        raise ValueError(
            f"Split sizes {(len(fit), len(search_validation), len(heldout))} "
            f"do not match requested sizes {expected}."
        )

    fit_ids, validation_ids, heldout_ids = map(_ids, (fit, search_validation, heldout))
    if set(fit_ids) & set(validation_ids) or set(fit_ids) & set(heldout_ids) or set(validation_ids) & set(heldout_ids):
        raise RuntimeError("Internal error: sample IDs overlap between experiment splits.")

    group_overlap = None
    if group_field:
        fit_groups = {str(row[group_field]) for row in fit}
        validation_groups = {str(row[group_field]) for row in search_validation}
        heldout_groups = {str(row[group_field]) for row in heldout}
        group_overlap = {
            "fit_validation": len(fit_groups & validation_groups),
            "fit_heldout": len(fit_groups & heldout_groups),
            "validation_heldout": len(validation_groups & heldout_groups),
        }
        if any(group_overlap.values()):
            raise RuntimeError("Internal error: source groups overlap between splits.")

    manifest = {
        "seed": seed,
        "source_count": len(records),
        "sampled_count": total_samples,
        "total_samples": total_samples,
        "calibration_size": calibration_size,
        "fit_size": len(fit),
        "search_validation_size": len(search_validation),
        "heldout_size": len(heldout),
        "group_field": group_field,
        "group_overlap": group_overlap,
        "fit_ids": fit_ids,
        "search_validation_ids": validation_ids,
        "heldout_ids": heldout_ids,
        "protocol_warning": (
            "If calibration/validation rows originate from a benchmark official test "
            "partition, report this as test-adapted evaluation, not an untouched official score."
        ),
    }
    return DatasetSplits(fit, search_validation, heldout, manifest)
