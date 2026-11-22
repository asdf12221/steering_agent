"""Explicit dataset loading and four-way leakage-aware experiment splitting."""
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
    parameter_selection: list[dict[str, Any]]
    independent_validation: list[dict[str, Any]]
    test: list[dict[str, Any]]
    manifest: dict[str, Any]

    @property
    def search_validation(self) -> list[dict[str, Any]]:
        """Backward-compatible alias; this split is used for parameter selection."""
        return self.parameter_selection

    @property
    def heldout(self) -> list[dict[str, Any]]:
        """Backward-compatible alias for independent validation, not final test."""
        return self.independent_validation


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
    """Find one exact subset of groups using subset-sum with seeded tie-breaking."""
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
    raise ValueError(f"Cannot create an exact {target_size}-row split using whole groups.")


def _choose_group_partition(
    groups: dict[str, list[dict[str, Any]]],
    targets: tuple[int, int, int],
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    """Assign disjoint whole groups to fit/selection/validation.

    A bounded seeded restart avoids a poor first subset-sum choice starving a
    later split. The unassigned groups are reserved for final test.
    """
    for attempt in range(256):
        rng = random.Random(seed + attempt * 104729)
        available = dict(groups)
        chosen_splits: list[set[str]] = []
        try:
            for target in targets:
                chosen = _choose_exact_groups(available, target, rng)
                chosen_splits.append(chosen)
                available = {key: value for key, value in available.items() if key not in chosen}
            return chosen_splits[0], chosen_splits[1], chosen_splits[2]
        except ValueError:
            continue
    raise ValueError(
        "Cannot partition source groups into exact 50/50/100-style split sizes "
        "after 256 deterministic attempts. Omit group_field or revise the sizes."
    )


def _ids(rows: Iterable[dict[str, Any]]) -> list[str]:
    return sorted(str(row["id"]) for row in rows)


def split_experiment_records(
    records: list[dict[str, Any]],
    *,
    direction_fit_size: int = 50,
    parameter_selection_size: int = 50,
    independent_validation_size: int = 100,
    seed: int = 42,
    group_field: str | None = None,
) -> DatasetSplits:
    """Split all records into 50-fit / 50-selection / 100-validation / rest-test.

    Every input row is assigned exactly once. The final test split is the
    remainder after the three explicitly sized development splits. When
    group_field is set, complete source groups stay within one split.
    """
    sizes = (direction_fit_size, parameter_selection_size, independent_validation_size)
    if any(not isinstance(size, int) or size <= 0 for size in sizes):
        raise ValueError("All three development split sizes must be positive integers.")
    required = sum(sizes)
    if len(records) <= required:
        raise ValueError(
            f"Need more than {required} records so a non-empty final test split remains; "
            f"found {len(records)}."
        )
    ids = [str(row.get("id", "")) for row in records]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Records must have unique, non-empty ids.")

    rng = random.Random(seed)
    if group_field:
        groups = _group_rows(records, group_field)
        fit_keys, selection_keys, validation_keys = _choose_group_partition(
            groups, sizes, seed
        )
        fit = [row for key in sorted(fit_keys) for row in groups[key]]
        parameter_selection = [
            row for key in sorted(selection_keys) for row in groups[key]
        ]
        independent_validation = [
            row for key in sorted(validation_keys) for row in groups[key]
        ]
        test_keys = set(groups) - fit_keys - selection_keys - validation_keys
        test = [row for key in sorted(test_keys) for row in groups[key]]
    else:
        shuffled = list(records)
        rng.shuffle(shuffled)
        fit_end = direction_fit_size
        selection_end = fit_end + parameter_selection_size
        validation_end = selection_end + independent_validation_size
        fit = shuffled[:fit_end]
        parameter_selection = shuffled[fit_end:selection_end]
        independent_validation = shuffled[selection_end:validation_end]
        test = shuffled[validation_end:]

    actual_sizes = (
        len(fit), len(parameter_selection), len(independent_validation), len(test)
    )
    expected_sizes = (*sizes, len(records) - required)
    if actual_sizes != expected_sizes:
        raise ValueError(
            f"Split sizes {actual_sizes} do not match requested sizes {expected_sizes}. "
            "With group_field, exact whole-group sizes may not be possible."
        )

    split_rows = (fit, parameter_selection, independent_validation, test)
    split_ids = [_ids(rows) for rows in split_rows]
    id_sets = [set(values) for values in split_ids]
    for left in range(len(id_sets)):
        for right in range(left + 1, len(id_sets)):
            if id_sets[left] & id_sets[right]:
                raise RuntimeError("Internal error: sample IDs overlap between splits.")
    if set.union(*id_sets) != set(ids):
        raise RuntimeError("Internal error: some source records were dropped from the split.")

    group_overlap = None
    if group_field:
        group_sets = [
            {str(row[group_field]) for row in split}
            for split in split_rows
        ]
        names = ("fit", "parameter_selection", "independent_validation", "test")
        group_overlap = {}
        for left in range(len(group_sets)):
            for right in range(left + 1, len(group_sets)):
                group_overlap[f"{names[left]}_{names[right]}"] = len(
                    group_sets[left] & group_sets[right]
                )
        if any(group_overlap.values()):
            raise RuntimeError("Internal error: source groups overlap between splits.")

    manifest = {
        "seed": seed,
        "source_count": len(records),
        "assigned_count": sum(actual_sizes),
        "direction_fit_size": len(fit),
        "parameter_selection_size": len(parameter_selection),
        "independent_validation_size": len(independent_validation),
        "final_test_size": len(test),
        "group_field": group_field,
        "group_overlap": group_overlap,
        "direction_fit_ids": split_ids[0],
        "parameter_selection_ids": split_ids[1],
        "independent_validation_ids": split_ids[2],
        "final_test_ids": split_ids[3],
        "protocol_warning": (
            "If the source file is an official benchmark test partition, the fit, "
            "selection and independent-validation subsets are test-adapted. The "
            "remaining final-test subset is internally held out, not an untouched "
            "official benchmark test score."
        ),
    }
    return DatasetSplits(
        fit=fit,
        parameter_selection=parameter_selection,
        independent_validation=independent_validation,
        test=test,
        manifest=manifest,
    )
