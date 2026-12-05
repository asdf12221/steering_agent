#!/usr/bin/env python3
"""ReAct few-shot adaptation with a strict 50/50/100 protocol.

The default DTVB architecture builds task-local error-mode atoms and learns
simplex weights from cross-fitted Fit margins. The legacy estimator pipeline
remains available for controlled comparisons. Base model weights are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_vsi import (  # noqa: E402
    QwenVSI,
    average_contrast,
    compute_metrics,
    format_number,
    make_negative_answer,
    parse_number,
)
from agent.adaptation_expert import AdaptationExpert  # noqa: E402
from agent.llm_planner import make_planner  # noqa: E402
from agent.tool_registry import ToolRegistry, ToolSpec  # noqa: E402
from strategies.vector_composition import (  # noqa: E402
    compose_vectors as compose_vector_tensors,
    cosine_similarity,
)
from strategies.vector_strategies import build_direction, strategy_catalog  # noqa: E402
from strategies.prompt_correctness import (  # noqa: E402
    fit_correctness_probe, leave_one_out_scores, score_prompt_state,
    quantile_threshold, binary_auc,
)
from strategies.pair_construction import (  # noqa: E402
    build_negative_answers, build_error_mode_foils, negative_strategy_catalog,
)
from strategies.vector_diagnostics import diagnose_vector  # noqa: E402
from strategies.error_modes import (  # noqa: E402
    build_error_profile, make_error_record, validate_error_records,
)
from strategies.vector_basis import build_error_basis as build_error_basis_bank, normalize_atom  # noqa: E402
from strategies.basis_diagnostics import (  # noqa: E402
    diagnose_basis, diagnose_cross_fold_stability,
)
from strategies.task_weighting import (  # noqa: E402
    build_oof_margin_matrix, learn_simplex_weights, make_oof_folds,
)
from validation.vector_validator import validate_vector  # noqa: E402
from validation.injection_validator import (  # noqa: E402
    validate_injection_candidates, select_preflight_eligible_candidates,
)
from tools.model_inspector import inspect_model as inspect_model_profile  # noqa: E402

FIT_SIZE = 50
SELECTION_SIZE = 50
VALIDATION_SIZE = 100
TOTAL_SIZE = FIT_SIZE + SELECTION_SIZE + VALIDATION_SIZE


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_no} of {path} must be a JSON object.")
            rows.append(row)
    return rows


def normalize_rows(
    rows: list[dict[str, Any]], question_type: str | None = "object_counting"
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, source in enumerate(rows):
        row = dict(source)
        if question_type and row.get("question_type", question_type) != question_type:
            continue
        row.setdefault("id", f"question_{index:05d}")
        row["id"] = str(row["id"])
        if "answer" not in row and "ground_truth" in row:
            row["answer"] = row["ground_truth"]
        if not (row.get("video") or row.get("video_path")):
            if row.get("dataset") and row.get("scene_name"):
                row["video"] = str(Path(str(row["dataset"])) / f"{row['scene_name']}.mp4")
        if not row.get("question"):
            raise ValueError(f"Question {row['id']} is missing a non-empty 'question'.")
        if "answer" not in row or parse_number(row["answer"]) is None:
            raise ValueError(
                f"Question {row['id']} must have a numeric 'answer' or 'ground_truth'; "
                "this first runner uses the repository's numeric-answer video backend."
            )
        if not (row.get("video") or row.get("video_path")):
            raise ValueError(
                f"Question {row['id']} has no 'video'/'video_path' (or dataset + scene_name)."
            )
        normalized.append(row)

    ids = [row["id"] for row in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be unique after normalization.")
    return normalized


def _exact_group_subset(
    groups: list[tuple[str, list[dict[str, Any]]]], target: int
) -> set[str]:
    """Find an exact row-count subset of groups without splitting any group."""
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for key, group_rows in groups:
        size = len(group_rows)
        for total, chosen in list(reachable.items()):
            new_total = total + size
            if new_total <= target and new_total not in reachable:
                reachable[new_total] = (*chosen, key)
        if target in reachable:
            return set(reachable[target])
    raise ValueError(
        f"Cannot make an exact {target}-question split without dividing a group. "
        "Try another --seed, use a different --group-column, or omit group splitting."
    )


def make_protocol_split(
    rows: list[dict[str, Any]],
    seed: int = 42,
    group_column: str | None = None,
    split_manifest: Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Return exactly 50 fit / 50 selection / 100 validation questions."""
    if len(rows) < TOTAL_SIZE:
        raise ValueError(f"Need at least {TOTAL_SIZE} eligible questions; found {len(rows)}.")

    by_id = {str(row["id"]): row for row in rows}
    if split_manifest is not None:
        manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
        aliases = {
            "fit": manifest.get("fit_ids", manifest.get("fit")),
            "selection": manifest.get("selection_ids", manifest.get("selection")),
            "validation": manifest.get("validation_ids", manifest.get("validation")),
        }
        expected = {"fit": FIT_SIZE, "selection": SELECTION_SIZE, "validation": VALIDATION_SIZE}
        for role, count in expected.items():
            if not isinstance(aliases[role], list) or len(aliases[role]) != count:
                raise ValueError(f"Split manifest role {role!r} must contain exactly {count} IDs.")
            aliases[role] = [str(value) for value in aliases[role]]
        all_ids = [value for values in aliases.values() for value in values]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Split manifest IDs must be unique and roles must be disjoint.")
        missing = sorted(set(all_ids) - set(by_id))
        if missing:
            raise ValueError(f"Split manifest references unknown question IDs: {missing[:10]}")
        parts = {
            role: [by_id[value] for value in aliases[role]]
            for role in ("fit", "selection", "validation")
        }
        split_source = "explicit_split_manifest"
    else:
        sampled = random.Random(seed).sample(rows, TOTAL_SIZE)
        if group_column:
            if not all(group_column in row and row[group_column] not in (None, "") for row in sampled):
                raise ValueError(f"--group-column {group_column!r} is missing from sampled rows.")
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in sampled:
                grouped.setdefault(str(row[group_column]), []).append(row)
            group_items = list(grouped.items())
            random.Random(seed + 1).shuffle(group_items)
            fit_groups = _exact_group_subset(group_items, FIT_SIZE)
            remaining = [(key, values) for key, values in group_items if key not in fit_groups]
            random.Random(seed + 2).shuffle(remaining)
            selection_groups = _exact_group_subset(remaining, SELECTION_SIZE)
            validation_groups = {key for key, _ in remaining} - selection_groups
            role_groups = {
                "fit": fit_groups,
                "selection": selection_groups,
                "validation": validation_groups,
            }
            parts = {
                role: [row for row in sampled if str(row[group_column]) in keys]
                for role, keys in role_groups.items()
            }
            split_source = f"seeded_group_split:{group_column}"
        else:
            shuffled = list(sampled)
            random.Random(seed + 1).shuffle(shuffled)
            parts = {
                "fit": shuffled[:FIT_SIZE],
                "selection": shuffled[FIT_SIZE:FIT_SIZE + SELECTION_SIZE],
                "validation": shuffled[FIT_SIZE + SELECTION_SIZE:],
            }
            split_source = "seeded_random_question_split"

    expected = {"fit": FIT_SIZE, "selection": SELECTION_SIZE, "validation": VALIDATION_SIZE}
    for role, count in expected.items():
        if len(parts[role]) != count:
            raise ValueError(f"Expected {count} {role} questions, got {len(parts[role])}.")
    role_ids = {role: [str(row["id"]) for row in values] for role, values in parts.items()}
    flat_ids = [value for values in role_ids.values() for value in values]
    if len(flat_ids) != TOTAL_SIZE or len(flat_ids) != len(set(flat_ids)):
        raise ValueError("The 200-question split must contain 200 unique, disjoint IDs.")

    group_overlap: dict[str, int] | None = None
    if group_column:
        group_sets = {
            role: {str(row[group_column]) for row in values}
            for role, values in parts.items()
        }
        group_overlap = {
            "fit_selection": len(group_sets["fit"] & group_sets["selection"]),
            "fit_validation": len(group_sets["fit"] & group_sets["validation"]),
            "selection_validation": len(group_sets["selection"] & group_sets["validation"]),
        }
        if any(group_overlap.values()):
            raise RuntimeError(f"Group leakage detected: {group_overlap}")

    metadata = {
        "protocol": "react_fewshot_50_fit_50_selection_100_final_validation",
        "seed": seed,
        "source_rows": len(rows),
        "sampled_rows": TOTAL_SIZE,
        "counts": expected,
        "ids": role_ids,
        "group_column": group_column,
        "group_overlap_counts": group_overlap,
        "split_source": split_source,
        "final_validation_used_for_adaptation": False,
        "warning": (
            "If the source questions are from a benchmark test split, this is a "
            "task-adapted evaluation, not an untouched official benchmark score."
        ),
    }
    return parts, metadata


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(row["id"]): row for row in read_jsonl(path)}


def score_predictions(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    scored = [
        {"answer": row["answer"], "prediction": row.get(field, "")}
        for row in rows
    ]
    return compute_metrics(scored)


def analyze_task(parts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    fit_rows = parts["fit"]
    targets = [parse_number(row["answer"]) for row in fit_rows]
    numeric = [value for value in targets if value is not None]
    types: dict[str, int] = {}
    for row in fit_rows:
        label = str(row.get("question_type", "unspecified"))
        types[label] = types.get(label, 0) + 1
    return {
        "task_type_counts": types,
        "fit_target_count": len(numeric),
        "fit_target_min": min(numeric) if numeric else None,
        "fit_target_max": max(numeric) if numeric else None,
        "fit_target_mean": float(np.mean(numeric)) if numeric else None,
        "fit_target_unique_values": len(set(numeric)),
        "question_examples": [row["question"] for row in fit_rows[:3]],
        "protocol_counts": {"fit": 50, "selection": 50, "final_validation": 100},
    }


def candidate_key(layer: int, strength: float) -> str:
    return f"layer_{layer}__strength_{strength:g}"


@dataclass
class AgentState:
    task_profile: dict[str, Any] | None = None
    vector_observation: dict[str, Any] | None = None
    selection_observation: dict[str, Any] | None = None
    validation_observation: dict[str, Any] | None = None
    export_observation: dict[str, Any] | None = None
    step: int = 0
    done: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


class AdaptationExecutor:
    """Expose the existing model/vector pipeline as bounded ReAct tools."""

    def __init__(
        self,
        runner: QwenVSI,
        parts: dict[str, list[dict[str, Any]]],
        out_dir: Path,
        layers: list[int],
        strengths: list[float],
        seed: int,
        max_new_tokens: int,
        fingerprint: str,
        vector_methods: list[str],
        max_candidates: int,
        negative_strategy: str = "multi_negative",
        activation_pooling: str = "answer_last_token",
        injection_samples: int = 4,
        preflight_policy: str = "strict",
        prompt_gate: bool = False,
        target_vector_norm: float | None = None,
        architecture: str = "legacy",
        basis_estimator: str = "robust_mean_contrastive",
        min_atom_examples: int = 5,
        weight_oof_folds: int = 5,
        weight_lambda_grid: list[float] | None = None,
        weight_reference_strength: float = 0.1,
        group_column: str | None = None,
    ) -> None:
        self.runner = runner
        self.parts = parts
        self.out_dir = out_dir
        self.layers = list(layers)
        self.default_layers = list(layers)
        self.strengths = strengths
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.fingerprint = fingerprint
        self.vector_methods = list(vector_methods)
        self.max_candidates = max_candidates
        self.negative_strategy = negative_strategy
        self.activation_pooling = activation_pooling
        self.injection_samples = injection_samples
        if preflight_policy not in {"strict", "diagnostic"}:
            raise ValueError("preflight_policy must be strict or diagnostic.")
        self.preflight_policy = preflight_policy
        self.prompt_gate = bool(prompt_gate)
        self.target_vector_norm = target_vector_norm
        if architecture not in {"legacy", "dtvb"}:
            raise ValueError("architecture must be legacy or dtvb.")
        if min_atom_examples < 2 or weight_oof_folds < 2:
            raise ValueError("DTVB support and OOF fold counts must be at least two.")
        if weight_reference_strength <= 0 or not math.isfinite(weight_reference_strength):
            raise ValueError("weight_reference_strength must be finite and positive.")
        self.architecture = architecture
        self.basis_estimator = basis_estimator
        self.min_atom_examples = int(min_atom_examples)
        self.weight_oof_folds = int(weight_oof_folds)
        self.weight_lambda_grid = sorted(set(float(x) for x in (weight_lambda_grid or [0.01, 0.1, 1.0])))
        if not self.weight_lambda_grid or any(x < 0 or not math.isfinite(x) for x in self.weight_lambda_grid):
            raise ValueError("weight_lambda_grid must contain finite non-negative values.")
        self.weight_reference_strength = float(weight_reference_strength)
        self.group_column = group_column
        self.error_records: list[dict[str, Any]] = []
        self.basis_bank: dict[str, dict[int, torch.Tensor]] | None = None
        self.basis_metadata: dict[str, Any] | None = None
        self.basis_diagnostics: dict[str, Any] | None = None
        self.task_weights: dict[int, dict[str, dict[str, float]]] = {}
        self.weight_training_metadata: dict[str, Any] = {}
        self.prompt_probe_bank: dict[int, dict[str, torch.Tensor]] = {}
        self.fit_fingerprint = fingerprint
        self.selection_fingerprint = fingerprint
        self.composition_metadata: dict[str, Any] | None = None
        self.vector_diagnostics: dict[str, dict[str, dict[str, Any]]] = {}
        self.injection_report: dict[str, Any] | None = None
        self.directions: dict[int, torch.Tensor] | None = None
        self.vector_bank: dict[str, dict[int, torch.Tensor]] | None = None
        self.policy: dict[str, Any] | None = None
        self.final_report: dict[str, Any] | None = None

    def _predict(
        self,
        row: dict[str, Any],
        layer: int | None = None,
        direction: torch.Tensor | None = None,
        strength: float = 0.0,
        method: str | None = None,
    ) -> str:
        if method == "prompt_correctness_probe" and self.prompt_gate and layer is not None:
            if not self.prompt_probe_bank:
                probe_path = self.out_dir / "prompt_probe_bank.pt"
                self.prompt_probe_bank = torch.load(
                    probe_path, map_location="cpu", weights_only=True
                )
            probe = self.prompt_probe_bank[int(layer)]
            state = self.runner.collect_prompt_states(row, [int(layer)])[int(layer)]
            if score_prompt_state(state, probe) > float(probe["gate_threshold"]):
                return self.runner.generate(row, max_new_tokens=self.max_new_tokens)
        return self.runner.generate(
            row,
            layer=layer,
            direction=direction,
            strength=strength,
            max_new_tokens=self.max_new_tokens,
        )

    def _refresh_fingerprints(self) -> None:
        fit_payload = {
            "protocol": self.fingerprint,
            "layers": self.layers,
            "negative_strategy": self.negative_strategy,
            "activation_pooling": self.activation_pooling,
            "architecture": self.architecture,
            "error_mode_schema": 1,
            "basis_estimator": self.basis_estimator,
            "min_atom_examples": self.min_atom_examples,
            "weight_oof_folds": self.weight_oof_folds,
            "weight_lambda_grid": self.weight_lambda_grid,
            "weight_reference_strength": self.weight_reference_strength,
            "group_column": self.group_column,
        }
        selection_payload = {
            "protocol": self.fingerprint,
            "layers": self.layers,
            "strengths": self.strengths,
            "vector_methods": list(self.vector_bank) if self.vector_bank is not None else self.vector_methods,
            "composition": self.composition_metadata,
            "prompt_gate": self.prompt_gate,
            "target_vector_norm": self.target_vector_norm,
            "architecture": self.architecture,
            "basis_estimator": self.basis_estimator,
            "min_atom_examples": self.min_atom_examples,
            "weight_oof_folds": self.weight_oof_folds,
            "weight_lambda_grid": self.weight_lambda_grid,
            "weight_reference_strength": self.weight_reference_strength,
            "preflight_policy": self.preflight_policy,
        }
        self.fit_fingerprint = hashlib.sha256(
            json.dumps(fit_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.selection_fingerprint = hashlib.sha256(
            json.dumps(selection_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def inspect_model(self) -> dict[str, Any]:
        profile = inspect_model_profile(self.runner)
        write_json(self.out_dir / "model_profile.json", profile)
        return profile

    def analyze_task(self) -> dict[str, Any]:
        profile = analyze_task(self.parts)
        profile["strategy_catalog"] = strategy_catalog()
        profile["error_mode_taxonomy"] = ["under_prediction", "over_prediction", "format_failure", "correct"]
        profile["basis_estimators"] = [
            "actadd_single_pair", "mean_contrastive", "mass_mean_shift",
            "normalized_contrastive", "robust_mean_contrastive",
            "probe_direction", "regularized_lda", "pca_direction",
        ]
        profile["negative_strategy_catalog"] = negative_strategy_catalog()
        profile["activation_pooling_modes"] = ["answer_last_token", "answer_mean_pool"]
        write_json(self.out_dir / "task_profile.json", profile)
        return profile

    def configure_search_space(
        self,
        layers: list[int] | None = None,
        strengths: list[float] | None = None,
        vector_methods: list[str] | None = None,
        negative_strategy: str | None = None,
        activation_pooling: str | None = None,
        basis_estimator: str | None = None,
        min_atom_examples: int | None = None,
        weight_oof_folds: int | None = None,
        weight_lambda_grid: list[float] | None = None,
    ) -> dict[str, Any]:
        available_count = len(self.runner.decoder_layers)
        if layers is None:
            selected_layers = self.default_layers or sorted({
                max(0, available_count // 3),
                max(0, min(available_count - 1, (2 * available_count) // 3)),
            })
        else:
            selected_layers = [int(value) for value in layers]
        if not selected_layers or len(set(selected_layers)) != len(selected_layers):
            raise ValueError("The expert must select one or more unique decoder layer indices.")
        invalid = [value for value in selected_layers if value < 0 or value >= available_count]
        if invalid:
            raise ValueError(f"Selected layers {invalid} are outside [0, {available_count - 1}].")
        selected_strengths = list(self.strengths if strengths is None else strengths)
        if not selected_strengths or len(set(selected_strengths)) != len(selected_strengths):
            raise ValueError("Strengths must be non-empty and unique.")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in selected_strengths):
            raise ValueError("Steering strengths must be finite and non-negative.")
        selected_methods = list(self.vector_methods if vector_methods is None else vector_methods)
        known_methods = {item["name"] for item in strategy_catalog()}
        if not selected_methods or len(set(selected_methods)) != len(selected_methods):
            raise ValueError("Vector methods must be non-empty and unique.")
        unknown = sorted(set(selected_methods) - known_methods)
        if unknown:
            raise ValueError(f"Unknown vector methods: {unknown}")
        if self.prompt_gate and "prompt_correctness_probe" not in selected_methods:
            raise ValueError("prompt_gate requires prompt_correctness_probe in the method list.")
        selected_negative_strategy = negative_strategy or self.negative_strategy
        known_negative_strategies = {item["name"] for item in negative_strategy_catalog()}
        if selected_negative_strategy not in known_negative_strategies:
            raise ValueError(f"Unknown negative strategy: {selected_negative_strategy}")
        selected_pooling = activation_pooling or self.activation_pooling
        if selected_pooling not in {"answer_last_token", "answer_mean_pool"}:
            raise ValueError(f"Unknown activation pooling mode: {selected_pooling}")
        selected_basis_estimator = basis_estimator or self.basis_estimator
        if selected_basis_estimator not in (self.task_profile_estimators if hasattr(self, "task_profile_estimators") else {
            "actadd_single_pair", "mean_contrastive", "mass_mean_shift", "normalized_contrastive",
            "robust_mean_contrastive", "probe_direction", "regularized_lda", "pca_direction",
        }):
            raise ValueError(f"Unsupported DTVB basis estimator: {selected_basis_estimator}")
        selected_min_support = int(min_atom_examples if min_atom_examples is not None else self.min_atom_examples)
        selected_oof_folds = int(weight_oof_folds if weight_oof_folds is not None else self.weight_oof_folds)
        selected_lambda_grid = sorted(set(float(x) for x in (weight_lambda_grid or self.weight_lambda_grid)))
        if selected_min_support < 2 or selected_oof_folds < 2 or not selected_lambda_grid:
            raise ValueError("DTVB support, OOF folds, and regularization grid must be non-empty and valid.")
        if any(x < 0 or not math.isfinite(x) for x in selected_lambda_grid):
            raise ValueError("Weight regularization values must be finite and non-negative.")
        candidate_count = (
            (len(selected_lambda_grid) + 2) * len(selected_layers) * len(selected_strengths)
            if self.architecture == "dtvb"
            else len(selected_layers) * len(selected_strengths) * len(selected_methods)
        )
        if candidate_count > self.max_candidates:
            raise ValueError(
                f"Search space has {candidate_count} candidates, exceeding "
                f"--max-candidates={self.max_candidates}."
            )
        self.layers = selected_layers
        self.strengths = [float(value) for value in selected_strengths]
        self.vector_methods = selected_methods
        self.negative_strategy = selected_negative_strategy
        self.activation_pooling = selected_pooling
        self.basis_estimator = selected_basis_estimator
        self.min_atom_examples = selected_min_support
        self.weight_oof_folds = selected_oof_folds
        self.weight_lambda_grid = selected_lambda_grid
        self.runner.layers = list(selected_layers)
        self._refresh_fingerprints()
        result = {
            "selected_layers": self.layers,
            "selected_strengths": self.strengths,
            "selected_vector_methods": self.vector_methods,
            "architecture": self.architecture,
            "basis_estimator": self.basis_estimator,
            "min_atom_examples": self.min_atom_examples,
            "weight_oof_folds": self.weight_oof_folds,
            "weight_lambda_grid": self.weight_lambda_grid,
            "negative_strategy": self.negative_strategy,
            "activation_pooling": self.activation_pooling,
            "candidate_count_before_composition": candidate_count,
            "max_candidates": self.max_candidates,
            "intervention_target": "decoder_block_output",
            "available_decoder_layers": available_count,
        }
        write_json(self.out_dir / "search_space.json", result)
        return result

    def _load_fit_checkpoint(self, index: int, row: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        checkpoint = self.out_dir / "fit_states" / f"{index:03d}.pt"
        if not checkpoint.exists():
            raise RuntimeError(f"Missing fit checkpoint {checkpoint}; run run_fit_baseline first.")
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if record.get("fingerprint") != self.fit_fingerprint or record.get("id") != row["id"]:
            raise RuntimeError(f"Stale fit checkpoint: {checkpoint}; use a fresh output directory.")
        return checkpoint, record

    def _save_fit_checkpoint(self, checkpoint: Path, record: dict[str, Any]) -> None:
        temp = checkpoint.with_suffix(".pt.tmp")
        torch.save(record, temp)
        temp.replace(checkpoint)

    def run_fit_baseline(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Baseline collection for adaptation is restricted to the fit split.")
        fit_dir = self.out_dir / "fit_states"
        fit_dir.mkdir(parents=True, exist_ok=True)
        cache_hits = 0
        records = []
        for index, row in enumerate(self.parts["fit"]):
            checkpoint = fit_dir / f"{index:03d}.pt"
            if checkpoint.exists():
                record = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if record.get("fingerprint") != self.fit_fingerprint or record.get("id") != row["id"]:
                    raise RuntimeError(f"Stale fit checkpoint: {checkpoint}; use a fresh output directory.")
                if "baseline" in record:
                    cache_hits += 1
                    records.append(record)
                    continue
            else:
                record = {"id": row["id"], "fingerprint": self.fit_fingerprint}
            record["baseline"] = self._predict(row)
            self._save_fit_checkpoint(checkpoint, record)
            records.append(record)
        baseline_rows = [
            {**row, "prediction": record["baseline"]}
            for row, record in zip(self.parts["fit"], records)
        ]
        metrics = score_predictions(baseline_rows, "prediction")
        write_jsonl(self.out_dir / "fit_baseline.jsonl", baseline_rows)
        write_json(self.out_dir / "fit_diagnostics.json", metrics)
        return {
            "fit_examples": len(records),
            "checkpoint_cache_hits": cache_hits,
            "baseline_metrics": metrics,
            "artifact": str(self.out_dir / "fit_baseline.jsonl"),
        }

    def analyze_fit_errors(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Error-mode analysis is restricted to the fit split.")
        records = []
        for index, row in enumerate(self.parts["fit"]):
            checkpoint, record = self._load_fit_checkpoint(index, row)
            target = parse_number(row["answer"])
            if target is None:
                raise ValueError(f"Fit example {row['id']} has no numeric target.")
            error = make_error_record(row["id"], record.get("baseline"), target)
            record["error_mode"] = error.error_mode
            record["error_record"] = error.to_dict()
            self._save_fit_checkpoint(checkpoint, record)
            records.append(error.to_dict())
        validate_error_records([row["id"] for row in self.parts["fit"]], records)
        self.error_records = records
        profile = build_error_profile(records)
        write_jsonl(self.out_dir / "error_records_fit.jsonl", records)
        write_json(self.out_dir / "error_profile_fit.json", profile)
        return {
            "source_split": "fit",
            "examples": len(records),
            "counts": profile["counts"],
            "error_examples": profile["error_examples"],
            "artifact": str(self.out_dir / "error_profile_fit.json"),
        }

    def collect_activations(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Activation collection for vector construction is restricted to fit.")
        if not self.layers:
            raise RuntimeError("Configure a non-empty search space before collecting activations.")
        cache_hits = 0
        pair_manifest = []
        for index, row in enumerate(self.parts["fit"]):
            checkpoint, record = self._load_fit_checkpoint(index, row)
            needs_prompt = "prompt_correctness_probe" in self.vector_methods
            if "states" in record and (not needs_prompt or "prompt_states" in record):
                cache_hits += 1
                pair_manifest.append({
                    "id": row["id"],
                    "error_mode": record.get("error_mode"),
                    "positive_answer": format_number(parse_number(row["answer"]) or 0.0),
                    "negative_answers": record.get("negative_answers", [record.get("negative_answer")]),
                    "negative_strategy": self.negative_strategy,
                    "activation_pooling": self.activation_pooling,
                })
                continue
            target = parse_number(row["answer"])
            assert target is not None
            if "error_mode" not in record:
                error = make_error_record(row["id"], record.get("baseline"), target)
                record["error_mode"] = error.error_mode
                record["error_record"] = error.to_dict()
            negative_answers = build_error_mode_foils(
                target,
                record.get("baseline"),
                record.get("error_mode", "format_failure"),
                strategy=self.negative_strategy,
                seed=self.seed + index,
            )
            layer_states: dict[int, dict[str, Any]] = {}
            for negative in negative_answers:
                pair_states = self.runner.collect_pair_states(
                    row, format_number(target), negative, pooling=self.activation_pooling
                )
                for layer, (positive_state, negative_state) in pair_states.items():
                    if layer not in layer_states:
                        layer_states[layer] = {"positive": positive_state, "negatives": []}
                    layer_states[layer]["negatives"].append(negative_state)
            if needs_prompt and "prompt_states" not in record:
                record["prompt_states"] = self.runner.collect_prompt_states(row, self.layers)
            record["negative_answers"] = negative_answers
            record["negative_answer"] = negative_answers[0]
            record["states"] = layer_states
            record["activation_pooling"] = self.activation_pooling
            record["negative_strategy"] = self.negative_strategy
            self._save_fit_checkpoint(checkpoint, record)
            pair_manifest.append({
                "id": row["id"],
                "error_mode": record.get("error_mode"),
                "positive_answer": format_number(target),
                "negative_answers": negative_answers,
                "negative_strategy": self.negative_strategy,
                "activation_pooling": self.activation_pooling,
            })
        write_jsonl(self.out_dir / "pair_manifest.jsonl", pair_manifest)
        write_json(self.out_dir / "activation_metadata.json", {
            "source_split": "fit",
            "activation_pooling": self.activation_pooling,
            "negative_strategy": self.negative_strategy,
            "answer_token_span": "assistant answer content tokens; trailing chat special tokens excluded",
            "layers": self.layers,
        })
        return {
            "fit_examples": len(self.parts["fit"]),
            "activation_cache_hits": cache_hits,
            "layers": self.layers,
            "negative_strategy": self.negative_strategy,
            "activation_pooling": self.activation_pooling,
            "pair_manifest": str(self.out_dir / "pair_manifest.jsonl"),
            "artifact_directory": str(self.out_dir / "fit_states"),
        }

    def _fit_pair_data(
        self, layer: int
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor], list[torch.Tensor]]:
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        positives: list[torch.Tensor] = []
        negatives: list[torch.Tensor] = []
        for index, row in enumerate(self.parts["fit"]):
            _checkpoint, record = self._load_fit_checkpoint(index, row)
            state = record["states"][layer]
            if isinstance(state, dict):
                positive = state["positive"]
                row_negatives = list(state["negatives"])
            else:
                positive, negative = state
                row_negatives = [negative]
            # Each question contributes one pair; multiple foils are averaged
            # before estimation so they cannot multiply that question's weight.
            negative_mean = torch.stack([
                value.detach().float().reshape(-1) for value in row_negatives
            ]).mean(0)
            positives.append(positive)
            negatives.append(negative_mean)
            pairs.append((positive, negative_mean))
        return pairs, positives, negatives

    def _fit_prompt_data(self, layer: int) -> tuple[list[torch.Tensor], list[int]]:
        states: list[torch.Tensor] = []
        labels: list[int] = []
        for index, row in enumerate(self.parts["fit"]):
            _checkpoint, record = self._load_fit_checkpoint(index, row)
            if "prompt_states" not in record:
                raise RuntimeError("Missing pre-answer prompt states for correctness probe.")
            states.append(record["prompt_states"][layer])
            prediction = parse_number(record.get("baseline", ""))
            target = parse_number(row["answer"])
            labels.append(int(
                prediction is not None
                and target is not None
                and abs(prediction - target) <= 1e-8
            ))
        return states, labels

    def _load_error_training_data(self):
        if not self.error_records:
            path = self.out_dir / "error_records_fit.jsonl"
            if not path.exists():
                raise RuntimeError("Run analyze_fit_errors before DTVB construction.")
            self.error_records = read_jsonl(path)
        activation_records = {}
        for index, row in enumerate(self.parts["fit"]):
            _checkpoint, record = self._load_fit_checkpoint(index, row)
            if "states" not in record:
                raise RuntimeError("Run collect_activations before DTVB construction.")
            activation_records[str(row["id"])] = record
        return list(self.error_records), activation_records

    def build_error_basis(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Error-mode basis construction is restricted to fit.")
        error_records, activation_records = self._load_error_training_data()
        basis, metadata = build_error_basis_bank(
            error_records=error_records,
            activation_records=activation_records,
            layers=self.layers,
            estimator=self.basis_estimator,
            min_examples=self.min_atom_examples,
            include_global_fallback=True,
        )
        self.basis_bank = basis
        self.basis_metadata = metadata
        torch.save(basis, self.out_dir / "basis_bank.pt")
        write_json(self.out_dir / "basis_metadata.json", metadata)
        return {
            "source_split": "fit",
            "estimator": self.basis_estimator,
            "atoms": sorted(basis),
            "support": metadata["support"],
            "layers": self.layers,
            "artifact": str(self.out_dir / "basis_bank.pt"),
        }

    def analyze_basis(self) -> dict[str, Any]:
        if self.basis_bank is None:
            path = self.out_dir / "basis_bank.pt"
            if not path.exists():
                raise RuntimeError("Build the error-mode basis before diagnostics.")
            self.basis_bank = torch.load(path, map_location="cpu", weights_only=True)
        if self.basis_metadata is None:
            path = self.out_dir / "basis_metadata.json"
            if path.exists():
                self.basis_metadata = json.loads(path.read_text(encoding="utf-8"))
        support = (self.basis_metadata or {}).get("support", {})
        report = (
            diagnose_basis(self.basis_bank, support=support)
            if self.basis_bank else {
                "schema_version": 1, "passed": False, "layers": {},
                "reason": "no_error_mode_atom_met_minimum_fit_support",
            }
        )
        self.basis_diagnostics = report
        write_json(self.out_dir / "basis_diagnostics.json", report)
        return report

    def fit_task_weights(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Task-weight fitting is restricted to fit.")
        error_records, activation_records = self._load_error_training_data()
        if self.basis_bank is None:
            basis_path = self.out_dir / "basis_bank.pt"
            if not basis_path.exists():
                raise RuntimeError("Build the final Fit basis before learning weights.")
            self.basis_bank = torch.load(basis_path, map_location="cpu", weights_only=True)

        if not self.basis_bank:
            self.task_weights = {}
            self.weight_training_metadata = {
                "schema_version": 1, "source_split": "fit",
                "status": "no_supported_error_atoms",
                "reason": "No error-mode atom met the configured Fit support threshold.",
            }
            write_json(self.out_dir / "task_weights.json", {
                "weights_by_layer_and_regularization": {},
                "training": self.weight_training_metadata,
            })
            return {
                "source_split": "fit", "layers_trained": [],
                "no_supported_atoms": True,
                "artifact": str(self.out_dir / "task_weights.json"),
            }

        fit_rows = self.parts["fit"]
        n = len(fit_rows)
        groups = None
        if self.group_column:
            groups = [
                row.get(self.group_column) if row.get(self.group_column) is not None else row["id"]
                for row in fit_rows
            ]
        n_splits = min(self.weight_oof_folds, n)
        if groups is not None:
            n_splits = min(n_splits, len({str(value) for value in groups}))
        if n_splits < 2:
            raise ValueError("Fit split has fewer than two distinct groups for OOF weight learning.")
        fold_ids = make_oof_folds(
            n_samples=n,
            n_splits=n_splits,
            seed=self.seed,
            groups=groups,
        )
        baseline_margins: list[float | None] = [None] * n
        all_layer_weights: dict[int, dict[str, dict[str, float]]] = {}
        layer_metadata: dict[str, Any] = {}
        oof_rows: list[dict[str, Any]] = []
        final_basis: dict[str, dict[int, torch.Tensor]] = {}
        basis_stability_by_layer: dict[str, Any] = {}

        for layer in self.layers:
            fold_bases: dict[int, dict[str, torch.Tensor]] = {}
            fold_mode_sets = []
            for fold in sorted(set(fold_ids)):
                train_indices = [i for i in range(n) if fold_ids[i] != fold]
                train_errors = [error_records[i] for i in train_indices]
                train_activations = {
                    str(fit_rows[i]["id"]): activation_records[str(fit_rows[i]["id"])]
                    for i in train_indices
                }
                fold_basis, _fold_meta = build_error_basis_bank(
                    error_records=train_errors,
                    activation_records=train_activations,
                    layers=[layer],
                    estimator=self.basis_estimator,
                    min_examples=self.min_atom_examples,
                    include_global_fallback=True,
                )
                fold_bases[fold] = {
                    mode: values[layer] for mode, values in fold_basis.items()
                    if layer in values
                }
                fold_mode_sets.append(set(fold_bases[fold]))

            common_modes = set.intersection(*fold_mode_sets) if fold_mode_sets else set()
            full_layer_modes = {
                mode for mode, values in self.basis_bank.items() if layer in values
            }
            common_modes &= full_layer_modes
            if not common_modes:
                layer_metadata[str(layer)] = {
                    "status": "skipped_no_cross_fold_atoms",
                    "fold_atom_modes": {str(k): sorted(v) for k, v in fold_bases.items()},
                }
                continue

            basis_stability = diagnose_cross_fold_stability(
                {mode: self.basis_bank[mode][layer] for mode in sorted(common_modes)},
                fold_bases,
            )
            basis_stability_by_layer[str(layer)] = basis_stability
            baseline_values = [0.0] * n
            atom_values = {mode: [0.0] * n for mode in sorted(common_modes)}
            for fold in sorted(set(fold_ids)):
                heldout = [i for i in range(n) if fold_ids[i] == fold]
                for index in heldout:
                    row = fit_rows[index]
                    record = activation_records[str(row["id"])]
                    target = parse_number(row["answer"])
                    if target is None:
                        raise ValueError(f"Non-numeric target in Fit row {row['id']}.")
                    positive = format_number(target)
                    negative_answers = record.get("negative_answers") or build_error_mode_foils(
                        target, record.get("baseline"),
                        record.get("error_mode", "format_failure"),
                        strategy=self.negative_strategy, seed=self.seed + index,
                        max_negatives=1,
                    )
                    negative = str(negative_answers[0])
                    if baseline_margins[index] is None:
                        positive_base = self.runner.score_completion(row, positive)
                        negative_base = self.runner.score_completion(row, negative)
                        baseline_margins[index] = positive_base - negative_base
                    baseline_values[index] = float(baseline_margins[index])
                    for mode in sorted(common_modes):
                        direction = fold_bases[fold][mode]
                        positive_score = self.runner.score_completion(
                            row, positive, layer=layer, direction=direction,
                            strength=self.weight_reference_strength,
                        )
                        negative_score = self.runner.score_completion(
                            row, negative, layer=layer, direction=direction,
                            strength=self.weight_reference_strength,
                        )
                        atom_values[mode][index] = positive_score - negative_score

            matrix_record = build_oof_margin_matrix(
                sample_ids=[str(row["id"]) for row in fit_rows],
                fold_ids=fold_ids,
                baseline_margins=[float(value) for value in baseline_values],
                atom_margins=atom_values,
            )
            matrix = matrix_record["margin_improvements"]
            correct_mask = [
                error_records[i]["error_mode"] == "correct" for i in range(n)
            ]
            layer_weights: dict[str, dict[str, float]] = {}
            layer_results = {}
            mean_improvement = {
                mode: float(matrix[:, column].mean())
                for column, mode in enumerate(matrix_record["atom_names"])
            }
            for regularization in self.weight_lambda_grid:
                result = learn_simplex_weights(
                    matrix,
                    correct_mask=correct_mask,
                    fold_ids=fold_ids,
                    regularization=regularization,
                )
                lambda_key = f"{regularization:g}"
                layer_weights[lambda_key] = {
                    mode: float(result["weights"][column])
                    for column, mode in enumerate(matrix_record["atom_names"])
                }
                layer_results[lambda_key] = result
            all_layer_weights[layer] = layer_weights
            layer_metadata[str(layer)] = {
                "status": "trained",
                "atom_names": matrix_record["atom_names"],
                "mean_oof_margin_improvement": mean_improvement,
                "basis_stability": basis_stability,
                "oof_results_by_regularization": layer_results,
                "oof_fold_sizes": {
                    str(fold): fold_ids.count(fold) for fold in sorted(set(fold_ids))
                },
            }
            for mode in sorted(common_modes):
                final_basis.setdefault(mode, {})[layer] = self.basis_bank[mode][layer]
            for index, row in enumerate(fit_rows):
                oof_rows.append({
                    "id": str(row["id"]),
                    "layer": int(layer),
                    "fold": int(fold_ids[index]),
                    "baseline_margin": float(baseline_values[index]),
                    "error_mode": error_records[index]["error_mode"],
                    "margin_improvements": {
                        mode: float(matrix[index, column])
                        for column, mode in enumerate(matrix_record["atom_names"])
                    },
                })

        if not all_layer_weights or not final_basis:
            self.basis_bank = {}
            self.task_weights = {}
            self.weight_training_metadata = {
                "schema_version": 1, "source_split": "fit",
                "status": "no_stable_oof_atoms",
                "reason": "No atom was supported in every group-safe OOF training fold.",
                "fold_count": len(set(fold_ids)),
            }
            torch.save(self.basis_bank, self.out_dir / "basis_bank.pt")
            write_json(self.out_dir / "task_weights.json", {
                "weights_by_layer_and_regularization": {},
                "training": self.weight_training_metadata,
            })
            return {
                "source_split": "fit", "layers_trained": [],
                "no_stable_oof_atoms": True,
                "artifact": str(self.out_dir / "task_weights.json"),
            }
        self.basis_bank = final_basis
        self.task_weights = all_layer_weights
        self.weight_training_metadata = {
            "schema_version": 1,
            "source_split": "fit",
            "method": "cross_fitted_teacher_forced_margin_simplex",
            "fold_ids": fold_ids,
            "fold_count": len(set(fold_ids)),
            "reference_strength": self.weight_reference_strength,
            "regularization_grid": self.weight_lambda_grid,
            "correct_case_guard": "penalize negative OOF margin improvement on baseline-correct Fit rows",
            "basis_stability_by_layer": basis_stability_by_layer,
            "layers": layer_metadata,
        }
        torch.save(self.basis_bank, self.out_dir / "basis_bank.pt")
        write_json(self.out_dir / "task_weights.json", {
            "weights_by_layer_and_regularization": {
                str(layer): values for layer, values in self.task_weights.items()
            },
            "training": self.weight_training_metadata,
        })
        write_json(self.out_dir / "basis_stability.json", basis_stability_by_layer)
        if self.basis_diagnostics is not None:
            self.basis_diagnostics["cross_fold_stability"] = basis_stability_by_layer
            write_json(self.out_dir / "basis_diagnostics.json", self.basis_diagnostics)
        write_jsonl(self.out_dir / "weight_oof_scores.jsonl", oof_rows)
        return {
            "source_split": "fit",
            "layers_trained": sorted(self.task_weights),
            "regularization_grid": self.weight_lambda_grid,
            "weight_training": {
                str(layer): values for layer, values in self.task_weights.items()
            },
            "oof_examples": n,
            "artifact": str(self.out_dir / "task_weights.json"),
        }

    def compose_task_vectors(self) -> dict[str, Any]:
        if not self.task_weights:
            path = self.out_dir / "task_weights.json"
            if not path.exists():
                raise RuntimeError("Fit task weights before composing task vectors.")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.task_weights = {
                int(layer): values
                for layer, values in payload["weights_by_layer_and_regularization"].items()
            }
        if self.basis_bank is None:
            self.basis_bank = torch.load(
                self.out_dir / "basis_bank.pt", map_location="cpu", weights_only=True
            )
        candidate_bank: dict[str, dict[int, torch.Tensor]] = {}
        composition: dict[str, Any] = {}
        if not self.task_weights or not self.basis_bank:
            self.vector_bank = {}
            self.directions = {}
            self.composition_metadata = {
                "architecture": "error_mode_basis_with_data_learned_simplex_weights",
                "status": "disabled_no_supported_oof_basis",
                "reason": self.weight_training_metadata.get("reason", "No stable Fit-only basis and weights."),
            }
            self.vector_diagnostics = {}
            torch.save(self.vector_bank, self.out_dir / "vector_bank.pt")
            torch.save(self.vector_bank, self.out_dir / "task_vectors.pt")
            write_json(self.out_dir / "vector_bank_metadata.json", {
                "layers": self.layers, "methods": [],
                "composition": self.composition_metadata,
            })
            write_json(self.out_dir / "vector_diagnostics.json", {})
            self._refresh_fingerprints()
            return {
                "architecture": "dtvb", "candidate_policies": [],
                "layers": [], "composition": self.composition_metadata,
                "artifact": str(self.out_dir / "task_vectors.pt"),
            }
        for layer, lambda_weights in self.task_weights.items():
            modes = sorted(
                mode for mode, values in self.basis_bank.items() if layer in values
            )
            if not modes:
                continue
            atoms = [normalize_atom(self.basis_bank[mode][layer]) for mode in modes]
            candidate_bank.setdefault("dtvb_uniform", {})[layer] = compose_vector_tensors(
                atoms, [1.0] * len(atoms)
            )
            mean_gain = (
                self.weight_training_metadata.get("layers", {})
                .get(str(layer), {}).get("mean_oof_margin_improvement", {})
            )
            best_single = max(modes, key=lambda mode: float(mean_gain.get(mode, 0.0)))
            candidate_bank.setdefault("dtvb_best_single", {})[layer] = normalize_atom(
                self.basis_bank[best_single][layer]
            )
            composition[str(layer)] = {
                "atom_modes": modes,
                "best_single_atom": best_single,
            }
            for lambda_key, weight_map in lambda_weights.items():
                name = "dtvb_learned_lambda_" + lambda_key.replace(".", "p")
                weights = [float(weight_map[mode]) for mode in modes]
                candidate_bank.setdefault(name, {})[layer] = compose_vector_tensors(
                    atoms, weights
                )
                composition[str(layer)][name] = {
                    "weights": {mode: float(weight_map[mode]) for mode in modes}
                }

        if not candidate_bank:
            raise RuntimeError("No layer has both a learned weight policy and a valid basis.")
        self.vector_bank = candidate_bank
        self.directions = candidate_bank.get(
            "dtvb_learned_lambda_" + f"{self.weight_lambda_grid[0]:g}".replace(".", "p"),
            candidate_bank.get("dtvb_uniform"),
        )
        self.composition_metadata = {
            "architecture": "error_mode_basis_with_data_learned_simplex_weights",
            "layers": composition,
            "regularization_grid": self.weight_lambda_grid,
            "normalization": "unit_l2_per_atom; no post-composition norm preservation",
        }
        self.vector_diagnostics = {}
        for method, layer_vectors in candidate_bank.items():
            for layer, vector in layer_vectors.items():
                structural = validate_vector(vector)
                self.vector_diagnostics.setdefault(method, {})[str(layer)] = {
                    "finite": structural["finite"],
                    "norm": structural["norm"],
                    "eligible": bool(structural["passed"]),
                    "structural_validation": structural,
                    "basis_diagnostics_passed": bool(
                        self.basis_diagnostics.get("passed", True)
                        if self.basis_diagnostics else True
                    ),
                }
        torch.save(candidate_bank, self.out_dir / "vector_bank.pt")
        torch.save(candidate_bank, self.out_dir / "task_vectors.pt")
        write_json(self.out_dir / "vector_bank_metadata.json", {
            "layers": self.layers,
            "methods": list(candidate_bank),
            "composition": self.composition_metadata,
        })
        write_json(self.out_dir / "vector_diagnostics.json", self.vector_diagnostics)
        self._refresh_fingerprints()
        return {
            "architecture": "dtvb",
            "candidate_policies": list(candidate_bank),
            "layers": sorted({layer for values in candidate_bank.values() for layer in values}),
            "composition": self.composition_metadata,
            "artifact": str(self.out_dir / "task_vectors.pt"),
        }

    def build_steering_vectors(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Steering-vector construction is restricted to the fit split.")
        if not self.layers:
            raise RuntimeError("Configure a non-empty search space before building vectors.")
        pair_records = []
        for index, row in enumerate(self.parts["fit"]):
            _checkpoint, record = self._load_fit_checkpoint(index, row)
            if "states" not in record:
                raise RuntimeError("Missing fit activations; run collect_activations first.")
            pair_records.append(record)
        self.vector_bank = {}
        self.prompt_probe_bank = {}
        for method in self.vector_methods:
            self.vector_bank[method] = {}
            for layer in self.layers:
                pairs, positives, negatives = self._fit_pair_data(layer)
                if method == "prompt_correctness_probe":
                    states, labels = self._fit_prompt_data(layer)
                    probe = fit_correctness_probe(states, labels)
                    if probe is None:
                        raise ValueError(
                            f"Cannot train correctness probe at layer {layer}: "
                            "need at least 2 baseline-correct and 2 baseline-incorrect fit questions."
                        )
                    loo = leave_one_out_scores(states, labels)
                    if loo is None:
                        raise ValueError("Leave-one-out correctness threshold unavailable.")
                    probe["gate_threshold"] = torch.tensor(quantile_threshold(loo, 0.75))
                    self.prompt_probe_bank[layer] = probe
                    direction = probe["direction"]
                else:
                    direction = build_direction(
                        method, pairs,
                        positive_activations=positives,
                        negative_activations=negatives,
                    )
                if self.target_vector_norm is not None:
                    norm = torch.linalg.vector_norm(direction.float())
                    if float(norm) <= 1e-12:
                        raise ValueError("Cannot rescale a near-zero steering direction.")
                    direction = direction.float() * (self.target_vector_norm / norm)
                self.vector_bank[method][layer] = direction
        if self.prompt_probe_bank:
            torch.save(self.prompt_probe_bank, self.out_dir / "prompt_probe_bank.pt")
        baseline_method = "mean_contrastive" if "mean_contrastive" in self.vector_bank else self.vector_methods[0]
        self.directions = self.vector_bank[baseline_method]
        torch.save(self.vector_bank, self.out_dir / "vector_bank.pt")
        self.composition_metadata = None
        write_json(self.out_dir / "vector_bank_metadata.json", {
            "layers": self.layers,
            "methods": list(self.vector_bank),
            "composition": None,
        })
        self._refresh_fingerprints()
        torch.save(self.directions, self.out_dir / "directions.pt")
        baseline_rows = [
            {**row, "prediction": record["baseline"]}
            for row, record in zip(self.parts["fit"], pair_records)
        ]
        fit_metrics = score_predictions(baseline_rows, "prediction")
        write_jsonl(self.out_dir / "fit_baseline.jsonl", baseline_rows)
        write_json(self.out_dir / "fit_diagnostics.json", fit_metrics)
        return {
            "fit_examples": len(pair_records),
            "layers": self.layers,
            "methods": list(self.vector_bank),
            "direction_dimensions": {
                method: {str(layer): int(vector.numel()) for layer, vector in vectors.items()}
                for method, vectors in self.vector_bank.items()
            },
            "fit_baseline_metrics": fit_metrics,
            "artifact": str(self.out_dir / "vector_bank.pt"),
        }

    def construct_vectors(self, source_split: str = "fit") -> dict[str, Any]:
        """Compatibility wrapper for the original all-in-one vector construction action."""
        self.run_fit_baseline(source_split=source_split)
        self.collect_activations(source_split=source_split)
        return self.build_steering_vectors(source_split=source_split)

    def analyze_vectors(self) -> dict[str, Any]:
        if self.vector_bank is None:
            bank_path = self.out_dir / "vector_bank.pt"
            if bank_path.exists():
                self.vector_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
            else:
                self.vector_bank = {
                    "mean_contrastive": torch.load(
                        self.out_dir / "directions.pt", map_location="cpu", weights_only=True
                    )
                }
        metadata_path = self.out_dir / "vector_bank_metadata.json"
        if metadata_path.exists():
            self.composition_metadata = json.loads(metadata_path.read_text(encoding="utf-8")).get("composition")
        self._refresh_fingerprints()
        comparisons = {}
        norms = {}
        self.vector_diagnostics = {}
        for layer in self.layers:
            norms[str(layer)] = {
                method: float(torch.linalg.vector_norm(vectors[layer].float()))
                for method, vectors in self.vector_bank.items()
            }
            pairs, _positives, _negatives = self._fit_pair_data(layer)
            for method, vectors in self.vector_bank.items():
                structural = validate_vector(vectors[layer], expected_dim=pairs[0][0].numel())
                if method == "prompt_correctness_probe":
                    states, labels = self._fit_prompt_data(layer)
                    positives = torch.stack([x.float() for x, correct in zip(states, labels) if correct])
                    negatives = torch.stack([x.float() for x, correct in zip(states, labels) if not correct])
                    gap = float(torch.dot(
                        positives.mean(0) - negatives.mean(0), vectors[layer].float()
                    ))
                    loo = leave_one_out_scores(states, labels)
                    diagnostic = {
                        "finite": structural["finite"],
                        "norm": structural["norm"],
                        "projection_gap": gap,
                        "fit_correct_count": sum(labels),
                        "fit_incorrect_count": len(labels) - sum(labels),
                        "leave_one_out_correctness_auc": (
                            binary_auc(labels, loo) if loo is not None else None
                        ),
                        "method": "correctness_conditioned_prompt",
                        "eligible": gap > 0 and bool(structural["passed"]),
                    }
                else:
                    diagnostic = diagnose_vector(vectors[layer], pairs, seed=self.seed + layer)
                diagnostic["structural_validation"] = structural
                diagnostic["eligible"] = bool(diagnostic.get("eligible") and structural["passed"])
                self.vector_diagnostics.setdefault(method, {})[str(layer)] = diagnostic
            if "mean_contrastive" in self.vector_bank and "normalized_contrastive" in self.vector_bank:
                comparisons[str(layer)] = cosine_similarity(
                    self.vector_bank["mean_contrastive"][layer],
                    self.vector_bank["normalized_contrastive"][layer],
                )
        write_json(self.out_dir / "vector_diagnostics.json", self.vector_diagnostics)
        composition_candidate_count = (
            (len(self.vector_bank) + 1) * len(self.layers) * len(self.strengths)
        )
        suggest = (
            bool(comparisons)
            and "weighted_sum" not in self.vector_bank
            and composition_candidate_count <= self.max_candidates
            and any(abs(value) < 0.995 for value in comparisons.values())
        )
        result = {
            "methods": list(self.vector_bank),
            "layer_norms": norms,
            "vector_diagnostics": self.vector_diagnostics,
            "same_layer_cosine_similarity": comparisons,
            "suggest_composition": suggest,
            "composition_rule": "Only combine vectors from the same layer and compatible dimensions.",
        }
        write_json(self.out_dir / "vector_analysis.json", result)
        return result

    def compose_vectors(
        self, method: str = "weighted_sum", weights: list[float] | None = None
    ) -> dict[str, Any]:
        if method != "weighted_sum":
            raise ValueError("Only weighted_sum composition is implemented in this version.")
        if self.vector_bank is None:
            self.vector_bank = torch.load(
                self.out_dir / "vector_bank.pt", map_location="cpu", weights_only=True
            )
        source_methods = ["mean_contrastive", "normalized_contrastive"]
        if any(name not in self.vector_bank for name in source_methods):
            raise ValueError("weighted_sum requires mean_contrastive and normalized_contrastive vectors.")
        if "weighted_sum" in self.vector_bank:
            return {
                "method": method,
                "already_composed": True,
                "artifact": str(self.out_dir / "vector_bank.pt"),
            }
        projected_candidates = (
            (len(self.vector_bank) + 1) * len(self.layers) * len(self.strengths)
        )
        if projected_candidates > self.max_candidates:
            raise ValueError(
                f"Composition would create {projected_candidates} candidates, "
                f"exceeding --max-candidates={self.max_candidates}."
            )
        weights = weights or [0.5, 0.5]
        if (
            len(weights) != 2
            or any(not math.isfinite(float(value)) or float(value) < 0 for value in weights)
            or sum(float(value) for value in weights) <= 0
        ):
            raise ValueError("weights must contain two finite non-negative values with a positive sum.")
        composed = {}
        for layer in self.layers:
            base = self.vector_bank["mean_contrastive"][layer]
            other = self.vector_bank["normalized_contrastive"][layer]
            composed[layer] = compose_vector_tensors(
                [base, other], [float(value) for value in weights], preserve_norm=base
            )
        self.vector_bank["weighted_sum"] = composed
        self.composition_metadata = {
            "method": method,
            "source_methods": source_methods,
            "weights": [float(value) for value in weights],
        }
        torch.save(self.vector_bank, self.out_dir / "vector_bank.pt")
        write_json(self.out_dir / "vector_bank_metadata.json", {
            "layers": self.layers,
            "methods": list(self.vector_bank),
            "composition": self.composition_metadata,
        })
        self._refresh_fingerprints()
        return {
            "method": method,
            "source_methods": source_methods,
            "weights": [float(value) for value in weights],
            "layers": self.layers,
            "same_layer_only": True,
            "artifact": str(self.out_dir / "vector_bank.pt"),
        }

    def validate_injection(self, source_split: str = "selection") -> dict[str, Any]:
        if source_split != "selection":
            raise ValueError("Injection preflight is restricted to the selection split.")
        if self.vector_bank is None:
            self.vector_bank = torch.load(
                self.out_dir / "vector_bank.pt", map_location="cpu", weights_only=True
            )
        if not self.vector_diagnostics:
            diagnostics_path = self.out_dir / "vector_diagnostics.json"
            if diagnostics_path.exists():
                self.vector_diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        for method, layer_vectors in self.vector_bank.items():
            for layer, vector in layer_vectors.items():
                if str(layer) not in self.vector_diagnostics.get(method, {}):
                    pairs, _positives, _negatives = self._fit_pair_data(int(layer))
                    if method == "prompt_correctness_probe":
                        raise RuntimeError("Correctness probe diagnostics must be computed by analyze_vectors.")
                    diagnostic = diagnose_vector(vector, pairs, seed=self.seed + int(layer))
                    structural = validate_vector(vector, expected_dim=pairs[0][0].numel())
                    diagnostic["structural_validation"] = structural
                    diagnostic["eligible"] = bool(diagnostic.get("eligible") and structural["passed"])
                    self.vector_diagnostics.setdefault(method, {})[str(layer)] = diagnostic
        reference_strengths = [value for value in self.strengths if value > 0]
        if not reference_strengths:
            raise ValueError("Injection preflight requires at least one positive steering strength.")
        report = validate_injection_candidates(
            runner=self.runner,
            rows=self.parts["selection"],
            vector_bank=self.vector_bank,
            vector_diagnostics=self.vector_diagnostics,
            negative_strategy=self.negative_strategy,
            seed=self.seed,
            strength=min(reference_strengths),
            sample_limit=self.injection_samples,
        )
        screened = list(report.get("passed_candidates", []))
        report["screen_passed_candidates"] = screened
        report["passed_candidates"] = select_preflight_eligible_candidates(
            report, self.vector_diagnostics, self.preflight_policy
        )
        report["preflight_policy"] = self.preflight_policy
        report["diagnostic_only_candidates"] = [
            item for item in report["passed_candidates"] if item not in screened
        ]
        self.injection_report = report
        write_json(self.out_dir / "injection_validation.json", report)
        write_json(self.out_dir / "vector_diagnostics.json", self.vector_diagnostics)
        return {
            "hook_contract_passed": report["hook_contract"]["passed"],
            "reference_strength": report["reference_strength"],
            "sample_count": report["sample_count"],
            "candidate_count": report["candidate_count"],
            "passed_candidates": report["passed_candidates"],
            "artifact": str(self.out_dir / "injection_validation.json"),
        }

    def select_parameters(self, source_split: str = "selection") -> dict[str, Any]:
        if source_split != "selection":
            raise ValueError("Parameter search is restricted to the selection split.")
        if self.vector_bank is None:
            bank_path = self.out_dir / "vector_bank.pt"
            if bank_path.exists():
                self.vector_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
            else:
                self.vector_bank = {
                    "mean_contrastive": torch.load(
                        self.out_dir / "directions.pt", map_location="cpu", weights_only=True
                    )
                }
        path = self.out_dir / "selection_predictions.jsonl"
        cached = read_jsonl_by_id(path)
        if self.injection_report is None:
            report_path = self.out_dir / "injection_validation.json"
            if report_path.exists():
                self.injection_report = json.loads(report_path.read_text(encoding="utf-8"))
        if self.injection_report is None:
            raise RuntimeError("Run validate_injection before parameter selection.")
        eligible_pairs = {
            (item["method"], int(item["layer"]))
            for item in self.injection_report.get("passed_candidates", [])
        }
        candidate_specs = [
            (method, layer, strength)
            for method in self.vector_bank
            for layer in self.layers
            if (method, layer) in eligible_pairs
            for strength in self.strengths
        ]
        if len(candidate_specs) > self.max_candidates:
            raise ValueError(
                f"Candidate grid has {len(candidate_specs)} combinations, exceeding "
                f"--max-candidates={self.max_candidates}. Reduce methods/layers/strengths."
            )
        candidate_fields = {
            (method, layer, strength): (
                f"{method}__layer_{layer}__strength_{strength:g}"
            )
            for method, layer, strength in candidate_specs
        }
        for row in self.parts["selection"]:
            row_id = str(row["id"])
            existing = cached.get(row_id)
            required = ["baseline", *candidate_fields.values()]
            if (
                existing
                and existing.get("selection_fingerprint") == self.selection_fingerprint
                and all(field in existing for field in required)
            ):
                continue
            record = {
                **row,
                "selection_fingerprint": self.selection_fingerprint,
                "baseline": self._predict(row),
            }
            for (method, layer, strength), field_name in candidate_fields.items():
                record[field_name] = self._predict(
                    row, layer, self.vector_bank[method][layer], strength,
                    method=method,
                )
            cached[row_id] = record
            append_jsonl(path, record)

        selection_rows = [cached[str(row["id"])] for row in self.parts["selection"]]
        baseline_metrics = score_predictions(selection_rows, "baseline")
        candidates = []
        for (method, layer, strength), field_name in candidate_fields.items():
            candidates.append({
                "method": method,
                "layer": layer,
                "strength": strength,
                "field": field_name,
                **score_predictions(selection_rows, field_name),
            })
        best = max(
            candidates,
            key=lambda item: (
                item["mra"], item["exact_match"], -item["strength"],
                -item["layer"], item["method"],
            ),
        ) if candidates else None
        enabled = bool(best is not None and best["mra"] > baseline_metrics["mra"] + 1e-12)
        self.policy = {
            "enabled": enabled,
            "selection_size": len(selection_rows),
            "selection_baseline": baseline_metrics,
            "candidates": candidates,
            "best_candidate": best,
            "selected_method": best["method"] if enabled else None,
            "selected_layer": best["layer"] if enabled else None,
            "selected_strength": best["strength"] if enabled else 0.0,
            "prompt_gate": bool(self.prompt_gate and best is not None and best.get("method") == "prompt_correctness_probe"),
            "target_vector_norm": self.target_vector_norm,
            "architecture": self.architecture,
            "basis_estimator": self.basis_estimator if self.architecture == "dtvb" else None,
            "task_weights": self.task_weights if self.architecture == "dtvb" else None,
            "injection_validation_passed": len(eligible_pairs),
            "preflight_policy": self.preflight_policy,
            "gate": "candidate passes structural checks and configured injection screening, then must strictly improve selection MRA",
            "selection_ids": [str(row["id"]) for row in self.parts["selection"]],
            "final_validation_used_for_selection": False,
            "frozen": False,
        }
        write_json(self.out_dir / "policy.json", self.policy)
        return {
            "selection_examples": len(selection_rows),
            "candidate_count": len(candidates),
            "baseline_mra": baseline_metrics["mra"],
            "best_candidate": best,
            "injection_eligible_pairs": len(eligible_pairs),
            "policy_enabled": enabled,
            "artifact": str(self.out_dir / "policy.json"),
        }

    def freeze_policy(self) -> dict[str, Any]:
        policy_path = self.out_dir / "policy.json"
        if not policy_path.exists():
            raise RuntimeError("Cannot freeze policy before parameter selection.")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        policy["frozen"] = True
        policy["selection_fingerprint"] = self.selection_fingerprint
        if self.architecture == "dtvb":
            basis_path = self.out_dir / "basis_bank.pt"
            weights_path = self.out_dir / "task_weights.json"
            if basis_path.exists():
                policy["basis_sha256"] = hashlib.sha256(basis_path.read_bytes()).hexdigest()
            if weights_path.exists():
                policy["task_weights_sha256"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
            vector_path = self.out_dir / "vector_bank.pt"
            if vector_path.exists():
                policy["vector_bank_sha256"] = hashlib.sha256(vector_path.read_bytes()).hexdigest()
        policy["final_validation_used_for_selection"] = False
        write_json(self.out_dir / "frozen_policy.json", policy)
        self.policy = policy
        return {
            "frozen": True,
            "enabled": bool(policy["enabled"]),
            "selected_method": policy.get("selected_method"),
            "selected_layer": policy.get("selected_layer"),
            "selected_strength": policy.get("selected_strength"),
            "artifact": str(self.out_dir / "frozen_policy.json"),
        }

    def final_validation(self) -> dict[str, Any]:
        frozen_path = self.out_dir / "frozen_policy.json"
        if not frozen_path.exists():
            raise RuntimeError("Final validation requires frozen_policy.json.")
        self.policy = json.loads(frozen_path.read_text(encoding="utf-8"))
        if not self.policy.get("frozen"):
            raise RuntimeError("Policy is not marked frozen.")
        if self.vector_bank is None:
            bank_path = self.out_dir / "vector_bank.pt"
            if bank_path.exists():
                self.vector_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
            else:
                self.vector_bank = {
                    "mean_contrastive": torch.load(
                        self.out_dir / "directions.pt", map_location="cpu", weights_only=True
                    )
                }
        validation_fingerprint = hashlib.sha256(
            json.dumps({
                "selection_fingerprint": self.selection_fingerprint,
                "frozen_policy": self.policy,
            }, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        enabled = bool(self.policy["enabled"])
        layer = self.policy.get("selected_layer")
        method = self.policy.get("selected_method") or "mean_contrastive"
        strength = float(self.policy.get("selected_strength", 0.0))
        direction = self.vector_bank[method][int(layer)] if enabled else None
        path = self.out_dir / "final_validation_predictions.jsonl"
        cached = read_jsonl_by_id(path)
        for row in self.parts["validation"]:
            row_id = str(row["id"])
            existing = cached.get(row_id)
            if (
                existing
                and existing.get("validation_fingerprint") == validation_fingerprint
                and "baseline" in existing
                and "agent" in existing
            ):
                continue
            baseline = self._predict(row)
            agent_prediction = (
                self._predict(row, int(layer), direction, strength, method=method)
                if enabled else baseline
            )
            cached[row_id] = {
                **row,
                "validation_fingerprint": validation_fingerprint,
                "baseline": baseline,
                "agent": agent_prediction,
            }
            append_jsonl(path, cached[row_id])

        validation_rows = [cached[str(row["id"])] for row in self.parts["validation"]]
        baseline_metrics = score_predictions(validation_rows, "baseline")
        agent_metrics = score_predictions(validation_rows, "agent")
        self.final_report = {
            "protocol": {"fit": 50, "selection": 50, "final_validation": 100},
            "validation_size": len(validation_rows),
            "baseline": baseline_metrics,
            "agent": agent_metrics,
            "delta_exact_match": agent_metrics["exact_match"] - baseline_metrics["exact_match"],
            "delta_mra": agent_metrics["mra"] - baseline_metrics["mra"],
            "selected_policy": {
                "architecture": self.architecture,
                "enabled": enabled,
                "method": method if enabled else None,
                "layer": layer,
                "strength": strength,
            },
            "validation_used_for_adaptation": False,
            "interpretation": (
                "The 100-question set is a frozen final evaluation set. Its metrics do not "
                "change the selected layer, strength, or policy."
            ),
        }
        write_json(self.out_dir / "metrics.json", self.final_report)
        return self.final_report

    def export_adapted_model(self) -> dict[str, Any]:
        frozen_path = self.out_dir / "frozen_policy.json"
        if not frozen_path.exists():
            raise RuntimeError("Adapter export requires a frozen policy.")
        self.policy = json.loads(frozen_path.read_text(encoding="utf-8"))
        if self.architecture == "dtvb":
            basis_path = self.out_dir / "basis_bank.pt"
            if basis_path.exists() and self.basis_bank is None:
                self.basis_bank = torch.load(basis_path, map_location="cpu", weights_only=True)
            metadata_path = self.out_dir / "basis_metadata.json"
            if metadata_path.exists() and self.basis_metadata is None:
                self.basis_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            diagnostics_path = self.out_dir / "basis_diagnostics.json"
            if diagnostics_path.exists() and self.basis_diagnostics is None:
                self.basis_diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            weights_path = self.out_dir / "task_weights.json"
            if weights_path.exists() and not self.task_weights:
                payload = json.loads(weights_path.read_text(encoding="utf-8"))
                self.task_weights = {
                    int(layer): values
                    for layer, values in payload.get("weights_by_layer_and_regularization", {}).items()
                }
                self.weight_training_metadata = payload.get("training", {})
        if self.vector_bank is None:
            self.vector_bank = torch.load(
                self.out_dir / "vector_bank.pt", map_location="cpu", weights_only=True
            )
        best = self.policy.get("best_candidate") or {}
        enabled = bool(self.policy["enabled"])
        layer = int(best["layer"]) if best.get("layer") is not None else None
        method = best.get("method", "mean_contrastive")
        strength = float(best.get("strength", 0.0))
        selected_direction = self.vector_bank[method][layer] if enabled and layer is not None else None
        package = {
            "method": "runtime_steering_adapter",
            "model": getattr(self.runner, "model_name", None),
            "policy_enabled": enabled,
            "selected_method": method if enabled else None,
            "selected_layer": layer if enabled else None,
            "selected_strength": strength if enabled else 0.0,
            "prompt_gate": bool(self.policy.get("prompt_gate")),
            "target_vector_norm": self.policy.get("target_vector_norm"),
            "selected_direction": selected_direction,
            "directions_by_method_and_layer": self.vector_bank,
            "basis_bank": self.basis_bank,
            "basis_metadata": self.basis_metadata,
            "basis_diagnostics": self.basis_diagnostics,
            "task_weights": self.task_weights,
            "weight_training_metadata": self.weight_training_metadata,
            "prompt_probe_bank": self.prompt_probe_bank,
            "policy": self.policy,
            "strategy_catalog": strategy_catalog(),
            "protocol": {"fit": 50, "selection": 50, "final_validation": 100},
            "selection_fingerprint": self.selection_fingerprint,
            "note": "Runtime steering adapter; base model weights are unchanged.",
        }
        artifact = self.out_dir / "adapted_model.pt"
        torch.save(package, artifact)
        return {
            "artifact": str(artifact),
            "base_model_weights_modified": False,
            "policy_enabled": enabled,
            "output_directory": str(self.out_dir),
        }


class ReActPlanner:
    """A deterministic, auditable planner; replaceable by an LLM planner later."""

    def decide(self, state: AgentState) -> tuple[str, str]:
        if state.task_profile is None:
            return "ANALYZE_TASK", "先检查任务分布和固定数据协议。"
        if state.vector_observation is None:
            return "CONSTRUCT_VECTORS", "只使用 50 道 fit 样本构造各层 steering direction。"
        if state.selection_observation is None:
            return "SELECT_PARAMETERS", "只使用独立的 50 道 selection 样本选择 layer/strength。"
        if state.validation_observation is None:
            return "FINAL_VALIDATION", "冻结策略，在未参与适配的 100 道题上做最终验证。"
        if state.export_observation is None:
            return "EXPORT_ADAPTED_MODEL", "导出 steering adapter、策略和完整实验轨迹。"
        return "STOP", "所有适配阶段均已完成。"


class ReActAdaptationAgent:
    def __init__(
        self,
        executor: AdaptationExecutor,
        out_dir: Path,
        max_steps: int = 6,
        planner: ReActPlanner | None = None,
    ) -> None:
        self.executor = executor
        self.out_dir = out_dir
        self.max_steps = max_steps
        self.planner = planner or ReActPlanner()
        self.state = AgentState()
        self.trajectory_path = out_dir / "react_trajectory.jsonl"

    def _execute(self, action: str) -> dict[str, Any] | None:
        tools = {
            "ANALYZE_TASK": self.executor.analyze_task,
            "CONSTRUCT_VECTORS": self.executor.construct_vectors,
            "SELECT_PARAMETERS": self.executor.select_parameters,
            "FINAL_VALIDATION": self.executor.final_validation,
            "EXPORT_ADAPTED_MODEL": self.executor.export_adapted_model,
        }
        if action == "STOP":
            return None
        if action not in tools:
            raise ValueError(f"Unknown ReAct action: {action}")
        return tools[action]()

    def _observe(self, action: str, observation: dict[str, Any] | None) -> None:
        if action == "ANALYZE_TASK":
            self.state.task_profile = observation
        elif action == "CONSTRUCT_VECTORS":
            self.state.vector_observation = observation
        elif action == "SELECT_PARAMETERS":
            self.state.selection_observation = observation
        elif action == "FINAL_VALIDATION":
            self.state.validation_observation = observation
        elif action == "EXPORT_ADAPTED_MODEL":
            self.state.export_observation = observation
            self.state.done = True

    def run(self) -> AgentState:
        while not self.state.done and self.state.step < self.max_steps:
            action, thought = self.planner.decide(self.state)
            if action == "STOP":
                self.state.done = True
                break
            observation = self._execute(action)
            self._observe(action, observation)
            event = {
                "step": self.state.step + 1,
                "thought": thought,
                "action": action,
                "observation": observation,
            }
            self.state.history.append(event)
            append_jsonl(self.trajectory_path, event)
            self.state.step += 1
        if not self.state.done:
            raise RuntimeError(
                f"ReAct agent reached max_steps={self.max_steps} before export completed."
            )
        return self.state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=Path("."))
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--question-type", default="object_counting",
                        help="Set to 'all' to keep every question type in the source JSONL.")
    parser.add_argument("--split-manifest", type=Path, default=None,
                        help="JSON with fit_ids[50], selection_ids[50], validation_ids[100].")
    parser.add_argument("--group-column", default=None,
                        help="Optional scene/group field; no group may cross partitions.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=None,
        help="Candidate decoder layers. Omit to let the expert choose representative middle layers.",
    )
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.4])
    parser.add_argument(
        "--vector-methods", nargs="+",
        choices=[
            "actadd_single_pair", "mean_contrastive", "mass_mean_shift",
            "normalized_contrastive", "robust_mean_contrastive",
            "probe_direction", "prompt_correctness_probe", "regularized_lda", "pca_direction",
        ],
        default=[
            "mean_contrastive", "mass_mean_shift", "probe_direction",
            "robust_mean_contrastive", "normalized_contrastive",
        ],
        help="Implemented vector estimators exposed to the adaptation expert.",
    )
    parser.add_argument(
        "--negative-strategy",
        choices=["model_hard", "near_miss", "plausible", "multi_negative"],
        default="multi_negative",
    )
    parser.add_argument(
        "--activation-pooling",
        choices=["answer_last_token", "answer_mean_pool"],
        default="answer_last_token",
    )
    parser.add_argument("--injection-validation-samples", type=int, default=4)
    parser.add_argument(
        "--preflight-policy", choices=["strict", "diagnostic"], default="strict",
        help="strict requires positive margin screen; diagnostic logs margin but allows structurally valid candidates into selection.",
    )
    parser.add_argument("--prompt-gate", action="store_true",
                        help="Use a fit-calibrated per-question correctness gate for prompt_correctness_probe.")
    parser.add_argument("--target-vector-norm", type=float, default=None,
                        help="Optionally rescale each candidate direction to this exact L2 norm.")
    parser.add_argument("--max-candidates", type=int, default=32)
    parser.add_argument("--architecture", choices=["dtvb", "legacy"], default="dtvb")
    parser.add_argument(
        "--basis-estimator",
        choices=["actadd_single_pair", "mean_contrastive", "mass_mean_shift", "normalized_contrastive", "robust_mean_contrastive", "probe_direction", "regularized_lda", "pca_direction"],
        default="robust_mean_contrastive",
    )
    parser.add_argument("--min-atom-examples", type=int, default=5)
    parser.add_argument("--weight-oof-folds", type=int, default=5)
    parser.add_argument("--weight-lambda-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    parser.add_argument("--weight-reference-strength", type=float, default=0.1)
    parser.add_argument("--planner-mode", choices=["auto", "llm", "deterministic"], default="auto")
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-base-url", default=None)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-agent-steps", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Validate and save the 200-question split without loading the model.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse checkpoints only when the saved protocol fingerprint matches.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--selection-only", action="store_true",
                       help="Stop after frozen selection policy; never access the 100 final-validation questions.")
    stage.add_argument("--finalize-only", action="store_true",
                       help="Evaluate the already-frozen policy on final validation, then export, without re-planning.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.layers is not None and (
        not args.layers or len(set(args.layers)) != len(args.layers) or any(x < 0 for x in args.layers)
    ):
        raise ValueError("--layers must contain unique non-negative layer indices.")
    if (
        not args.strengths
        or len(set(args.strengths)) != len(args.strengths)
        or any(not math.isfinite(x) or x < 0 for x in args.strengths)
    ):
        raise ValueError("--strengths must contain unique finite non-negative values.")
    if (
        args.num_frames < 1 or args.max_new_tokens < 1
        or args.max_candidates < 1 or args.injection_validation_samples < 1
    ):
        raise ValueError("Frame, token, candidate, and injection-validation counts must be positive.")
    if not args.vector_methods or len(set(args.vector_methods)) != len(args.vector_methods):
        raise ValueError("--vector-methods must contain unique strategy names.")
    if args.prompt_gate and "prompt_correctness_probe" not in args.vector_methods:
        raise ValueError("--prompt-gate requires --vector-methods prompt_correctness_probe.")
    if args.target_vector_norm is not None and (
        not math.isfinite(args.target_vector_norm) or args.target_vector_norm <= 0
    ):
        raise ValueError("--target-vector-norm must be finite and greater than zero.")
    if args.min_atom_examples < 2 or args.weight_oof_folds < 2:
        raise ValueError("--min-atom-examples and --weight-oof-folds must be at least two.")
    if (
        not args.weight_lambda_grid
        or len(set(args.weight_lambda_grid)) != len(args.weight_lambda_grid)
        or any(not math.isfinite(value) or value < 0 for value in args.weight_lambda_grid)
    ):
        raise ValueError("--weight-lambda-grid must contain unique finite non-negative values.")
    if not math.isfinite(args.weight_reference_strength) or args.weight_reference_strength <= 0:
        raise ValueError("--weight-reference-strength must be finite and positive.")
    if args.finalize_only and not args.resume:
        raise ValueError("--finalize-only requires --resume and a frozen policy.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    question_type = None if args.question_type.lower() == "all" else args.question_type
    rows = normalize_rows(read_jsonl(args.data_jsonl), question_type)
    parts, split_metadata = make_protocol_split(
        rows,
        seed=args.seed,
        group_column=args.group_column,
        split_manifest=args.split_manifest,
    )
    protocol = {
        "agent": "ReAct few-shot adaptation agent",
        "model": args.model,
        "data_jsonl": str(args.data_jsonl.resolve()),
        "video_root": str(args.video_root.resolve()),
        "question_type": question_type or "all",
        "seed": args.seed,
        "split": split_metadata,
        "layers": args.layers,
        "strengths": args.strengths,
        "vector_methods": args.vector_methods,
        "negative_strategy": args.negative_strategy,
        "activation_pooling": args.activation_pooling,
        "injection_validation_samples": args.injection_validation_samples,
        "preflight_policy": args.preflight_policy,
        "prompt_gate": args.prompt_gate,
        "target_vector_norm": args.target_vector_norm,
        "architecture": args.architecture,
        "basis_estimator": args.basis_estimator,
        "min_atom_examples": args.min_atom_examples,
        "weight_oof_folds": args.weight_oof_folds,
        "weight_lambda_grid": args.weight_lambda_grid,
        "weight_reference_strength": args.weight_reference_strength,
        "max_candidates": args.max_candidates,
        "planner_mode": args.planner_mode,
        "planner_backend": (
            "openai_compatible_llm"
            if args.planner_mode == "llm" or (
                args.planner_mode == "auto" and os.getenv("OPENAI_API_KEY")
            )
            else "deterministic"
        ),
        "planner_model": args.planner_model or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini",
        "planner_base_url": args.planner_base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        "num_frames": args.num_frames,
        "max_new_tokens": args.max_new_tokens,
        "adaptation_backend": "repository QwenVSI forward hooks + error-mode basis + cross-fitted simplex weights",
        "react_actions": (
            ["inspect_model", "analyze_task", "configure_search_space", "run_fit_baseline",
             "analyze_fit_errors", "collect_activations", "build_error_basis", "analyze_basis",
             "fit_task_weights", "compose_task_vectors", "validate_injection", "select_parameters",
             "freeze_policy", "final_validation", "export_adapter"]
            if args.architecture == "dtvb" else
            ["inspect_model", "analyze_task", "configure_search_space", "run_fit_baseline",
             "collect_activations", "build_steering_vectors", "analyze_vectors", "compose_vectors",
             "validate_injection", "select_parameters", "freeze_policy", "final_validation", "export_adapter"]
        ),
    }
    fingerprint = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    protocol["fingerprint"] = fingerprint

    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fingerprint:
            raise RuntimeError(
                "Output directory contains a different protocol. Use a new --out directory."
            )
        if not args.resume:
            raise RuntimeError(
                "Output directory already contains this run. Pass --resume to reuse checkpoints "
                "or choose a new --out directory."
            )
    else:
        write_json(protocol_path, protocol)
    write_json(args.out / "split.json", split_metadata)

    print("ReAct protocol counts:", split_metadata["counts"], flush=True)
    if args.prepare_only:
        print(f"Prepared split and protocol at {args.out}", flush=True)
        return

    planner = make_planner(args.planner_mode, model=args.planner_model, base_url=args.planner_base_url)
    print(f"Adaptation planner: {planner.name}", flush=True)
    runner = QwenVSI(args.model, args.video_root, args.num_frames, args.layers or [])
    runner.model_name = args.model
    executor = AdaptationExecutor(
        runner=runner,
        parts=parts,
        out_dir=args.out,
        layers=args.layers or [],
        strengths=args.strengths,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        fingerprint=fingerprint,
        vector_methods=args.vector_methods,
        max_candidates=args.max_candidates,
        negative_strategy=args.negative_strategy,
        activation_pooling=args.activation_pooling,
        injection_samples=args.injection_validation_samples,
        preflight_policy=args.preflight_policy,
        prompt_gate=args.prompt_gate,
        target_vector_norm=args.target_vector_norm,
        architecture=args.architecture,
        basis_estimator=args.basis_estimator,
        min_atom_examples=args.min_atom_examples,
        weight_oof_folds=args.weight_oof_folds,
        weight_lambda_grid=args.weight_lambda_grid,
        weight_reference_strength=args.weight_reference_strength,
        group_column=args.group_column,
    )
    if args.finalize_only:
        policy_path = args.out / "frozen_policy.json"
        if not policy_path.exists():
            raise RuntimeError("Cannot finalize: no frozen_policy.json in the selected trial directory.")
        if (args.out / "finalization_receipt.json").exists():
            raise RuntimeError("This frozen policy has already been finalized.")
        frozen = json.loads(policy_path.read_text(encoding="utf-8"))
        if not frozen.get("frozen"):
            raise RuntimeError("Refusing final evaluation of an unfrozen policy.")
        if args.architecture == "dtvb":
            for filename, hash_key in (
                ("basis_bank.pt", "basis_sha256"),
                ("task_weights.json", "task_weights_sha256"),
                ("vector_bank.pt", "vector_bank_sha256"),
            ):
                expected = frozen.get(hash_key)
                artifact_path = args.out / filename
                if expected and (
                    not artifact_path.exists()
                    or hashlib.sha256(artifact_path.read_bytes()).hexdigest() != expected
                ):
                    raise RuntimeError(f"Frozen DTVB artifact integrity check failed: {filename}")
        executor.selection_fingerprint = frozen["selection_fingerprint"]
        # If the process crashed after metrics.json but before export, resume
        # the export without rerunning/retuning final validation.
        if (args.out / "metrics.json").exists():
            report = json.loads((args.out / "metrics.json").read_text(encoding="utf-8"))
        else:
            report = executor.final_validation()
        exported = executor.export_adapted_model()
        write_json(args.out / "finalization_receipt.json", {
            "frozen_policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            "final_metrics": report, "adapter": exported,
        })
        print(json.dumps({
            "finalization_completed": True, "metrics": report, "adapter": exported,
        }, ensure_ascii=False, indent=2), flush=True)
        return
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="inspect_model",
        description="Read model configuration, decoder depth, hidden size, and supported hook targets.",
        handler=executor.inspect_model,
        enabled_when=lambda state: state.model_profile is None,
    ))
    registry.register(ToolSpec(
        name="analyze_task",
        description="Summarize task distribution and fit-set target statistics.",
        handler=executor.analyze_task,
        enabled_when=lambda state: state.task_profile is None,
    ))
    registry.register(ToolSpec(
        name="configure_search_space",
        description="Choose inspected layers, strengths, and the DTVB error-basis estimator and support settings.",
        handler=executor.configure_search_space,
        optional_args=("layers", "strengths", "vector_methods", "negative_strategy", "activation_pooling",
                       "basis_estimator", "min_atom_examples", "weight_oof_folds", "weight_lambda_grid"),
        enabled_when=lambda state: (
            state.model_profile is not None and state.task_profile is not None
            and state.search_space_observation is None
        ),
    ))
    registry.register(ToolSpec(
        name="run_fit_baseline",
        description="Run baseline inference and checkpoint predictions on Fit examples only.",
        handler=executor.run_fit_baseline,
        optional_args=("source_split",),
        enabled_when=lambda state: state.search_space_observation is not None and state.baseline_observation is None,
    ))
    if args.architecture == "dtvb":
        registry.register(ToolSpec(
            name="analyze_fit_errors",
            description="Classify Fit baseline outputs into under-prediction, over-prediction, format failure, and correct controls.",
            handler=executor.analyze_fit_errors,
            optional_args=("source_split",),
            enabled_when=lambda state: state.baseline_observation is not None and state.error_observation is None,
        ))
        registry.register(ToolSpec(
            name="collect_activations",
            description="Collect Fit-only answer activations with one cached record per question and error-mode label.",
            handler=executor.collect_activations,
            optional_args=("source_split",),
            enabled_when=lambda state: state.error_observation is not None and state.activation_observation is None,
        ))
        registry.register(ToolSpec(
            name="build_error_basis",
            description="Build one task-local steering atom per sufficiently supported error mode from Fit activations.",
            handler=executor.build_error_basis,
            optional_args=("source_split",),
            enabled_when=lambda state: state.activation_observation is not None and state.basis_observation is None,
        ))
        registry.register(ToolSpec(
            name="analyze_basis",
            description="Measure within-layer atom redundancy, effective rank, condition number, support, and dimensions.",
            handler=executor.analyze_basis,
            enabled_when=lambda state: state.basis_observation is not None and state.basis_analysis is None,
        ))
        registry.register(ToolSpec(
            name="fit_task_weights",
            description="Build out-of-fold teacher-forced margin improvements on Fit folds and learn non-negative simplex weights.",
            handler=executor.fit_task_weights,
            optional_args=("source_split",),
            enabled_when=lambda state: state.basis_analysis is not None and state.weight_observation is None,
        ))
        registry.register(ToolSpec(
            name="compose_task_vectors",
            description="Compose learned, uniform, and best-single-atom policies using Fit-learned weights only.",
            handler=executor.compose_task_vectors,
            enabled_when=lambda state: state.weight_observation is not None and state.composition_observation is None,
        ))
    else:
        registry.register(ToolSpec(
            name="collect_activations",
            description="Collect positive/negative teacher-forced activations from Fit examples only.",
            handler=executor.collect_activations,
            optional_args=("source_split",),
            enabled_when=lambda state: state.baseline_observation is not None and state.activation_observation is None,
        ))
        registry.register(ToolSpec(
            name="build_steering_vectors",
            description="Build configured legacy vector estimators from cached Fit activations.",
            handler=executor.build_steering_vectors,
            optional_args=("source_split",),
            enabled_when=lambda state: state.activation_observation is not None and state.vector_observation is None,
        ))
        registry.register(ToolSpec(
            name="analyze_vectors",
            description="Analyze legacy vector norms, projection gaps, pair consistency, and bootstrap stability.",
            handler=executor.analyze_vectors,
            enabled_when=lambda state: state.vector_observation is not None and state.vector_analysis is None,
        ))
        registry.register(ToolSpec(
            name="compose_vectors",
            description="Compose same-layer legacy estimators with a bounded weighted sum.",
            handler=executor.compose_vectors,
            optional_args=("method", "weights"),
            enabled_when=lambda state: (
                state.vector_analysis is not None and state.vector_analysis.get("suggest_composition")
                and state.composition_observation is None and state.selection_observation is None
            ),
        ))
    registry.register(ToolSpec(
        name="validate_injection",
        description="Run hook-contract checks and teacher-forced answer-margin preflight on selection examples; only passing vectors proceed.",
        handler=executor.validate_injection,
        optional_args=("source_split",),
        enabled_when=lambda state: (
            (state.vector_analysis is not None or state.composition_observation is not None)
            and state.injection_validation_observation is None
            and (
                state.composition_observation is not None
                or not state.vector_analysis.get("suggest_composition")
            )
        ),
    ))
    registry.register(ToolSpec(
        name="select_parameters",
        description="Evaluate method/layer/strength candidates on the 50 selection examples only.",
        handler=executor.select_parameters,
        optional_args=("source_split",),
        enabled_when=lambda state: (
            (state.vector_analysis is not None or state.composition_observation is not None)
            and state.injection_validation_observation is not None
            and state.selection_observation is None
        ),
    ))
    registry.register(ToolSpec(
        name="freeze_policy",
        description="Freeze the selection-set winner before final validation.",
        handler=executor.freeze_policy,
        enabled_when=lambda state: (
            state.selection_observation is not None and not state.policy_frozen
        ),
    ))
    registry.register(ToolSpec(
        name="final_validation",
        description="Evaluate the frozen policy on the 100 final-validation examples without tuning.",
        handler=executor.final_validation,
        enabled_when=lambda state: (
            state.policy_frozen and state.validation_observation is None
        ),
    ))
    registry.register(ToolSpec(
        name="export_adapter",
        description="Export the selected runtime adapter and strategy metadata.",
        handler=executor.export_adapted_model,
        enabled_when=lambda state: (
            state.validation_observation is not None and state.export_observation is None
        ),
    ))
    agent = AdaptationExpert(
        registry=registry,
        planner=planner,
        out_dir=args.out,
        max_steps=args.max_agent_steps,
        stop_after="freeze_policy" if args.selection_only else "export_adapter",
    )
    state = agent.run()
    print(json.dumps({
        "completed": state.finished,
        "stage": "selection_only" if args.selection_only else "full",
        "steps": state.step,
        "selection": state.selection_observation,
        "final_validation": state.validation_observation,
        "export": state.export_observation,
        "output": str(args.out.resolve()),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
