#!/usr/bin/env python3
"""ReAct-style few-shot adaptation with a strict 50/50/100 data protocol.

This agent orchestrates the repository's existing QwenVSI contrastive activation
backend. It does not add a new steering algorithm or change model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    for row in fit_rows + parts["selection"] + parts["validation"]:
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
    ) -> None:
        self.runner = runner
        self.parts = parts
        self.out_dir = out_dir
        self.layers = layers
        self.strengths = strengths
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.fingerprint = fingerprint
        self.directions: dict[int, torch.Tensor] | None = None
        self.policy: dict[str, Any] | None = None
        self.final_report: dict[str, Any] | None = None

    def _predict(
        self,
        row: dict[str, Any],
        layer: int | None = None,
        direction: torch.Tensor | None = None,
        strength: float = 0.0,
    ) -> str:
        return self.runner.generate(
            row,
            layer=layer,
            direction=direction,
            strength=strength,
            max_new_tokens=self.max_new_tokens,
        )

    def analyze_task(self) -> dict[str, Any]:
        profile = analyze_task(self.parts)
        write_json(self.out_dir / "task_profile.json", profile)
        return profile

    def construct_vectors(self) -> dict[str, Any]:
        fit_dir = self.out_dir / "fit_states"
        fit_dir.mkdir(parents=True, exist_ok=True)
        pair_records: list[dict[str, Any]] = []
        cache_hits = 0
        for index, row in enumerate(self.parts["fit"]):
            checkpoint = fit_dir / f"{index:03d}.pt"
            if checkpoint.exists():
                record = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if record.get("fingerprint") != self.fingerprint or record.get("id") != row["id"]:
                    raise RuntimeError(f"Stale fit checkpoint: {checkpoint}; use a fresh output directory.")
                cache_hits += 1
            else:
                baseline = self._predict(row)
                target = parse_number(row["answer"])
                assert target is not None
                negative = make_negative_answer(target, parse_number(baseline), self.seed + index)
                pair_states = self.runner.collect_pair_states(
                    row, format_number(target), negative
                )
                record = {
                    "id": row["id"],
                    "fingerprint": self.fingerprint,
                    "baseline": baseline,
                    "negative_answer": negative,
                    "states": pair_states,
                }
                temp = checkpoint.with_suffix(".pt.tmp")
                torch.save(record, temp)
                temp.replace(checkpoint)
            pair_records.append(record)

        self.directions = {
            layer: average_contrast([record["states"][layer] for record in pair_records])
            for layer in self.layers
        }
        torch.save(self.directions, self.out_dir / "directions.pt")
        baseline_rows = [
            {**row, "prediction": record["baseline"]}
            for row, record in zip(self.parts["fit"], pair_records)
        ]
        write_jsonl(self.out_dir / "fit_baseline.jsonl", baseline_rows)
        fit_metrics = score_predictions(baseline_rows, "prediction")
        write_json(self.out_dir / "fit_diagnostics.json", fit_metrics)
        return {
            "fit_examples": len(pair_records),
            "layers": self.layers,
            "direction_dimensions": {str(k): int(v.numel()) for k, v in self.directions.items()},
            "checkpoint_cache_hits": cache_hits,
            "fit_baseline_metrics": fit_metrics,
            "artifact": str(self.out_dir / "directions.pt"),
        }

    def select_parameters(self) -> dict[str, Any]:
        if self.directions is None:
            self.directions = torch.load(
                self.out_dir / "directions.pt", map_location="cpu", weights_only=True
            )
        path = self.out_dir / "selection_predictions.jsonl"
        cached = read_jsonl_by_id(path)
        candidate_fields = {
            (layer, strength): candidate_key(layer, strength)
            for layer in self.layers for strength in self.strengths
        }
        for index, row in enumerate(self.parts["selection"]):
            row_id = str(row["id"])
            existing = cached.get(row_id)
            required = ["baseline", *candidate_fields.values()]
            if existing and all(field in existing for field in required):
                continue
            record = {**row, "baseline": self._predict(row)}
            for (layer, strength), field_name in candidate_fields.items():
                record[field_name] = self._predict(
                    row, layer, self.directions[layer], strength
                )
            cached[row_id] = record
            append_jsonl(path, record)

        selection_rows = [cached[str(row["id"])] for row in self.parts["selection"]]
        baseline_metrics = score_predictions(selection_rows, "baseline")
        candidates = []
        for (layer, strength), field_name in candidate_fields.items():
            candidates.append({
                "layer": layer,
                "strength": strength,
                "field": field_name,
                **score_predictions(selection_rows, field_name),
            })
        best = max(
            candidates,
            key=lambda item: (item["mra"], item["exact_match"], -item["strength"], -item["layer"]),
        )
        enabled = best["mra"] > baseline_metrics["mra"] + 1e-12
        self.policy = {
            "enabled": enabled,
            "selection_size": len(selection_rows),
            "selection_baseline": baseline_metrics,
            "candidates": candidates,
            "best_candidate": best,
            "selected_layer": best["layer"] if enabled else None,
            "selected_strength": best["strength"] if enabled else 0.0,
            "gate": "enable only when candidate MRA is strictly greater than selection baseline MRA",
            "selection_ids": [str(row["id"]) for row in self.parts["selection"]],
            "final_validation_used_for_selection": False,
        }
        write_json(self.out_dir / "policy.json", self.policy)
        return {
            "selection_examples": len(selection_rows),
            "baseline_mra": baseline_metrics["mra"],
            "best_candidate": best,
            "policy_enabled": enabled,
            "artifact": str(self.out_dir / "policy.json"),
        }

    def final_validation(self) -> dict[str, Any]:
        if self.policy is None:
            self.policy = json.loads((self.out_dir / "policy.json").read_text(encoding="utf-8"))
        if self.directions is None:
            self.directions = torch.load(
                self.out_dir / "directions.pt", map_location="cpu", weights_only=True
            )
        enabled = bool(self.policy["enabled"])
        layer = self.policy["selected_layer"]
        strength = float(self.policy["selected_strength"])
        direction = self.directions[int(layer)] if enabled else None
        path = self.out_dir / "final_validation_predictions.jsonl"
        cached = read_jsonl_by_id(path)
        for row in self.parts["validation"]:
            row_id = str(row["id"])
            existing = cached.get(row_id)
            if existing and "baseline" in existing and "agent" in existing:
                continue
            baseline = self._predict(row)
            agent_prediction = (
                self._predict(row, int(layer), direction, strength)
                if enabled else baseline
            )
            cached[row_id] = {**row, "baseline": baseline, "agent": agent_prediction}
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
                "enabled": enabled,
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
        if self.policy is None:
            self.policy = json.loads((self.out_dir / "policy.json").read_text(encoding="utf-8"))
        if self.directions is None:
            self.directions = torch.load(
                self.out_dir / "directions.pt", map_location="cpu", weights_only=True
            )
        best = self.policy["best_candidate"]
        enabled = bool(self.policy["enabled"])
        layer = int(best["layer"])
        strength = float(best["strength"])
        package = {
            "method": "existing_contrastive_activation_vector",
            "model": getattr(self.runner, "model_name", None),
            "policy_enabled": enabled,
            "selected_layer": layer if enabled else None,
            "selected_strength": strength if enabled else 0.0,
            "selected_direction": self.directions[layer] if enabled else None,
            "directions_by_layer": self.directions,
            "policy": self.policy,
            "protocol": {"fit": 50, "selection": 50, "final_validation": 100},
            "note": "This package stores a runtime steering adapter; base model weights are unchanged.",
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
    parser.add_argument("--layers", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.4])
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-agent-steps", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Validate and save the 200-question split without loading the model.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse checkpoints only when the saved protocol fingerprint matches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.layers or len(set(args.layers)) != len(args.layers) or any(x < 0 for x in args.layers):
        raise ValueError("--layers must contain unique non-negative layer indices.")
    if not args.strengths or len(set(args.strengths)) != len(args.strengths) or any(x < 0 for x in args.strengths):
        raise ValueError("--strengths must contain unique non-negative values.")
    if args.num_frames < 1 or args.max_new_tokens < 1:
        raise ValueError("--num-frames and --max-new-tokens must be positive.")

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
        "num_frames": args.num_frames,
        "max_new_tokens": args.max_new_tokens,
        "adaptation_backend": "repository scripts/run_vsi.py QwenVSI + average_contrast",
        "react_actions": [
            "ANALYZE_TASK", "CONSTRUCT_VECTORS", "SELECT_PARAMETERS",
            "FINAL_VALIDATION", "EXPORT_ADAPTED_MODEL",
        ],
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

    runner = QwenVSI(args.model, args.video_root, args.num_frames, args.layers)
    runner.model_name = args.model
    executor = AdaptationExecutor(
        runner=runner,
        parts=parts,
        out_dir=args.out,
        layers=args.layers,
        strengths=args.strengths,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        fingerprint=fingerprint,
    )
    agent = ReActAdaptationAgent(
        executor=executor,
        out_dir=args.out,
        max_steps=args.max_agent_steps,
    )
    state = agent.run()
    print(json.dumps({
        "completed": state.done,
        "steps": state.step,
        "policy": state.selection_observation,
        "final_validation": state.validation_observation,
        "export": state.export_observation,
        "output": str(args.out.resolve()),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
