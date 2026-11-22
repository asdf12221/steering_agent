"""Deterministic task analysis and experiment/tool planning."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from steering_toolbox.task_adapter import TaskProfile

from .strategies import StrategyRegistry


@dataclass
class StrategyPlan:
    task_name: str
    modality: str
    methods: list[str]
    tools: list[str]
    candidate_layers: list[int]
    strengths: list[float]
    candidate_count: int
    experiment_budget: int
    skipped_methods: dict[str, str]
    rationale: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskAnalyzer:
    """Analyze task metadata and fit-split labels without inspecting held-out labels."""

    def analyze(
        self,
        profile: TaskProfile,
        fit_records: Sequence[Mapping[str, Any]],
        *,
        group_field: str | None = None,
    ) -> dict[str, Any]:
        target_field = profile.schema.target_field
        targets = [str(row[target_field]) for row in fit_records if target_field in row]
        groups = (
            {str(row[group_field]) for row in fit_records if group_field in row}
            if group_field else set()
        )
        return {
            "task_name": profile.task_name,
            "modality": profile.modality.upper(),
            "metric_name": profile.metric_name,
            "higher_is_better": profile.higher_is_better,
            "fit_examples": len(fit_records),
            "fit_target_cardinality": len(set(targets)),
            "fit_target_examples": len(targets),
            "fit_source_groups": len(groups) if group_field else None,
            "input_field": profile.schema.input_field,
            "target_field": target_field,
            "group_field": group_field,
            "analysis_scope": "direction_fit_split_only",
        }


class StrategyPlanner:
    """Selects compatible, fully implemented methods and the required tool chain."""

    TOOLCHAIN = [
        "task_analysis",
        "model_module_inspection",
        "activation_capture",
        "direction_estimation",
        "direction_stability_diagnostics",
        "paired_candidate_evaluation",
        "familywise_bootstrap_selection",
        "frozen_policy_compilation",
        "independent_validation",
        "final_test",
    ]

    def __init__(self, registry: StrategyRegistry | None = None):
        self.registry = registry or StrategyRegistry()

    def plan(
        self,
        profile: TaskProfile,
        layers: Sequence[int],
        strengths: Sequence[float],
        *,
        requested: str | Sequence[str] = "auto",
        experiment_budget: int = 32,
    ) -> StrategyPlan:
        if not layers or len(set(layers)) != len(layers):
            raise ValueError("candidate layers must be non-empty and unique.")
        if not strengths or any(value <= 0 for value in strengths):
            raise ValueError("strengths must be positive and non-empty.")
        available = {item.method_id: item for item in self.registry.available(profile.modality)}
        skipped = {
            method_id: "not registered as a complete native v1 strategy"
            for method_id in ("actadd", "iti", "cast", "sae-feature", "reft")
        }
        if requested == "auto":
            methods = sorted(available)
        else:
            requested_methods = (
                [requested] if isinstance(requested, str) else list(requested)
            )
            methods = []
            for method in requested_methods:
                normalized = str(method).casefold().replace("_", "-")
                if normalized not in available:
                    raise ValueError(
                        f"Requested strategy {method!r} is not executable for "
                        f"{profile.modality}. Available: {sorted(available)}"
                    )
                if normalized not in methods:
                    methods.append(normalized)
        if not methods:
            raise RuntimeError(
                f"No executable Steering strategy is available for modality {profile.modality}."
            )
        candidate_count = len(methods) * len(layers) * len(strengths)
        if candidate_count > experiment_budget:
            raise ValueError(
                f"Planned {candidate_count} candidates exceeds experiment_budget="
                f"{experiment_budget}. Reduce methods/layers/strengths or raise the budget."
            )
        rationale = [
            "Use deterministic planning; no external LLM or generated code is required.",
            "Compare all candidate methods in one family-wise corrected selection.",
            "Fit directions only on the 50-example direction-fit split.",
            "Select method/layer/strength only on the separate 50-example selection split.",
            "Do not tune on the 100-example independent-validation or final-test splits.",
        ]
        return StrategyPlan(
            task_name=profile.task_name,
            modality=profile.modality.upper(),
            methods=methods,
            tools=list(self.TOOLCHAIN),
            candidate_layers=[int(layer) for layer in layers],
            strengths=[float(value) for value in strengths],
            candidate_count=candidate_count,
            experiment_budget=int(experiment_budget),
            skipped_methods=skipped,
            rationale=rationale,
        )
