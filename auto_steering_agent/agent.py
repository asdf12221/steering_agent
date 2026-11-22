"""Autonomous task-level Steering search with a fixed 50/50/100/remainder protocol."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from steering_toolbox import __version__ as TOOLBOX_VERSION
from steering_toolbox.construction.parameter_search import paired_bootstrap_ci
from steering_toolbox.policy import FrozenSteeringPolicy, paired_score_report
from steering_toolbox.task_adapter import TaskProfile, split_experiment_records

from .contracts import TaskAdapter
from .planner import StrategyPlan, StrategyPlanner, TaskAnalyzer
from .strategies import StrategyRegistry


@dataclass
class AgentRunResult:
    output_dir: Path
    policy: FrozenSteeringPolicy
    deployable: bool
    plan: StrategyPlan
    selection: dict[str, Any]
    independent_validation: dict[str, Any]
    final_test: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "policy_enabled": self.policy.enabled,
            "policy_method": self.policy.method,
            "policy_layer": self.policy.layer,
            "policy_strength": self.policy.strength,
            "deployable": self.deployable,
            "selection": self.selection,
            "independent_validation": self.independent_validation,
            "final_test": self.final_test,
        }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def _as_hidden_vector(value: Any, *, row_id: str, layer: int, polarity: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().float().cpu()
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 1:
        raise ValueError(
            f"TaskAdapter must return pooled [hidden] states; row={row_id}, "
            f"layer={layer}, polarity={polarity}, shape={tuple(tensor.shape)}."
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite activation for row={row_id}, layer={layer}.")
    return tensor


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty sequence.")
    return sum(float(value) for value in values) / len(values)


class AutoSteeringAgent:
    """Plan, execute, select, validate and compile a task-level Steering policy.

    V1 is a deterministic research agent, not an LLM-driven code generator or
    per-token dynamic controller. It uses the Toolbox registry to select from
    complete native direction recipes (CAA and Ridge Probe), and relies on a
    TaskAdapter for model/task-specific preprocessing, scoring and capture.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        layers: Sequence[int] | None = None,
        strengths: Sequence[float] = (0.05, 0.1, 0.2, 0.4),
        strategies: str | Sequence[str] = "auto",
        experiment_budget: int = 32,
        n_bootstrap: int = 2000,
        min_selection_gain: float = 0.0,
        min_validation_gain: float = 0.0,
        direction_repeats: int = 5,
        direction_sample_fraction: float = 0.8,
        min_direction_cosine: float | None = None,
        strategy_registry: StrategyRegistry | None = None,
    ):
        self.seed = int(seed)
        self.layers = tuple(int(value) for value in layers) if layers else None
        self.strengths = tuple(float(value) for value in strengths)
        self.strategies = strategies
        self.experiment_budget = int(experiment_budget)
        self.n_bootstrap = int(n_bootstrap)
        self.min_selection_gain = float(min_selection_gain)
        self.min_validation_gain = float(min_validation_gain)
        self.direction_repeats = int(direction_repeats)
        self.direction_sample_fraction = float(direction_sample_fraction)
        self.min_direction_cosine = min_direction_cosine
        self.strategy_registry = strategy_registry or StrategyRegistry()
        if not self.strengths or any(value <= 0 or not math.isfinite(value) for value in self.strengths):
            raise ValueError("strengths must be finite, positive and non-empty.")
        if self.experiment_budget < 1 or self.n_bootstrap < 100:
            raise ValueError("experiment_budget must be positive and n_bootstrap >= 100.")
        if self.min_selection_gain < 0 or self.min_validation_gain < 0:
            raise ValueError("minimum gains cannot be negative.")
        if self.direction_repeats < 2:
            raise ValueError("direction_repeats must be >= 2.")
        if not 0.5 <= self.direction_sample_fraction <= 1.0:
            raise ValueError("direction_sample_fraction must be in [0.5, 1.0].")
        if min_direction_cosine is not None and not -1 <= min_direction_cosine <= 1:
            raise ValueError("min_direction_cosine must be in [-1, 1].")

    def optimize(
        self,
        records: Sequence[dict[str, Any]],
        adapter: TaskAdapter,
        output_dir: str | Path,
        *,
        group_field: str | None = None,
    ) -> AgentRunResult:
        self._validate_adapter(adapter)
        profile = adapter.profile
        rows = [dict(row) for row in records]
        prepare = getattr(adapter, "prepare_records", None)
        if callable(prepare):
            rows = [dict(row) for row in prepare(rows)]
        if not rows:
            raise ValueError("No task records remain after adapter preprocessing.")
        ids = [str(row.get("id", "")) for row in rows]
        if any(not value for value in ids) or len(ids) != len(set(ids)):
            raise ValueError("Task records must have unique, non-empty ids.")

        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                f"Output directory {output} is not empty. Use a fresh directory for each run."
            )
        output.mkdir(parents=True, exist_ok=True)

        effective_group_field = (
            group_field if group_field is not None else profile.schema.group_field
        )
        # This is the fixed project protocol: 50 fit / 50 selection /
        # 100 independent validation / every remaining row final test.
        splits = split_experiment_records(
            rows,
            direction_fit_size=50,
            parameter_selection_size=50,
            independent_validation_size=100,
            seed=self.seed,
            group_field=effective_group_field,
        )
        layers = self.layers or tuple(int(value) for value in adapter.candidate_layers)
        if not layers:
            raise ValueError("TaskAdapter must expose at least one candidate layer.")
        target_by_layer = dict(adapter.target_by_layer(layers))
        if set(target_by_layer) != set(layers):
            raise ValueError(
                "TaskAdapter.target_by_layer must return one exact module path for every candidate layer."
            )
        if any(not isinstance(target, str) or not target for target in target_by_layer.values()):
            raise ValueError("All target module paths must be non-empty strings.")

        planner = StrategyPlanner(self.strategy_registry)
        plan = planner.plan(
            profile,
            layers,
            self.strengths,
            requested=self.strategies,
            experiment_budget=self.experiment_budget,
        )
        analyzer = TaskAnalyzer()
        analysis = analyzer.analyze(
            profile, splits.fit, group_field=effective_group_field
        )
        protocol = {
            "agent_version": "0.1.0",
            "toolbox_version": TOOLBOX_VERSION,
            "task_profile": profile.to_dict(),
            "seed": self.seed,
            "split_protocol": "50_direction_fit/50_parameter_selection/100_independent_validation/remainder_final_test",
            "counts": {
                "direction_fit": len(splits.fit),
                "parameter_selection": len(splits.parameter_selection),
                "independent_validation": len(splits.independent_validation),
                "final_test": len(splits.test),
                "total": len(rows),
            },
            "group_field": effective_group_field,
            "split_manifest": splits.manifest,
            "target_modules": {str(key): value for key, value in target_by_layer.items()},
            "layers": list(layers),
            "strengths": list(self.strengths),
            "strategies": plan.methods,
            "experiment_budget": self.experiment_budget,
            "n_bootstrap": self.n_bootstrap,
            "min_selection_gain": self.min_selection_gain,
            "min_validation_gain": self.min_validation_gain,
        }
        _write_json(output / "protocol.json", protocol)
        _write_json(output / "task_analysis.json", analysis)
        _write_json(output / "agent_plan.json", plan.to_dict())
        _write_json(output / "split_ids.json", {
            "direction_fit": [str(row["id"]) for row in splits.fit],
            "parameter_selection": [str(row["id"]) for row in splits.parameter_selection],
            "independent_validation": [str(row["id"]) for row in splits.independent_validation],
            "final_test": [str(row["id"]) for row in splits.test],
        })

        # Phase 1: collect paired states from direction-fit examples only.
        pair_lists: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {
            layer: ([], []) for layer in layers
        }
        fit_log: list[dict[str, Any]] = []
        fit_baseline_raw: list[float] = []
        for index, row in enumerate(splits.fit):
            row_id = str(row["id"])
            baseline = adapter.predict(row, None)
            baseline_metric = float(adapter.score(baseline, row))
            fit_baseline_raw.append(baseline_metric)
            positive_answer, negative_answer = adapter.contrastive_answers(
                row, baseline, self.seed + index
            )
            if not positive_answer or not negative_answer:
                raise ValueError(f"Empty contrastive completion for fit row {row_id}.")
            if str(positive_answer) == str(negative_answer):
                raise ValueError(f"Positive and negative completions are identical for row {row_id}.")
            captured = adapter.collect_pair_states(
                row, str(positive_answer), str(negative_answer), target_by_layer
            )
            missing_layers = set(layers) - set(captured)
            if missing_layers:
                raise ValueError(
                    f"Activation capture missed layers {sorted(missing_layers)} for row {row_id}."
                )
            for layer in layers:
                positive_state, negative_state = captured[layer]
                pair_lists[layer][0].append(_as_hidden_vector(
                    positive_state, row_id=row_id, layer=layer, polarity="positive"
                ))
                pair_lists[layer][1].append(_as_hidden_vector(
                    negative_state, row_id=row_id, layer=layer, polarity="negative"
                ))
            fit_log.append({
                "id": row_id,
                "baseline_prediction": str(baseline),
                "baseline_metric": baseline_metric,
                "positive_completion": str(positive_answer),
                "negative_completion": str(negative_answer),
            })
        _write_jsonl(output / "direction_fit.jsonl", fit_log)
        analysis["fit_baseline_mean_metric"] = _mean(fit_baseline_raw)
        analysis["fit_baseline_metric_direction"] = (
            "higher_is_better" if profile.higher_is_better else "lower_is_better"
        )
        _write_json(output / "task_analysis.json", analysis)
        pairs_by_layer = {
            layer: (torch.stack(values[0]), torch.stack(values[1]))
            for layer, values in pair_lists.items()
        }

        # Phase 2: fit all planned direction methods on the same 50 fit examples.
        fitted: dict[str, dict[int, torch.Tensor]] = {}
        direction_diagnostics: dict[str, Any] = {}
        for method in plan.methods:
            result = self.strategy_registry.get(method).fit(
                pairs_by_layer,
                seed=self.seed,
                repeats=self.direction_repeats,
                sample_fraction=self.direction_sample_fraction,
                min_direction_cosine=self.min_direction_cosine,
            )
            fitted[method] = result.directions_by_layer
            direction_diagnostics[method] = result.diagnostics
        _write_json(output / "direction_diagnostics.json", direction_diagnostics)

        # Phase 3: baseline and candidate evaluation on the separate 50 selection rows.
        selection_baseline_predictions = [
            adapter.predict(row, None) for row in splits.parameter_selection
        ]
        selection_baseline_raw = [
            float(adapter.score(prediction, row))
            for prediction, row in zip(
                selection_baseline_predictions, splits.parameter_selection, strict=True
            )
        ]
        selection_baseline_utility = self._utility(selection_baseline_raw, profile)
        _write_jsonl(output / "parameter_selection_baseline.jsonl", [
            {
                "id": str(row["id"]),
                "prediction": str(prediction),
                "metric": raw_score,
                "utility": utility_score,
            }
            for row, prediction, raw_score, utility_score in zip(
                splits.parameter_selection,
                selection_baseline_predictions,
                selection_baseline_raw,
                selection_baseline_utility,
                strict=True,
            )
        ])

        candidates: list[dict[str, Any]] = []
        for method in plan.methods:
            for layer, vector in sorted(fitted[method].items()):
                for strength in self.strengths:
                    candidates.append({
                        "method": method,
                        "layer": int(layer),
                        "target": target_by_layer[int(layer)],
                        "strength": float(strength),
                        "vector": vector,
                    })
        search_results: list[dict[str, Any]] = []
        family_size = max(1, len(candidates))
        for index, candidate in enumerate(candidates):
            candidate_policy = FrozenSteeringPolicy(
                task_name=profile.task_name,
                model_id=profile.model_id,
                model_revision=getattr(adapter, "model_revision", None),
                method=candidate["method"],
                target=candidate["target"],
                layer=candidate["layer"],
                strength=candidate["strength"],
                vector=candidate["vector"],
                enabled=True,
                metric_name=profile.metric_name,
                metadata={
                    "agent_candidate": True,
                    "direction_refit_after_selection": False,
                },
            )
            predictions = [
                adapter.predict(row, candidate_policy)
                for row in splits.parameter_selection
            ]
            raw_scores = [
                float(adapter.score(prediction, row))
                for prediction, row in zip(
                    predictions, splits.parameter_selection, strict=True
                )
            ]
            utility_scores = self._utility(raw_scores, profile)
            deltas = [
                new - old
                for new, old in zip(
                    utility_scores, selection_baseline_utility, strict=True
                )
            ]
            ci = paired_bootstrap_ci(
                deltas,
                family_size=family_size,
                n_bootstrap=self.n_bootstrap,
                seed=self.seed + index * 31,
            )
            mean_delta = _mean(deltas)
            search_results.append({
                "method": candidate["method"],
                "layer": candidate["layer"],
                "target": candidate["target"],
                "strength": candidate["strength"],
                "baseline_mean_metric": _mean(selection_baseline_raw),
                "candidate_mean_metric": _mean(raw_scores),
                "mean_utility_delta": mean_delta,
                "utility_delta_ci": list(ci),
                "improved": sum(value > 0 for value in deltas),
                "regressed": sum(value < 0 for value in deltas),
                "unchanged": sum(value == 0 for value in deltas),
                "paired_utility_deltas": deltas,
                "baseline_utility_scores": selection_baseline_utility,
                "candidate_utility_scores": utility_scores,
                "passed_selection": (
                    mean_delta >= self.min_selection_gain and ci[0] > 0.0
                ),
            })

        eligible = [item for item in search_results if item["passed_selection"]]
        best_result = max(
            eligible or search_results,
            key=lambda item: (
                item["mean_utility_delta"], -item["strength"], -item["layer"]
            ),
            default=None,
        )
        if best_result is None:
            policy = FrozenSteeringPolicy(
                task_name=profile.task_name,
                model_id=profile.model_id,
                model_revision=getattr(adapter, "model_revision", None),
                method="baseline",
                target=target_by_layer[int(layers[0])],
                layer=int(layers[0]),
                strength=0.0,
                vector=None,
                enabled=False,
                metric_name=profile.metric_name,
                selection_metrics={"acceptance_reason": "no executable direction was fitted"},
                metadata={"auto_steering_agent": True, "fallback": "no_candidate_direction"},
            )
            selection_reason = "no executable candidate direction was fitted; use baseline"
        else:
            selected_vector = fitted[best_result["method"]][int(best_result["layer"])]
            selection_enabled = bool(best_result["passed_selection"])
            policy = FrozenSteeringPolicy(
                task_name=profile.task_name,
                model_id=profile.model_id,
                model_revision=getattr(adapter, "model_revision", None),
                method=best_result["method"],
                target=best_result["target"],
                layer=int(best_result["layer"]),
                strength=float(best_result["strength"]),
                vector=selected_vector,
                enabled=selection_enabled,
                metric_name=profile.metric_name,
                selection_metrics={
                    "baseline_mean_metric": best_result["baseline_mean_metric"],
                    "candidate_mean_metric": best_result["candidate_mean_metric"],
                    "mean_utility_delta": best_result["mean_utility_delta"],
                    "utility_delta_ci": best_result["utility_delta_ci"],
                    "n_selection": len(splits.parameter_selection),
                    "family_size": family_size,
                    "acceptance_reason": (
                        "passed global family-wise selection"
                        if selection_enabled else
                        "no candidate passed selection; baseline fallback"
                    ),
                },
                metadata={
                    "auto_steering_agent": True,
                    "agent_version": "0.1.0",
                    "toolbox_version": TOOLBOX_VERSION,
                    "direction_fit_examples": len(splits.fit),
                    "parameter_selection_examples": len(splits.parameter_selection),
                    "direction_refit_after_selection": False,
                    "independent_validation_used_for_selection": False,
                    "final_test_used_for_selection": False,
                    "direction_diagnostics": direction_diagnostics[
                        best_result["method"]
                    ][str(best_result["layer"])],
                    "gate": "always_on" if selection_enabled else "disabled_baseline_fallback",
                },
            )
            selection_reason = (
                "selected the best candidate that passed the corrected confidence-bound rule"
                if selection_enabled else
                "no candidate passed the corrected confidence-bound rule; baseline fallback"
            )

        search_summary = {
            "enabled": policy.enabled,
            "reason": selection_reason,
            "metric_name": profile.metric_name,
            "score_direction": "higher_is_better" if profile.higher_is_better else "lower_is_better",
            "n_selection": len(splits.parameter_selection),
            "family_size": family_size,
            "baseline_mean_metric": _mean(selection_baseline_raw),
            "candidate_results": search_results,
            "best_candidate": (
                {key: best_result[key] for key in (
                    "method", "layer", "target", "strength",
                    "mean_utility_delta", "utility_delta_ci", "passed_selection",
                )} if best_result else None
            ),
        }
        _write_json(output / "strategy_search.json", search_summary)
        policy_dir = output / "frozen_policy" / "policy"
        policy.save(policy_dir)
        # Validate that the saved artifact can be reloaded and belongs to this model.
        policy = FrozenSteeringPolicy.load(policy_dir)
        policy.validate_model(profile.model_id, getattr(adapter, "model_revision", None))

        # Phase 4: independent validation. This split is report-only; it never tunes.
        validation_report, validation_rows = self._evaluate_split(
            adapter, profile, splits.independent_validation, policy,
            seed=self.seed, split_name="independent_validation",
        )
        validation_report["accepted_for_deployment"] = bool(
            policy.enabled
            and validation_report["mean_delta"] >= self.min_validation_gain
            and validation_report["delta_ci"][0] > 0.0
        )
        validation_report["policy_mutated"] = False
        _write_jsonl(output / "independent_validation.jsonl", validation_rows)
        validation_path = output / "independent_validation_metrics.json"
        _write_json(validation_path, validation_report)
        deployment = {
            "deployable": validation_report["accepted_for_deployment"],
            "policy_enabled": policy.enabled,
            "reason": (
                "independent validation passed"
                if validation_report["accepted_for_deployment"] else
                "policy is not deployable: selection fallback or independent validation did not pass"
            ),
            "validation_metrics_file": validation_path.name,
            "policy_mutated_after_validation": False,
        }
        _write_json(output / "deployment.json", deployment)

        # Phase 5: the remainder is evaluated only after the validation report
        # and deployment decision have been durably written.
        if not validation_path.is_file() or not (output / "deployment.json").is_file():
            raise RuntimeError("Final test cannot start before independent validation is saved.")
        final_report, final_rows = self._evaluate_split(
            adapter, profile, splits.test, policy,
            seed=self.seed + 1, split_name="final_test",
        )
        final_report["policy_deployable"] = deployment["deployable"]
        _write_jsonl(output / "final_test.jsonl", final_rows)
        _write_json(output / "final_test_metrics.json", final_report)

        summary = {
            "task_name": profile.task_name,
            "model_id": profile.model_id,
            "policy_enabled": policy.enabled,
            "policy_method": policy.method,
            "policy_layer": policy.layer,
            "policy_strength": policy.strength,
            "deployable": deployment["deployable"],
            "selection": search_summary,
            "independent_validation": validation_report,
            "final_test": final_report,
            "counts": protocol["counts"],
        }
        _write_json(output / "run_summary.json", summary)
        return AgentRunResult(
            output_dir=output,
            policy=policy,
            deployable=bool(deployment["deployable"]),
            plan=plan,
            selection=search_summary,
            independent_validation=validation_report,
            final_test=final_report,
        )

    @staticmethod
    def _validate_adapter(adapter: TaskAdapter) -> None:
        required = (
            "profile", "candidate_layers", "target_by_layer", "predict", "score",
            "contrastive_answers", "collect_pair_states",
        )
        missing = [name for name in required if not hasattr(adapter, name)]
        if missing:
            raise TypeError(f"TaskAdapter is missing required member(s): {missing}.")
        if not isinstance(adapter.profile, TaskProfile):
            raise TypeError("TaskAdapter.profile must be a steering_toolbox TaskProfile.")

    @staticmethod
    def _utility(scores: Sequence[float], profile: TaskProfile) -> list[float]:
        values = [float(value) for value in scores]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("TaskAdapter.score returned a non-finite metric.")
        return values if profile.higher_is_better else [-value for value in values]

    def _evaluate_split(
        self,
        adapter: TaskAdapter,
        profile: TaskProfile,
        rows: Sequence[Mapping[str, Any]],
        policy: FrozenSteeringPolicy,
        *,
        seed: int,
        split_name: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if not rows:
            raise ValueError(f"{split_name} split cannot be empty.")
        baseline_raw: list[float] = []
        steered_raw: list[float] = []
        predictions: list[dict[str, Any]] = []
        for row in rows:
            baseline_prediction = adapter.predict(row, None)
            if policy.enabled:
                steered_prediction = adapter.predict(row, policy)
            else:
                steered_prediction = baseline_prediction
            baseline_score = float(adapter.score(baseline_prediction, row))
            steered_score = float(adapter.score(steered_prediction, row))
            baseline_raw.append(baseline_score)
            steered_raw.append(steered_score)
            predictions.append({
                "id": str(row["id"]),
                "baseline_prediction": str(baseline_prediction),
                "steered_prediction": str(steered_prediction),
                "baseline_metric": baseline_score,
                "steered_metric": steered_score,
            })
        baseline_utility = self._utility(baseline_raw, profile)
        steered_utility = self._utility(steered_raw, profile)
        report = paired_score_report(
            baseline_utility,
            steered_utility,
            n_bootstrap=self.n_bootstrap,
            seed=seed,
        )
        report.update({
            "split": split_name,
            "metric_name": profile.metric_name,
            "score_direction": "higher_is_better" if profile.higher_is_better else "lower_is_better",
            "baseline_mean_metric": _mean(baseline_raw),
            "steered_mean_metric": _mean(steered_raw),
            "mean_metric_delta": (
                _mean(steered_raw) - _mean(baseline_raw)
            ),
            "mean_utility_delta": report["mean_delta"],
        })
        return report, predictions


def load_deployable_policy(run_directory: str | Path) -> FrozenSteeringPolicy:
    """Load a policy only when the independent-validation deployment gate passed."""
    run_directory = Path(run_directory)
    deployment_path = run_directory / "deployment.json"
    if not deployment_path.is_file():
        raise FileNotFoundError(f"Missing deployment decision: {deployment_path}")
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    if not deployment.get("deployable", False):
        raise RuntimeError(
            "The Auto Steering policy did not pass independent validation and is not deployable."
        )
    return FrozenSteeringPolicy.load(run_directory / "frozen_policy" / "policy")
