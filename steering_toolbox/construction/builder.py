"""Offline CAA construction on fit data and layer/strength selection on a disjoint split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import json

import torch

from .direction_builder import (
    build_caa_direction,
    fit_caa_replicates,
    summarize_direction_stability,
)
from .parameter_search import GridSearchResult, grid_search_frozen_policy
from ..policy.frozen_policy import FrozenSteeringPolicy


@dataclass
class FrozenPolicyBuildResult:
    policy: FrozenSteeringPolicy
    search: GridSearchResult
    direction_diagnostics: dict[str, Any]

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.policy.save(path / "policy")
        (path / "search.json").write_text(
            json.dumps(self.search.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (path / "direction_diagnostics.json").write_text(
            json.dumps(self.direction_diagnostics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


class FrozenPolicyBuilder:
    """Fit CAA directions on fit data and choose layer/strength on selection data.

    The direction is never refit on the parameter-selection, independent-
    validation, or final-test examples. The returned policy is fixed and uses
    AlwaysOnGate at inference time; there is no per-example controller.
    """

    def __init__(
        self,
        *,
        task_name: str,
        model_id: str,
        model_revision: str | None = None,
        strengths: Sequence[float] = (0.05, 0.1, 0.2),
        metric_name: str = "score",
        min_selection_gain: float = 0.0,
        n_bootstrap: int = 2000,
        seed: int = 42,
        direction_repeats: int = 5,
        direction_sample_fraction: float = 0.8,
        min_direction_cosine: float | None = None,
        positions: str = "last",
    ):
        self.task_name = task_name
        self.model_id = model_id
        self.model_revision = model_revision
        self.strengths = tuple(float(value) for value in strengths)
        self.metric_name = metric_name
        self.min_selection_gain = float(min_selection_gain)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self.direction_repeats = int(direction_repeats)
        self.direction_sample_fraction = float(direction_sample_fraction)
        self.min_direction_cosine = min_direction_cosine
        self.positions = positions
        if not self.task_name or not self.model_id:
            raise ValueError("task_name and model_id are required.")
        if not self.strengths or any(value <= 0 for value in self.strengths):
            raise ValueError("strengths must be a non-empty sequence of positive values.")
        if self.min_selection_gain < 0:
            raise ValueError("min_selection_gain cannot be negative.")
        if self.n_bootstrap < 100:
            raise ValueError("n_bootstrap must be at least 100.")
        if self.direction_repeats < 2:
            raise ValueError("direction_repeats must be at least 2.")
        if min_direction_cosine is not None and not -1 <= min_direction_cosine <= 1:
            raise ValueError("min_direction_cosine must be in [-1, 1].")

    def build_caa(
        self,
        *,
        fit_pairs_by_layer: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
        selection_records: Sequence[Any],
        selection_baseline_scores: Sequence[float],
        target_by_layer: Mapping[int, str],
        evaluate_candidate: Callable,
        metric_name: str | None = None,
    ) -> FrozenPolicyBuildResult:
        if not fit_pairs_by_layer:
            raise ValueError("No direction-fit activation pairs were supplied.")
        if not selection_records:
            raise ValueError("Parameter-selection split cannot be empty.")
        if len(selection_records) != len(selection_baseline_scores):
            raise ValueError(
                "selection_baseline_scores must align with selection_records."
            )

        fit_directions: dict[int, torch.Tensor] = {}
        diagnostics: dict[str, Any] = {}
        fit_counts: set[int] = set()
        for layer in sorted(fit_pairs_by_layer):
            positive, negative = fit_pairs_by_layer[layer]
            positive = torch.as_tensor(positive)
            negative = torch.as_tensor(negative)
            if positive.shape != negative.shape or positive.ndim != 2:
                raise ValueError(
                    f"Layer {layer} fit pairs must have matching [examples, hidden] tensors."
                )
            fit_counts.add(int(positive.shape[0]))
            direction = build_caa_direction(positive, negative)
            replicates = fit_caa_replicates(
                positive, negative,
                repeats=self.direction_repeats,
                sample_fraction=self.direction_sample_fraction,
                seed=self.seed + int(layer) * 101,
            )
            stability = summarize_direction_stability(replicates)
            diagnostics[str(layer)] = {
                **stability,
                "fit_pairs": int(positive.shape[0]),
                "direction_norm": float(torch.linalg.vector_norm(direction)),
                "eligible": (
                    self.min_direction_cosine is None
                    or stability["mean_pairwise_cosine"] >= self.min_direction_cosine
                ),
            }
            if diagnostics[str(layer)]["eligible"]:
                fit_directions[int(layer)] = direction
        if len(fit_counts) != 1:
            raise ValueError("Every candidate layer must use the same direction-fit examples.")
        if not fit_directions:
            raise RuntimeError(
                "All candidate layers failed the configured direction-stability threshold."
            )

        search = grid_search_frozen_policy(
            fit_directions,
            target_by_layer,
            self.strengths,
            selection_records,
            selection_baseline_scores,
            evaluate_candidate,
            method="caa",
            metric_name=metric_name or self.metric_name,
            min_selection_gain=self.min_selection_gain,
            n_bootstrap=self.n_bootstrap,
            seed=self.seed,
            require_positive_ci=True,
        )
        best = search.best_candidate
        if best is None:
            raise RuntimeError("Parameter search did not produce a candidate.")

        # Crucially, retain the direction built from the 50 fit examples.
        # The 50 parameter-selection examples choose only layer and strength.
        selected_direction = fit_directions[best.layer]
        best_result = next(
            item for item in search.candidate_results
            if item["layer"] == best.layer and item["strength"] == best.strength
        )
        fit_count = next(iter(fit_counts))
        policy = FrozenSteeringPolicy(
            task_name=self.task_name,
            model_id=self.model_id,
            model_revision=self.model_revision,
            method="caa",
            target=best.target,
            layer=best.layer,
            strength=best.strength,
            vector=selected_direction,
            enabled=search.enabled,
            positions=self.positions,
            metric_name=metric_name or self.metric_name,
            selection_metrics={
                "baseline_mean": search.baseline_mean,
                "candidate_mean": best_result["candidate_mean"],
                "mean_delta": best_result["mean_delta"],
                "delta_ci": best_result["delta_ci"],
                "n_selection": search.n_selection,
                "acceptance_reason": search.reason,
            },
            metadata={
                "direction_fit_pairs": fit_count,
                "parameter_selection_examples": search.n_selection,
                "direction_refit_after_selection": False,
                "direction_stability": diagnostics[str(best.layer)],
                "strengths_searched": list(self.strengths),
                "seed": self.seed,
                "runtime_controller": False,
                "gate": "always_on" if search.enabled else "disabled_baseline_fallback",
            },
        )
        return FrozenPolicyBuildResult(policy, search, diagnostics)
