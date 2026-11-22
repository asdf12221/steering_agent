"""Contracts implemented by task-specific LLM/VLM runners."""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import torch

from steering_toolbox.policy import FrozenSteeringPolicy
from steering_toolbox.task_adapter import TaskProfile


@runtime_checkable
class TaskAdapter(Protocol):
    """Bridge between the task-agnostic agent and a concrete model/task.

    Implementations own prompt construction, multimodal preprocessing,
    generation, task scoring, contrastive-answer construction, and activation
    capture. Returned pair states must be pooled one-dimensional hidden vectors
    for the requested layers.
    """

    profile: TaskProfile
    model_revision: str | None
    candidate_layers: Sequence[int]

    def target_by_layer(self, layers: Sequence[int]) -> Mapping[int, str]:
        """Return exact named_modules paths for the requested decoder layers."""

    def predict(
        self, row: Mapping[str, Any], policy: FrozenSteeringPolicy | None = None
    ) -> Any:
        """Generate a prediction; None or a disabled policy means baseline."""

    def score(self, prediction: Any, row: Mapping[str, Any]) -> float:
        """Return the task metric in its natural direction."""

    def contrastive_answers(
        self, row: Mapping[str, Any], baseline_prediction: Any, seed: int
    ) -> tuple[str, str]:
        """Return (positive_completion, negative_completion) for fit examples."""

    def collect_pair_states(
        self,
        row: Mapping[str, Any],
        positive_completion: str,
        negative_completion: str,
        target_by_layer: Mapping[int, str],
    ) -> Mapping[int, tuple[torch.Tensor, torch.Tensor]]:
        """Capture (positive, negative) pooled states for every requested layer."""
