"""Portable, immutable task-level Steering Policy."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..gates import AlwaysOnGate
from ..pipeline import SteeringPipeline, SteeringRule
from ..transforms import AdditiveTransform


@dataclass
class FrozenSteeringPolicy:
    task_name: str
    model_id: str
    method: str
    target: str
    layer: int | None
    strength: float
    vector: torch.Tensor | None
    enabled: bool
    model_revision: str | None = None
    positions: str = "last"
    transform: str = "additive"
    metric_name: str = "score"
    selection_metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.task_name or not self.model_id or not self.method or not self.target:
            raise ValueError("task_name, model_id, method and target are required.")
        if self.strength < 0:
            raise ValueError("strength cannot be negative.")
        if self.positions not in {"last", "all", "prefill_last"}:
            raise ValueError("Unsupported policy position.")
        if self.transform != "additive":
            raise ValueError("Frozen Policy v1 supports the additive transform only.")
        if self.enabled and self.vector is None:
            raise ValueError("An enabled frozen policy requires a steering vector.")
        if self.enabled and self.strength <= 0:
            raise ValueError("An enabled frozen policy requires a positive strength.")
        if self.vector is not None:
            if self.vector.ndim not in {1, 2}:
                raise ValueError("Policy vector must be [hidden] or [sequence, hidden].")
            if not torch.isfinite(self.vector).all():
                raise ValueError("Policy vector contains non-finite values.")

    def validate_model(
        self,
        model_id: str,
        model_revision: str | None = None,
        *,
        allow_revision_mismatch: bool = False,
    ) -> None:
        if model_id != self.model_id:
            raise ValueError(f"Policy was built for {self.model_id!r}, not {model_id!r}.")
        if (
            self.model_revision is not None
            and model_revision is not None
            and self.model_revision != model_revision
            and not allow_revision_mismatch
        ):
            raise ValueError("Model revision differs from the frozen policy provenance.")

    def to_rule(self) -> SteeringRule:
        if not self.enabled or self.vector is None:
            raise RuntimeError("This policy is disabled; run the baseline without steering.")
        return SteeringRule(
            name=f"frozen-{self.task_name}",
            target=self.target,
            vector=self.vector,
            strength=self.strength,
            gate=AlwaysOnGate(),
            transform=AdditiveTransform(),
            positions=self.positions,
            gate_scope="request",
            metadata={
                **self.metadata,
                "frozen_policy": True,
                "task_name": self.task_name,
                "method": self.method,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
            },
        )

    def to_pipeline(self) -> SteeringPipeline:
        return SteeringPipeline([self.to_rule()], name=f"frozen-{self.task_name}")

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vector_name = None
        vector_sha256 = None
        if self.vector is not None:
            vector_name = "direction.pt"
            vector_path = directory / vector_name
            temporary = vector_path.with_suffix(".pt.tmp")
            torch.save(self.vector.detach().float().cpu(), temporary)
            temporary.replace(vector_path)
            vector_sha256 = hashlib.sha256(vector_path.read_bytes()).hexdigest()

        payload = {
            "format_version": 1,
            "task_name": self.task_name,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "method": self.method,
            "target": self.target,
            "layer": self.layer,
            "strength": self.strength,
            "enabled": self.enabled,
            "positions": self.positions,
            "transform": self.transform,
            "metric_name": self.metric_name,
            "selection_metrics": self.selection_metrics,
            "metadata": self.metadata,
            "vector_file": vector_name,
            "vector_sha256": vector_sha256,
            "gate": "always_on",
        }
        policy_path = directory / "policy.json"
        temporary_policy = policy_path.with_suffix(".json.tmp")
        temporary_policy.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_policy.replace(policy_path)

    @classmethod
    def load(cls, directory: str | Path, *, map_location: str = "cpu") -> "FrozenSteeringPolicy":
        directory = Path(directory)
        payload = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported frozen policy format version.")
        vector = None
        vector_name = payload.get("vector_file")
        if vector_name:
            vector_path = directory / vector_name
            actual_hash = hashlib.sha256(vector_path.read_bytes()).hexdigest()
            if actual_hash != payload.get("vector_sha256"):
                raise ValueError("Frozen policy direction checksum mismatch.")
            vector = torch.load(vector_path, map_location=map_location, weights_only=True)
        return cls(
            task_name=payload["task_name"],
            model_id=payload["model_id"],
            model_revision=payload.get("model_revision"),
            method=payload["method"],
            target=payload["target"],
            layer=payload.get("layer"),
            strength=float(payload["strength"]),
            vector=vector,
            enabled=bool(payload["enabled"]),
            positions=payload.get("positions", "last"),
            transform=payload.get("transform", "additive"),
            metric_name=payload.get("metric_name", "score"),
            selection_metrics=payload.get("selection_metrics", payload.get("validation_metrics", {})),
            metadata=payload.get("metadata", {}),
        )
