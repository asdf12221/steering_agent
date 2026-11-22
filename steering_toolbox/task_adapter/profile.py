"""Explicit task and dataset contracts; no benchmark schema is guessed."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any

@dataclass(frozen=True)
class DatasetSchema:
    input_field: str = "question"
    target_field: str = "answer"
    id_field: str = "id"
    group_field: str | None = None

    def __post_init__(self):
        for name in ("input_field", "target_field", "id_field"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be non-empty.")

@dataclass(frozen=True)
class TaskProfile:
    task_name: str
    model_id: str
    modality: str = "VLM"
    metric_name: str = "accuracy"
    higher_is_better: bool = True
    schema: DatasetSchema = field(default_factory=DatasetSchema)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.task_name or not self.model_id:
            raise ValueError("task_name and model_id are required.")
        if self.modality.upper() not in {"LLM", "VLM"}:
            raise ValueError("modality must be LLM or VLM.")
        if not self.metric_name:
            raise ValueError("metric_name is required.")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["modality"] = self.modality.upper()
        return result
