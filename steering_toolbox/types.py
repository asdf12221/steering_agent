"""Shared runtime types."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping

@dataclass(frozen=True)
class SteeringContext:
    """Metadata for one model forward pass inside a steering session."""
    request_id: str | None = None
    phase: str = "forward"  # prefill, decode, or forward
    forward_index: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)
