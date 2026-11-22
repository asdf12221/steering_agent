"""Apply one already-selected policy without per-input decisions."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Any, Iterator, Mapping

from ..adapters import HuggingFaceHookAdapter
from ..policy import FrozenSteeringPolicy


@contextmanager
def frozen_steering_session(
    adapter: HuggingFaceHookAdapter,
    policy: FrozenSteeringPolicy,
    *,
    request_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[None]:
    """Apply a fixed AlwaysOn policy; disabled policies run baseline unchanged."""
    if not policy.enabled:
        with nullcontext():
            yield
        return
    with adapter.session(
        policy.to_pipeline(), request_id=request_id, metadata=metadata
    ):
        yield
