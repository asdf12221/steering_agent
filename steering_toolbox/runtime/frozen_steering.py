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



def generate_with_frozen_policy(
    model: Any,
    adapter: HuggingFaceHookAdapter,
    policy: FrozenSteeringPolicy,
    *,
    model_id: str,
    model_revision: str | None = None,
    request_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    **generate_kwargs: Any,
) -> Any:
    """Call model.generate under a validated, request-scoped frozen policy.

    A disabled policy deliberately runs the unmodified baseline. The caller
    owns inference_mode/autocast and generation arguments. Model identity and
    adapter ownership are checked before any generation begins.
    """
    if adapter.model is not model:
        raise ValueError("The Hugging Face adapter must wrap the model being generated.")
    if policy.model_revision is not None and model_revision is None:
        raise ValueError(
            "This policy pins a model revision; pass the loaded model_revision explicitly."
        )
    policy.validate_model(model_id, model_revision)
    with frozen_steering_session(
        adapter, policy, request_id=request_id, metadata=metadata
    ):
        return model.generate(**generate_kwargs)
