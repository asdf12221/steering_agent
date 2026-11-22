"""Model-agnostic activation collection with a task-supplied batch builder."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from ..adapters import HuggingFaceHookAdapter


def _batches(items: Sequence[dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield list(items[start:start + batch_size])


def collect_activations(
    model: torch.nn.Module,
    adapter: HuggingFaceHookAdapter,
    records: Sequence[dict[str, Any]],
    targets: str | Sequence[str],
    *,
    batch_builder: Callable[[list[dict[str, Any]]], Mapping[str, Any]],
    batch_size: int = 1,
    positions: str = "last",
    source: str = "output",
) -> dict[str, torch.Tensor]:
    """Capture [n_examples, hidden] states at one or more exact module paths.

    batch_builder is deliberately task-specific: it can call a text processor,
    image processor, video sampler or multimodal chat template. It must return
    keyword arguments accepted by model.forward. positions is restricted to
    last/mean so variable-length multimodal batches remain stackable.
    """
    if not records:
        raise ValueError("Cannot collect activations from an empty record set.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if positions not in {"last", "mean"}:
        raise ValueError("positions must be last or mean for stackable activation caches.")
    target_names = [targets] if isinstance(targets, str) else list(targets)
    if not target_names or len(set(target_names)) != len(target_names):
        raise ValueError("Provide unique, non-empty target module paths.")

    chunks: dict[str, list[torch.Tensor]] = {name: [] for name in target_names}
    was_training = model.training
    model.eval()
    try:
        for batch in _batches(list(records), batch_size):
            model_inputs = batch_builder(batch)
            if not isinstance(model_inputs, Mapping):
                raise TypeError("batch_builder must return a mapping of model keyword inputs.")
            with adapter.capture(
                target_names, positions=positions, only_first_forward=True,
                to_cpu=True, source=source,
            ) as captured:
                with torch.inference_mode():
                    model(**dict(model_inputs))
            for target in target_names:
                values = captured[target]
                if len(values) != 1:
                    raise RuntimeError(
                        f"Expected exactly one capture for {target!r} in one model forward; "
                        f"received {len(values)}."
                    )
                activation = values[0]
                if activation.ndim != 2 or activation.shape[0] != len(batch):
                    raise ValueError(
                        f"Captured {target!r} with shape {tuple(activation.shape)}; "
                        f"expected [batch={len(batch)}, hidden_size]."
                    )
                chunks[target].append(activation.float().cpu())
    finally:
        model.train(was_training)
    return {target: torch.cat(values, dim=0) for target, values in chunks.items()}
