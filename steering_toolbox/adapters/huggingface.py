"""Request-scoped PyTorch hooks for Hugging Face LLMs and VLMs.

The adapter does not guess architecture-specific module paths. Inspect
model.named_modules(), then target a decoder block output, attention output,
vision block, or projector explicitly.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping
from threading import Lock
import torch
from torch import nn
from ..pipeline import SteeringPipeline
from ..types import SteeringContext

@dataclass
class _SessionState:
    request_id: str | None
    metadata: Mapping[str, Any]
    forward_index: int = 0
    gate_cache: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def phase(self) -> str:
        return "prefill" if self.forward_index <= 1 else "decode"

    def context(self) -> SteeringContext:
        return SteeringContext(request_id=self.request_id, phase=self.phase,
                               forward_index=self.forward_index, metadata=self.metadata)

_ACTIVE_SESSION: ContextVar[_SessionState | None] = ContextVar(
    "steering_toolbox_active_session", default=None
)

def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        "Target module must return a Tensor or tuple/list with a Tensor first. "
        "For custom architectures, add a model-specific adapter."
    )

def _replace_first(output: Any, hidden: torch.Tensor):
    if isinstance(output, torch.Tensor):
        return hidden
    if isinstance(output, tuple):
        return (hidden, *output[1:])
    if isinstance(output, list):
        return [hidden, *output[1:]]
    raise TypeError("Unsupported module output container.")


def _first_input(args: tuple, kwargs: Mapping[str, Any]) -> torch.Tensor:
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    for value in kwargs.values():
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError("Target module must receive a Tensor as its first positional or keyword input.")


def _replace_first_input(args: tuple, kwargs: Mapping[str, Any], hidden: torch.Tensor):
    if args and isinstance(args[0], torch.Tensor):
        return (hidden, *args[1:]), kwargs
    updated = dict(kwargs)
    for key, value in updated.items():
        if isinstance(value, torch.Tensor):
            updated[key] = hidden
            return args, updated
    raise TypeError("Could not locate a Tensor input to replace.")

class HuggingFaceHookAdapter:
    """Apply a SteeringPipeline during one model.generate() call.

    Basic adapter contract: one active generation session per model instance;
    beam reordering and speculative decoding are not guaranteed. Hooks are
    always removed in finally, including when generation raises.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self._session_lock = Lock()

    def candidate_modules(self, contains: tuple[str, ...] = ("layers", "vision", "visual", "projector", "merger")):
        """List likely hook points; the user must choose the exact path."""
        return [
            {"name": name, "class": type(module).__name__}
            for name, module in self.model.named_modules()
            if name and any(part in name.lower() for part in contains)
        ]


    @contextmanager
    def capture(self, targets, *, positions: str = "last",
                only_first_forward: bool = True, to_cpu: bool = True,
                source: str = "output"):
        """Capture module inputs or outputs during forward/generation.

        Returns dict[path, list[Tensor]]. For ITI-style head analysis, capture
        source="input" on an attention output projection such as o_proj and
        positions="all"; these are the concatenated pre-projection head states.
        """
        if _ACTIVE_SESSION.get() is not None:
            raise RuntimeError("Activation capture cannot be nested inside a steering session.")
        if positions not in {"last", "mean", "all"}:
            raise ValueError("capture positions must be last, mean, or all.")
        if source not in {"input", "output"}:
            raise ValueError("source must be input or output.")
        target_names = [targets] if isinstance(targets, str) else list(targets)
        if not target_names:
            raise ValueError("At least one capture target is required.")
        modules = dict(self.model.named_modules())
        missing = sorted(set(target_names) - set(modules))
        if missing:
            raise KeyError(f"Unknown capture target(s): {missing}. Inspect candidate_modules().")
        if not self._session_lock.acquire(blocking=False):
            raise RuntimeError("Only one capture or steering session may use a model instance at a time.")
        captured = {name: [] for name in target_names}
        forward_index = {"value": 0}
        handles = []

        def root_pre_hook(_module, _args, _kwargs):
            forward_index["value"] += 1
            return None

        def store(target_name, hidden):
            if positions == "last":
                value = hidden[:, -1, :] if hidden.ndim >= 3 else hidden
            elif positions == "mean":
                value = hidden.mean(dim=1) if hidden.ndim >= 3 else hidden
            else:
                value = hidden
            value = value.detach()
            if to_cpu:
                value = value.cpu()
            captured[target_name].append(value)

        try:
            handles.append(self.model.register_forward_pre_hook(root_pre_hook, with_kwargs=True))
            for target in target_names:
                if source == "output":
                    def make_capture(target_name):
                        def hook(_module, _inputs, output):
                            if only_first_forward and forward_index["value"] > 1:
                                return None
                            store(target_name, _first_tensor(output))
                            return None
                        return hook
                    handles.append(modules[target].register_forward_hook(make_capture(target)))
                else:
                    def make_capture_input(target_name):
                        def hook(_module, args, kwargs):
                            if only_first_forward and forward_index["value"] > 1:
                                return None
                            store(target_name, _first_input(args, kwargs))
                            return None
                        return hook
                    handles.append(modules[target].register_forward_pre_hook(
                        make_capture_input(target), with_kwargs=True
                    ))
            yield captured
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._session_lock.release()

    @contextmanager
    def session(self, pipeline: SteeringPipeline, *,
                request_id: str | None = None,
                metadata: Mapping[str, Any] | None = None) -> Iterator[_SessionState]:
        modules = dict(self.model.named_modules())
        grouped = pipeline.by_target()
        missing = sorted(set(grouped) - set(modules))
        if missing:
            examples = [name for name in modules if any(
                key in name.lower() for key in ("layers", "vision", "visual", "projector")
            )][:20]
            raise KeyError(
                f"Unknown hook target(s): {missing}. Inspect candidate_modules(); "
                f"sample candidate paths: {examples}"
            )

        if _ACTIVE_SESSION.get() is not None:
            raise RuntimeError("Nested steering sessions on the same execution context are unsupported.")
        if not self._session_lock.acquire(blocking=False):
            raise RuntimeError("Only one capture or steering session may use a model instance at a time.")
        state = _SessionState(request_id=request_id, metadata=metadata or {})
        token = _ACTIVE_SESSION.set(state)
        handles = []

        def root_pre_hook(_module, _args, _kwargs):
            active = _ACTIVE_SESSION.get()
            if active is not None:
                active.forward_index += 1
            return None

        try:
            try:
                handles.append(self.model.register_forward_pre_hook(root_pre_hook, with_kwargs=True))
            except TypeError as exc:
                raise RuntimeError(
                    "This adapter requires PyTorch forward_pre_hook(with_kwargs=True); upgrade to torch>=2.3."
                ) from exc

            for target, rules in grouped.items():
                module = modules[target]
                output_rules = [rule for rule in rules if rule.hook_type == "output"]
                input_rules = [rule for rule in rules if rule.hook_type == "input"]

                if output_rules:
                    def make_output_hook(target_rules):
                        def hook(_module, _inputs, output):
                            active = _ACTIVE_SESSION.get()
                            if active is None:
                                return None
                            hidden = _first_tensor(output)
                            updated = hidden
                            context = active.context()
                            for rule in target_rules:
                                updated = rule.apply(updated, context, active.gate_cache)
                            if updated is hidden:
                                return None
                            return _replace_first(output, updated)
                        return hook
                    handles.append(module.register_forward_hook(make_output_hook(output_rules)))

                if input_rules:
                    def make_input_hook(target_rules):
                        def hook(_module, args, kwargs):
                            active = _ACTIVE_SESSION.get()
                            if active is None:
                                return None
                            hidden = _first_input(args, kwargs)
                            updated = hidden
                            context = active.context()
                            for rule in target_rules:
                                updated = rule.apply(updated, context, active.gate_cache)
                            if updated is hidden:
                                return None
                            return _replace_first_input(args, kwargs, updated)
                        return hook
                    handles.append(module.register_forward_pre_hook(
                        make_input_hook(input_rules), with_kwargs=True
                    ))

            yield state
        finally:
            for handle in reversed(handles):
                handle.remove()
            _ACTIVE_SESSION.reset(token)
            self._session_lock.release()
