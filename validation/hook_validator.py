"""Shared, testable steering-hook implementation and runtime contract checks."""
from __future__ import annotations

from typing import Any

import torch


def steer_hidden(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    strength: float,
    start: int | None = None,
    end: int | None = None,
) -> torch.Tensor:
    if hidden.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, hidden], got {tuple(hidden.shape)}")
    vector = direction.detach().to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
    if vector.numel() != hidden.shape[-1]:
        raise ValueError(
            f"Steering dimension {vector.numel()} does not match hidden size {hidden.shape[-1]}."
        )
    if not torch.isfinite(vector).all() or not torch.isfinite(torch.tensor(float(strength))):
        raise ValueError("Steering vector and strength must be finite.")
    if strength == 0.0:
        return hidden
    begin = hidden.shape[1] - 1 if start is None else int(start)
    finish = hidden.shape[1] if end is None else int(end)
    if begin < 0 or finish > hidden.shape[1] or finish <= begin:
        raise ValueError(f"Invalid steering token range [{begin}, {finish}).")
    updated = hidden.clone()
    updated[:, begin:finish, :] = updated[:, begin:finish, :] + float(strength) * vector.view(1, 1, -1)
    return updated


def steer_module_output(
    output: Any,
    direction: torch.Tensor,
    strength: float,
    start: int | None = None,
    end: int | None = None,
) -> Any:
    if isinstance(output, tuple):
        if not output:
            raise ValueError("Cannot steer an empty module output tuple.")
        return (steer_hidden(output[0], direction, strength, start, end), *output[1:])
    if isinstance(output, list):
        if not output:
            raise ValueError("Cannot steer an empty module output list.")
        return [steer_hidden(output[0], direction, strength, start, end), *output[1:]]
    return steer_hidden(output, direction, strength, start, end)


def run_hook_contract_checks() -> dict[str, Any]:
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    vector = torch.tensor([0.5, -1.0, 2.0])
    zero = steer_hidden(hidden, vector, 0.0)
    positive = steer_hidden(hidden, vector, 0.25)
    negative = steer_hidden(hidden, vector, -0.25)
    zero_noop = torch.equal(zero, hidden)
    delta_plus = positive - hidden
    delta_minus = negative - hidden
    opposite = torch.allclose(delta_plus, -delta_minus)
    only_last = bool(torch.count_nonzero(delta_plus[:, :-1, :]) == 0)
    expected = torch.full_like(delta_plus[:, -1, :], 0.25) * vector
    exact_delta = torch.allclose(delta_plus[:, -1, :], expected)

    module = torch.nn.Identity()
    handle = module.register_forward_hook(
        lambda _module, _inputs, output: steer_module_output(output, vector, 0.25)
    )
    _ = module(hidden)
    handle.remove()
    cleanup = torch.equal(module(hidden), hidden)
    passed = all([zero_noop, opposite, only_last, exact_delta, cleanup])
    return {
        "passed": passed,
        "zero_strength_noop": zero_noop,
        "positive_negative_symmetry": opposite,
        "only_target_position_changed": only_last,
        "injection_delta_matches_strength": exact_delta,
        "hook_cleanup": cleanup,
    }
