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


def steer_visual_tokens(
    hidden: torch.Tensor,
    visual_mask: torch.Tensor,
    direction: torch.Tensor | None = None,
    strength: float = 0.0,
    contrast_gain: float = 0.0,
) -> torch.Tensor:
    """Amplify distributed spatial representations strictly on visual token positions.

    Leaves all non-visual (text/prompt/assistant) tokens bitwise unchanged.
    """
    if hidden.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, hidden], got {tuple(hidden.shape)}")
    mask = visual_mask.to(device=hidden.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(hidden.shape[0], -1)
    if mask.shape != hidden.shape[:2]:
        raise ValueError(
            f"visual_mask shape {tuple(mask.shape)} does not match hidden batch/seq {tuple(hidden.shape[:2])}."
        )
    if not torch.isfinite(torch.tensor(float(strength))) or not torch.isfinite(
        torch.tensor(float(contrast_gain))
    ):
        raise ValueError("Visual steering strength and contrast_gain must be finite.")
    if (direction is None or strength == 0.0) and contrast_gain == 0.0:
        return hidden
    if not bool(mask.any()):
        return hidden

    updated = hidden.clone()
    if contrast_gain != 0.0:
        for batch_idx in range(hidden.shape[0]):
            pos = mask[batch_idx]
            if int(pos.sum()) >= 2:
                vis = updated[batch_idx, pos, :]
                vis_mean = vis.mean(dim=0, keepdim=True)
                updated[batch_idx, pos, :] = vis + float(contrast_gain) * (vis - vis_mean)

    if direction is not None and strength != 0.0:
        vector = direction.detach().to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
        if vector.numel() != hidden.shape[-1]:
            raise ValueError(
                f"Visual direction dim {vector.numel()} does not match hidden size {hidden.shape[-1]}."
            )
        if not torch.isfinite(vector).all():
            raise ValueError("Visual steering direction must be finite.")
        updated = updated + mask.unsqueeze(-1).to(hidden.dtype) * (float(strength) * vector.view(1, 1, -1))
    return updated


def recalibrate_attention_heads(
    attn_output: torch.Tensor,
    num_heads: int,
    head_scales: dict[int, float] | None = None,
    head_directions: dict[int, torch.Tensor] | None = None,
    strength: float = 1.0,
) -> torch.Tensor:
    """Recalibrate selected attention head slices in a [batch, seq, hidden] tensor.

    ``strength`` interpolates each scale ``s`` toward identity: ``1 + strength * (s - 1)``,
    so ``strength == 0.0`` is strictly a no-op and non-selected heads are untouched.
    """
    if attn_output.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, hidden], got {tuple(attn_output.shape)}")
    if num_heads < 1 or attn_output.shape[-1] % num_heads != 0:
        raise ValueError(
            f"Hidden size {attn_output.shape[-1]} is not divisible by num_heads={num_heads}."
        )
    if not torch.isfinite(torch.tensor(float(strength))):
        raise ValueError("Attention recalibration strength must be finite.")
    if strength == 0.0 or (not head_scales and not head_directions):
        return attn_output

    head_dim = attn_output.shape[-1] // num_heads
    reshaped = attn_output.clone().view(attn_output.shape[0], attn_output.shape[1], num_heads, head_dim)
    if head_scales:
        for head_idx, scale in head_scales.items():
            idx = int(head_idx)
            if idx < 0 or idx >= num_heads:
                raise ValueError(f"Head index {idx} out of range [0, {num_heads - 1}].")
            if not torch.isfinite(torch.tensor(float(scale))):
                raise ValueError(f"Non-finite scale for head {idx}.")
            effective = 1.0 + float(strength) * (float(scale) - 1.0)
            reshaped[:, :, idx, :] = reshaped[:, :, idx, :] * effective

    if head_directions:
        for head_idx, direction in head_directions.items():
            idx = int(head_idx)
            if idx < 0 or idx >= num_heads:
                raise ValueError(f"Head index {idx} out of range [0, {num_heads - 1}].")
            vec = direction.detach().to(device=attn_output.device, dtype=attn_output.dtype).reshape(-1)
            if vec.numel() != head_dim or not torch.isfinite(vec).all():
                raise ValueError(f"Invalid head direction for head {idx} (expected dim {head_dim}).")
            reshaped[:, :, idx, :] = reshaped[:, :, idx, :] + float(strength) * vec.view(1, 1, -1)

    return reshaped.view_as(attn_output)


def permute_visual_tokens_hidden(
    hidden: torch.Tensor,
    visual_mask: torch.Tensor,
    seed: int = 0,
) -> torch.Tensor:
    """Permute visual token positions to build an online spatial-layout null control.

    Preserves the exact set of visual token vectors and leaves text tokens untouched,
    while destroying spatial ordering across patches/frames.
    """
    if hidden.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, hidden], got {tuple(hidden.shape)}")
    mask = visual_mask.to(device=hidden.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(hidden.shape[0], -1)
    if mask.shape != hidden.shape[:2]:
        raise ValueError("visual_mask shape does not match hidden batch/seq.")
    updated = hidden.clone()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    for batch_idx in range(hidden.shape[0]):
        indices = torch.nonzero(mask[batch_idx], as_tuple=False).reshape(-1)
        if indices.numel() >= 2:
            perm = torch.randperm(indices.numel(), generator=generator).to(indices.device)
            # Guarantee a non-identity permutation when >= 2 visual tokens exist.
            if torch.equal(perm, torch.arange(indices.numel(), device=indices.device)):
                perm = torch.roll(perm, shifts=1)
            updated[batch_idx, indices, :] = hidden[batch_idx, indices[perm], :]
    return updated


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


def run_dual_pathway_hook_contract_checks() -> dict[str, Any]:
    """Verify all three cross-modal steering primitives + visual permutation control."""
    base_report = run_hook_contract_checks()
    hidden = torch.arange(48, dtype=torch.float32).reshape(1, 6, 8)
    visual_mask = torch.tensor([[True, True, True, False, False, False]])
    vis_dir = torch.linspace(-1.0, 1.0, 8)

    vis_zero = steer_visual_tokens(hidden, visual_mask, vis_dir, strength=0.0, contrast_gain=0.0)
    vis_steered = steer_visual_tokens(hidden, visual_mask, vis_dir, strength=0.5, contrast_gain=0.2)
    visual_zero_noop = torch.equal(vis_zero, hidden)
    text_tokens_untouched = torch.equal(vis_steered[:, 3:, :], hidden[:, 3:, :])
    visual_tokens_changed = not torch.equal(vis_steered[:, :3, :], hidden[:, :3, :])

    attn_zero = recalibrate_attention_heads(hidden, num_heads=4, head_scales={1: 1.3}, strength=0.0)
    attn_steered = recalibrate_attention_heads(hidden, num_heads=4, head_scales={1: 1.3}, strength=1.0)
    attn_zero_noop = torch.equal(attn_zero, hidden)
    # Head 1 spans dims [2:4]; heads 0, 2, 3 must remain unchanged.
    other_heads_untouched = (
        torch.equal(attn_steered[:, :, :2], hidden[:, :, :2])
        and torch.equal(attn_steered[:, :, 4:], hidden[:, :, 4:])
    )
    target_head_scaled = torch.allclose(attn_steered[:, :, 2:4], hidden[:, :, 2:4] * 1.3)

    permuted = permute_visual_tokens_hidden(hidden, visual_mask, seed=7)
    perm_text_untouched = torch.equal(permuted[:, 3:, :], hidden[:, 3:, :])
    perm_changed_order = not torch.equal(permuted[:, :3, :], hidden[:, :3, :])

    passed = all([
        base_report["passed"],
        visual_zero_noop,
        text_tokens_untouched,
        visual_tokens_changed,
        attn_zero_noop,
        other_heads_untouched,
        target_head_scaled,
        perm_text_untouched,
        perm_changed_order,
    ])
    return {
        "passed": passed,
        "base_hook_contract": base_report,
        "visual_zero_noop": visual_zero_noop,
        "visual_text_isolation": text_tokens_untouched,
        "visual_tokens_changed": visual_tokens_changed,
        "attention_zero_noop": attn_zero_noop,
        "attention_head_isolation": other_heads_untouched,
        "attention_target_head_scaled": target_head_scaled,
        "permute_visual_text_isolation": perm_text_untouched,
        "permute_visual_order_changed": perm_changed_order,
    }
