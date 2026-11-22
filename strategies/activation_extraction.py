"""Locate answer content tokens and pool their decoder hidden states."""
from __future__ import annotations

from typing import Any

import torch


def _find_subsequence(sequence: list[int], target: list[int], start: int = 0) -> tuple[int, int] | None:
    if not target:
        return None
    limit = len(sequence) - len(target) + 1
    for index in range(max(0, start), limit):
        if sequence[index:index + len(target)] == target:
            return index, index + len(target)
    return None


def answer_token_span(
    full_input_ids: torch.Tensor | list[int],
    prompt_input_ids: torch.Tensor | list[int],
    completion: str,
    tokenizer: Any,
) -> tuple[int, int]:
    """Return [start, end) for answer content, excluding chat end markers.

    First locate the tokenized completion in the full chat sequence. If context
    tokenization prevents an exact match, fall back to the common prompt prefix
    and strip trailing special tokens. Failing closed is preferable to silently
    pooling an arbitrary final token.
    """
    full_ids = full_input_ids.tolist() if isinstance(full_input_ids, torch.Tensor) else list(full_input_ids)
    prompt_ids = prompt_input_ids.tolist() if isinstance(prompt_input_ids, torch.Tensor) else list(prompt_input_ids)
    if full_ids and isinstance(full_ids[0], list):
        full_ids = full_ids[0]
    if prompt_ids and isinstance(prompt_ids[0], list):
        prompt_ids = prompt_ids[0]

    prefix = 0
    for left, right in zip(full_ids, prompt_ids):
        if int(left) != int(right):
            break
        prefix += 1

    encoded = tokenizer.encode(str(completion), add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    encoded = [int(value) for value in encoded]
    span = _find_subsequence([int(value) for value in full_ids], encoded, start=max(0, prefix - 2))
    if span is None:
        start = prefix
        end = len(full_ids)
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        while end > start and int(full_ids[end - 1]) in special_ids:
            end -= 1
        span = (start, end)
    start, end = span
    if start < 0 or end > len(full_ids) or end <= start:
        raise ValueError(
            f"Could not locate non-empty answer token span for completion {completion!r}."
        )
    return start, end


def pool_answer_hidden(
    hidden: torch.Tensor,
    span: tuple[int, int],
    pooling: str = "answer_last_token",
) -> torch.Tensor:
    """Pool a [sequence, hidden] or [batch, sequence, hidden] state tensor."""
    if pooling not in {"answer_last_token", "answer_mean_pool"}:
        raise ValueError(f"Unknown activation pooling mode: {pooling}")
    if hidden.ndim == 3:
        if hidden.shape[0] != 1:
            raise ValueError("Activation extraction currently expects batch size one.")
        sequence = hidden[0]
    elif hidden.ndim == 2:
        sequence = hidden
    else:
        raise ValueError(f"Expected 2D/3D hidden states, got shape {tuple(hidden.shape)}")
    start, end = span
    if start < 0 or end > sequence.shape[0] or end <= start:
        raise ValueError(f"Answer span {span} is outside hidden sequence length {sequence.shape[0]}.")
    selected = sequence[start:end].float()
    pooled = selected[-1] if pooling == "answer_last_token" else selected.mean(dim=0)
    return pooled.detach().cpu()
