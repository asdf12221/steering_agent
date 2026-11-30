#!/usr/bin/env python3
"""50-shot Contrastive Activation Steering (CAS) for Qwen3-VL-4B on VSI."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# Support "python scripts/run_vsi.py" when the repository is not pip-installed.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategies.activation_extraction import answer_token_span, pool_answer_hidden
from validation.hook_validator import steer_module_output


NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_number(value: Any) -> float | None:
    match = NUMBER_RE.search(str(value).replace(",", ""))
    return float(match.group(0)) if match else None


def format_number(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def make_negative_answer(
    ground_truth: float, baseline_prediction: float | None, seed: int
) -> str:
    """Use the model's wrong answer as a hard negative, otherwise a nearby foil."""
    if baseline_prediction is not None and not math.isclose(
        baseline_prediction, ground_truth
    ):
        return format_number(baseline_prediction)

    # Deterministic, minimally different counterfactual for already-correct rows.
    delta = 1.0 if seed % 2 == 0 or ground_truth <= 0 else -1.0
    foil = ground_truth + delta
    if foil < 0 or math.isclose(foil, ground_truth):
        foil = ground_truth + 1.0
    return format_number(foil)


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """VSI numerical MRA (0.50..0.95) plus exact match and MAE."""
    if not rows:
        return {"n": 0, "exact_match": 0.0, "mra": 0.0, "mae": None}
    exact: list[float] = []
    mra: list[float] = []
    errors: list[float] = []
    thresholds = np.arange(0.50, 0.951, 0.05)
    for row in rows:
        pred = parse_number(row.get("prediction", ""))
        target = parse_number(row.get("answer", row.get("ground_truth", "")))
        if pred is None or target is None or target == 0:
            exact.append(0.0)
            mra.append(0.0)
            continue
        error = abs(pred - target)
        errors.append(error)
        exact.append(float(math.isclose(pred, target, abs_tol=1e-8)))
        relative_error = error / abs(target)
        mra.append(float(np.mean(relative_error <= (1.0 - thresholds))))
    return {
        "n": len(rows),
        "exact_match": float(np.mean(exact)),
        "mra": float(np.mean(mra)),
        "mae": float(np.mean(errors)) if errors else None,
    }


def first_hidden(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def average_contrast(
    pairs: list[tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
    """CAA direction: mean(final-state positive - final-state negative)."""
    if not pairs:
        raise ValueError("Cannot build a contrast direction from zero pairs.")
    differences = [positive - negative for positive, negative in pairs]
    return torch.stack(differences, dim=0).mean(dim=0)


class QwenVSI:
    def __init__(
        self,
        model_name: str,
        video_root: Path,
        num_frames: int,
        layers: list[int],
    ) -> None:
        self.video_root = video_root
        self.num_frames = num_frames
        self.layers = layers
        self.frame_cache: dict[str, np.ndarray] = {}
        # Positive completion activations are identical across multiple foils.
        # Cache them per question, layer set, completion, and pooling mode.
        self._positive_state_cache: dict[tuple[Any, ...], dict[int, torch.Tensor]] = {}

        self.processor = AutoProcessor.from_pretrained(model_name)
        if torch.cuda.is_available():
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto",
                attn_implementation="sdpa",
            ).eval()
        else:
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_name, torch_dtype=torch.float32
            ).eval()
            self.model.to("cpu")

        self.device = next(self.model.parameters()).device
        try:
            self.decoder_layers = self.model.model.language_model.layers
        except AttributeError as exc:
            raise RuntimeError(
                "Could not find model.model.language_model.layers. "
                "Check the installed Transformers version and Qwen3-VL model class."
            ) from exc

        n_layers = len(self.decoder_layers)
        invalid = [layer for layer in layers if layer < 0 or layer >= n_layers]
        if invalid:
            raise ValueError(
                f"Invalid decoder layers {invalid}; model has {n_layers} layers."
            )

    def video_frames(self, row: dict[str, Any]) -> np.ndarray:
        video_value = row.get("video") or row.get("video_path")
        if not video_value:
            raise ValueError(
                f"Row {row.get('id')} needs a local video or video_path field."
            )
        path = Path(video_value)
        if not path.is_absolute():
            path = self.video_root / path
        path = path.resolve()
        key = str(path)
        if key in self.frame_cache:
            return self.frame_cache[key]
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            import decord
        except ImportError as exc:
            raise RuntimeError("Install decord with: pip install decord") from exc

        reader = decord.VideoReader(str(path), ctx=decord.cpu(0))
        if len(reader) == 0:
            raise ValueError(f"Video has no frames: {path}")
        frame_ids = np.linspace(
            0, len(reader) - 1, min(self.num_frames, len(reader)), dtype=int
        )
        frames = np.ascontiguousarray(reader.get_batch(frame_ids).asnumpy())
        self.frame_cache[key] = frames
        return frames

    def make_inputs(
        self, row: dict[str, Any], assistant_completion: str | None = None
    ):
        question = row["question"]
        user_prompt = (
            "These are frames of a video.\n"
            f"{question}\n"
            "Please answer the question using a single number."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": self.video_frames(row)},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ]
        generation_prompt = assistant_completion is None
        if assistant_completion is not None:
            messages.append(
                {"role": "assistant", "content": str(assistant_completion)}
            )
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=generation_prompt,
            return_dict=True,
            return_tensors="pt",
        )
        # Qwen3-VL consumes mm_token_type_ids, not the text-only token_type_ids.
        inputs.pop("token_type_ids", None)
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }

    def generate(
        self,
        row: dict[str, Any],
        layer: int | None = None,
        direction: torch.Tensor | None = None,
        strength: float = 0.0,
        max_new_tokens: int = 8,
    ) -> str:
        inputs = self.make_inputs(row)
        handle = None
        if direction is not None and strength != 0.0 and layer is not None:
            module = self.decoder_layers[layer]

            def steering_hook(_module, _inputs, output):
                # During generation the final hidden position predicts the next token.
                return steer_module_output(output, direction, strength)

            handle = module.register_forward_hook(steering_hook)

        try:
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
        finally:
            if handle is not None:
                handle.remove()

        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = generated[0, prompt_length:]
        return self.processor.decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def collect_prompt_states(
        self, row: dict[str, Any], layers: list[int] | None = None
    ) -> dict[int, torch.Tensor]:
        """Get the pre-answer final prompt state for each selected decoder layer."""
        selected = list(self.layers if layers is None else layers)
        if not selected:
            raise ValueError("Prompt-state capture needs one or more decoder layers.")
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(index: int):
            def hook(_module, _inputs, output):
                hidden = first_hidden(output)
                captured[index] = hidden[0, -1, :].detach().float().cpu()
                return output
            return hook

        try:
            for index in selected:
                if index < 0 or index >= len(self.decoder_layers):
                    raise ValueError(f"Invalid decoder layer: {index}")
                handles.append(self.decoder_layers[index].register_forward_hook(make_hook(index)))
            inputs = self.make_inputs(row)
            with torch.inference_mode():
                try:
                    self.model(**inputs, use_cache=False, logits_to_keep=1)
                except TypeError:
                    self.model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        missing = set(selected) - set(captured)
        if missing:
            raise RuntimeError(f"Prompt-state capture missing layers: {sorted(missing)}")
        return captured

    def _answer_span(
        self, row: dict[str, Any], inputs: dict[str, Any], completion: str
    ) -> tuple[int, int]:
        prompt_inputs = self.make_inputs(row)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        return answer_token_span(
            inputs["input_ids"][0],
            prompt_inputs["input_ids"][0],
            completion,
            tokenizer,
        )

    def collect_pair_states(
        self,
        row: dict[str, Any],
        positive_answer: str,
        negative_answer: str,
        pooling: str = "answer_last_token",
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Capture answer-content activations, excluding assistant end markers."""
        if pooling not in {"answer_last_token", "answer_mean_pool"}:
            raise ValueError(f"Unsupported activation pooling: {pooling}")
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_capture_hook(layer: int, span: tuple[int, int]):
            def capture_hook(_module, _inputs, output):
                hidden = first_hidden(output)
                captured[layer] = pool_answer_hidden(hidden[0], span, pooling)
                return output
            return capture_hook

        def forward_completion(completion: str) -> dict[int, torch.Tensor]:
            captured.clear()
            inputs = self.make_inputs(row, assistant_completion=completion)
            span = self._answer_span(row, inputs, completion)
            local_handles = [
                self.decoder_layers[layer].register_forward_hook(
                    make_capture_hook(layer, span)
                )
                for layer in self.layers
            ]
            try:
                with torch.inference_mode():
                    try:
                        self.model(**inputs, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        self.model(**inputs, use_cache=False)
            finally:
                for handle in local_handles:
                    handle.remove()
            missing = set(self.layers) - set(captured)
            if missing:
                raise RuntimeError(f"Activation hooks did not fire for layers {missing}")
            return dict(captured)

        cache_key = (
            str(row.get("id", "")),
            str(row.get("video") or row.get("video_path") or ""),
            str(row.get("question", "")),
            str(positive_answer),
            tuple(self.layers),
            pooling,
        )
        if cache_key not in self._positive_state_cache:
            self._positive_state_cache[cache_key] = forward_completion(positive_answer)
        positive = self._positive_state_cache[cache_key]
        negative = forward_completion(negative_answer)
        return {
            layer: (positive[layer], negative[layer])
            for layer in self.layers
        }

    def score_completion(
        self,
        row: dict[str, Any],
        completion: str,
        layer: int | None = None,
        direction: torch.Tensor | None = None,
        strength: float = 0.0,
    ) -> float:
        """Mean teacher-forced log probability of answer content tokens."""
        inputs = self.make_inputs(row, assistant_completion=completion)
        start, end = self._answer_span(row, inputs, completion)
        if start < 1:
            raise RuntimeError("Answer span has no preceding context token for causal scoring.")
        handle = None
        if direction is not None and strength != 0.0 and layer is not None:
            def scoring_hook(_module, _inputs, output):
                # Position t predicts answer token t+1; mirror cached generation.
                return steer_module_output(
                    output, direction, strength, start=start - 1, end=end - 1
                )
            handle = self.decoder_layers[layer].register_forward_hook(scoring_hook)
        prompt_length = int(inputs["input_ids"].shape[1])
        retained = prompt_length - (start - 1)
        try:
            with torch.inference_mode():
                try:
                    outputs = self.model(
                        **inputs, use_cache=False, logits_to_keep=retained
                    )
                    logits = outputs.logits[0, :end - start, :].float()
                except TypeError:
                    outputs = self.model(**inputs, use_cache=False)
                    logits = outputs.logits[0, start - 1:end - 1, :].float()
        finally:
            if handle is not None:
                handle.remove()
        targets = inputs["input_ids"][0, start:end]
        if logits.shape[0] != targets.shape[0] or targets.numel() == 0:
            raise RuntimeError(
                f"Answer scoring span mismatch: logits={logits.shape[0]}, targets={targets.numel()}."
            )
        token_log_probs = torch.log_softmax(logits, dim=-1).gather(
            1, targets.unsqueeze(1)
        )
        return float(token_log_probs.mean().item())

    # ------------------------------------------------------------------
    # Dual-pathway cross-modal spatial steering & diagnostic extensions
    # ------------------------------------------------------------------
    supports_dual_pathway: bool = True

    def num_attention_heads(self) -> int:
        config = getattr(self.model, "config", None)
        text_cfg = getattr(config, "text_config", config)
        return int(getattr(text_cfg, "num_attention_heads", 1))

    def visual_token_mask(self, inputs: dict[str, Any]) -> torch.Tensor:
        """Return boolean mask [1, seq_len] marking visual (image/video) tokens."""
        input_ids = inputs["input_ids"]
        mm_types = inputs.get("mm_token_type_ids")
        if isinstance(mm_types, torch.Tensor) and mm_types.shape == input_ids.shape:
            return (mm_types > 0).to(device=input_ids.device, dtype=torch.bool)
        config = getattr(self.model, "config", None)
        vis_ids = [
            getattr(config, attr, None)
            for attr in ("image_token_id", "video_token_id", "vision_token_id")
        ]
        vis_ids = [int(v) for v in vis_ids if v is not None]
        if vis_ids:
            mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for vid in vis_ids:
                mask = mask | (input_ids == vid)
            return mask
        # Conservative fallback: treat no tokens as visual if metadata is unavailable.
        return torch.zeros_like(input_ids, dtype=torch.bool)

    def collect_spatial_diagnostics(
        self,
        row: dict[str, Any],
        layers: list[int] | None = None,
    ) -> dict[str, Any]:
        """Collect visual-token pooled states, pre-answer states, and visual attention stats."""
        from strategies.spatial_diagnostics import compute_attention_diagnostics

        selected = list(self.layers if layers is None else layers)
        inputs = self.make_inputs(row)
        vis_mask = self.visual_token_mask(inputs)[0]
        visual_states: dict[int, torch.Tensor] = {}
        prompt_states: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(layer_idx: int):
            def hook(_module, _inputs, output):
                hidden = first_hidden(output)[0]
                prompt_states[layer_idx] = hidden[-1, :].detach().float().cpu()
                if bool(vis_mask.any()):
                    visual_states[layer_idx] = hidden[vis_mask, :].detach().float().mean(dim=0).cpu()
                else:
                    visual_states[layer_idx] = hidden.detach().float().mean(dim=0).cpu()
                return output
            return hook

        # Temporarily switch SDPA -> eager ONLY during fit-time diagnostic forward pass
        # so output_attentions=True returns real attention matrices without slowing generation.
        prev_attn_impl = getattr(getattr(self.model, "config", None), "_attn_implementation", None)
        text_cfg = getattr(getattr(self.model, "config", None), "text_config", None)
        prev_text_attn_impl = getattr(text_cfg, "_attn_implementation", None) if text_cfg is not None else None
        switched_to_eager = False
        if prev_attn_impl != "eager":
            try:
                if hasattr(self.model, "set_attn_implementation"):
                    self.model.set_attn_implementation("eager")
                    switched_to_eager = True
                elif getattr(self.model, "config", None) is not None:
                    self.model.config._attn_implementation = "eager"
                    if text_cfg is not None:
                        text_cfg._attn_implementation = "eager"
                    switched_to_eager = True
            except Exception:
                switched_to_eager = False

        try:
            for layer_idx in selected:
                handles.append(self.decoder_layers[layer_idx].register_forward_hook(make_hook(layer_idx)))
            with torch.inference_mode():
                try:
                    outputs = self.model(**inputs, use_cache=False, output_attentions=True)
                except TypeError:
                    outputs = self.model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
            if switched_to_eager:
                try:
                    if hasattr(self.model, "set_attn_implementation") and prev_attn_impl:
                        self.model.set_attn_implementation(prev_attn_impl)
                    elif getattr(self.model, "config", None) is not None:
                        self.model.config._attn_implementation = prev_attn_impl
                        if text_cfg is not None:
                            text_cfg._attn_implementation = prev_text_attn_impl
                except Exception:
                    pass

        attn_stats: dict[int, dict[str, Any]] = {}
        attentions = getattr(outputs, "attentions", None)
        if attentions is not None and bool(vis_mask.any()):
            for layer_idx in selected:
                if layer_idx < len(attentions) and attentions[layer_idx] is not None:
                    # Query from final pre-answer token over all visual tokens: [num_heads, num_vis]
                    layer_attn = attentions[layer_idx][0, :, -1, :][:, vis_mask].detach().float().cpu()
                    summary = compute_attention_diagnostics(layer_attn)
                    # Per-head visual mass & sink concentration for head ranking.
                    head_mass = layer_attn.clamp_min(0.0).sum(dim=-1)
                    norm_p = layer_attn.clamp_min(0.0) / head_mass.clamp_min(1e-8).unsqueeze(-1)
                    k = max(1, int(math.ceil(layer_attn.shape[1] * 0.05)))
                    head_sink = torch.topk(norm_p, k=min(k, layer_attn.shape[1]), dim=-1).values.sum(dim=-1)
                    summary["head_visual_mass"] = head_mass
                    summary["head_sink_concentration"] = head_sink
                    attn_stats[layer_idx] = summary

        return {
            "visual_states": visual_states,
            "prompt_states": prompt_states,
            "attention_stats": attn_stats,
            "attention_extraction_succeeded": bool(attn_stats),
            "attention_layers_captured": sorted(attn_stats.keys()),
            "num_visual_tokens": int(vis_mask.sum().item()),
        }

    def generate_dual_pathway(
        self,
        row: dict[str, Any],
        spec: Any,
        max_new_tokens: int = 8,
    ) -> str:
        """Generate with a DualPathwaySteeringSpec (visual + attention + gated decoder)."""
        from strategies.dual_pathway_steering import (
            DualPathwayHookManager,
            should_apply_decoder_gate,
        )

        inputs = self.make_inputs(row)
        vis_mask = self.visual_token_mask(inputs)
        apply_decoder = True
        if (
            "gated_decoder_residual" in spec.active_primitives
            and spec.gate_probe is not None
            and spec.gate_threshold is not None
            and spec.decoder_layer is not None
        ):
            state = self.collect_prompt_states(row, [int(spec.decoder_layer)])[int(spec.decoder_layer)]
            apply_decoder = should_apply_decoder_gate(state, spec.gate_probe, spec.gate_threshold)

        with DualPathwayHookManager(
            self.decoder_layers,
            spec,
            visual_mask=vis_mask,
            apply_decoder_residual=apply_decoder,
        ):
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = generated[0, prompt_length:]
        return self.processor.decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def score_completion_dual_pathway(
        self,
        row: dict[str, Any],
        completion: str,
        spec: Any,
    ) -> float:
        """Mean teacher-forced answer log-probability under a DualPathwaySteeringSpec."""
        from strategies.dual_pathway_steering import DualPathwayHookManager

        inputs = self.make_inputs(row, assistant_completion=completion)
        start, end = self._answer_span(row, inputs, completion)
        if start < 1:
            raise RuntimeError("Answer span has no preceding context token for causal scoring.")
        vis_mask = self.visual_token_mask(inputs)
        prompt_length = int(inputs["input_ids"].shape[1])
        retained = prompt_length - (start - 1)
        with DualPathwayHookManager(
            self.decoder_layers,
            spec,
            visual_mask=vis_mask,
            decoder_start=start - 1,
            decoder_end=end - 1,
            apply_decoder_residual=True,
        ):
            with torch.inference_mode():
                try:
                    outputs = self.model(**inputs, use_cache=False, logits_to_keep=retained)
                    logits = outputs.logits[0, : end - start, :].float()
                except TypeError:
                    outputs = self.model(**inputs, use_cache=False)
                    logits = outputs.logits[0, start - 1 : end - 1, :].float()
        targets = inputs["input_ids"][0, start:end]
        token_log_probs = torch.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1))
        return float(token_log_probs.mean().item())


def load_rows(path: Path, question_type: str) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    normalized = []
    for index, row in enumerate(rows):
        row = dict(row)
        row.setdefault("id", f"{row.get('scene_name', 'row')}_{index}")
        if row.get("question_type", question_type) == question_type:
            if "answer" not in row and "ground_truth" in row:
                row["answer"] = row["ground_truth"]
            if (
                not (row.get("video") or row.get("video_path"))
                and row.get("dataset")
                and row.get("scene_name")
            ):
                row["video"] = str(Path(row["dataset"]) / f"{row['scene_name']}.mp4")
            for key in ("question", "answer"):
                if key not in row:
                    raise ValueError(f"Row {row['id']} is missing {key!r}.")
            normalized.append(row)
    return normalized


def sample_experiment_rows(
    rows: list[dict[str, Any]], total_samples: int, seed: int
) -> list[dict[str, Any]]:
    """Sample the fixed-size experiment pool before any steering/evaluation."""
    if total_samples <= 0:
        raise ValueError("total_samples must be positive.")
    if len(rows) < total_samples:
        raise ValueError(
            f"Need at least {total_samples} task rows, but found {len(rows)}."
        )
    return random.Random(seed).sample(rows, total_samples)


def split_rows(
    rows: list[dict[str, Any]],
    calibration_size: int,
    seed: int,
    group_column: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    if group_column:
        if not all(group_column in row for row in rows):
            raise ValueError(
                f"--group-column {group_column!r} requested but not present in all rows."
            )
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(str(row[group_column]), []).append(row)
        keys = list(groups)
        rng.shuffle(keys)

        # Find an exact-size subset of whole scenes for calibration. This keeps
        # every selected scene entirely on one side of the 50/100 split.
        reachable: dict[int, list[str]] = {0: []}
        for key in keys:
            group_size = len(groups[key])
            for total, chosen in list(reachable.items()):
                new_total = total + group_size
                if new_total <= calibration_size and new_total not in reachable:
                    reachable[new_total] = chosen + [key]
            if calibration_size in reachable:
                break
        if calibration_size not in reachable:
            raise ValueError(
                "Cannot form exactly the requested calibration size using whole "
                "groups from the sampled experiment pool. Try another --seed or "
                "omit --group-column for row-level splitting."
            )
        calibration_keys = set(reachable[calibration_size])
        calibration = [
            row for row in rows if str(row[group_column]) in calibration_keys
        ]
        heldout = [
            row for row in rows if str(row[group_column]) not in calibration_keys
        ]
        return calibration, heldout

    shuffled = list(rows)
    rng.shuffle(shuffled)
    return shuffled[:calibration_size], shuffled[calibration_size:]


def dump_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="150-example experiment: 50-shot CAS construction plus 100 held-out evaluation."
    )
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("runs/vsi_cas"))
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--question-type", default="object_counting")
    parser.add_argument("--total-samples", type=int, default=150)
    parser.add_argument("--calibration-size", type=int, default=50)
    parser.add_argument("--search-validation-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 30])
    parser.add_argument(
        "--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4]
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--group-column",
        default=None,
        help="Optional scene/group column for strict group-disjoint calibration split.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data_jsonl, args.question_type)
    experiment_rows = sample_experiment_rows(
        rows, args.total_samples, args.seed
    )
    calibration, heldout = split_rows(
        experiment_rows, args.calibration_size, args.seed + 1, args.group_column
    )
    expected_heldout = args.total_samples - args.calibration_size
    if (
        len(calibration) != args.calibration_size
        or len(heldout) != expected_heldout
    ):
        raise ValueError(
            f"Expected {args.calibration_size} calibration and {expected_heldout} "
            f"held-out rows; got {len(calibration)} and {len(heldout)}."
        )
    if not 0 < args.search_validation_size < args.calibration_size:
        raise ValueError("search-validation-size must be between 1 and calibration-size-1.")

    calibration_ids = {str(row["id"]) for row in calibration}
    heldout_ids = {str(row["id"]) for row in heldout}
    group_overlap = None
    if all("scene_name" in row for row in experiment_rows):
        calibration_scenes = {str(row["scene_name"]) for row in calibration}
        heldout_scenes = {str(row["scene_name"]) for row in heldout}
        group_overlap = len(calibration_scenes & heldout_scenes)

    (args.out / "split.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "question_type": args.question_type,
                "source_task_rows": len(rows),
                "experiment_sample_size": len(experiment_rows),
                "unused_source_rows": len(rows) - len(experiment_rows),
                "calibration_size": len(calibration),
                "heldout_size": len(heldout),
                "calibration_ids": sorted(calibration_ids),
                "heldout_ids": sorted(heldout_ids),
                "scene_overlap_count": group_overlap,
                "group_column": args.group_column,
                "protocol_warning": (
                    "Calibration examples are sampled from the supplied benchmark "
                    "test split. This is test-adapted evaluation, not an untouched "
                    "official test score."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    runner = QwenVSI(args.model, args.video_root, args.num_frames, args.layers)

    # 1) Baseline on the 50 calibration examples. These predictions define hard
    # negatives when wrong; already-correct rows receive a nearby numeric foil.
    calibration_baseline = []
    pair_specs: dict[str, tuple[str, str]] = {}
    for row in tqdm(calibration, desc="Calibration baseline"):
        prediction = runner.generate(row, max_new_tokens=args.max_new_tokens)
        record = {**row, "prediction": prediction}
        calibration_baseline.append(record)
        target = parse_number(row["answer"])
        if target is None:
            raise ValueError(
                f"CAS MVP currently expects numeric answers; got {row['answer']!r} "
                f"for row {row['id']}."
            )
        baseline_number = parse_number(prediction)
        negative = make_negative_answer(
            target, baseline_number, args.seed + len(pair_specs)
        )
        pair_specs[str(row["id"])] = (format_number(target), negative)
    dump_jsonl(args.out / "calibration_baseline.jsonl", calibration_baseline)

    # 2) Collect positive/negative teacher-forced final-turn states for each layer.
    # First 40 (by default) construct candidate directions; final 10 select layer/alpha.
    pair_states: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    pair_records = []
    for row in tqdm(calibration, desc="Contrastive activation collection"):
        positive, negative = pair_specs[str(row["id"])]
        states = runner.collect_pair_states(row, positive, negative)
        pair_states[str(row["id"])] = states
        pair_records.append(
            {
                "id": row["id"],
                "positive_completion": positive,
                "negative_completion": negative,
                "negative_source": (
                    "baseline_wrong_answer"
                    if parse_number(calibration_baseline[len(pair_records)]["prediction"])
                    != parse_number(row["answer"])
                    else "nearby_counterfactual"
                ),
            }
        )
    dump_jsonl(args.out / "contrastive_pairs.jsonl", pair_records)

    fit_rows = calibration[: len(calibration) - args.search_validation_size]
    validation_rows = calibration[len(calibration) - args.search_validation_size :]
    fit_ids = [str(row["id"]) for row in fit_rows]
    directions: dict[int, torch.Tensor] = {}
    for layer in args.layers:
        directions[layer] = average_contrast(
            [pair_states[row_id][layer] for row_id in fit_ids]
        )

    baseline_by_id = {
        str(row["id"]): row for row in calibration_baseline
    }
    validation_baseline = [
        baseline_by_id[str(row["id"])] for row in validation_rows
    ]
    validation_baseline_metrics = compute_metrics(validation_baseline)

    # 3) Search layer and strength only on the internal calibration validation fold.
    search_results = []
    for layer in args.layers:
        for strength in args.strengths:
            steered_rows = []
            for row in tqdm(
                validation_rows,
                desc=f"Search layer={layer} strength={strength}",
                leave=False,
            ):
                prediction = runner.generate(
                    row,
                    layer=layer,
                    direction=directions[layer],
                    strength=strength,
                    max_new_tokens=args.max_new_tokens,
                )
                steered_rows.append({**row, "prediction": prediction})
            result = {
                "layer": layer,
                "strength": strength,
                **compute_metrics(steered_rows),
            }
            search_results.append(result)
    dump_jsonl(args.out / "search_results.jsonl", search_results)

    best = max(
        search_results,
        key=lambda item: (
            float(item["mra"]),
            float(item["exact_match"]),
            -float(item["strength"]),
        ),
    )
    enabled = float(best["mra"]) > float(validation_baseline_metrics["mra"])
    selected_layer = int(best["layer"]) if enabled else None
    selected_strength = float(best["strength"]) if enabled else 0.0

    # 4) Refit the selected direction on all 50 calibration examples.
    final_vectors = {
        layer: average_contrast(
            [pair_states[str(row["id"])][layer] for row in calibration]
        )
        for layer in args.layers
    }
    if enabled:
        selected_direction = final_vectors[selected_layer]
    else:
        selected_direction = None

    torch.save(
        {layer: vector.cpu() for layer, vector in final_vectors.items()},
        args.out / "contrastive_directions.pt",
    )
    torch.save(
        {
            "layer": selected_layer,
            "strength": selected_strength,
            "direction": (
                selected_direction.cpu() if selected_direction is not None else None
            ),
            "model": args.model,
            "task": args.question_type,
        },
        args.out / "selected_steering.pt",
    )

    policy = {
        "method": "Contrastive Activation Steering (CAA-style)",
        "model": args.model,
        "task": args.question_type,
        "total_experiment_samples": args.total_samples,
        "heldout_evaluation_size": len(heldout),
        "calibration_size": args.calibration_size,
        "fit_size_for_search": len(fit_rows),
        "search_validation_size": len(validation_rows),
        "candidate_layers": args.layers,
        "candidate_strengths": args.strengths,
        "selected_layer": selected_layer,
        "selected_strength": selected_strength,
        "enabled": enabled,
        "activation_site": "Qwen3-VL language decoder layer output, final token",
        "contrast_state": "final assistant-turn token under teacher forcing",
        "negative_policy": (
            "baseline wrong numeric answer; otherwise deterministic adjacent "
            "numeric counterfactual"
        ),
        "validation_baseline": validation_baseline_metrics,
        "best_validation_action": best,
        "note": (
            "This is a static task-level CAS policy. Per-instance dynamic gating "
            "with a probe/bandit is a later milestone."
        ),
    }
    (args.out / "policy.json").write_text(
        json.dumps(policy, indent=2), encoding="utf-8"
    )

    # 5) Evaluate both baseline and selected CAS policy on the held-out rows.
    heldout_baseline = []
    heldout_steered = []
    for row in tqdm(heldout, desc="Held-out evaluation"):
        baseline_prediction = runner.generate(
            row, max_new_tokens=args.max_new_tokens
        )
        heldout_baseline.append({**row, "prediction": baseline_prediction})
        if enabled and selected_direction is not None:
            steered_prediction = runner.generate(
                row,
                layer=selected_layer,
                direction=selected_direction,
                strength=selected_strength,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            steered_prediction = baseline_prediction
        heldout_steered.append({**row, "prediction": steered_prediction})

    dump_jsonl(args.out / "heldout_baseline.jsonl", heldout_baseline)
    dump_jsonl(args.out / "heldout_steered.jsonl", heldout_steered)
    baseline_metrics = compute_metrics(heldout_baseline)
    steered_metrics = compute_metrics(heldout_steered)
    report = {
        "heldout_baseline": baseline_metrics,
        "heldout_steered": steered_metrics,
        "delta_mra": float(steered_metrics["mra"]) - float(baseline_metrics["mra"]),
        "delta_exact_match": (
            float(steered_metrics["exact_match"])
            - float(baseline_metrics["exact_match"])
        ),
        "selected_policy_enabled": enabled,
        "protocol_warning": (
            "The 50 calibration items and 100 held-out items are sampled from the supplied benchmark test "
            "split. The 100 held-out items are not used for adaptation, but the result is "
            "not an untouched official benchmark score."
        ),
    }
    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
