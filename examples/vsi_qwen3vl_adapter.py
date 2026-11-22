"""Qwen3-VL VSI-Bench adapter for Auto Steering Agent v1."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scripts.run_vsi import QwenVSI, format_number, make_negative_answer, parse_number
from steering_toolbox.policy import FrozenSteeringPolicy
from steering_toolbox.runtime import generate_with_frozen_policy


class Qwen3VLVSIAdapter:
    def __init__(self, args, profile):
        self.profile = profile
        self.model_revision = args.model_revision
        self.candidate_layers = tuple(args.layers)
        self.max_new_tokens = int(args.max_new_tokens)
        self.question_type = args.question_type
        self.runner = QwenVSI(
            args.model,
            Path(args.video_root),
            int(args.num_frames),
            list(self.candidate_layers),
            model_revision=args.model_revision,
        )

    def prepare_records(self, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared = []
        for source in records:
            row = dict(source)
            if self.question_type and row.get("question_type") != self.question_type:
                continue
            row.setdefault("question", row.get("input"))
            row.setdefault("answer", row.get("target"))
            row["target"] = row.get("target", row.get("answer"))
            if not row.get("video") and row.get("video_path"):
                row["video"] = row["video_path"]
            if not row.get("video") and row.get("dataset") and row.get("scene_name"):
                row["video"] = str(Path(str(row["dataset"])) / f"{row['scene_name']}.mp4")
            if not row.get("video"):
                raise ValueError(
                    f"VSI row {row.get('id')} needs video/video_path or dataset + scene_name."
                )
            prepared.append(row)
        if not prepared:
            raise ValueError(
                f"No VSI rows match question_type={self.question_type!r}."
            )
        return prepared

    def target_by_layer(self, layers: Sequence[int]) -> Mapping[int, str]:
        missing = sorted(set(layers) - set(self.runner.layer_targets))
        if missing:
            raise ValueError(f"Qwen3VLSIAdapter was not initialized for layers {missing}.")
        return {int(layer): self.runner.layer_targets[int(layer)] for layer in layers}

    def predict(
        self, row: Mapping[str, Any], policy: FrozenSteeringPolicy | None = None
    ) -> str:
        inputs = self.runner.make_inputs(dict(row))
        generation_kwargs = {
            **inputs,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "use_cache": True,
        }
        with torch.inference_mode():
            if policy is not None and policy.enabled:
                generated = generate_with_frozen_policy(
                    self.runner.model,
                    self.runner.steering_adapter,
                    policy,
                    model_id=self.profile.model_id,
                    model_revision=self.model_revision,
                    request_id=str(row.get("id", "")) or None,
                    **generation_kwargs,
                )
            else:
                generated = self.runner.model.generate(**generation_kwargs)
        prompt_length = inputs["input_ids"].shape[1]
        return self.runner.processor.decode(
            generated[0, prompt_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def score(self, prediction: Any, row: Mapping[str, Any]) -> float:
        predicted_number = parse_number(prediction)
        target_number = parse_number(row.get("target", row.get("answer")))
        if target_number is None:
            raise ValueError(f"VSI row {row.get('id')} has a non-numeric target.")
        if predicted_number is None:
            return 0.0
        if abs(target_number) < 1e-12:
            return float(abs(predicted_number) < 1e-8)
        relative_error = abs(predicted_number - target_number) / abs(target_number)
        return sum(
            relative_error <= tolerance / 100.0 + 1e-12
            for tolerance in range(5, 51, 5)
        ) / 10.0

    def contrastive_answers(
        self, row: Mapping[str, Any], baseline_prediction: Any, seed: int
    ) -> tuple[str, str]:
        target = parse_number(row.get("target", row.get("answer")))
        if target is None:
            raise ValueError(f"VSI row {row.get('id')} has a non-numeric target.")
        negative = make_negative_answer(target, parse_number(baseline_prediction), seed)
        return format_number(target), negative

    def collect_pair_states(
        self,
        row: Mapping[str, Any],
        positive_completion: str,
        negative_completion: str,
        target_by_layer: Mapping[int, str],
    ) -> Mapping[int, tuple[torch.Tensor, torch.Tensor]]:
        captured = self.runner.collect_pair_states(
            dict(row), positive_completion, negative_completion
        )
        missing = sorted(set(target_by_layer) - set(captured))
        if missing:
            raise RuntimeError(f"Qwen3-VL activation capture missed layers {missing}.")
        return captured


def build_adapter(args, profile):
    """Factory loaded by auto_steering_agent.cli via --adapter."""
    return Qwen3VLVSIAdapter(args, profile)
