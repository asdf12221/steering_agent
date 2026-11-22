"""Command-line entry point for plugin-based Auto Steering runs."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from steering_toolbox.task_adapter import DatasetSchema, TaskProfile, load_records

from .agent import AutoSteeringAgent


def _load_factory(spec: str):
    if ":" not in spec:
        raise ValueError("--adapter must use the form package.module:factory")
    module_name, factory_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise ValueError(f"Adapter factory {factory_name!r} is not callable in {module_name!r}.")
    return factory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automatically search task-level Steering policies with a fixed 50/50/100/remainder protocol."
    )
    parser.add_argument("--data", type=Path, required=True, help="JSONL, JSON or CSV task data.")
    parser.add_argument("--adapter", required=True, help="Python plugin factory: module:function.")
    parser.add_argument("--task", required=True, help="Task name.")
    parser.add_argument("--model", required=True, help="Model ID or local model path.")
    parser.add_argument("--modality", choices=("LLM", "VLM"), default="VLM")
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--lower-is-better", action="store_true")
    parser.add_argument("--input-field", default="question")
    parser.add_argument("--target-field", default="answer")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--group-field", default=None)
    parser.add_argument("--records-key", default=None)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 30])
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--strategies", default="auto", help="auto or comma-separated method IDs.")
    parser.add_argument("--experiment-budget", type=int, default=32)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--direction-repeats", type=int, default=5)
    parser.add_argument("--direction-sample-fraction", type=float, default=0.8)
    parser.add_argument("--min-direction-cosine", type=float, default=None)
    parser.add_argument("--min-selection-gain", type=float, default=0.0)
    parser.add_argument("--min-validation-gain", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    # Common optional arguments consumed by the supplied Qwen3-VL VSI plugin.
    parser.add_argument("--video-root", type=Path, default=Path("."))
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--question-type", default=None)
    parser.add_argument("--task-description", default="")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    schema = DatasetSchema(
        input_field=args.input_field,
        target_field=args.target_field,
        id_field=args.id_field,
        group_field=args.group_field,
    )
    profile = TaskProfile(
        task_name=args.task,
        model_id=args.model,
        modality=args.modality,
        metric_name=args.metric,
        higher_is_better=not args.lower_is_better,
        schema=schema,
        metadata={"task_description": args.task_description},
    )
    records = load_records(
        args.data,
        schema=schema,
        records_key=args.records_key,
    )
    adapter = _load_factory(args.adapter)(args, profile)
    requested = (
        "auto" if args.strategies.strip().casefold() == "auto"
        else [value.strip() for value in args.strategies.split(",") if value.strip()]
    )
    agent = AutoSteeringAgent(
        seed=args.seed,
        layers=args.layers,
        strengths=args.strengths,
        strategies=requested,
        experiment_budget=args.experiment_budget,
        n_bootstrap=args.n_bootstrap,
        min_selection_gain=args.min_selection_gain,
        min_validation_gain=args.min_validation_gain,
        direction_repeats=args.direction_repeats,
        direction_sample_fraction=args.direction_sample_fraction,
        min_direction_cosine=args.min_direction_cosine,
    )
    result = agent.optimize(
        records,
        adapter,
        args.out,
        group_field=args.group_field,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
