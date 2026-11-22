"""CLI for steering discovery, dataset splitting and policy inspection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends import available_backends
from .catalog import get_method, list_methods
from .policy import FrozenSteeringPolicy
from .task_adapter import DatasetSchema, load_records, split_experiment_records


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(prog="steering-toolbox")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="List steering methods")
    listing.add_argument("--modality", choices=("LLM", "VLM"))
    listing.add_argument("--status", choices=("native", "adapter", "reference"))

    show = sub.add_parser("show", help="Show one method")
    show.add_argument("name")

    sub.add_parser("backends", help="Check optional backend availability")

    dataset = sub.add_parser("dataset", help="Dataset utilities")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)
    split = dataset_sub.add_parser(
        "split", help="Create 50-fit / 50-selection / 100-validation / remaining-test splits"
    )
    split.add_argument("--path", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--format", choices=("jsonl", "json", "csv"))
    split.add_argument("--records-key", default=None)
    split.add_argument("--input-field", default="question")
    split.add_argument("--target-field", default="answer")
    split.add_argument("--id-field", default="id")
    split.add_argument("--group-field", default=None)
    split.add_argument("--direction-fit-size", type=int, default=50)
    split.add_argument("--parameter-selection-size", type=int, default=50)
    split.add_argument("--independent-validation-size", type=int, default=100)
    split.add_argument("--seed", type=int, default=42)

    policy = sub.add_parser("policy", help="Inspect a saved frozen policy")
    policy_sub = policy.add_subparsers(dest="policy_command", required=True)
    inspect = policy_sub.add_parser("inspect", help="Print policy metadata")
    inspect.add_argument("directory", type=Path)

    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps(list_methods(modality=args.modality, status=args.status), indent=2))
    elif args.command == "show":
        print(json.dumps(get_method(args.name), indent=2))
    elif args.command == "backends":
        print(json.dumps(available_backends(), indent=2))
    elif args.command == "dataset":
        schema = DatasetSchema(
            input_field=args.input_field,
            target_field=args.target_field,
            id_field=args.id_field,
            group_field=args.group_field,
        )
        records = load_records(
            args.path, schema=schema, format=args.format, records_key=args.records_key
        )
        splits = split_experiment_records(
            records,
            direction_fit_size=args.direction_fit_size,
            parameter_selection_size=args.parameter_selection_size,
            independent_validation_size=args.independent_validation_size,
            seed=args.seed,
            group_field=args.group_field,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(args.out / "direction_fit.jsonl", splits.fit)
        _write_jsonl(args.out / "parameter_selection.jsonl", splits.parameter_selection)
        _write_jsonl(
            args.out / "independent_validation.jsonl", splits.independent_validation
        )
        _write_jsonl(args.out / "final_test.jsonl", splits.test)
        (args.out / "split.json").write_text(
            json.dumps(splits.manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(splits.manifest, indent=2))
    elif args.command == "policy":
        frozen = FrozenSteeringPolicy.load(args.directory)
        print(json.dumps({
            "task_name": frozen.task_name,
            "model_id": frozen.model_id,
            "model_revision": frozen.model_revision,
            "method": frozen.method,
            "target": frozen.target,
            "layer": frozen.layer,
            "strength": frozen.strength,
            "enabled": frozen.enabled,
            "positions": frozen.positions,
            "metric_name": frozen.metric_name,
            "selection_metrics": frozen.selection_metrics,
            "metadata": frozen.metadata,
        }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
