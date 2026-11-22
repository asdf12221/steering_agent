"""Bridge the previous task adapters to the upstream AutoSteeringAgent."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/steering_agent-8b92cb2"
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "scripts")]

import torch
from auto_steering_agent import AutoSteeringAgent
from steering_toolbox.adapters import HuggingFaceHookAdapter
from steering_toolbox.runtime import generate_with_frozen_policy
from steering_toolbox.task_adapter import DatasetSchema, TaskProfile, split_experiment_records
from run_frozen_multitask import (
    TASKS, LAYERS, STRENGTHS, collect, load, module_targets, numeric_mra,
    make_negative_answer, format_number, parse_number, spatial_correct, additional_correct, write_json,
)

REVISION = "8b92cb2de81afaab06c364d7e206933305777c27"
OLD = ROOT / "results/frozen-toolbox-multitask-20261122/seed-42"


class Adapter:
    candidate_layers = LAYERS
    model_revision = None

    def __init__(self, args, runner, source):
        self.runner = runner
        self.task = args.dataset
        self.numeric = self.task in ("vsi", "cv")
        self.max_tokens = 24 if self.task == "ssi" else 4
        self.profile = TaskProfile(
            task_name=self.task, model_id=args.model, metric_name="MRA" if self.numeric else "exact_accuracy",
            schema=DatasetSchema(group_field="source_group"),
            metadata={"dataset_source": str(source), "upstream_revision": REVISION,
                      "generation_limit": self.max_tokens},
        )
        self.adapter = HuggingFaceHookAdapter(runner.model)
        self.input_id = None
        self.inputs = None
        self.calls = 0

    def target_by_layer(self, layers):
        return module_targets(self.runner, layers)

    def inputs_for(self, row):
        if self.input_id != row["id"]:
            self.inputs = self.runner.make_inputs(row)
            self.input_id = row["id"]
        return self.inputs

    def predict(self, row, policy=None):
        inputs = self.inputs_for(row)
        kwargs = dict(**inputs, do_sample=False, use_cache=True, max_new_tokens=self.max_tokens)
        with torch.inference_mode():
            if policy is None or not policy.enabled:
                output = self.runner.model.generate(**kwargs)
            else:
                output = generate_with_frozen_policy(
                    self.runner.model, self.adapter, policy, model_id=self.profile.model_id,
                    request_id=str(row["id"]), **kwargs,
                )
        self.calls += 1
        if self.calls % 100 == 0:
            print(f"{self.task} generated {self.calls} predictions across all stages", flush=True)
        return self.runner.processor.decode(
            output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def score(self, prediction, row):
        if self.numeric:
            return numeric_mra(prediction, row["answer"])
        return float((additional_correct if "format" in row else spatial_correct)(prediction, row))

    def contrastive_answers(self, row, baseline, seed):
        if self.numeric:
            target = parse_number(row["answer"])
            return format_number(target), make_negative_answer(target, parse_number(baseline), seed)
        target = row["answer"]
        return target, target[1:] + target[:1] if self.task == "ssi" else ("B" if target == "A" else "A")

    def collect_pair_states(self, row, positive, negative, target_by_layer):
        inputs = self.inputs_for(row)
        pos = collect(self.runner, self.adapter, inputs, positive, target_by_layer)
        neg = collect(self.runner, self.adapter, inputs, negative, target_by_layer)
        return {l: (pos[l], neg[l]) for l in target_by_layer}


def locked_split(rows, **kwargs):
    """Keep the official FlowBench test and all linked sources in final test."""
    locked = {r["source_group"] for r in rows if r.get("official_split") == "test"}
    selected = split_experiment_records([r for r in rows if r["source_group"] not in locked], **kwargs)
    if not locked:
        return selected
    added = [r for r in rows if r["source_group"] in locked]
    final = selected.test + added
    return replace(selected, test=final, manifest={
        **selected.manifest, "source_count": len(rows), "assigned_count": len(rows),
        "final_test_size": len(final), "final_test_ids": sorted(str(r["id"]) for r in final),
        "official_test_rows_in_final": sum(r.get("official_split") == "test" for r in final),
        "official_test_group_policy": "all linked source groups reserved for final test",
    })


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full evaluation.")
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    rows, images, source, video_root, factory = load(args.dataset, args.data_root)
    expected = json.loads((OLD / args.dataset / "protocol.json").read_text())["ids"]
    split = locked_split(rows, seed=42, group_field="source_group")
    parts = dict(fit=split.fit, selection=split.parameter_selection,
                 validation=split.independent_validation, test=split.test)
    actual = {k: [str(r["id"]) for r in v] for k, v in parts.items()}
    if actual != expected:
        raise ValueError(f"Sample IDs/order do not match previous campaign for {args.dataset}")
    groups = [{r["source_group"] for r in v} for v in parts.values()]
    if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i)):
        raise ValueError("Source groups overlap")
    print(f"{args.dataset} matched previous split ({[len(v) for v in parts.values()]})", flush=True)
    runner = factory(args.model, video_root / "videos")
    runner.images = images
    adapter = Adapter(args, runner, source)
    print(f"{args.dataset} model loaded on {runner.device}: {torch.cuda.get_device_name()}", flush=True)
    if runner.device.type != "cuda":
        raise RuntimeError("Model is not running on CUDA")
    agent = AutoSteeringAgent(seed=42, layers=LAYERS, strengths=STRENGTHS,
                             strategies="auto", experiment_budget=32)
    # The upstream API does not expose a reserved-test field. Supply the audited
    # splitter only for FlowBench; policy selection and scoring remain upstream.
    if args.dataset == "flow":
        with patch("auto_steering_agent.agent.split_experiment_records", locked_split):
            result = agent.optimize(rows, adapter, args.out)
    else:
        result = agent.optimize(rows, adapter, args.out)
    old_rows = {str(x["id"]): x for x in map(json.loads, (OLD / args.dataset / "test.jsonl").read_text().splitlines())}
    new_rows = list(map(json.loads, (args.out / "final_test.jsonl").read_text().splitlines()))
    if [x["id"] for x in new_rows] != expected["test"]:
        raise ValueError("Final predictions do not match audited sample order")
    by_id = {str(r["id"]): r for r in split.test}
    exacts = []
    for item in new_rows:
        row = by_id[item["id"]]
        old = old_rows[item["id"]]
        def exact(value):
            return parse_number(value) == parse_number(row["answer"]) if adapter.numeric else bool(adapter.score(value, row))
        exacts.append([exact(old["steered"]), exact(item["baseline_prediction"]), exact(item["steered_prediction"])])
    n = len(new_rows)
    summary = dict(task=args.dataset, upstream=REVISION, n=n, metric=adapter.profile.metric_name,
                   runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   prior_policy=sum(adapter.score(old_rows[r["id"]]["steered"], by_id[r["id"]]) for r in new_rows)/n,
                   baseline=sum(r["baseline_metric"] for r in new_rows)/n,
                   candidate=sum(r["steered_metric"] for r in new_rows)/n,
                   deployable=result.deployable, candidate_enabled=result.policy.enabled,
                   exact=dict(zip(("prior_policy", "baseline", "candidate"), (sum(v)/n for v in zip(*exacts)))),
                   baseline_text_matches=sum(r["baseline_prediction"]==old_rows[r["id"]]["baseline"] for r in new_rows))
    summary["deployed"] = summary["candidate"] if result.deployable else summary["baseline"]
    summary["exact"]["deployed"] = summary["exact"]["candidate"] if result.deployable else summary["exact"]["baseline"]
    write_json(args.out / "comparison.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=TASKS)
    parser.add_argument("--data-root", type=Path, default=ROOT.parents[1] / "datasets")
    parser.add_argument("--model", default=str(ROOT.parent / "image-token-selector/models/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    run(parser.parse_args())
