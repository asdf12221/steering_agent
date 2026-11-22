"""Run frozen CAA experiments across task pools through Steering Toolbox APIs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

import torch
from run_vsi import make_negative_answer, format_number, parse_number
from run_counting_cas_v2 import load_dataset as load_counting
from run_counting_full import FullRunner
from run_spatial_cas_v2 import SpatialRunner, load_spatial, correct as spatial_correct
from run_transfer_cas_v2 import TransferRunner, load_transfer
from run_additional_cas_v2 import Runner, load_dataset as load_additional, correct as additional_correct
from run_frozen_vsi import module_targets, numeric_mra, write_json
from steering_toolbox import __version__ as TOOLBOX_VERSION
from steering_toolbox.adapters import HuggingFaceHookAdapter
from steering_toolbox.construction import FrozenPolicyBuilder
from steering_toolbox.policy import FrozenSteeringPolicy, paired_score_report, validate_frozen_policy
from steering_toolbox.runtime import generate_with_frozen_policy
from steering_toolbox.task_adapter import split_experiment_records

TASKS = ("vsi", "cv", "3dsr", "spacecast", "flow", "depth", "distance",
         "mmsi", "ssi", "mmvp", "perception", "multihop")
LAYERS = (8, 16, 24, 30)
STRENGTHS = (.05, .1, .2, .4)


def load(task, root):
    if task in ("vsi", "cv"):
        return (*load_counting(task, root), FullRunner)
    if task in ("3dsr", "spacecast"):
        return (*load_spatial(task, root), SpatialRunner)
    if task in ("flow", "depth", "distance", "mmsi"):
        return (*load_transfer(task, root), TransferRunner)
    return (*load_additional(task, root), Runner)


def split_task(rows, seed, smoke):
    locked = {r["source_group"] for r in rows if r.get("official_split") == "test"}
    pool = [r for r in rows if r["source_group"] not in locked]
    splits = split_experiment_records(
        pool, seed=seed, group_field="source_group",
        **(dict(direction_fit_size=2, parameter_selection_size=2,
                independent_validation_size=2) if smoke else {}),
    )
    parts = dict(fit=splits.fit, selection=splits.parameter_selection,
                 validation=splits.independent_validation,
                 test=splits.test + [r for r in rows if r["source_group"] in locked])
    if smoke:
        parts["test"] = parts["test"][:2]
    ids = [str(r["id"]) for split in parts.values() for r in split]
    assert len(ids) == len(set(ids)) and (smoke or len(ids) == len(rows))
    groups = [{r["source_group"] for r in split} for split in parts.values()]
    assert not any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i))
    return parts, sum(r.get("official_split") == "test" for r in parts["test"])


def collect(runner, adapter, inputs, completion, target_by_layer):
    """Teacher-force a completion and capture target states through Toolbox."""
    inputs = dict(inputs)
    ids = runner.processor.tokenizer(
        str(completion), add_special_tokens=False, return_tensors="pt"
    )["input_ids"].to(runner.device)
    if "position_ids" in inputs:
        raise ValueError("Cannot append to an explicitly positioned prompt.")
    inputs["input_ids"] = torch.cat((inputs["input_ids"], ids), dim=1)
    for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if key in inputs:
            extension = inputs[key].new_full(
                ids.shape, int(key == "attention_mask")
            )
            inputs[key] = torch.cat((inputs[key], extension), dim=1)

    targets = list(target_by_layer.values())
    with adapter.capture(
        targets, positions="last", only_first_forward=True, to_cpu=True
    ) as captured:
        with torch.inference_mode():
            runner.model(**inputs, use_cache=False, logits_to_keep=1)

    missing = [target for target in targets if not captured[target]]
    if missing:
        raise RuntimeError(f"Toolbox activation capture missed targets: {missing}")
    return {
        layer: captured[target][0][0].detach().float().cpu()
        for layer, target in target_by_layer.items()
    }


def run(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rows, images, source, video_root, factory = load(args.dataset, args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        parts, n_official = split_task(rows, args.seed, args.smoke)
    except ValueError as exc:
        write_json(args.out / "split_error.json", dict(task=args.dataset, rows=len(rows), error=str(exc)))
        raise
    layers = (16,) if args.smoke else tuple(args.layers)
    strengths = (.1,) if args.smoke else tuple(args.strengths)
    numeric = args.dataset in ("vsi", "cv")
    max_tokens = 24 if args.dataset == "ssi" else 4
    metric_name = "MRA" if numeric else "exact_accuracy"
    manifest = dict(task=args.dataset, seed=args.seed, source=str(source), model=args.model,
                    toolbox_version=TOOLBOX_VERSION,
                    toolbox_runtime_api="generate_with_frozen_policy",
                    layers=list(layers), strengths=list(strengths),
                    metric=metric_name, max_new_tokens=max_tokens, smoke=args.smoke,
                    official_test_rows_in_final=n_official,
                    counts={k: len(v) for k, v in parts.items()},
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    ids={k: [str(r["id"]) for r in v] for k, v in parts.items()})
    path = args.out / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Existing protocol differs; choose a new output directory.")
    write_json(path, manifest)
    print(args.dataset, manifest["counts"], flush=True)
    if args.prepare_only:
        return
    if (args.out / "metrics.json").exists():
        return
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires CUDA. Use --smoke for a CPU execution check.")
    runner = factory(args.model, video_root / "videos")
    runner.images = images
    targets = module_targets(runner, layers)
    adapter = HuggingFaceHookAdapter(runner.model)

    def generate(inputs, policy=None, request_id=None):
        generation_kwargs = dict(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=max_tokens,
        )
        with torch.inference_mode():
            if policy is None:
                output = runner.model.generate(**generation_kwargs)
            else:
                output = generate_with_frozen_policy(
                    runner.model,
                    adapter,
                    policy,
                    model_id=args.model,
                    request_id=request_id,
                    **generation_kwargs,
                )
        return runner.processor.decode(
            output[0, inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    def exact(text, row):
        if numeric:
            return parse_number(text) == parse_number(row["answer"])
        return (additional_correct if "format" in row else spatial_correct)(text, row)

    def score(text, row):
        return numeric_mra(text, row["answer"]) if numeric else float(exact(text, row))

    def completions(row, baseline, index):
        if numeric:
            target = parse_number(row["answer"])
            return format_number(target), make_negative_answer(target, parse_number(baseline),
                                                              args.seed + index)
        answer = row["answer"]
        return answer, answer[1:] + answer[:1] if args.dataset == "ssi" else (
            "B" if answer == "A" else "A")

    fit = {l: ([], []) for l in layers}
    with (args.out / "fit_baseline.jsonl").open("w") as stream:
        for index, row in enumerate(parts["fit"]):
            inputs = runner.make_inputs(row)
            baseline = generate(inputs)
            positive, negative = completions(row, baseline, index)
            for j, completion in enumerate((positive, negative)):
                for l, state in collect(runner, adapter, inputs, completion, targets).items():
                    fit[l][j].append(state)
            stream.write(json.dumps(dict(id=row["id"], baseline=baseline,
                                         positive=positive, negative=negative)) + "\n")
            print(f"fit {index + 1}/{len(parts['fit'])}", flush=True)

    def predictions(records, policy=None):
        return [
            generate(runner.make_inputs(row), policy, request_id=str(row["id"]))
            for row in records
        ]

    selection = parts["selection"]
    selection_base = predictions(selection)

    def candidate_scores(candidate, records):
        policy = FrozenSteeringPolicy(args.dataset, args.model, candidate.method,
                                     candidate.target, candidate.layer, candidate.strength,
                                     candidate.vector, True)
        return [score(x, row) for x, row in zip(predictions(records, policy), records, strict=True)]

    builder = FrozenPolicyBuilder(task_name=args.dataset, model_id=args.model,
                                  strengths=list(strengths), metric_name=metric_name,
                                  seed=args.seed)
    build = builder.build_caa(
        fit_pairs_by_layer={l: tuple(torch.stack(v) for v in pair) for l, pair in fit.items()},
        selection_records=selection,
        selection_baseline_scores=[score(x, r) for x, r in zip(selection_base, selection, strict=True)],
        target_by_layer=targets, evaluate_candidate=candidate_scores,
    )
    policy_dir = args.out / "frozen_policy"
    build.save(policy_dir)
    policy = FrozenSteeringPolicy.load(policy_dir / "policy")
    policy.validate_model(args.model)
    print(f"frozen enabled={policy.enabled}, layer={policy.layer}, strength={policy.strength}",
          flush=True)
    metrics = dict(enabled=policy.enabled, layer=policy.layer, strength=policy.strength,
                   selection=build.search.to_dict())
    for name in ("validation", "test"):
        base_scores, policy_scores, base_exact, policy_exact = [], [], [], []
        with (args.out / f"{name}.jsonl").open("w") as stream:
            for index, row in enumerate(parts[name]):
                inputs = runner.make_inputs(row)
                baseline = generate(inputs)
                steered = (
                    generate(inputs, policy, request_id=str(row["id"]))
                    if policy.enabled else baseline
                )
                base_scores.append(score(baseline, row))
                policy_scores.append(score(steered, row))
                base_exact.append(exact(baseline, row))
                policy_exact.append(exact(steered, row))
                stream.write(json.dumps(dict(id=row["id"], answer=row["answer"],
                                             baseline=baseline, steered=steered)) + "\n")
                if index % 25 == 0:
                    print(f"{name} {index + 1}/{len(parts[name])}", flush=True)
        metrics[name] = paired_score_report(base_scores, policy_scores, seed=args.seed)
        metrics[name].update(baseline_exact=sum(base_exact) / len(base_exact),
                             steered_exact=sum(policy_exact) / len(policy_exact))
        if name == "validation":
            metrics[name]["acceptance"] = validate_frozen_policy(policy, base_scores, policy_scores)
        write_json(args.out / f"{name}_metrics.json", metrics[name])
    write_json(args.out / "metrics.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=TASKS, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument("--strengths", type=float, nargs="+", default=list(STRENGTHS))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
