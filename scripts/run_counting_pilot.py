#!/usr/bin/env python3
"""Small, difficulty-stratified CAS comparison on three local counting datasets."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re

import pyarrow.parquet as pq
from PIL import Image
import torch

from run_vsi import (
    QwenVSI, average_contrast, compute_metrics, dump_jsonl, format_number,
    load_rows, make_negative_answer, parse_number,
)

LAYERS = (16, 24)
STRENGTHS = (0.1, 0.4)
MAX_NEW_TOKENS = 4
NUM_FRAMES = 4
ROLES = ("fit", "validation", "heldout")


class CountingRunner(QwenVSI):
    def __init__(self, model, video_root):
        super().__init__(model, video_root, NUM_FRAMES, list(LAYERS))
        self.images = {}

    def make_inputs(self, row, assistant_completion=None):
        if "image_id" not in row:
            return super().make_inputs(row, assistant_completion)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": self.images[row["image_id"]]},
            {"type": "text", "text": row["question"]
             + "\nPlease answer the question using a single number."},
        ]}]
        if assistant_completion is not None:
            messages.append({"role": "assistant", "content": str(assistant_completion)})
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=assistant_completion is None,
            return_dict=True, return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        return {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for key, value in inputs.items()}


def image_records(path, is_cv):
    image_key = "image" if is_cv else "image_1"
    extra = ["task", "source_dataset", "source_filename"] if is_cv else [
        "image_2", "image_3", "image_4",
    ]
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=16, columns=["idx", "question", "answer", "choices", image_key, *extra],
    ):
        for record in batch.to_pylist():
            if is_cv and record["task"] != "Count":
                continue
            if not is_cv and any(record[k] for k in extra):
                continue
            label = re.fullmatch(r"\(([A-Z])\)", record["answer"])
            if not label or not record[image_key]:
                continue
            count = record["choices"][ord(label[1]) - ord("A")]
            data = record[image_key]["bytes"]
            if not str(count).isdigit() or not data:
                continue
            checksum = hashlib.sha256(data).hexdigest()
            with Image.open(BytesIO(data)) as image:
                image = image.convert("RGB")
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            source = (str(record["source_dataset"]) + "/" + str(record["source_filename"])
                      if is_cv and record["source_filename"] else checksum)
            yield ({"id": str(record["idx"]), "question": record["question"],
                    "answer": str(count), "image_id": checksum, "source_group": source}, image)


def sample(records, seed):
    groups = {"low_count": [], "high_count": []}
    pool = list(records)
    random.Random(seed).shuffle(pool)
    seen = set()
    images = {}
    for row, image in pool:
        count = int(row["answer"])
        stratum = "low_count" if 1 <= count <= 2 else "high_count" if count >= 4 else None
        keys = {("source", row["source_group"])}
        if image is not None:
            keys.add(("image", row["image_id"]))
        if stratum is None or keys & seen or len(groups[stratum]) >= 8:
            continue
        seen.update(keys)
        groups[stratum].append({**row, "difficulty_proxy": stratum})
        if image is not None:
            images[row["image_id"]] = image
        if all(len(rows) == 8 for rows in groups.values()):
            break
    if any(len(rows) != 8 for rows in groups.values()):
        raise ValueError("Need eight unique sources per stratum")
    parts = {role: [row for rows in groups.values() for row in rows[lo:hi]]
             for role, (lo, hi) in zip(ROLES, ((0, 2), (2, 4), (4, 8)))}
    return parts, images


def metrics(rows, field):
    return compute_metrics([{**r, "prediction": r[field]} for r in rows])


def paired(rows):
    result = {field: metrics(rows, field) for field in ("baseline", "agent", "candidate")}
    def correct(row, field):
        p = parse_number(row[field])
        return p is not None and math.isclose(p, float(row["answer"]), abs_tol=1e-8)
    result["exact_transitions"] = dict(Counter(
        f"{int(correct(r, 'baseline'))}->{int(correct(r, 'agent'))}" for r in rows
    ))
    return result


def evaluate(runner, parts, out, seed):
    def predict(row, layer=None, direction=None, strength=0.0):
        return runner.generate(row, layer=layer, direction=direction, strength=strength,
                               max_new_tokens=MAX_NEW_TOKENS)

    out.mkdir(parents=True, exist_ok=True)
    dump_jsonl(out / "split.jsonl", [{**row, "role": role}
                                   for role, rows in parts.items() for row in rows])
    cal, states = [], []
    for row in parts["fit"] + parts["validation"]:
        baseline = predict(row)
        target = float(row["answer"])
        negative = make_negative_answer(target, parse_number(baseline), seed + len(cal))
        cal.append({**row, "baseline": baseline, "negative_completion": negative})
        states.append(runner.collect_pair_states(row, format_number(target), negative))
        print(out.name, "calibration", len(cal), baseline, flush=True)
    dump_jsonl(out / "calibration.jsonl", cal)

    fit_n = len(parts["fit"])
    validation = cal[fit_n:]
    baseline_validation = metrics(validation, "baseline")
    search = []
    for layer in LAYERS:
        direction = average_contrast([s[layer] for s in states[:fit_n]])
        for strength in STRENGTHS:
            predictions = [{**r, "prediction": predict(r, layer, direction, strength)}
                           for r in validation]
            search.append({"layer": layer, "strength": strength,
                           **compute_metrics(predictions),
                           "predictions": [{"id": r["id"], "prediction": r["prediction"]}
                                           for r in predictions]})
            print(out.name, "search", layer, strength, search[-1]["mra"], flush=True)
    dump_jsonl(out / "search.jsonl", search)
    best = max(search, key=lambda r: (r["mra"], r["exact_match"], -r["strength"]))
    enabled = best["mra"] > baseline_validation["mra"]
    layer, strength = best["layer"], best["strength"]
    direction = average_contrast([s[layer] for s in states])
    torch.save({"direction": direction, "layer": layer, "strength": strength,
                "agent_enabled": enabled}, out / "best_candidate.pt")

    predictions = []
    for row in parts["heldout"]:
        baseline = predict(row)
        candidate = predict(row, layer, direction, strength)
        predictions.append({**row, "baseline": baseline, "candidate": candidate,
                            "agent": candidate if enabled else baseline})
        print(out.name, "heldout", len(predictions), baseline, candidate, flush=True)
    dump_jsonl(out / "heldout.jsonl", predictions)
    result = {
        "enabled": enabled,
        "validation_baseline": baseline_validation,
        "best_candidate": best,
        "overall": paired(predictions),
        **{stratum: paired([r for r in predictions if r["difficulty_proxy"] == stratum])
           for stratum in ("low_count", "high_count")},
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    root = args.data_root
    vsi = root / "VSI-Bench"
    sources = {
        "vsi": vsi / "test.jsonl",
        "cv": root / "CV-Bench/test_2d.parquet",
        "blink": root / "BLINK/Counting/val-00000-of-00001.parquet",
    }
    plan = {}
    for name, path in sources.items():
        if name == "vsi":
            records = (({**r, "source_group": r["video"]}, None)
                       for r in load_rows(path, "object_counting"))
        else:
            records = image_records(path, is_cv=name == "cv")
        plan[name] = sample(records, args.seed)
        print(name, "split:", {role: [r["answer"] for r in rows]
                              for role, rows in plan[name][0].items()}, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "protocol.json").write_text(json.dumps({
        "model": args.model, "seed": args.seed, "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dataset_sources": {key: str(p) for key, p in sources.items()},
        "difficulty_proxy": {"low_count": "1–2", "high_count": ">=4"},
        "split_counts_per_dataset": {"fit": 4, "validation": 4, "heldout": 8},
        "frames_per_video": NUM_FRAMES, "static_image_max_edge": 512,
        "decoding": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "choices_shown": False},
        "layers": LAYERS, "strengths": STRENGTHS,
        "gate": "enable only if the best candidate strictly improves validation MRA",
        "candidate": "validation-selected steering applied even when the agent gate is off",
    }, indent=2) + "\n")
    runner = CountingRunner(args.model, vsi / "videos")
    summary, predictions = {}, []
    for name, (parts, images) in plan.items():
        runner.images = images
        result, rows = evaluate(runner, parts, args.out / name, args.seed)
        runner.frame_cache.clear()
        summary[name] = result
        predictions.extend({**row, "dataset": name} for row in rows)
    pooled = {stratum: paired([r for r in predictions if stratum == "overall"
                              or r["difficulty_proxy"] == stratum])
              for stratum in ("overall", "low_count", "high_count")}
    dump_jsonl(args.out / "heldout.jsonl", predictions)
    (args.out / "summary.json").write_text(json.dumps({
        "datasets": summary, "pooled": pooled,
    }, indent=2) + "\n")
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
