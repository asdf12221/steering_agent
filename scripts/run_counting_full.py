#!/usr/bin/env python3
"""Fit on 50, tune on 100, then compare baseline and CAS on all remaining rows."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import torch

from run_counting_pilot import CountingRunner, LAYERS, STRENGTHS, MAX_NEW_TOKENS, NUM_FRAMES, image_records
from run_vsi import average_contrast, format_number, load_rows, make_negative_answer, parse_number


def write_json(path, result):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def saved(path):
    if not path.exists():
        return {}
    with path.open() as f:
        return {row["id"]: row for line in f if (row := json.loads(line))}


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def exact_groups(groups, target):
    paths = {0: ()}
    for key, rows in groups:
        for n, chosen in list(paths.items()):
            m = n + len(rows)
            if m <= target and m not in paths:
                paths[m] = (*chosen, key)
        if target in paths:
            return set(paths[target])
    raise ValueError(f"Unable to split {target} examples without splitting a source group")


def split(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_group"]].append(row)
    group_list = list(groups.items())
    random.Random(seed).shuffle(group_list)
    fit = exact_groups(group_list, 50)
    validation = exact_groups([(k, r) for k, r in group_list if k not in fit], 100)
    roles = {"fit": [], "validation": [], "heldout": []}
    for row in rows:
        key = row["source_group"]
        roles["fit" if key in fit else "validation" if key in validation else "heldout"].append(row)
    if (len(roles["fit"]), len(roles["validation"])) != (50, 100) or not roles["heldout"]:
        raise ValueError("Expected exact fit/validation counts and nonempty held-out set")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question IDs")
    return roles


def measures(rows, field):
    exact = mra = 0.0
    errors = []
    for row in rows:
        target, pred = float(row["answer"]), parse_number(row[field])
        if pred is None:
            continue
        error = abs(pred - target)
        errors.append(error)
        correct = math.isclose(pred, target, abs_tol=1e-8)
        exact += correct
        mra += (correct if target == 0 else
                sum(error / abs(target) <= t / 100 + 1e-12 for t in range(5, 51, 5)) / 10)
    n = len(rows)
    return {"n": n, "correct": int(exact), "exact_match": exact / n, "mra": mra / n,
            "unparsed": n - len(errors), "mae_parsed": sum(errors) / len(errors) if errors else None}


class FullRunner(CountingRunner):
    def video_frames(self, row):
        frames = super().video_frames(row)
        if len(self.frame_cache) > 4:
            self.frame_cache.pop(next(iter(self.frame_cache)))
        return frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("vsi", "cv"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    vsi = a.data_root / "VSI-Bench"
    images = {}
    if a.dataset == "vsi":
        source = vsi / "test.jsonl"
        rows = [{**r, "id": str(r["id"]), "source_group": r["video"]}
                for r in load_rows(source, "object_counting")]
        assert all((vsi / "videos" / r["video"]).is_file() for r in rows)
    else:
        source = a.data_root / "CV-Bench/test_2d.parquet"
        rows = []
        # Merge source groups that share the same encoded image.
        by_hash = {}
        parent = {}
        def group(key):
            while key in parent:
                key = parent[key]
            return key
        for row, image in image_records(source, is_cv=True):
            h, key = row["image_id"], row["source_group"]
            canonical = group(by_hash.setdefault(h, key))
            key = group(key)
            if canonical != key:
                parent[key] = canonical
            rows.append(row)
            if not a.prepare_only:
                images[h] = image
        for row in rows:
            row["source_group"] = group(row["source_group"])
    parts = split(rows, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": a.dataset, "source": str(source), "model": a.model, "seed": a.seed,
        "split": {key: len(value) for key, value in parts.items()},
        "layers": list(LAYERS), "strengths": list(STRENGTHS),
        "num_frames": NUM_FRAMES, "image_max_edge": 512, "max_new_tokens": MAX_NEW_TOKENS,
        "implementation": {
            filename: hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
            for filename in ("run_counting_full.py", "run_counting_pilot.py", "run_vsi.py")
        },
        "choices_shown": False, "grouping": "scene for video; source image or matching encoded image for CV",
        "gate": "enable only on strict validation MRA gain",
        "zero_count": "exact match gets MRA 1; other predictions get MRA 0",
    }
    pp = a.out / "protocol.json"
    sp = a.out / "split.json"
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise RuntimeError("Existing protocol differs; choose a different output directory.")
    if sp.exists() and json.loads(sp.read_text()) != parts:
        raise RuntimeError("Existing split differs; choose a different output directory.")
    write_json(pp, protocol)
    write_json(sp, parts)
    print(a.dataset, "split", protocol["split"], flush=True)
    if a.prepare_only:
        return
    runner = FullRunner(a.model, vsi / "videos")
    runner.images = images

    def predict(row, layer=None, direction=None, strength=0.0):
        return runner.generate(row, layer=layer, direction=direction, strength=strength,
                               max_new_tokens=MAX_NEW_TOKENS)

    cache = a.out / "fit_states"
    cache.mkdir(exist_ok=True)
    states = []
    for i, row in enumerate(parts["fit"], 1):
        path = cache / f"{i:03d}.pt"
        if path.exists():
            record = torch.load(path, map_location="cpu", weights_only=True)
            assert record["id"] == row["id"]
        else:
            baseline = predict(row)
            target = float(row["answer"])
            negative = make_negative_answer(target, parse_number(baseline), a.seed + i - 1)
            record = {"id": row["id"], "baseline": baseline, "negative": negative,
                      "states": runner.collect_pair_states(row, format_number(target), negative)}
            temp = path.with_suffix(".tmp")
            torch.save(record, temp)
            temp.replace(path)
        states.append(record)
        print(a.dataset, "fit", i, "/", len(parts["fit"]), flush=True)
    directions = {layer: average_contrast([r["states"][layer] for r in states]) for layer in LAYERS}
    torch.save(directions, a.out / "directions.pt")
    val = a.out / "validation.jsonl"
    validation = saved(val)
    candidate_keys = {(layer, strength): f"CAS_{layer}_{strength}" for layer in LAYERS for strength in STRENGTHS}
    for i, row in enumerate(parts["validation"], 1):
        if row["id"] not in validation:
            record = {**row, "baseline": predict(row)}
            for (layer, strength), field in candidate_keys.items():
                record[field] = predict(row, layer, directions[layer], strength)
            append(val, record)
            validation[row["id"]] = record
        print(a.dataset, "validation", i, "/", len(parts["validation"]), flush=True)
    validation = list(validation.values())
    baseline = measures(validation, "baseline")
    candidates = [{"layer": layer, "strength": strength, **measures(validation, field)}
                  for (layer, strength), field in candidate_keys.items()]
    best = max(candidates, key=lambda r: (r["mra"], r["exact_match"], -r["strength"]))
    enabled = best["mra"] > baseline["mra"]
    policy = {"enabled": enabled, "validation_baseline": baseline, "candidates": candidates,
              "best_candidate": best}
    write_json(a.out / "policy.json", policy)
    print(a.dataset, "policy", enabled, best["layer"], best["strength"], flush=True)

    pred = a.out / "heldout.jsonl"
    heldout = saved(pred)
    for i, row in enumerate(parts["heldout"], 1):
        if row["id"] not in heldout:
            baseline = predict(row)
            layer, strength = best["layer"], best["strength"]
            agent = predict(row, layer, directions[layer], strength) if enabled else baseline
            record = {**row, "baseline": baseline, "agent": agent}
            append(pred, record)
            heldout[row["id"]] = record
        print(a.dataset, "heldout", i, "/", len(parts["heldout"]), flush=True)
    rows = list(heldout.values())
    b, c = measures(rows, "baseline"), measures(rows, "agent")
    write_json(a.out / "metrics.json", {"baseline": b, "agent": c,
               "delta_exact_match": c["exact_match"] - b["exact_match"],
               "delta_mra": c["mra"] - b["mra"], "enabled": enabled})


if __name__ == "__main__":
    main()
