"""Evaluate the small GPU target on all tasks supported by the historical scorer."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import run_llama31_pr7_steer2adapt_bo as bo
from run_llama32_3b_pr7_fresh_social import MODEL, MIB, SmallLlama

BATCH_SIZE = {"code": 6, "logic": 6, "game": 6, "refuse": 6, "hallu": 6, "bias": 6}


def prepare_scope(task, model):
    scope = bo.history.evaluator(task, model)
    raw_score = scope["scores"]
    test_rows = scope.get("test", [])
    cached_test = None

    def evaluate(rows, layer=None, delta=None):
        nonlocal cached_test
        is_direct_test = delta is None and task != "arithmetic" and rows is test_rows
        if is_direct_test and cached_test is not None:
            return cached_test
        shifts = {} if delta is None else (delta if isinstance(delta, dict) else {layer: delta})
        hooks = []
        try:
            for index, direction in shifts.items():
                shift = direction.to(model.model.device, model.model.dtype)

                def inject(_, args, vector=shift):
                    return (args[0] + vector, *args[1:])

                hooks.append(model.model.model.layers[index].register_forward_pre_hook(inject))
            if task in BATCH_SIZE:
                batch = BATCH_SIZE[task]
                scores = np.concatenate([raw_score(rows[i:i+batch]) for i in range(0, len(rows), batch)])
            else:
                scores = raw_score(rows)
        finally:
            for hook in hooks:
                hook.remove()
        if is_direct_test:
            cached_test = scores
        return scores

    scope["scores"] = evaluate
    return scope


def balanced_partition(task, seed, scope, baseline_pool=None):
    if task == "arithmetic":
        rows = scope["data"]
    else:
        rows, test = scope["pool"], scope["test"]
        _, _, historical = bo.history.settings(task, seed)
        path = historical / "metrics.json"
        if not path.exists():
            path = historical / "direct.json"
        expected = json.loads(path.read_text())["test_ids"]
        if [row[0] for row in test] != expected:
            raise ValueError(f"{task} held-out rows differ from the historical evaluator")
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(baseline_pool > 0), np.flatnonzero(baseline_pool <= 0)
    if min(len(good), len(bad)) < 6:
        raise ValueError(f"{task} has too few correct or incorrect examples for 6+6 calibration")
    for draw in range(1, 33):
        indices = list(rng.choice(good, 6, replace=False)) + list(rng.choice(bad, 6, replace=False))
        fit = [rows[i] for i in indices]
        gap = scope["margins"](scope["scores"](fit))
        if (gap[:6] > 0).all() and (gap[6:] <= 0).all():
            if task == "arithmetic":
                selected = set(indices)
                test = [row for i, row in enumerate(rows) if i not in selected]
                assert len(test) == 988
            print(task, seed, "calibration draw", draw, flush=True)
            return fit, test, None, None
    raise ValueError(f"{task}/{seed} failed stable calibration balance")


def read_approved(task_dir, timeout):
    path = task_dir / "approved_features.json"
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Feature planning not ready: {path}")
        time.sleep(4)
    features = json.loads(path.read_text())
    reviewed = json.loads((task_dir / "reviewed_features.json").read_text())
    if any(feature not in reviewed for feature in features):
        raise ValueError("Approved features must be unchanged members of the fresh reviewed set")
    return features


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=list(bo.history.DESCRIPTIONS), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=bo.history.SEEDS, default=bo.history.SEEDS)
    parser.add_argument("--gpu-mib", type=int, default=7424)
    args = parser.parse_args()
    rev = subprocess.check_output(["git", "-C", str(bo.pr7.REPO), "rev-parse", "HEAD"], text=True).strip()
    if rev != bo.pr7.HEAD:
        raise ValueError(f"Unexpected upstream revision {rev}")
    bo.history.choose_partition = balanced_partition
    bo.pr7.LAYERS = bo.LAYERS
    model = None
    for task in args.tasks:
        task_dir = args.out/task
        if all((task_dir/str(seed)/"metrics.json").exists() for seed in args.seeds):
            continue
        features = read_approved(task_dir, timeout=1800)
        if model is None:
            model = SmallLlama(args.gpu_mib)
        scope = prepare_scope(task, model)
        pool = scope["data"] if task == "arithmetic" else scope["pool"]
        base = scope["margins"](scope["scores"](pool))
        print(task, "target", MODEL, "pool", len(pool), "correct", int((base > 0).sum()),
              "approved features", len(features), flush=True)
        for seed in args.seeds:
            bo.run_seed(task, seed, model, scope, features, base, task_dir/str(seed))
        print(task, "complete; peak target memory MiB", torch.cuda.max_memory_reserved() // MIB, flush=True)


if __name__ == "__main__":
    main()

