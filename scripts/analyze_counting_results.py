#!/usr/bin/env python3
"""Paired significance analysis for saved counting CAS held-out predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from cas_v2_utils import paired_stats, parse_number

def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def summarize(path: Path, seed: int, bootstrap_samples: int):
    rows = read_jsonl(path)
    result = paired_stats(rows, "baseline", "agent", seed=seed,
                          n_bootstrap=bootstrap_samples)
    bins = {
        "zero": lambda target: target == 0,
        "one_two": lambda target: 1 <= target <= 2,
        "three_four": lambda target: 3 <= target <= 4,
        "five_plus": lambda target: target >= 5,
    }
    result["count_bands"] = {}
    for name, predicate in bins.items():
        subset = [
            row for row in rows
            if (target := parse_number(row.get("answer", row.get("ground_truth")))) is not None
            and predicate(target)
        ]
        if subset:
            result["count_bands"][name] = paired_stats(
                subset, "baseline", "agent", seed=seed + len(name),
                n_bootstrap=bootstrap_samples,
            )
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = {}
    for dataset in ("vsi", "cv"):
        path = args.campaign / dataset / "heldout.jsonl"
        if path.is_file():
            result[dataset] = summarize(path, args.seed, args.bootstrap_samples)
    output = args.campaign / "paired_analysis.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
