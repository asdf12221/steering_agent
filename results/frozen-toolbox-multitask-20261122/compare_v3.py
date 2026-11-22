"""Compare Frozen CAA and CAS v3 on IDs held out by both protocols."""
from pathlib import Path
import json
import sys

campaign = Path(__file__).resolve().parent
project = campaign.parents[1]
sys.path.insert(0, str(project / "scripts"))

from cas_v2_utils import mra_value, parse_number
from run_spatial_cas_v2 import correct as spatial_correct
from run_additional_cas_v2 import correct as additional_correct

def load_predictions(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {str(row["id"]): row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate prediction ID in {path}")
    return indexed

def score(task, row, key, reference):
    if task in ("vsi", "cv"):
        return mra_value(parse_number(reference["answer"]), parse_number(row[key]))
    checker = additional_correct if "format" in reference else spatial_correct
    return float(checker(row[key], reference))

print("| Task | Shared final n | Baseline (frozen run) | Frozen | Baseline (v3 run) | CAS v3 | Frozen minus v3 (pp) |")
print("|---|---:|---:|---:|---:|---:|---:|")
old_campaign = campaign.parent / "cas-v3-20261122" / "seed-42"
for run in sorted((campaign / "seed-42").glob("*")):
    task = run.name
    old = old_campaign / task
    if not ((run / "metrics.json").is_file() and (old / "metrics.json").is_file()):
        continue
    new_rows = load_predictions(run / "test.jsonl")
    old_rows = load_predictions(old / "heldout.jsonl")
    shared = sorted(new_rows.keys() & old_rows.keys())
    if not shared:
        continue
    sums = [0.0] * 4
    for key in shared:
        a, b = new_rows[key], old_rows[key]
        if a["answer"] != b["answer"]:
            raise ValueError(f"Ground truth changed: {task} / {key}")
        for i, (row, field) in enumerate(((a, "baseline"), (a, "steered"),
                                          (b, "baseline"), (b, "agent"))):
            sums[i] += score(task, row, field, b)
    n = len(shared)
    a, b, c, d = (value / n for value in sums)
    print(f"| {task} | {n} | {a:.2%} | {b:.2%} | {c:.2%} | {d:.2%} | {100*(b-d):+.2f} |")
