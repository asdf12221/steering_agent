#!/usr/bin/env python3
"""Show progress or write aggregate results for the full counting campaign."""
import argparse
import json
from pathlib import Path

NAMES = {"vsi": "VSI-Bench", "cv": "CV-Bench"}


def line_count(path):
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(line.endswith("\n") for line in f)


def summarize(campaign):
    pending, metrics = {}, {}
    for name, label in NAMES.items():
        root = campaign / name
        if (root / "metrics.json").is_file():
            metrics[label] = json.loads((root / "metrics.json").read_text())
        else:
            pending[label] = {
                "fit": len(list((root / "fit_states").glob("*.pt"))),
                "validation": line_count(root / "validation.jsonl"),
                "heldout": line_count(root / "heldout.jsonl"),
            }
            if (root / "exit_status").is_file():
                pending[label]["exit_status"] = int((root / "exit_status").read_text())
    if pending:
        return {"completed": metrics, "incomplete": pending}

    overall = {}
    for system in ("baseline", "agent"):
        scores = [row[system] for row in metrics.values()]
        count = sum(row["n"] for row in scores)
        correct = sum(row["correct"] for row in scores)
        overall[system] = {"n": count, "correct": correct,
                           "exact_match": correct / count,
                           "mra": sum(row["mra"] * row["n"] for row in scores) / count}
    for score in ("exact_match", "mra"):
        overall[f"delta_{score}"] = overall["agent"][score] - overall["baseline"][score]
    return {"datasets": metrics, "pooled": overall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    result = summarize(args.campaign)
    contents = json.dumps(result, indent=2) + "\n"
    print(contents, end="")
    if "pooled" in result:
        temp = args.campaign / "summary.json.tmp"
        temp.write_text(contents)
        temp.replace(args.campaign / "summary.json")


if __name__ == "__main__":
    main()
