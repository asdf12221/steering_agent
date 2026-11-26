"""Certify named student checks without exposing calibration or test outcomes."""
import argparse
import json
from pathlib import Path
from run_llama31_pr7_steer2adapt_bo import save

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("task")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    directory = args.root / args.task
    reviewed = json.loads((directory / "approved_features.json").read_text())
    indexed = {entry["name"]: entry for entry in reviewed}
    selected = [indexed[name] for name in args.names]
    if len(set(args.names)) != len(selected):
        raise ValueError("Duplicate eligible feature")
    legacy = args.root / "legacy_bo" / args.task
    legacy.mkdir(exist_ok=True, parents=True)
    for p in (directory / "eligible_features.json", legacy / "approved_features.json"):
        if p.exists() and json.loads(p.read_text()) != selected:
            raise ValueError("Eligibility is frozen")
    save(directory / "eligible_features.json", selected)
    save(legacy / "reviewed_features.json", selected)
    save(legacy / "approved_features.json", selected)
    print(args.task, args.names)
