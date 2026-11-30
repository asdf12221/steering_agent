#!/usr/bin/env python3
"""Aggregate multi-seed Dual-Pathway Spatial Steering runs with clustered paired CIs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from validation.paired_metrics import compute_paired_bootstrap_report


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_multiseed_root(
    root: Path,
    group_column: str = "scene_name",
    bootstrap_resamples: int = 5000,
) -> dict[str, Any]:
    seed_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "metrics.json").exists())
    if not seed_dirs:
        raise FileNotFoundError(f"No completed seed directories with metrics.json under {root}")

    per_seed: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    variant_names: set[str] = set()

    for seed_dir in seed_dirs:
        metrics = json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
        diag_path = seed_dir / "spatial_diagnosis.json"
        diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}
        per_seed.append({
            "seed_dir": seed_dir.name,
            "policy_enabled": metrics.get("policy_enabled"),
            "selected_candidate": metrics.get("selected_candidate"),
            "effective_hooks": metrics.get("effective_hooks", []),
            "attention_extraction_succeeded": diag.get("attention_extraction_succeeded"),
            "primary_bottleneck": metrics.get("primary_bottleneck"),
            "baseline_em": metrics["baseline"]["exact_match"],
            "agent_em": metrics["agent"]["exact_match"],
            "delta_em": metrics["delta_exact_match"],
            "baseline_mra": metrics["baseline"]["mra"],
            "agent_mra": metrics["agent"]["mra"],
            "delta_mra": metrics["delta_mra"],
            "mae_valid_count_agent": metrics["agent"].get("mae_valid_count"),
            "em_flips": metrics.get("em_flips"),
        })
        pred_path = seed_dir / "final_validation_predictions.jsonl"
        if pred_path.exists():
            rows = read_jsonl(pred_path)
            for r in rows:
                r["_seed_dir"] = seed_dir.name
                for key in r:
                    if key.startswith("ablation_") or key.startswith("control_"):
                        variant_names.add(key)
            pooled_rows.extend(rows)

    pooled_agent = (
        compute_paired_bootstrap_report(
            pooled_rows,
            "baseline",
            "agent",
            group_column=group_column,
            bootstrap_resamples=bootstrap_resamples,
            seed=42,
        )
        if pooled_rows
        else None
    )

    pooled_variants: dict[str, Any] = {}
    for variant in sorted(variant_names):
        eligible_rows = [r for r in pooled_rows if variant in r]
        if eligible_rows:
            pooled_variants[variant] = {
                "vs_baseline": compute_paired_bootstrap_report(
                    eligible_rows, "baseline", variant,
                    group_column=group_column, bootstrap_resamples=bootstrap_resamples, seed=42,
                ),
                "agent_minus_variant": compute_paired_bootstrap_report(
                    eligible_rows, variant, "agent",
                    group_column=group_column, bootstrap_resamples=bootstrap_resamples, seed=42,
                ),
            }

    summary = {
        "num_seeds": len(per_seed),
        "positive_mra_seeds": sum(1 for item in per_seed if item["delta_mra"] > 0),
        "mean_delta_em": round(float(np.mean([item["delta_em"] for item in per_seed])), 6),
        "mean_delta_mra": round(float(np.mean([item["delta_mra"] for item in per_seed])), 6),
        "per_seed": per_seed,
        "pooled_paired_report": pooled_agent,
        "pooled_ablation_and_controls": pooled_variants,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="Parent directory containing seed-* subdirectories.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--group-column", default="scene_name")
    ap.add_argument("--bootstrap-resamples", type=int, default=5000)
    args = ap.parse_args()

    summary = summarize_multiseed_root(
        args.root, group_column=args.group_column, bootstrap_resamples=args.bootstrap_resamples
    )
    out_path = args.out or (args.root / "multiseed_summary.json")
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "num_seeds": summary["num_seeds"],
        "positive_mra_seeds": summary["positive_mra_seeds"],
        "mean_delta_em": summary["mean_delta_em"],
        "mean_delta_mra": summary["mean_delta_mra"],
        "pooled_95ci": (summary["pooled_paired_report"] or {}).get("paired_bootstrap_95ci"),
        "saved_to": str(out_path.resolve()),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
