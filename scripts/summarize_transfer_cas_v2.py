"""Audit and report full-sized CAS v2 transfer evaluations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from run_transfer_cas_v2 import TASKS
from summarize_spatial_cas_v2 import SEEDS, analyze, cluster_stats, contrast


def flow_subsets(root, seed):
    run = root / f"seed-{seed}" / "flow"
    split = json.loads((run / "split.json").read_text())
    assert all(r["official_split"] == "train" for k in ("fit", "validation") for r in split[k])
    rows = [json.loads(line) for line in (run / "heldout.jsonl").read_text().splitlines()]
    result = {}
    for role, n in (("test", 193), ("train", 290)):
        selected = [r for r in rows if r["official_split"] == role]
        assert len(selected) == n
        result[role] = {}
        for variant in ("agent", "candidate"):
            groups = defaultdict(list)
            for r in selected:
                groups[r["source_group"]].append(contrast(r, variant))
            result[role][variant] = cluster_stats(groups)
    return result


def interval(stats):
    lo, hi = stats["ci95"]
    return f"{100*stats['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def audit_validation(run):
    split = json.loads((run / "split.json").read_text())
    with (run / "validation.jsonl").open() as f:
        logged_ids = [json.loads(line)["id"] for line in f]
    assert sorted(logged_ids) == sorted(r["id"] for r in split["validation"]), run
    assert len(list((run / "fit_states").glob("*.pt"))) == 50, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    root = parser.parse_args().campaign
    lines = ["# CAS v2 on four additional visual reasoning tasks", "",
             "Qwen3-VL-4B-Instruct; seeds 42 and 43. Each run uses exactly 50 fit and 100",
             "validation questions, with the entire remainder held out and no difficulty strata.",
             "The metric is paired exact option accuracy. The deployed agent falls back to the",
             "baseline unless the candidate passes the original v2 validation gate",
             "(LOO AUC ≥0.55, observed gain ≥1 pp, Bonferroni-adjusted lower CI >0).",
             "Holdout intervals below resample source groups. The validation gate uses the original",
             "question-level bootstrap for comparability. CV-Bench uses source scene/frame IDs",
             "available in the parquet; MMSI has no scene IDs, so its groups only capture sharing",
             "of exact image bytes. The two seeds reuse questions; the two CV-Bench tasks can",
             "also share source scenes, so their results should not be pooled as independent.", "",
             "| Task | Seed | Holdout (groups) | Baseline → agent | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp | Validation best Δ (adjusted CI), pp | Enabled |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    results = {}
    for task, (name, expected) in TASKS.items():
        runs = [root / f"seed-{seed}" / task for seed in SEEDS]
        if not all((r / "exit_status").exists() and
                   (r / "exit_status").read_text().strip() == "0" for r in runs):
            raise RuntimeError(f"Both seeds must finish successfully: {task}")
        for run in runs:
            audit_validation(run)
        data = results[task] = analyze(root, task, expected)
        for seed, row in data["runs"].items():
            c, b = row["clustered"], row["validation_best_candidate"]
            val = interval(dict(ci95=b["exact_delta_ci"], delta=b["delta_exact_match"])) if b else "—"
            lines.append(f"| {name} | {seed} | {c['n']} ({c['groups']}) | "
                         f"{row['baseline']:.2%} → {row['agent']:.2%} | {interval(c)} | "
                         f"{interval(row['diagnostic'])} | {val} | {'yes' if row['gate'] else 'no'} |")
    all_runs = [run for data in results.values() for run in data["runs"].values()]
    enabled = sum(run["gate"] for run in all_runs)
    n_heldout = sum(run["clustered"]["n"] for run in all_runs)
    lines[2:2] = [f"**{enabled}/{len(all_runs)} runs enabled steering; {n_heldout:,} held-out comparisons completed.**", ""]
    lines += ["", "The diagnostic column scores the best validation candidate even when deployment is disabled.",
              "", "## FlowBench official test and unused training rows", "",
              "FlowBench receives the motion prompt and the before image only. All 193 official test",
              "questions stay held out; the other 290 held-out questions come from the train parquet.",
              "", "| Seed | Subset | Held out | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp |",
              "|---:|---|---:|---:|---:|"]
    results["flow"]["subsets"] = {}
    for seed in SEEDS:
        subsets = results["flow"]["subsets"][seed] = flow_subsets(root, seed)
        for role, r in subsets.items():
            lines.append(f"| {seed} | {role} | {r['agent']['n']} | {interval(r['agent'])} | {interval(r['candidate'])} |")
    lines += ["", "## Common holdout across seeds", "",
              "On the intersection of the two holdouts, average the two agent deltas for each",
              "question before resampling groups. These intervals are conditional on the two fits.", ""]
    for task, (name, _) in TASKS.items():
        c = results[task]["common_holdout"]
        lines.append(f"- {name}: {c['n']} questions, {c['groups']} groups, {interval(c)} pp.")
    (root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    (root / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
