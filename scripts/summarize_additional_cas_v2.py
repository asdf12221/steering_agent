"""Audit and summarize all completed CAS v2 additional-task runs."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

from run_additional_cas_v2 import TASKS, correct, permutation
from summarize_spatial_cas_v2 import SEEDS, analyze
from summarize_transfer_cas_v2 import audit_validation, interval


def auxiliary(run, task):
    if task not in ("mmvp","ssi"):
        return None
    with (run/"heldout.jsonl").open() as f:
        rows = list(map(json.loads,f))
    out = {}
    pairs = defaultdict(list)
    if task == "mmvp":
        for r in rows:
            pairs[r["pair"]].append(r)
        assert all(len(p) == 2 and p[0]["source_group"] == p[1]["source_group"] for p in pairs.values())

    def ssi_order(r, field):
        gt = r["answer"]
        pred = permutation(r[field],len(gt))
        if pred is None:
            return 0.0
        ranking = {item:i for i,item in enumerate(pred)}
        compared = [ranking[a] < ranking[b] for a,b in combinations(gt,2)]
        return sum(compared)/len(compared)

    for field in ("baseline","agent","candidate"):
        if task == "mmvp":
            values = [all(correct(r[field],r) for r in pair) for pair in pairs.values()]
        else:
            values = [ssi_order(r,field) for r in rows]
        out[field] = sum(values)/len(values)
    out["n"] = len(pairs) if task == "mmvp" else len(rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--partial", action="store_true", help="Report tasks with both seeds completed")
    args = parser.parse_args()
    root = args.campaign
    lines = ["# CAS v2: four more visual tasks", "",
             "Qwen3-VL-4B-Instruct, seeds 42 and 43. Each run fits on 50 questions,",
             "validates on 100 questions, and evaluates the full remaining eligible pool.",
             "No difficulty strata. Steering is enabled only with LOO AUC ≥0.55, ≥1 pp",
             "validation gain, and a strictly positive Bonferroni-adjusted lower confidence bound.",
             "Holdout intervals resample source groups; the validation gate retains the original",
             "question-level bootstrap. The two seeds reuse questions.", "",
             "| Task | Seed | Held out (groups) | Baseline → agent | Agent Δ (95% CI), pp | Diagnostic Δ (95% CI), pp | Validation best Δ (adjusted CI), pp | Enabled |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    results = {}
    for task,(name,total) in TASKS.items():
        statuses = [root/f"seed-{seed}"/task/"exit_status" for seed in SEEDS]
        if args.partial and not all(p.exists() and p.read_text().strip() == "0" for p in statuses):
            continue
        for seed in SEEDS:
            audit_validation(root/f"seed-{seed}"/task)
        data = results[task] = analyze(root,task,total-150,scorer=correct)
        for seed,r in data["runs"].items():
            c,b = r["clustered"],r["validation_best_candidate"]
            val = interval(dict(ci95=b["mra_delta_ci"],delta=b["delta_mra"])) if b else "—"
            diagnostic = interval(r["diagnostic"]) if b else "—"
            r["auxiliary"] = auxiliary(root/f"seed-{seed}"/task,task)
            lines.append(f"| {name} | {seed} | {c['n']} ({c['groups']}) | "
                         f"{r['baseline']:.2%} → {r['agent']:.2%} | {interval(c)} | "
                         f"{diagnostic} | {val} | {'yes' if r['gate'] else 'no'} |")

    all_runs = [r for d in results.values() for r in d["runs"].values()]
    n, enabled = sum(r["clustered"]["n"] for r in all_runs), sum(r["gate"] for r in all_runs)
    lines[2:2] = [f"**{enabled}/{len(all_runs)} runs enabled steering; {n:,} paired holdout comparisons.**",""]
    if len(results) != len(TASKS):
        pending = ", ".join(name for task,(name,_) in TASKS.items() if task not in results)
        lines[2:2] = [f"**Interim report. Still awaiting both seeds for: {pending}.**", ""]
    lines += ["", "The diagnostic column compares the best validation candidate even if the agent",
              "falls back. A dash indicates that no probe met the LOO AUC requirement.", "",
              "- SSI-Bench: all 1,000 structure ordering questions, using the original prompt templates",
              "  and exact permutation accuracy. Output budget is 24 tokens, versus 4 for letter answers.",
              "- MMVP: all 300 questions, with the 150 paired image groups assigned together.",
              "- PerceptionBench: all 1,309 rows with sequential lettered options and matching letter",
              "  labels. This is a subset of the benchmark; it excludes free-text answers.",
              "- MultihopSpatial: all 1,500 three-hop rows, with egocentric and exocentric questions.",
              "  Only the choice prediction is evaluated; this does not score bounding box grounding.",
              "- Source grouping uses MMVP pair IDs, available MultihopSpatial image paths, and",
              "  exact shared image bytes. For the other pools, there are no source scene IDs.", "",
              "| Auxiliary metric | Seed | Held-out units | Baseline | Agent | Diagnostic |",
              "|---|---:|---:|---:|---:|---:|"]
    for task,label in (("ssi","SSI ordering pairwise accuracy"),("mmvp","MMVP both images correct")):
        if task not in results:
            continue
        for seed,r in results[task]["runs"].items():
            a = r["auxiliary"]
            diag = f"{a['candidate']:.2%}" if r["validation_best_candidate"] else "—"
            lines.append(f"| {label} | {seed} | {a['n']} | {a['baseline']:.2%} | {a['agent']:.2%} | {diag} |")
    lines += ["", "On the intersection of the two holdouts, we average each item's deltas across",
              "the two seeds. The 95% source-group intervals are conditional on these two fits:", ""]
    for task,(name,_) in TASKS.items():
        if task not in results:
            continue
        c = results[task]["common_holdout"]
        d = results[task]["common_holdout_diagnostic"]
        lines.append(f"- {name}: {c['n']} items, agent {interval(c)} pp, diagnostic {interval(d)} pp.")
    (root/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    (root/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
