#!/usr/bin/env python3
"""Verify and report repeated CAS v2 splits, including common holdout questions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from cas_v2_utils import mra_value, parse_number


def read(path):
    return json.loads(path.read_text())


def common_stats(runs):
    common = set.intersection(*(set(run) for run in runs))
    groups = defaultdict(list)
    per_run = [[] for run in runs]
    baseline_disagreements = 0
    for key in sorted(common):
        rows = [run[key] for run in runs]
        row = rows[0]
        assert all((r["source_group"], r["answer"]) ==
                   (row["source_group"], row["answer"]) for r in rows)
        baseline_disagreements += len({r["baseline"] for r in rows}) > 1
        target = float(row["answer"])
        deltas = [mra_value(target, parse_number(r["agent"])) -
                  mra_value(target, parse_number(r["baseline"])) for r in rows]
        groups[row["source_group"]].append(mean(deltas))
        for values, delta in zip(per_run, deltas):
            values.append(delta)
    if not common:
        return {"n": 0}
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    rng = np.random.default_rng(92026)
    indices = rng.integers(0, len(groups), size=(10000, len(groups)))
    bootstrap = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return {"n": len(common), "source_groups": len(groups),
            "baseline_disagreements": baseline_disagreements,
            "mean_delta_mra": float(sums.sum() / sizes.sum()),
            "per_seed_delta_mra": [mean(deltas) for deltas in per_run],
            "cluster_ci_conditional_on_seeds": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("reference", type=Path)
    a = p.parse_args()
    report = {"new_seeds": [43, 44, 45, 46], "datasets": {}}
    lines = [
        "# CAS v2 stability across calibration splits",
        "",
        "Seeds 43–46 were fixed before scoring. Each uses 50 fitting and 100 validation questions,",
        "with the remaining questions held out by source group. Seed 42 is the prior result.",
        "All CAS settings match the reference. Deltas are percentage points.",
        "",
        "| Dataset | Seed | Held out | Gate | Validation candidate Δ MRA | Held-out agent Δ exact | Held-out agent Δ MRA | Held-out diagnostic candidate Δ MRA |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]

    def pp(x):
        return "—" if x is None else f"{100*x:+.2f}"

    for dataset in ("vsi", "cv"):
        predictions = []
        results = []
        split_ids = set()
        for seed in range(42, 47):
            folder = (a.reference if seed == 42 else a.campaign / f"seed-{seed}") / dataset
            assert (folder/"exit_status").read_text().strip() == "0"
            protocol = read(folder/"protocol.json")
            if seed == 42:
                reference_settings = {k:v for k,v in protocol.items() if k != "seed"}
            assert {k:v for k,v in protocol.items() if k != "seed"} == reference_settings
            assert protocol["seed"] == seed
            split = read(folder/"split.json")
            assert [len(split[k]) for k in ("fit", "validation", "heldout")] == [
                50, 100, 415 if dataset == "vsi" else 638]
            fit, val, hold = (set(row["source_group"] for row in split[k])
                              for k in ("fit", "validation", "heldout"))
            assert not (fit & val or fit & hold or val & hold)
            signature = tuple(frozenset(row["id"] for row in split[k]) for k in ("fit","validation"))
            assert signature not in split_ids
            split_ids.add(signature)
            heldout = [json.loads(line) for line in (folder/"heldout.jsonl").read_text().splitlines()]
            assert len(heldout) == len(split["heldout"])
            assert {r["id"] for r in heldout} == {r["id"] for r in split["heldout"]}
            predictions.append({r["id"]: r for r in heldout})
            policy, metrics = read(folder/"policy.json"), read(folder/"metrics.json")
            candidate = policy["best_candidate"]
            best = candidate["delta_mra"] if candidate else None
            agent = metrics["baseline_vs_agent"]
            diag = metrics["baseline_vs_candidate"]
            results.append({"seed": seed, "enabled": policy["enabled"], "reason": policy["reason"],
                            "validation_candidate_delta_mra": best, "best_candidate": candidate,
                            "agent": agent, "diagnostic_candidate": diag})
            gate = "on" if policy["enabled"] else "off"
            lines.append(f"| {dataset} | {seed} | {len(heldout)} | {gate} | {pp(best)} | {pp(agent['delta_exact_match'])} | {pp(agent['delta_mra'])} | {pp(diag['delta_mra'])} |")
        new = results[1:]
        common = common_stats(predictions[1:])
        report["datasets"][dataset] = {
            "per_seed": results, "new_seeds_common_holdout": common,
            "new_seeds_gate_enabled": sum(r["enabled"] for r in new),
            "new_seeds_positive_mra": sum(r["agent"]["delta_mra"] > 0 for r in new),
            "new_seeds_mean_delta_mra": mean(r["agent"]["delta_mra"] for r in new),
        }

    lines.extend(["", "The holdout sets overlap. Seed-level counts describe reproducibility;",
                  "they are not independent replications on different data.", ""])
    for dataset, entry in report["datasets"].items():
        c = entry["new_seeds_common_holdout"]
        lines.append(f"- {dataset}: gate enabled {entry['new_seeds_gate_enabled']}/4; "
                     f"positive deployed MRA {entry['new_seeds_positive_mra']}/4; "
                     f"mean held-out MRA change {pp(entry['new_seeds_mean_delta_mra'])} pp.")
        if c["n"]:
            lo, hi = c["cluster_ci_conditional_on_seeds"]
            lines.append(f"  Common holdout: {c['n']} questions in {c['source_groups']} source groups, "
                         f"mean change {pp(c['mean_delta_mra'])} pp "
                         f"(95% source-group bootstrap interval {pp(lo)} to {pp(hi)} pp, conditional on these four seeds).")
    (a.campaign/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    (a.campaign/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
