"""Summarize full spatial CAS runs and account for shared scenes in the intervals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from run_spatial_cas_v2 import correct

DATASETS = {"3dsr": ("3DSRBench", 2475), "spacecast": ("SpaceCast-Bench", 2344)}
SEEDS = (42, 43)


def read(path):
    return json.loads(path.read_text())


def contrast(row, key, scorer=correct):
    return int(scorer(row[key], row)) - int(scorer(row["baseline"], row))


def cluster_stats(groups):
    """Resample source groups, retaining all rows belonging to each group."""
    totals = np.array([(sum(deltas), len(deltas)) for deltas in groups.values()])
    rng = np.random.default_rng(20261122)
    indices = rng.integers(len(totals), size=(10000, len(totals)))
    resampled = totals[indices].sum(axis=1)
    return {"n": int(totals[:, 1].sum()), "groups": len(totals),
            "delta": float(totals[:, 0].sum()/totals[:, 1].sum()),
            "ci95": np.quantile(resampled[:, 0]/resampled[:, 1], [.025,.975]).tolist()}


def analyze(root, tag, count, scorer=correct):
    output, runs, groups_by_seed = {}, [], []
    for seed in SEEDS:
        run = root/f"seed-{seed}"/tag
        assert (run/"exit_status").read_text().strip() == "0", run
        split = read(run/"split.json")
        roles = ("fit", "validation", "heldout")
        assert [len(split[r]) for r in roles] == [50, 100, count]
        role_groups = [{row["source_group"] for row in split[r]} for r in roles]
        assert all(not role_groups[i] & role_groups[j] for i in range(3) for j in range(i))
        groups_by_seed.append(role_groups)
        rows = [json.loads(line) for line in (run/"heldout.jsonl").read_text().splitlines()]
        assert len(rows) == count and {r["id"] for r in rows} == {r["id"] for r in split["heldout"]}
        runs.append({row["id"]:row for row in rows})
        metrics, policy = read(run/"metrics.json"), read(run/"policy.json")
        groups = defaultdict(list)
        diagnostic = defaultdict(list)
        for row in rows:
            groups[row["source_group"]].append(contrast(row,"agent",scorer))
            diagnostic[row["source_group"]].append(contrast(row,"candidate",scorer))
        result = metrics["baseline_vs_agent"]
        clustered = cluster_stats(groups)
        assert np.isclose(clustered["delta"],result["delta_exact_match"])
        output[seed] = dict(baseline=result["baseline_exact_match"], agent=result["candidate_exact_match"],
                            gate=metrics["enabled"], reason=policy["reason"],
                            validation_baseline=policy["validation_baseline"]["exact_match"],
                            validation_best_candidate=policy["best_candidate"],
                            fit_probe_diagnostics=policy["probe_diagnostics"],
                            clustered=clustered, diagnostic=cluster_stats(diagnostic),
                            changes=result["exact_transitions"])
    assert groups_by_seed[0][0] != groups_by_seed[1][0] and groups_by_seed[0][1] != groups_by_seed[1][1]
    common = runs[0].keys() & runs[1].keys()
    common_groups = defaultdict(list)
    common_diagnostic_groups = defaultdict(list)
    for key in sorted(common):
        a,b = (run[key] for run in runs)
        assert a["source_group"] == b["source_group"]
        common_groups[a["source_group"]].append((contrast(a,"agent",scorer)+contrast(b,"agent",scorer))/2)
        common_diagnostic_groups[a["source_group"]].append(
            (contrast(a,"candidate",scorer)+contrast(b,"candidate",scorer))/2)
    return {"runs": output, "common_holdout": cluster_stats(common_groups),
            "common_holdout_diagnostic": cluster_stats(common_diagnostic_groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    root = parser.parse_args().campaign
    combined = {tag:analyze(root,tag,count) for tag,(_,count) in DATASETS.items()}
    lines = ["# CAS v2 on two spatial reasoning tasks", "",
             "Qwen3-VL-4B-Instruct; seeds 42 and 43; each dataset per seed uses 50 questions to fit,",
             "100 to select a policy, and evaluates the remaining pool. 3DSRBench uses original,",
             "unflipped items; SpaceCast-Bench uses single-answer L2/L3 items. Original choice order",
             "was preserved. This is a paired, test-adapted comparison using option accuracy.",
             "The v2 validation gate uses accuracy in place of numeric MRA; all other thresholds",
             "are unchanged. Confidence intervals in this report resample source images/scenes.",
             "", "| Dataset | Seed | Held out | Baseline → agent | Δ (95% CI), pp | Diagnostic candidate Δ, pp | Enabled |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for tag, data in combined.items():
        name = DATASETS[tag][0]
        for seed, r in data["runs"].items():
            lo,hi = r["clustered"]["ci95"]
            lines.append(f"| {name} | {seed} | {r['clustered']['n']} | {r['baseline']:.2%} → {r['agent']:.2%} | "
                         f"{100*r['clustered']['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | "
                         f"{100*r['diagnostic']['delta']:+.2f} | {'yes' if r['gate'] else 'no'} |")
    lines += ["", "Diagnostic candidate results are reported even when the agent falls back to baseline.", "",
              "The two splits reuse questions. The common holdout is the intersection of the two held-out sets;",
              "its interval is conditional on these seeds, not an estimate across unseen splits.", ""]
    for tag,data in combined.items():
        c = data["common_holdout"]; lo,hi=c["ci95"]
        lines.append(f"- {DATASETS[tag][0]}: {c['n']} common questions across {c['groups']} source groups; "
                     f"mean accuracy change {100*c['delta']:+.2f} pp (95% CI {100*lo:+.2f} to {100*hi:+.2f} pp).")
    (root/"summary.json").write_text(json.dumps(combined,indent=2)+"\n")
    (root/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
