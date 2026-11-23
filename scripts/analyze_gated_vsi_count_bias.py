"""Audit numeric answer bias from saved gated VSI-Bench counting predictions."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def number(text):
    match = re.search(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return float(match.group()) if match else None


def score(pred, truth):
    """Frozen evaluator MRA in integer tenths, avoiding cancellation noise."""
    if pred is None:
        return 0
    if not truth:
        return 10 * math.isclose(pred, 0, abs_tol=1e-8)
    return sum(abs(pred - truth) / abs(truth) <= i / 100 + 1e-12 for i in range(5, 51, 5))


def stats(rows, field):
    n = len(rows)
    truth, base, agent = ([number(r[k]) for r in rows] for k in ("answer", "baseline", field))
    assert all(x is not None for x in truth)
    delta_by_truth, delta_by_changed_to, corrections, regressions = (Counter() for _ in range(4))
    base_score = agent_score = em_base = em_agent = reverted_2 = outside_2_gain = 0
    new_2 = new_2_wrong = new_2_right = 0
    for t, b, a in zip(truth, base, agent):
        sb, sa = score(b, t), score(a, t)
        diff = sa - sb
        base_score += sb
        agent_score += sa
        em_base += b == t
        em_agent += a == t
        delta_by_truth[t] += diff
        if a != b:
            delta_by_changed_to[a] += diff
        if a == 2 and b != 2:
            new_2 += 1
            new_2_wrong += t != 2
            new_2_right += t == 2
            reverted_2 += diff
            if t != 2:
                outside_2_gain += diff
        if b != t == a:
            corrections[t] += 1
        if b == t != a:
            regressions[t] += 1
    total_delta = agent_score - base_score
    truths, bases, agents = map(Counter, (truth, base, agent))
    mode, mode_n = agents.most_common(1)[0]
    non2_n = n - truths[2]
    pp = lambda units: round(10 * units / n, 9)
    as_json = lambda mapping: json.dumps({str(int(k)) if k is not None and k.is_integer() else str(k): v
                                          for k, v in mapping.items()}, ensure_ascii=False)
    return dict(n=n, baseline_mra=base_score / (10 * n), agent_mra=agent_score / (10 * n),
                mra_delta_pp=pp(total_delta), baseline_exact=em_base / n, agent_exact=em_agent / n,
                exact_delta_pp=round(100 * (em_agent-em_base) / n, 9), truth_2=truths[2],
                baseline_2=bases[2], agent_2=agents[2], net_pred_2=agents[2]-bases[2],
                new_2=new_2, new_2_true=new_2_right, new_2_false=new_2_wrong,
                truth_2_contribution_pp=pp(delta_by_truth[2]),
                non2_mra_delta_pp=round(10 * (total_delta-delta_by_truth[2]) / non2_n, 9) if non2_n else None,
                non2_exact_delta_pp=(round(100 * (em_agent-em_base-corrections[2]+regressions[2]) / non2_n, 9)
                                    if non2_n else None),
                new_2_contribution_pp=pp(reverted_2),
                new_2_non2_contribution_pp=pp(outside_2_gain),
                delta_if_revert_new_2_pp=pp(total_delta-reverted_2),
                output_mode=mode, output_mode_count=mode_n, corrected=sum(corrections.values()),
                corrected_truth_2=corrections[2], regressed=sum(regressions.values()),
                regressed_truth_2=regressions[2], const_2_mra=sum(score(2, t) for t in truth) / (10 * n),
                const_2_exact=truths[2] / n, truth_counts=as_json(truths),
                baseline_counts=as_json(bases), agent_counts=as_json(agents),
                mra_pp_by_truth=as_json({k: pp(v) for k, v in delta_by_truth.items()}),
                mra_pp_by_changed_to=as_json({k: pp(v) for k, v in delta_by_changed_to.items()}),
                corrections_by_truth=as_json(corrections), regressions_by_truth=as_json(regressions))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dir", type=Path)
    p.add_argument("--csv", required=True, type=Path)
    a = p.parse_args()
    validation_ids = set(read(a.task_dir / "four_way_split.json")["ids"]["validation"])
    validation_baseline = {r["id"]: r["baseline"] for r in jsonl(a.task_dir / "dev100_baseline.jsonl")}
    assert validation_baseline.keys() == validation_ids
    audits = []
    for round_path in sorted((a.task_dir / "trials").glob("trial-*/trial_summary.json")):
        trial = round_path.parent
        for candidate in read(round_path)["fold_results"]:
            if candidate.get("status") == "failed" or not candidate.get("best_candidate"):
                continue
            f = trial / f"fold-{candidate['fold']}"
            frozen_file = f / "frozen_policy.json"
            policy = read(frozen_file)
            c = policy["best_candidate"]
            ident = dict(trial=trial.name, fold=f.name, proposal_id=candidate["proposal_id"], method=c["method"],
                         layer=c["layer"], strength=c["strength"], injection_target=c["injection_target"],
                         injection_head=c["injection_head"], injection_position=c["injection_position"],
                         toolbox_method=c["toolbox_method"], gate_enabled=policy["enabled"])
            rows = jsonl(f / "selection_predictions.jsonl")
            assert len(rows) == len(policy["selection_ids"]) and {row["id"] for row in rows} == set(policy["selection_ids"]), f
            audit = stats(rows, c["field"])
            for actual, expected in ((audit["baseline_mra"], policy["selection_baseline"]["mra"]),
                                     (audit["agent_mra"], c["mra"]),
                                     (audit["mra_delta_pp"], candidate["delta_mra"] * 100)):
                assert math.isclose(actual, expected, abs_tol=1e-8), (f, actual, expected)
            audits.append(dict(split="selection50", **ident, **audit))

            if (f / "dev100_metrics.json").is_file():
                m = read(f / "dev100_metrics.json")
                rows = jsonl(f / "dev100_predictions.jsonl")
                digest = hashlib.sha256(frozen_file.read_bytes()).hexdigest()
                assert len(rows) == m["n"] == 100 and {r["id"] for r in rows} == validation_ids, f
                assert {r["id"]: r["baseline"] for r in rows} == validation_baseline, f
                assert {r["policy_sha256"] for r in rows} == {digest} == {m["policy_sha256"]}, f
                audit = stats(rows, "agent")
                for kind in ("baseline", "agent"):
                    assert math.isclose(audit[f"{kind}_mra"], m[kind]["mra"], abs_tol=1e-8), f
                    assert math.isclose(audit[f"{kind}_exact"], m[kind]["exact_match"], abs_tol=1e-8), f
                assert math.isclose(audit["mra_delta_pp"], m["delta_pp"], abs_tol=1e-8), f
                audits.append(dict(split="dev100", **ident, **audit))
    with a.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audits[0]))
        writer.writeheader()
        writer.writerows(audits)


if __name__ == "__main__":
    main()
