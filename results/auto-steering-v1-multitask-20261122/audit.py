"""Validate recorded runs, audited splits and per-task candidate counts."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
old = root.parent / "frozen-toolbox-multitask-20261122" / "seed-42"
tasks = "vsi cv 3dsr spacecast flow depth distance mmsi ssi mmvp perception multihop".split()

def load(path):
    return json.loads(path.read_text())

totals = dict(final_examples=0, baseline_text_matches=0,
              evaluated_candidates=0, selected=0, deployable=0)
for task in tasks:
    task_dir = root / task
    agent = task_dir / "agent"
    assert (task_dir / "exit_status").read_text().strip() == "0", task
    old_ids = load(old / task / "protocol.json")["ids"]
    new_ids = load(agent / "split_ids.json")
    for a, b in zip(
        ("fit", "selection", "validation", "test"),
        ("direction_fit", "parameter_selection", "independent_validation", "final_test"),
        strict=True,
    ):
        assert old_ids[a] == new_ids[b], (task, b)
    split_ids = list(new_ids.values())
    assert sum(map(len, split_ids)) == len(set().union(*map(set, split_ids))), task
    old_predictions = [json.loads(line) for line in (old / task / "test.jsonl").read_text().splitlines()]
    new_predictions = [json.loads(line) for line in (agent / "final_test.jsonl").read_text().splitlines()]
    summary = load(agent / "comparison.json")
    search = load(agent / "strategy_search.json")
    assert [r["id"] for r in new_predictions] == new_ids["final_test"], task
    assert [str(r["id"]) for r in old_predictions] == old_ids["test"], task
    assert len(new_predictions) == summary["n"], task
    assert len(search["candidate_results"]) == 32, task
    assert {r["method"] for r in search["candidate_results"]} == {"caa", "ridge-probe"}, task
    if not summary["candidate_enabled"]:
        assert all(r["baseline_prediction"] == r["steered_prediction"] for r in new_predictions), task
    assert summary["deployable"] == load(agent / "deployment.json")["deployable"], task
    totals["final_examples"] += summary["n"]
    totals["baseline_text_matches"] += sum(
        a["baseline"] == b["baseline_prediction"]
        for a, b in zip(old_predictions, new_predictions, strict=True))
    totals["evaluated_candidates"] += len(search["candidate_results"])
    totals["selected"] += summary["candidate_enabled"]
    totals["deployable"] += summary["deployable"]
    top = max(search["candidate_results"], key=lambda r: r["mean_utility_delta"])
    print(f"{task}: top selection {top['method']} gain={100*top['mean_utility_delta']:+.2f} pp "
          f"(corrected CI {top['utility_delta_ci']}); enabled={summary['candidate_enabled']}; "
          f"deployable={summary['deployable']}")
print(json.dumps(totals, sort_keys=True))
