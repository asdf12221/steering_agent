"""Verify per-task planning isolation and the frozen final evaluation artifacts."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "results/frozen-toolbox-multitask-20261122/seed-42").is_dir())
PRIOR = ROOT / "results/frozen-toolbox-multitask-20261122/seed-42"
TASKS = "vsi cv 3dsr spacecast flow depth distance mmsi ssi mmvp perception multihop".split()
out = Path(sys.argv[1])


def read(p):
    return json.loads(p.read_text())


def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


total = dict(tasks=0, final_examples=0, baseline_matches=0, policies_enabled=0, candidates=0)
fingerprints = set()
for task in TASKS:
    p = out / task
    if not (p/"test_metrics.json").is_file():
        continue
    assert (p/"exit_status").read_text().strip() == "0", task
    protocol = read(p/"protocol.json")
    assert protocol["task"] == task and protocol["ids"] == read(PRIOR/task/"protocol.json")["ids"]
    ctx = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    assert ctx not in fingerprints
    fingerprints.add(ctx)
    journal = jsonl(p/"memory.jsonl")
    traces = jsonl(p/"planner_rounds.jsonl")
    assert len(journal) == len(traces) == 3
    assert all(row["trace"] == trace and row["context"] == ctx
               for row,trace in zip(journal,traces,strict=True))
    first = json.JSONDecoder().raw_decode(traces[0]["input"].split("\n",1)[1])[0]
    assert set(first) == {"fit_profile","fit_observation","strengths"} and first["fit_profile"]["task"] == task
    assert first["fit_profile"] == read(p/"task_profile.json")
    assert first["fit_observation"] == read(p/"fit_observation.json")
    candidates = []
    layers = set()
    for k,trace in enumerate(traces,1):
        assert trace["turn"] == k
        if k > 1:
            payload = json.JSONDecoder().raw_decode(trace["input"].removeprefix("Selection tool returned: "))[0]
            assert payload == traces[k-2]["tool_observation"]
        layer = trace["layer"]
        if layer is None:
            assert k == 3 and trace["action"] == "S"
            continue
        assert layer in protocol["layers"] and layer not in layers
        layers.add(layer)
        observation = trace["tool_observation"]
        raw = read(p/"selection_rounds"/f"round-{k}"/"policy.json")
        assert raw["candidates"] == observation["candidates"]
        assert raw["selection_baseline"] == observation["selection_baseline"]
        assert {c["strength"] for c in raw["candidates"]} == set(protocol["strengths"])
        assert all(c["layer"] == layer for c in raw["candidates"])
        assert raw["selection_ids"] == protocol["ids"]["selection"]
        candidates.extend(raw["candidates"])
    policy = read(p/"policy.json")
    expected = max(candidates, key=lambda c:(c["mra"], c["exact_match"], -c["strength"], -c["layer"]))
    assert not policy["final_validation_used_for_selection"]
    assert policy["best_candidate"] == expected and policy["candidates"] == candidates
    assert policy["enabled"] == (expected["mra"] > policy["selection_baseline"]["mra"] + 1e-12)
    for split in ("validation","test"):
        predictions = jsonl(p/f"{split}_predictions.jsonl")
        metrics = read(p/f"{split}_metrics.json")
        assert [str(record["id"]) for record in predictions] == protocol["ids"][split]
        assert len(predictions) == metrics["n"] and metrics["selected"] == policy["enabled"]
        if not policy["enabled"]:
            assert all(r["baseline"] == r["agent"] for r in predictions)
    prior = jsonl(PRIOR/task/"test.jsonl")
    assert [str(row["id"]) for row in prior] == protocol["ids"]["test"]
    matches = sum(a["baseline"] == b["baseline"] for a,b in zip(predictions,prior,strict=True))
    print(f"{task}: {len(layers)} sweeps, {len(candidates)} candidates, enabled={policy['enabled']}, "
          f"final n={len(predictions)}, delta={metrics['delta_pp']:+.2f} pp, baseline matches={matches}")
    total["tasks"] += 1
    total["final_examples"] += len(predictions)
    total["baseline_matches"] += matches
    total["policies_enabled"] += policy["enabled"]
    total["candidates"] += len(candidates)

print(json.dumps(total,sort_keys=True))
if "--require-complete" in sys.argv[2:]:
    assert total["tasks"] == len(TASKS)
