"""Compare completed CAS v3 runs against CAS v2 on identical splits."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text())

print("| Task | Seed | Holdout | v2 agent Δ | v3 agent Δ | v3 candidate Δ | v3 enabled | Status |")
print("|---|---:|---:|---:|---:|---:|---|---|")
for line in (root/"runs.tsv").read_text().splitlines():
    seed, task, _, ref = line.split("\t")
    base = root.parent/ref
    run = root/f"seed-{seed}"/task
    v2split = read(base/"split.json")
    n = len(v2split["heldout"])
    status = run/"exit_status"
    if not status.exists() or status.read_text().strip() != "0":
        state = f"exit {status.read_text().strip()}" if status.exists() else (
            "started" if (run/"run.log").exists() else "queued")
        print(f"| {task} | {seed} | {n} | — | — | — | — | {state} |")
        continue
    assert read(run/"split.json") == v2split, (task,seed,"split mismatch")
    with (run/"heldout.jsonl").open() as f:
        ids = [str(json.loads(line)["id"]) for line in f]
    assert sorted(ids) == sorted(str(row["id"]) for row in v2split["heldout"]), (task,seed)
    v2, v3 = read(base/"metrics.json"), read(run/"metrics.json")
    def delta(metrics, field="agent"):
        s = metrics[f"baseline_vs_{field}"]
        assert s["n"] == n
        return f"{s['delta_mra'] * 100:+.2f}"
    same = v2["baseline_vs_agent"]["baseline_mra"] == v3["baseline_vs_agent"]["baseline_mra"]
    print(f"| {task} | {seed} | {n} | {delta(v2)} | {delta(v3)} | {delta(v3,'candidate')} | "
          f"{'yes' if v3['enabled'] else 'no'} | {'complete' if same else 'baseline scores differ'} |")
