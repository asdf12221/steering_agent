"""Print campaign progress and paired final-test scores."""
from pathlib import Path
import json

out = Path(__file__).resolve().parent
tasks = "vsi cv 3dsr spacecast flow depth distance mmsi ssi mmvp perception multihop".split()

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

print("| Task | Final n | State | Baseline | Frozen | Delta (pp) | 95% CI (pp) |")
print("|---|---:|---|---:|---:|---:|---:|")
for task in tasks:
    path = out / "seed-42" / task
    protocol = read(path / "protocol.json") or read(path / "preflight_protocol.json")
    metrics = read(path / "metrics.json")
    if metrics:
        test = metrics["test"]
        low, high = test["delta_ci"]
        state = "enabled" if metrics["enabled"] else "baseline fallback"
        print(f"| {task} | {test['n']} | {state} | {test['baseline_mean']:.2%} | "
              f"{test['steered_mean']:.2%} | {100*test['mean_delta']:+.2f} | "
              f"[{100*low:+.2f}, {100*high:+.2f}] |")
    else:
        exit_status = path / "exit_status"
        state = (f"exit {exit_status.read_text().strip()}" if exit_status.exists()
                 else "started" if (path / "run.log").exists()
                 else "queued")
        if (path / "split_error.json").exists():
            state = "split unavailable"
        print(f"| {task} | {protocol.get('counts', {}).get('test', '—')} | {state} | — | — | — | — |")
