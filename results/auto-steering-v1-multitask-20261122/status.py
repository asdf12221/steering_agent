"""Report the candidate and actual deployable policy versus the previous run."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
tasks = "vsi cv 3dsr spacecast flow depth distance mmsi ssi mmvp perception multihop".split()
print("| Task | Final n | Metric | Previous | New baseline | New candidate | New deployed | Deployed Δ (pp) |")
print("|---|---:|---|---:|---:|---:|---:|---:|")
for task in tasks:
    run = ROOT / task
    path = run / "agent/comparison.json"
    if not path.is_file():
        exit_status = run / "exit_status"
        state = f"exit {exit_status.read_text().strip()}" if exit_status.is_file() else (
            "running" if (run / "run.log").exists() else "queued")
        print(f"| {task} | — | {state} | — | — | — | — | — |")
        continue
    m = json.loads(path.read_text())
    print(f"| {task} | {m['n']:,} | {m['metric']} | {m['prior_policy']:.2%} | "
          f"{m['baseline']:.2%} | {m['candidate']:.2%} | {m['deployed']:.2%} | "
          f"{(m['deployed']-m['prior_policy'])*100:+.2f} |")
