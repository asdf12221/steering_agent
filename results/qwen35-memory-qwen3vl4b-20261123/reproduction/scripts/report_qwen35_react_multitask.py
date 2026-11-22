"""Summarize finished Qwen3.5/ReAct tasks and audit comparable final predictions."""
import json
import os
from pathlib import Path
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
old = root/"results/frozen-toolbox-multitask-20261122/seed-42"
out = Path(sys.argv[1])
tasks = "vsi cv 3dsr spacecast flow depth distance mmsi ssi mmvp perception multihop".split()
rows = ["| Task | Final n | Metric | Qwen3-VL baseline | With ReAct steering | Δ vs baseline (pp) | Validation Δ (pp) | Prior baseline text matches |",
        "|---|---:|---|---:|---:|---:|---:|---:|"]
done = 0
for task in tasks:
    p = out/task
    report = p/"test_metrics.json"
    if not report.is_file():
        status = p/"exit_status"
        label = f"Exit {status.read_text().strip()}" if status.exists() else ("Running" if (p/"run.log").exists() else "Queued")
        rows.append(f"| {task} | — | {label} | — | — | — | — | — |")
        continue
    read = lambda f: json.loads(f.read_text())
    m, v = read(report), read(p/"validation_metrics.json")
    ids = read(p/"protocol.json")["ids"]
    assert ids == read(old/task/"protocol.json")["ids"], task
    pairs = [list(map(json.loads, f.read_text().splitlines())) for f in
             (p/"test_predictions.jsonl",old/task/"test.jsonl")]
    for pair in pairs:
        assert [str(r["id"]) for r in pair] == ids["test"], task
    matches = sum(a["baseline"] == b["baseline"] for a,b in zip(*pairs,strict=True))
    rows.append(f"| {task} | {m['n']:,} | {m['metric']} | {m['baseline']['mra']:.2%} | "
                f"{m['agent']['mra']:.2%} | {m['delta_pp']:+.2f} | {v['delta_pp']:+.2f} | "
                f"{matches:,}/{m['n']:,} |")
    done += 1
text = f"{done}/12 tasks complete.\n\n" + "\n".join(rows) + "\n"
with tempfile.NamedTemporaryFile(mode="w", dir=os.getenv("TMPDIR"), delete=False) as temp:
    temp.write(text)
try:
    os.replace(temp.name,out/"final_results.md")
except OSError:
    Path(out/"final_results.md").write_text(text)
    Path(temp.name).unlink()
print(text,end="")
