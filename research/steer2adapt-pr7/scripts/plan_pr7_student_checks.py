"""Plan and check learner-facing operations solely from the task description."""
import argparse
import json
import re
from pathlib import Path
import torch

from plan_qwen35_pr7_full import base, pairs, reply

META = re.compile(r"\b(json|snake.case|feature proposal|activation|metadata|instruction length|instructions? (short|brief)|knowledge bases?|external sources?)\b", re.I)


@torch.inference_mode()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("out", type=Path)
    args.add_argument("--tasks", nargs="+", required=True, choices=list(base.NOTES))
    opts = args.parse_args()
    model = base.fresh.TaskPlanner("cuda:0")
    for task in opts.tasks:
        folder = opts.out / task
        folder.mkdir(exist_ok=True)
        if (folder / "approved_features.json").exists():
            continue
        brief = base.BO.history.DESCRIPTIONS[task] + " " + base.NOTES[task]
        ask = ("A student will take this multiple-choice test: " + brief +
               "\nWhat specific mental checks can the student use to distinguish the choices? Write only checks the student "
               "can actually perform using the question and their own knowledge. Each must be correct when its stated "
               "conditions hold. Give as few as needed (at most six), avoiding duplicates. "
               "Supply a JSON list of {name, operation}, where operation is a short imperative sentence addressed to the student.")
        proposed = reply(model, "You teach practical exam skills. Answer in English.", ask, pairs, folder, "proposal")
        audit_prompt = ("The student's exam: " + brief + "\nWhich of the following tips really help the student answer accurately? "
                        "Reject false generalizations, irrelevant tips, inaccessible tools, style rules, instructions to an author, "
                        "vague goals, and redundant tips. Require a single specific observable mental check. "
                        "An operation may be used only where its premises actually exist. "
                        "Return one JSON object per tip in an array: name, accept (boolean), reason.\n" +
                        json.dumps([dict(name=p["name"], tip=p["rationale"]) for p in proposed]))
        audit = reply(model, "You spot errors in exam advice; check whether a tip could mislead a student.", audit_prompt,
                      lambda records: base.fresh.review_proposals(records, proposed), folder, "audit") if proposed else []
        flags = {a["name"] for a in audit if a["accept"]}
        selected = [p for p in proposed if p["name"] in flags and not META.search(p["rationale"])]
        base.BO.save(folder/"proposals.json", proposed)
        base.BO.save(folder/"semantic_review.json", audit)
        base.BO.save(folder/"reviewed_features.json", selected)
        base.BO.save(folder/"planning_protocol.json", dict(task=task, model="Qwen3.5-9B", device="cuda",
                     decoded_count=len(proposed), proposed=len(selected), max_count=6, brief=brief, source="task-only independent generation + review"))
        base.BO.save(folder/"approved_features.json", selected)
        print(task, [(f["name"], f["rationale"]) for f in selected], flush=True)


if __name__ == "__main__":
    main()
