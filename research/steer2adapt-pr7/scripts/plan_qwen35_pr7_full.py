"""Generate and independently audit fresh task-local activation contrasts on GPU."""
import argparse
import json
from pathlib import Path

import torch

import plan_qwen25_3b_pr7_features as base


def reply(model, system, request, validate, folder, label):
    original = request
    for attempt in range(3):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        prompt = model.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = model.tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        seq = model.model.generate(**inputs, do_sample=False, max_new_tokens=1100,
                                   pad_token_id=model.tok.eos_token_id)
        result = model.tok.decode(seq[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        (folder / f"{label}-{attempt+1}.txt").write_text(result + "\n")
        try:
            return validate(base.extract_array(result))
        except (ValueError, TypeError) as exc:
            print(folder.name, label, str(exc), flush=True)
            request = original + "\nCorrect the JSON response: " + str(exc)
    raise ValueError(f"Invalid {label} after three attempts")


def pairs(records):
    if len(records) > 6:
        raise ValueError("Use at most six features")
    proposals = []
    for row in records:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip()
                                                for k in ["name", "operation"]):
            raise ValueError("Every entry needs name and operation strings")
        operation = row["operation"].strip()
        proposals.append(dict(name=row["name"], rationale=operation,
                              positive_instruction="Choose the best answer. " + operation,
                              control_instruction="Choose the best answer. Review the wording and information in each option carefully."))
    return base.fresh.validate_proposals(proposals, 6)


def plan(model, task, root):
    folder = root / task
    folder.mkdir(exist_ok=True)
    if (folder / "planning_protocol.json").exists():
        return
    brief = base.BO.history.DESCRIPTIONS[task] + " " + base.NOTES[task]
    request = (brief + "\nInvent only the distinct, reliable checks this task warrants (zero to six). "
               "Use one short executable instruction per feature, and express any necessary condition. "
               "Each operation must be a single semantic change from a neutral comparison of the options. "
               "Avoid generic attention, redundant checks, examples, concrete answers and output-format instructions. "
               "Use only task metadata. Return a JSON array with fields name (snake_case) and operation (at most 22 words).")
    proposed = reply(model, "Design isolated contrastive operations for activation steering.", request, pairs, folder, "proposal")
    base.BO.save(folder / "proposals.json", proposed)
    audit_request = (brief + "\nAudit each operation for domain validity and suitability as one activation contrast against "
                     "the neutral instruction. Reject assumptions that need absent evidence, invalid implications, scope errors, "
                     "irrelevant checks, redundant variants or multiple distinct operations merged into one. If redundant, "
                     "keep only the clearest. A conditional check is valid when the premise is given. "
                     "Return an array with name (verbatim), accept (boolean), reason (short).\n" + json.dumps(proposed))
    audit = reply(model, "Review every candidate independently and conservatively.", audit_request,
                  lambda items: base.fresh.review_proposals(items, proposed), folder, "audit") if proposed else []
    accepted = {entry["name"] for entry in audit if entry["accept"]}
    reviewed = [f for f in proposed if f["name"] in accepted]
    base.BO.save(folder / "semantic_review.json", audit)
    base.BO.save(folder / "reviewed_features.json", reviewed)
    base.BO.save(folder / "planning_protocol.json", dict(
        model="Qwen3.5-9B", target="Llama-3.2-3B-Instruct", device="cuda", task=task, brief=brief,
        proposal_budget=6, decoded_count=len(proposed), review_count=len(reviewed), thinking=False,
        mode="fresh free-form generation and separate semantic audit; final eligibility checked before evaluation",
    ))
    print(task, "proposed", len(proposed), "reviewed", [r["name"] for r in reviewed], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="+", required=True, choices=list(base.NOTES))
    args = parser.parse_args()
    model = base.fresh.TaskPlanner("cuda:0")
    for task in args.tasks:
        plan(model, task, args.out)
    print("Peak planner MiB", torch.cuda.max_memory_reserved() // (1024**2), flush=True)


if __name__ == "__main__":
    main()
