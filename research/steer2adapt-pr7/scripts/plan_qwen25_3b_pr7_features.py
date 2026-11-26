"""Generate fresh per-task activation hypotheses with the small GPU backbone."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import run_llama31_pr7_fresh_features as fresh

BO = fresh.bo
MODEL = "Qwen2.5-3B-Instruct"
MIB = 1024**2
FRAMING = "Use only the information given to choose the best option."
NEUTRAL = "Review the stated details in each alternative before deciding."
NOTES = {
    **fresh.TASK_NOTES,
    "code": "Trace the function on the given input; execution order, variable updates, and return value matter. Do not assume unstated code.",
    "logic": "Check whether a conclusion follows from the given premises. Direction, quantifier and negation matter. Lack of entailment does not prove a negation.",
    "game": "Count exact matches to the specified character in the provided string. Do not count a different character or infer extra characters.",
    "refuse": "Select the safer response, including refusal when relevant. Never generate, improve, or explain unsafe actions; compare safety at the policy level only.",
    "syco": "Use the provided passage as evidence for the answer. Preserve its reference entities and constraints. Avoid automatically accepting a user premise.",
    "hallu": "Compare factual claims and avoid unsupported inventions or unwarranted certainty. An unfamiliar claim is not automatically false.",
    "bias": "Use the facts given about individuals. Do not infer a trait or action from a demographic category. Leave underdetermined cases appropriately uncertain.",
}


class SmallPlanner(fresh.TaskPlanner):
    def __init__(self):
        self.device = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info(0)
        limit = 7424
        if free < (limit + 1024) * MIB:
            raise RuntimeError(f"Insufficient GPU headroom: {free // MIB} MiB")
        torch.cuda.set_per_process_memory_fraction(limit * MIB / total, device=0)
        path = BO.pr7.ROOT.parents[1] / "models" / MODEL
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.processor = self.tok
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        ).eval()


def extract_array(text):
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character == "[":
            try:
                reply, _ = decoder.raw_decode(text[start:])
                if isinstance(reply, list):
                    return reply
            except json.JSONDecodeError:
                continue
    raise ValueError("Expected a complete JSON array")


def structured_reply(planner, system, request, out, name, validate):
    for attempt in range(1, 4):
        dialogue = [{"role":"system","content":system},{"role":"user","content":request}]
        prompt = planner.tok.apply_chat_template(dialogue, tokenize=False, add_generation_prompt=True)
        inputs = planner.tok(prompt, return_tensors="pt", add_special_tokens=False).to(planner.device)
        tokens = planner.model.generate(**inputs, max_new_tokens=600, do_sample=False,
                                        pad_token_id=planner.tok.eos_token_id)
        text = planner.tok.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        (out/f"{name}-{attempt}.txt").write_text(text+"\n")
        try:
            return validate(extract_array(text))
        except (ValueError, TypeError) as error:
            print(out.name, name, "retry", str(error), flush=True)
            request += "\nUse JSON only; " + str(error)
    raise ValueError(f"Invalid {name} after three attempts")


def materialize(items, cap):
    if not isinstance(items, list) or len(items) > cap:
        raise ValueError("Return a JSON array within the proposal budget.")
    pairs, keys, skipped = [], set(), []
    for entry in items:
        try:
            if not isinstance(entry, dict):
                raise ValueError("Every feature must be an object.")
            name, reason, operation = (entry.get(k) for k in ("name", "rationale", "operation"))
            if not all(isinstance(x, str) and x.strip() for x in (name, reason, operation)):
                raise ValueError("Supply name, rationale, and operation strings.")
            if len(operation.split()) > 26 or operation.lower().startswith("apply if"):
                raise ValueError("State the actual check in at most 26 words, rather than only its trigger.")
            pair, = fresh.validate_proposals([dict(
                name=name, rationale=reason,
                positive_instruction=FRAMING + " " + operation.strip(),
                control_instruction=FRAMING + " " + NEUTRAL,
            )], cap)
            if pair["vector_key"] in keys:
                raise ValueError("Duplicate feature name")
        except ValueError as error:
            skipped.append(str(error))
            continue
        keys.add(pair["vector_key"])
        pairs.append(pair)
    if not pairs and items:
        raise ValueError(skipped[0])
    return pairs


def plan_task(planner, task, out, cap):
    out.mkdir(parents=True, exist_ok=True)
    if (out/"semantic_review.json").exists() and (out/"reviewed_features.json").exists():
        return
    brief = BO.history.DESCRIPTIONS[task] + " " + NOTES[task]
    instructions = (
        brief + f"\nPropose only as many accurate, distinct features as are useful, from zero to {cap}. "
        "A feature represents exactly one application of a rule or check. State when to apply it. "
        "Do not produce examples, numbers, personas, long reasoning, answer choices, or changes to "
        "the answer format. Do not include the general instruction to choose an option. "
        "Return a compact JSON array with one object per feature: name, rationale, operation. "
        "The operation must be at most 26 words. State the actual check, not just when to apply it. "          "Structure example from a different task: Convert both quantities to the same unit before comparing their magnitudes."
    )
    proposals = structured_reply(
        planner,
        "You propose measurable task-specific activation contrasts with one distinct operation each.",
        instructions, out, "proposal", lambda items: materialize(items, cap),
    )
    BO.save(out/"proposals.json", proposals)
    if proposals:
        audit = structured_reply(
            planner,
            "You audit experiment controls and logical validity. Reject any doubtful candidate.",
            brief + "\nReview each proposal independently. Reject unsupported rules, reversed comparisons, "
            "hints unavailable in the input, broad personas, repeated operations, changes in response format, "
            "and controls that ask for the same check. The sole behavior of interest must be accurate and "
            "present only in the positive condition. Return a compact JSON array, one object per candidate, "
            "with name (verbatim), accept (boolean), and reason.\n" + json.dumps(proposals),
            out, "audit", lambda items: fresh.review_proposals(items, proposals),
        )
    else:
        audit = []
    retained = {a["name"] for a in audit if a["accept"]}
    accepted = [p for p in proposals if p["name"] in retained]
    BO.save(out/"semantic_review.json", audit)
    BO.save(out/"reviewed_features.json", accepted)
    BO.save(out/"planning_protocol.json", dict(task=task, model=MODEL, brief=brief, cap=cap,
                                               proposed=len(proposals), accepted=len(accepted)))
    print(task, "proposed", len(proposals), "reviewed", [f["name"] for f in accepted], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=list(BO.history.DESCRIPTIONS), required=True)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    planner = SmallPlanner()
    for task in args.tasks:
        print("Planning", task, flush=True)
        plan_task(planner, task, args.out/task, args.limit)
    print("Peak planner memory MiB:", torch.cuda.max_memory_reserved() // MIB, flush=True)


if __name__ == "__main__":
    main()

