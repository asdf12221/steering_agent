"""Propose and review a variable number of fresh steering features, then fit them."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import torch

import run_llama31_pr7_steer2adapt_bo as bo
from agent.task_features import feature_vector_key

GRID = bo.history
CHECKED_FIELDS = ("name", "rationale", "positive_instruction", "control_instruction")
TASK_NOTES = {
    "social": (
        "The task chooses the more coherent one of two short social stories, using only stated evidence. "
        "Distinguish an agent's observation from the true world state. Keep object, location, person, "
        "and comparison direction fixed when checking coherence. Treat action or effort as conditional "
        "evidence of preference. Random choice alone does not establish either preference or indifference. "
        "An unstated fact does not by itself justify the opposite. Apply checks only when their premise is stated."
    ),
    "arithmetic": (
        "The task chooses a candidate solution to a linear equation. Preserve equality when rearranging "
        "terms, distinguish a coefficient from the adjusted right side, and check only the supplied options."
    ),
}


def validate_proposals(items, budget):
    if not isinstance(items, list) or len(items) > budget:
        raise ValueError("Expected a JSON array within the proposal budget")
    result = []
    keys = set()
    for entry in items:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip() for key in CHECKED_FIELDS
        ):
            raise ValueError("Each feature needs four non-empty string fields")
        feature = {key: entry[key].strip() for key in CHECKED_FIELDS}
        key = feature_vector_key(feature["name"])
        if key in keys:
            raise ValueError("Duplicate feature name")
        positive, control = (feature[k] for k in ("positive_instruction", "control_instruction"))
        sizes = [len(x.split()) for x in (positive, control)]
        if positive.casefold() == control.casefold() or max(sizes) > 40 or max(sizes) > 3 * min(sizes):
            raise ValueError("Positive/control wording is identical or poorly matched")
        if any(re.search(r"\d|\b(?:persona|roleplay|verbosity|answer format)\b", x, flags=re.I)
               for x in (positive, control)):
            raise ValueError("Instructions must avoid task instances and format or persona changes")
        keys.add(key)
        result.append(dict(**feature, vector_key=key, source="fresh_task_planner"))
    return result


def parse_array(reply):
    return json.loads(reply[reply.index("["):reply.rindex("]") + 1])


class TaskPlanner:
    def __init__(self, device):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        model_path = bo.pr7.ROOT.parents[1] / "models/Qwen3.5-9B"
        self.device = torch.device(device)
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.tok = self.processor.tokenizer
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=dtype,
            attn_implementation="sdpa", device_map={"": self.device},
        ).eval()

    def json_reply(self, system, request, out, name, validate):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        for attempt in range(2):
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
            result = self.model.generate(
                **inputs, max_new_tokens=512, do_sample=False, pad_token_id=self.tok.eos_token_id,
            )
            reply = self.tok.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            (out / f"{name}-{attempt + 1}.txt").write_text(reply + "\n")
            try:
                return validate(parse_array(reply))
            except (ValueError, TypeError) as error:
                print(name, "retry", str(error), flush=True)
                messages[1]["content"] = request + "\nUse compact JSON and meet structural rules: " + str(error)
        raise ValueError(f"Planner did not return a valid {name}")


def review_proposals(items, proposals):
    if not isinstance(items, list):
        raise ValueError("Expected one audit record per feature")
    expected = {x["name"] for x in proposals}
    seen = set()
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError("Invalid audit record")
        name, passed, reason = (entry.get(k) for k in ("name", "accept", "reason"))
        if name not in expected or name in seen or type(passed) is not bool or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Audit records must contain the exact feature name, a boolean accept, and a reason")
        seen.add(name)
    if seen != expected:
        raise ValueError("Audit must cover every proposal")
    return items


def plan(task, args):
    note = GRID.DESCRIPTIONS[task] + " " + TASK_NOTES.get(task, "")
    print("Loading Qwen planner on", args.device, flush=True)
    planner = TaskPlanner(args.device)
    proposal_brief = (
        note
        + "\nPropose only distinguishable, factually valid single checks useful for this task. "
          "Choose how many the task warrants, including zero if none are justified. "
          "The maximum is " + str(args.budget) + ", which is only a budget, not a target. "
          "A positive instruction should add one bounded check to the ordinary task. "
          "Its control should be a neutral way to ask for the same task, with comparable length, "
          "the same response format, and without that one check. Do not include personas, "
          "example items, explicit answer options, changes in verbosity, or an instruction to "
          "produce a chain of reasoning. Give each pair in plain English at most two short sentences. "
          "Use a compact JSON array of objects: name, rationale, positive_instruction, control_instruction."
    )
    proposals = planner.json_reply(
        "You design contrastive prompts for extracting task-specific activation directions.",
        proposal_brief, args.out, "proposal", lambda items: validate_proposals(items, args.budget),
    )
    bo.save(args.out / "proposals.json", proposals)
    print("Fresh proposals:", [f["name"] for f in proposals], flush=True)
    audit_brief = (
        note
        + "\nReview every candidate conservatively. Reject an invalid implication, an unstated assumption, "
          "a broad persona, an irrelevant cue, a mixture of operations, a near duplicate, changes in "
          "the requested answer, or a control that explicitly requires the same check. An agent's belief "
          "need not be true. A random choice is not evidence of indifference. Watch for reversals of more/less. "
          "Accept only a clear task-grounded positive/control contrast suitable for measuring activation differences. "
          "Do not rewrite the features. Return one compact JSON object per feature in an array, "
          "with name (verbatim), accept (boolean), and reason.\n"
        + json.dumps(proposals)
    )
    audit = planner.json_reply(
        "You independently audit the factual validity and experimental control of steering proposals.",
        audit_brief, args.out, "audit", lambda items: review_proposals(items, proposals),
    ) if proposals else []
    bo.save(args.out / "semantic_review.json", audit)
    accepted_names = {entry["name"] for entry in audit if entry["accept"]}
    accepted = [f for f in proposals if f["name"] in accepted_names]
    bo.save(args.out / "reviewed_features.json", accepted)
    bo.save(args.out / "planning_protocol.json", dict(
        task=task, model="Qwen3.5-9B", device=args.device, proposal_budget=args.budget,
        proposed=len(proposals), accepted=len(accepted), task_description=note,
    ))
    print("Semantically accepted:", [x["name"] for x in accepted], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", choices=list(GRID.DESCRIPTIONS), default="social")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", choices=GRID.SEEDS, default=GRID.SEEDS)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plan:
        plan(args.task, args)
        return

    revision = subprocess.check_output(
        ["git", "-C", str(bo.pr7.REPO), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != bo.pr7.HEAD:
        raise ValueError(f"Unexpected upstream revision {revision}")
    features = json.loads((args.out / "reviewed_features.json").read_text())
    bo.pr7.LAYERS = bo.LAYERS
    model = bo.pr7.Llama()
    scope = GRID.evaluator(args.task, model)
    baseline = None
    if args.task == "arithmetic":
        baseline = scope["margins"](scope["scores"](scope["data"]))
    for seed in args.seeds:
        out = args.out / str(seed)
        bo.run_seed(args.task, seed, model, scope, features, baseline, out)


if __name__ == "__main__":
    main()

