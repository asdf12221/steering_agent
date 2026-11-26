"""Evaluate PR 7's instruction-contrast steering with Llama on text option pairs."""
import argparse
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party/steering_agent-main-20261125"
sys.path.insert(0, str(REPO))
from agent.task_features import normalize_task_features
from strategies.vector_composition import compose_vectors, cosine_similarity
from strategies.vector_strategies import build_direction
from serve_steering_planner import request

LAYERS = (12, 18, 24)
STRENGTHS = (0.1, 0.4)
HEAD = "c1fca838d0ee0e9dcbe7bc0563e18394d89b0179"
DESCRIPTIONS = {
    "number_sequence_easy": "Infer the next value of an integer sequence.",
    "simple_equations_easy": "Solve an elementary linear equation.",
    "spatial_relational": "Choose the spatial description with consistent reciprocal relations.",
    "object_motion_forces": "Choose the physically consistent description of motion and forces.",
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_rows(task):
    source = ROOT.parents[1] / "datasets/Steer2Adapt-author-copy/data/eval_data" / f"{task}.json"
    rng = random.Random(42)
    raw = list(enumerate(json.loads(source.read_text())))
    rng.shuffle(raw)
    rows, seen = [], set()
    for index, item in raw:
        question = item["problem"].strip()
        correct, wrong = (str(item[k]).strip() for k in ("correct_answer", "incorrect_answer"))
        key = (" ".join(question.casefold().split()),) if question else tuple(sorted((correct, wrong)))
        if key in seen or not correct or not wrong or correct == wrong:
            continue
        seen.add(key)
        options = [correct, wrong]
        rng.shuffle(options)
        prompt = f"{question or 'Choose the consistent description.'}\nA) {options[0]}\nB) {options[1]}\nReply with the correct option letter only."
        rows.append(dict(id=index, prompt=prompt, answer="AB"[options.index(correct)]))
    if len(rows) < 200:
        raise ValueError(f"{task} has only {len(rows)} distinct examples")
    return rows[:50], rows[50:100], rows[100:200]


def propose(socket, task, fit, out):
    user = (
        "Propose exactly 3 distinct, task-specific behavioral hypotheses for activation steering. "
        "For each use JSON keys name, rationale, positive_instruction, control_instruction. "
        "Use paired instructions of roughly equal length, with only the behavior differing. "
        "Each instruction must solve the task and use the original response format. "
        "Do not put example answers inside the instructions. Return only a JSON array.\n"
        + DESCRIPTIONS[task] + "\nFit examples:\n" + "\n\n".join(x["prompt"] for x in fit[:5])
    )
    replies = []
    for attempt in range(3):
        prompt = user + ("\nUse strict JSON, no markdown. Keep each field under 20 words." if attempt else "")
        result = request(socket, {"chat": [{"role": "user", "content": prompt}], "explain": True})
        raw = result["explanation"]
        replies.append(raw)
        save(out / "feature_replies.json", replies)
        try:
            features = normalize_task_features(json.loads(raw[raw.index("["):raw.rindex("]") + 1]))
            if len(features) == 3:
                return features
        except ValueError:
            continue
    raise RuntimeError("Qwen did not produce three valid feature hypotheses")


class Llama:
    def __init__(self):
        model_path = ROOT.parents[1] / "models/Llama-3.1-8B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        ).eval()
        self.labels = [self.tokenizer.encode(x, add_special_tokens=False) for x in "AB"]
        if any(len(x) != 1 for x in self.labels):
            raise ValueError("Each option label must be one token")
        self.labels = [x[0] for x in self.labels]

    def prompt_ids(self, row, instruction=None):
        chat = []
        if instruction:
            chat.append({"role": "system", "content": instruction})
        chat.append({"role": "user", "content": row["prompt"]})
        prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return ids if not instruction else ids + self.tokenizer.encode(row["answer"], add_special_tokens=False)

    def forward(self, ids, capture=(), steer=None):
        batch = self.tokenizer.pad({"input_ids": ids}, return_tensors="pt").to(self.model.device)
        end = batch.attention_mask.sum(1) - 1
        row = torch.arange(len(ids), device=end.device)
        states, hooks = {}, []

        def capture_at(layer):
            def hook(_, args):
                states[layer] = args[0][row, end].float().cpu()
            return hook

        def inject(_, args):
            hidden = args[0].clone()
            raw = hidden[row, end]
            direction, strength = steer[1:]
            delta = raw.float().norm(dim=-1, keepdim=True) * direction.to(raw.device) * strength
            hidden[row, end] = (raw.float() + delta).to(raw.dtype)
            return (hidden, *args[1:])

        for layer in capture:
            hooks.append(self.model.model.layers[layer].register_forward_pre_hook(capture_at(layer)))
        if steer:
            hooks.append(self.model.model.layers[steer[0]].register_forward_pre_hook(inject))
        try:
            hidden = self.model.model(**batch, use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[row, end])[:, self.labels].float().cpu()
        finally:
            for hook in hooks:
                hook.remove()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite option logits")
        return states, logits

    def extract(self, rows, instruction):
        ids = [self.prompt_ids(row, instruction) for row in rows]
        batches = [self.forward(ids[i:i+12], capture=LAYERS)[0] for i in range(0, len(ids), 12)]
        return {layer: torch.cat([batch[layer] for batch in batches]) for layer in LAYERS}

    def logits(self, rows, steer=None, instruction=None):
        # Instruction controls are placed in the prompt without supplying the answer.
        plain = [self.prompt_ids(row) if instruction is None else self.prompt_ids(row, instruction)[:-1]
                 for row in rows]
        return torch.cat([self.forward(plain[i:i+16], steer=steer)[1] for i in range(0, len(plain), 16)])


def predictions(logits):
    return ["AB"[index] for index in logits.argmax(1).tolist()]


def correct(rows, logits):
    return sum(row["answer"] == pred for row, pred in zip(rows, predictions(logits), strict=True))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DESCRIPTIONS)
    parser.add_argument("socket", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() == HEAD
    args.out.mkdir(parents=True, exist_ok=True)
    fit, selection, test = load_rows(args.task)
    save(args.out / "split.json", {key: [r["id"] for r in rows] for key, rows in
                                  zip(("fit", "selection", "test"), (fit, selection, test))})
    features = propose(args.socket, args.task, fit, args.out)
    save(args.out / "features.json", features)
    print("Qwen feature hypotheses ready", flush=True)

    model = Llama()
    bank = {}
    for feature in features:
        pos = model.extract(fit, feature["positive_instruction"])
        ctl = model.extract(fit, feature["control_instruction"])
        vectors = {}
        for layer in LAYERS:
            direction = build_direction("mean_contrastive", list(zip(pos[layer], ctl[layer], strict=True)))
            if direction.norm() <= 1e-8:
                raise ValueError("Degenerate feature vector")
            vectors[layer] = torch.nn.functional.normalize(direction, dim=0)
        bank[feature["name"]] = vectors

    names = list(bank)
    pairs = list(itertools.combinations(names, 2))
    similarity = {str(layer): {f"{a} / {b}": cosine_similarity(bank[a][layer], bank[b][layer])
                               for a, b in pairs} for layer in LAYERS}
    save(args.out / "fit_cosines.json", similarity)

    chat = [{"role": "user", "content": (
        "Choose the best pair of complementary task behaviors to combine. "
        "Pick the corresponding option letter. Use the fit-only cosine similarities and hypotheses.\n"
        + DESCRIPTIONS[args.task] + "\n" + json.dumps(features)
        + "\nChoices: " + json.dumps(dict(zip("ABC", pairs)))
        + "\nCosines: " + json.dumps(similarity)
    )}]
    ballot = request(args.socket, {"chat": chat, "labels": list("ABC")})
    pair = pairs["ABC".index(ballot["action"])]
    weight_ballot = request(args.socket, {"chat": [{"role": "user", "content": (
        "Set weights for two complementary steering features using the task and feature descriptions. "
        "Choose A for [0.5,0.5], B for [0.67,0.33], C for [0.33,0.67].\n"
        + DESCRIPTIONS[args.task] + "\nOrdered pair: " + str(pair) + "\n" + json.dumps(features)
    )}], "labels": list("ABC")})
    weights = dict(A=[0.5, 0.5], B=[0.67, 0.33], C=[0.33, 0.67])[weight_ballot["action"]]
    composition = "weighted_composition"
    bank[composition] = {
        layer: torch.nn.functional.normalize(compose_vectors([bank[name][layer] for name in pair], weights), dim=0)
        for layer in LAYERS
    }
    save(args.out / "composition.json", dict(pair=pair, weights=weights, pair_ballot=ballot,
                                            weight_ballot=weight_ballot))
    torch.save(bank, args.out / "vector_bank.pt")

    baseline_selection = model.logits(selection)
    baseline_hits = correct(selection, baseline_selection)
    trials, best, best_hits = [], None, -1
    for name, vectors in bank.items():
        for layer, vector in vectors.items():
            for strength in STRENGTHS:
                steer = (layer, vector, strength)
                steered = model.logits(selection, steer)
                margin_delta = ((steered[:, 0] - steered[:, 1]) -
                                (baseline_selection[:, 0] - baseline_selection[:, 1])).abs().mean().item()
                hits = correct(selection, steered)
                trial = dict(name=name, layer=layer, strength=strength, hits=hits, margin_delta=margin_delta)
                trials.append(trial)
                if margin_delta > 0.001 and hits > best_hits:
                    best, best_hits = trial, hits
    if best is None:
        raise RuntimeError("No candidate passed injection preflight")
    enabled = best_hits > baseline_hits
    save(args.out / "frozen_policy.json", dict(candidate=best, enabled=enabled, baseline_hits=baseline_hits,
                                              selected_hits=best_hits, n=len(selection), trials=trials))

    config = (best["layer"], bank[best["name"]][best["layer"]], best["strength"])
    baseline = model.logits(test)
    intervention = model.logits(test, config)
    base_hits, forced_hits = (correct(test, scores) for scores in (baseline, intervention))
    compare = [(row["answer"] == b, row["answer"] == s)
               for row, b, s in zip(test, predictions(baseline), predictions(intervention), strict=True)]
    save(args.out / "predictions.json", [
        dict(id=r["id"], answer=r["answer"], baseline=b, forced=s, agent=s if enabled else b)
        for r, b, s in zip(test, predictions(baseline), predictions(intervention), strict=True)
    ])
    metrics = dict(n=len(test), baseline=base_hits, forced=forced_hits,
                   agent=forced_hits if enabled else base_hits, enabled=enabled,
                   forced_gains=compare.count((False, True)), forced_losses=compare.count((True, False)),
                   candidate=best, selection_baseline=baseline_hits, selection_candidate=best_hits,
                   head=HEAD, target="Llama-3.1-8B-Instruct", backbone="Qwen3.5-9B")
    save(args.out / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()

