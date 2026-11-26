"""Use PR #7 feature directions as inputs to the Steer2Adapt coefficient optimizer."""
import argparse
import json
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import run_llama31_pr7_steer2adapt_replay as history
import run_llama31_pr7_text as pr7

LAYERS = tuple(range(8, 27, 2))
MIN_MEDIAN_COSINE = 0.10
MIN_AGREEING_LAYERS = 6
INIT, SEARCH, CANDIDATE_POWER = 50, 350, 11
BOUND = 2.0
OPTION_INSTRUCTION = "Preserve the requested response format. Give only the option letter."


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    pr7.save(temporary, data)
    temporary.replace(path)


def propose(task, endpoint, out):
    artifact = out / "features.json"
    if artifact.exists():
        return json.loads(artifact.read_text())
    prompt = (
        "Design three activation contrasts for the following multiple-choice task: "
        + history.DESCRIPTIONS[task]
        + "\nEach positive instruction specifies exactly one concrete operation directly useful for choosing "
          "an option. For example it can tell the model to check one named relationship, or compare "
          "one quantity. Use generic instructions that apply across all questions in the task. "
          "The control should ask for the same decision using ordinary judgment without that operation. "
          "Keep each instruction one short sentence and make the positive and control lengths comparable. "
          "Both must preserve the original task, information, language, and answer format. "
          "Do not put sample questions, equations, numbers, answers, option letters, personas, "
          "verbosity changes, or output-format requirements into either instruction. "
          "Avoid general traits and bundles such as 'carefully reason step by step and verify'. "
          "The three operations must differ in what they check. Candidate substitution and comparing "
          "both sides after substitution are the same operation. For an equation task, consider three "
          "different operations: select the inverse operation, infer the sign, and verify the candidate. "
          "Return only a JSON array of exactly 3 objects with the keys name, rationale, "
          "positive_instruction, control_instruction."
    )
    replies = []
    for attempt in range(3):
        request_text = prompt
        if attempt:
            request_text += "\nUse strict JSON. Each instruction must be under 24 words and contain no digits."
        result = pr7.request(endpoint, {"chat": [{"role": "user", "content": request_text}], "explain": True})
        reply = result["explanation"]
        replies.append(reply)
        save(out / "feature_replies.json", replies)
        try:
            features = pr7.normalize_task_features(json.loads(reply[reply.index("["):reply.rindex("]") + 1]))
            if len(features) != 3:
                continue
            valid = True
            for feature in features:
                pair = [feature["positive_instruction"], feature["control_instruction"]]
                lengths = [len(instruction.split()) for instruction in pair]
                valid &= max(lengths) <= 28 and max(lengths) <= 2.5 * min(lengths)
                valid &= not any(re.search(r"\d|\b(?:step.by.step|format|output|letter)\b", text, re.I) for text in pair)
            if valid:
                save(artifact, features)
                return features
        except (ValueError, TypeError):
            continue
    raise ValueError("Qwen did not return three short, matched feature contrasts")


def build_basis(model, scope, fit, features, out):
    rows = [dict(prompt=scope["prompts"][row[0]], answer="ABCDEFGH"[row[2]]) for row in fit]
    halves = ([0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11])
    basis = {layer: [] for layer in LAYERS}
    accepted, diagnostics = [], []
    for feature in features:
        positive = model.extract(rows, feature["positive_instruction"] + " " + OPTION_INSTRUCTION)
        control = model.extract(rows, feature["control_instruction"] + " " + OPTION_INSTRUCTION)
        vectors, cosines, norms = {}, {}, {}
        for layer in LAYERS:
            difference = positive[layer] - control[layer]
            left, right = (difference[indices].mean(dim=0) for indices in halves)
            cosine = torch.nn.functional.cosine_similarity(left, right, dim=0)
            cosines[layer] = float(cosine)
            vectors[layer] = pr7.build_direction(
                "mean_contrastive", list(zip(positive[layer], control[layer], strict=True))
            )
            norms[layer] = float(vectors[layer].norm())
        median = float(np.median(list(cosines.values())))
        agreeing = sum(cosine > 0 for cosine in cosines.values())
        passed = (all(np.isfinite(list(cosines.values()))) and
                  all(np.isfinite(norm) and norm > 1e-8 for norm in norms.values()) and
                  median >= MIN_MEDIAN_COSINE and agreeing >= MIN_AGREEING_LAYERS)
        redundancy = {
            name: float(np.median([
                abs(pr7.cosine_similarity(vectors[layer], basis[layer][index])) for layer in LAYERS
            ]))
            for index, name in enumerate(accepted)
        }
        passed = passed and all(similarity < 0.85 for similarity in redundancy.values())
        diagnostics.append(dict(name=feature["name"], median_cosine=median, agreeing_layers=agreeing,
                                cosines=cosines, raw_norms=norms, redundancy=redundancy, accepted=passed))
        if passed:
            accepted.append(feature["name"])
            for layer in LAYERS:
                basis[layer].append(torch.nn.functional.normalize(vectors[layer], dim=0))
    save(out / "feature_diagnostics.json", diagnostics)
    if accepted:
        matrices = {layer: torch.stack(vectors) for layer, vectors in basis.items()}
        torch.save(matrices, out / "bases.pt")
        return accepted, {layer: value.to(model.model.device) for layer, value in matrices.items()}
    return [], {}


def optimize(evaluate, dimensions, seed, out):
    # Same candidate pool and GP/EI procedure as the historical Steer2Adapt
    # evaluator. The size of the coefficient vector follows the surviving bases.
    candidates = 2 * BOUND * qmc.Sobol(dimensions, scramble=True, seed=seed).random_base2(CANDIDATE_POWER) - BOUND
    kernel = ConstantKernel(1., (.01, 10.)) * Matern(1., (.1, 10.), nu=2.5) + WhiteKernel(.01, (1e-4, 1.))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
    checkpoint = out / "bo_history.json"
    picked, values = [], []
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["features"] != dimensions or state["seed"] != seed:
            raise ValueError("Incompatible BO checkpoint")
        picked, values = state["candidate_indices"], state["objectives"]
        if state["kernel_theta"] is not None:
            gp.kernel = kernel.clone_with_theta(np.asarray(state["kernel_theta"]))
    for k in range(len(picked), INIT + SEARCH):
        if k < INIT:
            index = k
        else:
            gp.optimizer = "fmin_l_bfgs_b" if k % 25 == 0 else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(candidates[picked], values)
            gp.kernel = gp.kernel_
            mean, std = gp.predict(candidates, return_std=True)
            gain = mean - max(values)
            z = gain / np.maximum(std, 1e-9)
            ei = gain * ndtr(z) + std * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
            ei[picked] = -np.inf
            index = int(ei.argmax())
        value = evaluate(candidates[index])
        if not np.isfinite(value):
            raise ValueError("Nonfinite calibration objective")
        picked.append(index)
        values.append(value)
        if (k + 1) % 25 == 0:
            save(checkpoint, dict(features=dimensions, seed=seed, candidate_indices=picked, objectives=values,
                                  kernel_theta=gp.kernel.theta.tolist() if k >= INIT else None))
        if (k + 1) % 50 == 0:
            print(f"BO {k+1}/{INIT+SEARCH}, best objective {max(values):.3f}", flush=True)
    best = int(np.argmax(values))
    return candidates[picked[best]], values[best], best + 1


def run_seed(task, seed, model, scope, features, baseline_pool, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        return
    fit, test, prior_correct, _ = history.choose_partition(task, seed, scope, baseline_pool)
    save(out / "split.json", dict(fit=[row[0] for row in fit], test=[row[0] for row in test]))
    score, margin = scope["scores"], scope["margins"]
    base = score(fit)
    fit_margin = margin(base)
    if not ((fit_margin[:6] > 0).all() and (fit_margin[6:] <= 0).all()):
        raise ValueError("Historical fit does not have the expected first-six/last-six balance")
    names, basis = build_basis(model, scope, fit, features, out)
    print(f"{task}/{seed} accepted {names}", flush=True)
    device = model.model.device

    def compose(weights):
        coefficients = torch.as_tensor(weights, dtype=torch.float32, device=device)
        return {layer: coefficients @ basis[layer] for layer in LAYERS}

    def objective(candidate):
        gap = margin(candidate)
        gain = (candidate[6:, 0] - base[6:, 0]).sum()
        flips = (gap[:6] <= 0).sum()
        confidence_drops = (gap[:6] < fit_margin[:6] - 0.1).sum()
        return float(gain - 20 * flips - 10 * confidence_drops)

    policy = dict(features=names, enabled=bool(names), fit_baseline=6)
    delta = None
    if names:
        def evaluate(weights):
            return objective(score(fit, LAYERS[0], compose(weights)))

        weights, best_objective, step = optimize(evaluate, len(names), seed, out)
        delta = compose(weights)
        fit_steered = margin(score(fit, LAYERS[0], delta))
        policy.update(weights=dict(zip(names, weights.tolist(), strict=True)), layers=LAYERS,
                      objective=best_objective, winning_evaluation=step, fit_steered=int((fit_steered > 0).sum()),
                      evaluations=INIT + SEARCH)
    save(out / "frozen_policy.json", policy)
    if task == "arithmetic":
        by_id = dict(zip((row[0] for row in scope["data"]), baseline_pool, strict=True))
        direct = np.asarray([by_id[row[0]] for row in test])
    else:
        direct = margin(score(test))
    n_correct = int((direct > 0).sum())
    if prior_correct is not None and n_correct != prior_correct:
        raise ValueError(f"Baseline mismatch: {n_correct} versus historical {prior_correct}")
    steered = margin(score(test, LAYERS[0], delta)) if delta is not None else direct
    results = dict(n=len(test), baseline=n_correct, agent=int((steered > 0).sum()), historical=prior_correct,
                   gains=int(((direct <= 0) & (steered > 0)).sum()),
                   losses=int(((direct > 0) & (steered <= 0)).sum()), policy=policy)
    np.savez_compressed(out / "margins.npz", baseline=direct, agent=steered)
    save(out / "metrics.json", results)
    print(json.dumps(results), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", choices=list(history.DESCRIPTIONS), default="arithmetic")
    parser.add_argument("--plan-with", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=history.SEEDS, default=list(history.SEEDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plan_with:
        print([x["name"] for x in propose(args.task, args.plan_with, args.out)], flush=True)
        return

    commit = subprocess.check_output(["git", "-C", str(pr7.REPO), "rev-parse", "HEAD"], text=True).strip()
    if commit != pr7.HEAD:
        raise ValueError(f"Unexpected upstream revision {commit}")
    features = json.loads((args.out / "features.json").read_text())
    pr7.LAYERS = LAYERS
    model = pr7.Llama()
    scope = history.evaluator(args.task, model)
    baseline_pool = None
    if args.task == "arithmetic":
        baseline_pool = scope["margins"](scope["scores"](scope["data"]))
    for seed in args.seeds:
        run_seed(args.task, seed, model, scope, features, baseline_pool, args.out / str(seed))


if __name__ == "__main__":
    main()

