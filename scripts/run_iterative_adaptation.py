#!/usr/bin/env python3
"""Iterative, history-aware steering research with a protected 100-question final set.

The long-horizon agent proposes and executes *multiple* fixed 50-fit/50-select
adaptation experiments, remembers both failures and successes, and continues
until an explicit trial budget. A small improvement NEVER ends the campaign.
The 100 final-validation questions are accessed only by --finalize-trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.research_memory import ExperimentMemory, canonical_hash
from agent.research_planner import ResearchPlanner
from agent.task_context import build_task_profile


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_layers(model: str, requested: list[int] | None) -> list[int]:
    """Infer candidate decoder indices from the current model config."""
    if requested is not None:
        values = list(dict.fromkeys(requested))
        if not values or any(value < 0 for value in values):
            raise ValueError("--layers requires one or more nonnegative decoder indices.")
        return values
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model, trust_remote_code=False)
        text_config = getattr(config, "text_config", None)
        if text_config is None:
            text_config = getattr(config, "language_config", None)
        relevant = text_config if text_config is not None else config
        count = getattr(relevant, "num_hidden_layers", None)
        if count is None:
            count = getattr(relevant, "n_layer", None)
        if count is None or int(count) < 2:
            raise ValueError("Could not infer decoder depth from model config.")
        depth = int(count)
        return list(dict.fromkeys([
            min(depth - 1, max(0, round(depth * fraction)))
            for fraction in (0.5, 0.75)
        ]))
    except (OSError, ValueError, ImportError) as exc:
        raise ValueError(
            "Cannot infer decoder depth; pass explicit --layers "
            "for this model."
        ) from exc


def make_session(args: argparse.Namespace) -> dict[str, Any]:
    args.out.mkdir(parents=True, exist_ok=True)
    data_digest = hashlib.sha256(args.data_jsonl.read_bytes()).hexdigest()
    signature_data = {
        "data_digest": data_digest,
        "task_id": args.task_id,
        "task_family": args.task_family,
        "task_tags": sorted(args.task_tags),
        "modality": args.modality,
        "answer_format": args.answer_format,
        "data_jsonl": str(args.data_jsonl.resolve()),
        "video_root": str(args.video_root.resolve()),
        "model": args.model,
        "seed": args.seed,
        "question_type": args.question_type,
        "group_column": args.group_column,
        "num_frames": args.num_frames,
        "max_new_tokens": args.max_new_tokens,
        "crossfit_rounds": args.crossfit_rounds,
        "layers": args.layers,
        "architecture": "dtvb",
        "basis_estimator": args.basis_estimator,
        "min_atom_examples": args.min_atom_examples,
        "weight_oof_folds": args.weight_oof_folds,
        "weight_lambda_grid": args.weight_lambda_grid,
        "weight_reference_strength": args.weight_reference_strength,
    }
    path = args.out / "session.json"
    if path.exists():
        data = read_json(path)
        if data["session_signature"] != canonical_hash(signature_data):
            raise RuntimeError(
                "Session metadata differs from this invocation. Use the original parameters "
                "or a new --out directory to prevent mixing experiments."
            )
        return data

    # Lazy import: unit tests for pure research memory/planner don't require transformers.
    from scripts.run_react_adaptation import (
        make_protocol_split, normalize_rows, read_jsonl
    )
    filtered_type = None if args.question_type == "all" else args.question_type
    rows = normalize_rows(read_jsonl(args.data_jsonl), filtered_type)
    splits, metadata = make_protocol_split(rows, seed=args.seed, group_column=args.group_column)
    task_profile = build_task_profile(
        splits["fit"],
        task_id=args.task_id,
        task_family=args.task_family,
        model=args.model,
        modality=args.modality,
        answer_format=args.answer_format,
        metric="mra",
        tags=args.task_tags,
    )
    write_json(args.out / "task_profile_fit_only.json", task_profile)
    manifest = {
        "fit_ids": [row["id"] for row in splits["fit"]],
        "selection_ids": [row["id"] for row in splits["selection"]],
        "validation_ids": [row["id"] for row in splits["validation"]],
    }
    assert len(set(manifest["fit_ids"] + manifest["selection_ids"] + manifest["validation_ids"])) == 200
    write_json(args.out / "base_split_manifest.json", manifest)
    write_json(args.out / "split_metadata.json", metadata)
    record = {
        "session_signature": canonical_hash(signature_data),
        "parameters": signature_data,
        "manifest_sha256": canonical_hash(manifest),
        "task_profile": task_profile,
        "created_with": "scripts/run_iterative_adaptation.py",
        "final_validation_policy": (
            "The final 100 question IDs are held aside. Historical test-set "
            "results are context only. No trial may generate predictions for "
            "these 100 IDs until --finalize-trial is explicitly invoked."
        ),
    }
    write_json(path, record)
    return record


def fold_manifest(base: dict[str, list[str]], fold: int) -> dict[str, list[str]]:
    if fold == 0:
        return dict(base)
    if fold == 1:
        return {
            "fit_ids": list(base["selection_ids"]),
            "selection_ids": list(base["fit_ids"]),
            "validation_ids": list(base["validation_ids"]),
        }
    raise ValueError("Only the two complementary 50/50 development folds are supported.")


def build_trial_command(
    args: argparse.Namespace,
    config: dict[str, Any],
    manifest_path: Path,
    output: Path,
    mode: str,
) -> list[str]:
    """Use an allow-listed argument list, never arbitrary LLM-generated shell."""
    if mode not in {"selection", "finalize"}:
        raise ValueError(f"Unexpected experiment mode: {mode}")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_react_adaptation.py"),
        "--data-jsonl", str(args.data_jsonl.resolve()),
        "--video-root", str(args.video_root.resolve()),
        "--model", args.model,
        "--out", str(output.resolve()),
        "--question-type", args.question_type,
        "--split-manifest", str(manifest_path.resolve()),
        "--seed", str(args.seed),
        "--num-frames", str(args.num_frames),
        "--max-new-tokens", str(args.max_new_tokens),
        "--max-agent-steps", "20",
        "--planner-mode", "deterministic",
        "--layers", *[str(value) for value in config["layers"]],
        "--strengths", *[str(value) for value in config["strengths"]],
        "--architecture", "dtvb",
        "--basis-estimator", config["basis_estimator"],
        "--min-atom-examples", str(config["min_atom_examples"]),
        "--weight-oof-folds", str(config["weight_oof_folds"]),
        "--weight-lambda-grid", *[str(value) for value in config["weight_lambda_grid"]],
        "--weight-reference-strength", str(config["weight_reference_strength"]),
        "--vector-methods", *config["vector_methods"],
        "--negative-strategy", config["negative_strategy"],
        "--activation-pooling", config["activation_pooling"],
        "--injection-validation-samples", str(config.get("injection_validation_samples", 4)),
        "--preflight-policy", "diagnostic",
        "--max-candidates", "32",
    ]
    if args.group_column:
        command.extend(["--group-column", args.group_column])
    if config.get("prompt_gate"):
        command.append("--prompt-gate")
    target_norm = config.get("target_vector_norm")
    if target_norm is not None:
        command.extend(["--target-vector-norm", str(target_norm)])
    if mode == "selection":
        command.append("--selection-only")
    else:
        command.append("--finalize-only")
    if (output / "protocol.json").exists() or mode == "finalize":
        command.append("--resume")
    return command


def execute_command(command: list[str], output: Path, stage_name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    # Save command tokens for reproducibility (no API keys or shell expansions).
    write_json(output / f"{stage_name}_invocation.json", {"argv": command})
    with (output / f"{stage_name}_stdout.log").open("a", encoding="utf-8") as stdout, (
        output / f"{stage_name}_stderr.log"
    ).open("a", encoding="utf-8") as stderr:
        try:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
        except subprocess.CalledProcessError as exc:
            stderr.flush()
            stderr_path = output / (stage_name + "_stderr.log")
            detail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1800:]
            raise RuntimeError(
                f"{stage_name} failed (exit={exc.returncode}); "
                f"check {stderr_path}. Tail: {detail}"
            ) from exc


def selection_result(
    output: Path, config: dict[str, Any], fold: int
) -> dict[str, Any]:
    policy = read_json(output / "frozen_policy.json")
    if not policy.get("frozen"):
        raise RuntimeError("Selection returned an unfrozen policy.")
    baseline = policy["selection_baseline"]
    best = policy.get("best_candidate")
    candidate_mra = float(best["mra"]) if best else float(baseline["mra"])
    delta = candidate_mra - float(baseline["mra"])
    return {
        "fold": fold,
        "n": int(policy["selection_size"]),
        "baseline_mra": float(baseline["mra"]),
        "candidate_mra": candidate_mra,
        "delta_mra": delta,
        "policy_enabled": bool(policy["enabled"]),
        "best_candidate": {
            "method": best.get("method"), "layer": best.get("layer"),
            "strength": best.get("strength"),
        } if best else None,
        "injection_passed_pairs": policy.get("injection_validation_passed", 0),
        "policy_path": str(output / "frozen_policy.json"),
        "status": "no_eligible_vectors" if not best else "evaluated",
    }


def perform_trial(
    args: argparse.Namespace,
    memory: ExperimentMemory,
    trial: dict[str, Any],
) -> None:
    trial_id = trial["trial_id"]
    config = trial["proposal"]["config"]
    trial_root = args.out / "trials" / trial_id
    trial_root.mkdir(parents=True, exist_ok=True)
    write_json(trial_root / "proposal.json", trial["proposal"])
    base = read_json(args.out / "base_split_manifest.json")
    fold_results: list[dict[str, Any]] = []
    for fold in range(args.crossfit_rounds):
        output = trial_root / f"fold-{fold}"
        manifest_path = output / "fold_manifest.json"
        if not manifest_path.exists():
            write_json(manifest_path, fold_manifest(base, fold))
        if (output / "frozen_policy.json").exists():
            # A completed fold is idempotent on resume. Its policy is a
            # selection artifact; no final-validation questions were scored.
            fold_results.append(selection_result(output, config, fold))
            continue
        command = build_trial_command(args, config, manifest_path, output, "selection")
        execute_command(command, output, f"selection_fold_{fold}")
        if (output / "metrics.json").exists() or (output / "final_validation_predictions.jsonl").exists():
            raise RuntimeError("Data-leakage guard: selection-only trial touched final validation.")
        fold_results.append(selection_result(output, config, fold))

    deltas = [item["delta_mra"] for item in fold_results]
    summary = {
        "selection_mean_delta_mra": sum(deltas) / len(deltas),
        "selection_min_delta_mra": min(deltas),
        "positive_folds": sum(value > 0 for value in deltas),
        "fold_results": fold_results,
        "fit_selection_rotations": args.crossfit_rounds,
        "uses_final_validation": False,
        "interpretation": (
            "Selection-set evidence only. Repeated search over the same development "
            "questions induces optimism; confirm the final frozen policy once on "
            "a genuinely untouched data partition."
        ),
    }
    write_json(trial_root / "trial_summary.json", summary)
    memory.finish_trial(trial_id, summary)


def classify_failure(exc: Exception) -> str:
    message = str(exc).lower()
    if "correctness probe" in message or "no eligible" in message or "support threshold" in message or "stable oof" in message:
        return "method_not_applicable"
    if "cuda" in message or "out of memory" in message:
        return "infrastructure_gpu"
    if "video" in message or "file not found" in message:
        return "infrastructure_data"
    return "execution_failure"


def best_trial_for_finalization(memory: ExperimentMemory) -> dict[str, Any]:
    summary = memory.summary()
    best = summary["best_selection_trial"]
    if best is None:
        raise RuntimeError("No completed development trial is available to finalize.")
    trial = memory.trial_events()[best["trial_id"]]
    if trial["status"] != "completed":
        raise RuntimeError("Best trial is not completed.")
    return trial


def finalize_trial(
    args: argparse.Namespace,
    memory: ExperimentMemory,
    trial_id: str,
) -> None:
    if (args.out / "finalization.json").exists() or any(
        event["type"] == "finalization" for event in memory.events
    ):
        raise RuntimeError("This research session has already been finalized. No repeated final evaluation.")
    trials = memory.trial_events()
    if trial_id == "best":
        trial = best_trial_for_finalization(memory)
    else:
        trial = trials.get(trial_id)
        if trial is None or trial["status"] != "completed":
            raise RuntimeError(f"Unknown or incomplete trial: {trial_id}")
    trial_id = trial["trial_id"]
    # The fold to finalize is fixed in advance, not chosen post hoc from
    # whichever fold had the better selection score.
    output = args.out / "trials" / trial_id / "fold-0"
    manifest = output / "fold_manifest.json"
    frozen = output / "frozen_policy.json"
    if not frozen.exists():
        raise RuntimeError(f"No frozen policy exists at {frozen}")
    config = trial["proposal"]["config"]
    receipt_path = output / "finalization_receipt.json"
    if not receipt_path.exists():
        command = build_trial_command(args, config, manifest, output, "finalize")
        execute_command(command, output, "finalization")
    receipt = read_json(receipt_path)
    result = {
        "trial_id": trial_id,
        "fold": 0,
        "frozen_policy_path": str(frozen),
        "metrics": receipt["final_metrics"],
        "source": "final_validation_once_only",
        "warning": (
            "Previously reported benchmark test items used as historical evidence "
            "cannot be treated as newly untouched data."
        ),
    }
    write_json(args.out / "finalization.json", result)
    memory.append("finalization", trial_id=trial_id, result=result)
    print(json.dumps({"finalized": result}, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--question-type", default="all",
        help="Input question-type filter; 'all' avoids inheriting a counting-only default.",
    )
    parser.add_argument(
        "--task-id", default="auto",
        help="Stable semantic task identifier (auto: infer from fit question types).",
    )
    parser.add_argument(
        "--task-family", default="auto",
        help="Task family used for comparable experience retrieval (e.g. object_counting, distance_estimation).",
    )
    parser.add_argument(
        "--task-tags", nargs="*", default=[],
        help="Optional semantic tags for task similarity; only used as metadata.",
    )
    parser.add_argument("--modality", choices=["video"], default="video")
    parser.add_argument("--answer-format", choices=["numeric"], default="numeric")
    parser.add_argument("--group-column", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-trials", type=int, default=12,
                        help="Total cumulative attempt budget. Increase on resume to keep exploring.")
    parser.add_argument("--crossfit-rounds", type=int, choices=[1, 2], default=1,
                        help="Use 2 to cross-check each proposal on complementary 50-fit/50-select folds.")
    parser.add_argument("--basis-estimator", choices=[
        "actadd_single_pair", "mean_contrastive", "mass_mean_shift",
        "normalized_contrastive", "robust_mean_contrastive",
        "probe_direction", "regularized_lda", "pca_direction",
    ], default="robust_mean_contrastive")
    parser.add_argument("--min-atom-examples", type=int, default=5)
    parser.add_argument("--weight-oof-folds", type=int, default=5)
    parser.add_argument("--weight-lambda-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    parser.add_argument("--weight-reference-strength", type=float, default=0.1)
    parser.add_argument(
        "--layers", type=int, nargs="+", default=None,
        help="Allowed decoder layers; omitted: infer middle/deeper candidates from current model config.",
    )
    parser.add_argument("--research-planner-mode",
                        choices=["deterministic", "auto", "llm"], default="auto")
    parser.add_argument("--research-planner-model", default=None)
    parser.add_argument("--research-planner-base-url", default=None)
    parser.add_argument("--execute", action="store_true",
                        help="Run available experiments up to max-trials instead of previewing a plan.")
    parser.add_argument("--one-trial", action="store_true",
                        help="With --execute, run at most one new or pending trial.")
    parser.add_argument("--finalize-trial", default=None, metavar="TRIAL_ID",
                        help="Explicitly finalize one completed trial, or 'best', on final validation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_jsonl.exists():
        raise FileNotFoundError(args.data_jsonl)
    if args.max_trials < 1 or args.num_frames < 1 or args.max_new_tokens < 1:
        raise ValueError("Trial, frame and token budgets must be positive.")
    if args.min_atom_examples < 2 or args.weight_oof_folds < 2:
        raise ValueError("DTVB atom support and OOF fold counts must be at least two.")
    if (
        not args.weight_lambda_grid
        or len(set(args.weight_lambda_grid)) != len(args.weight_lambda_grid)
        or any(not math.isfinite(value) or value < 0 for value in args.weight_lambda_grid)
    ):
        raise ValueError("DTVB weight regularization values must be unique, finite, non-negative and non-empty.")
    if not math.isfinite(args.weight_reference_strength) or args.weight_reference_strength <= 0:
        raise ValueError("DTVB weight reference strength must be positive.")
    if args.execute and args.finalize_trial is not None:
        raise ValueError("--execute and --finalize-trial cannot be combined.")
    args.layers = resolve_layers(args.model, args.layers)
    session = make_session(args)
    task_profile = session["task_profile"]
    # Per-task isolation: no shared store and no automatic history imports.
    # All trial feedback is scoped to args.out/memory.
    memory = ExperimentMemory(args.out / "memory")
    planner = ResearchPlanner(
        mode=args.research_planner_mode,
        model=args.research_planner_model,
        base_url=args.research_planner_base_url,
    )
    if args.finalize_trial is not None:
        finalize_trial(args, memory, args.finalize_trial)
        return
    if (args.out / "finalization.json").exists():
        raise RuntimeError("Finalized session cannot be used for more exploratory trials.")

    campaign_config = {
        "architecture": "dtvb",
        "preferred_basis_estimator": args.basis_estimator,
        "min_atom_examples": args.min_atom_examples,
        "weight_oof_folds": args.weight_oof_folds,
        "weight_lambda_grid": list(args.weight_lambda_grid),
        "weight_reference_strength": args.weight_reference_strength,
    }

    def get_or_start() -> dict[str, Any] | None:
        pending = memory.pending()
        if pending is not None:
            return pending
        if memory.summary()["total_attempts"] >= args.max_trials:
            return None
        proposal = planner.propose(
            memory, layers=args.layers, task_profile=task_profile,
            base_config=campaign_config,
        )
        if proposal is None:
            return None
        return memory.start_trial(proposal)

    if not args.execute:
        pending = memory.pending()
        proposal = pending["proposal"] if pending else planner.propose(
            memory, layers=args.layers, task_profile=task_profile,
            base_config=campaign_config,
        )
        print(json.dumps({
            "mode": "preview_only", "existing_trials": memory.summary()["total_attempts"],
            "max_trials": args.max_trials, "next_proposal": proposal,
            "task_profile": task_profile,
            "memory_scope": "current_task_only",
            "memory_summary": str(memory.summary_path),
            "final_validation_untouched_by_campaign": True,
        }, indent=2, ensure_ascii=False), flush=True)
        return

    ran = 0
    consecutive_infrastructure_failures = 0
    while True:
        trial = get_or_start()
        if trial is None:
            break
        print(json.dumps({
            "trial": trial["trial_id"],
            "hypothesis": trial["proposal"]["hypothesis"],
            "configuration": trial["proposal"]["config"],
            "attempt_count": memory.summary()["total_attempts"],
            "budget": args.max_trials,
        }, ensure_ascii=False), flush=True)
        try:
            perform_trial(args, memory, trial)
            consecutive_infrastructure_failures = 0
        except Exception as exc:
            category = classify_failure(exc)
            memory.fail_trial(trial["trial_id"], str(exc), category=category)
            print(f"{trial['trial_id']} failed ({category}): {exc}", file=sys.stderr, flush=True)
            if category.startswith("infrastructure_"):
                consecutive_infrastructure_failures += 1
            else:
                consecutive_infrastructure_failures = 0
            if consecutive_infrastructure_failures >= 3:
                raise RuntimeError(
                    "Three consecutive infrastructure failures require human repair; "
                    "research memory was saved and can be resumed."
                ) from exc
        ran += 1
        if args.one_trial:
            break

    summary = memory.summary()
    print(json.dumps({
        "research_campaign_completed_this_invocation": True,
        "trials_run_this_invocation": ran,
        "total_attempts": summary["total_attempts"],
        "max_trials": args.max_trials,
        "best_development_trial": summary["best_selection_trial"],
        "memory_path": str(memory.events_path),
        "memory_scope": "current_task_only",
        "task_id": task_profile["task_id"],
        "final_validation_used_for_search": False,
        "next": (
            "Increase --max-trials on a later invocation to keep exploring, "
            "or explicitly choose --finalize-trial best once."
        ),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
