#!/usr/bin/env python3
"""Single-row real-model injection smoke test (not a task accuracy evaluation)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from scripts.run_react_adaptation import normalize_rows, read_jsonl
from scripts.run_vsi import QwenVSI, format_number, parse_number
from strategies.pair_construction import build_negative_answers
from strategies.vector_strategies import build_direction, strategy_catalog
from validation.hook_validator import run_hook_contract_checks
from validation.vector_validator import validate_vector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-jsonl", required=True, type=Path)
    parser.add_argument("--video-root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--strength", type=float, default=0.1)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--question-type", default="object_counting")
    parser.add_argument("--method", default="mean_contrastive",
                        choices=[item["name"] for item in strategy_catalog()])
    parser.add_argument("--activation-pooling", default="answer_last_token",
                        choices=["answer_last_token", "answer_mean_pool"])
    parser.add_argument("--negative-strategy", default="model_hard",
                        choices=["model_hard", "near_miss", "plausible", "multi_negative"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.strength <= 0 or not math.isfinite(args.strength):
        parser.error("--strength must be finite and greater than zero.")
    rows = normalize_rows(
        read_jsonl(args.data_jsonl),
        None if args.question_type.lower() == "all" else args.question_type,
    )
    if args.row_index < 0 or args.row_index >= len(rows):
        parser.error(f"--row-index must be within [0, {len(rows) - 1}]")
    row = rows[args.row_index]
    target = parse_number(row["answer"])
    if target is None:
        raise ValueError("Numeric target required for this smoke test.")

    runner = QwenVSI(args.model, args.video_root, args.num_frames, [args.layer])
    baseline_prediction = runner.generate(row, max_new_tokens=args.max_new_tokens)
    positive = format_number(target)
    negatives = build_negative_answers(
        target, parse_number(baseline_prediction),
        strategy=args.negative_strategy, seed=42, max_negatives=1,
    )
    negative = negatives[0]
    pairs = runner.collect_pair_states(row, positive, negative,
                                       pooling=args.activation_pooling)
    vector = build_direction(args.method, [pairs[args.layer]])
    structural = validate_vector(vector, expected_dim=pairs[args.layer][0].numel())
    hook_contract = run_hook_contract_checks()

    positive_inputs = runner.make_inputs(row, assistant_completion=positive)
    negative_inputs = runner.make_inputs(row, assistant_completion=negative)
    pos_span = runner._answer_span(row, positive_inputs, positive)
    neg_span = runner._answer_span(row, negative_inputs, negative)

    base_pos = runner.score_completion(row, positive)
    base_neg = runner.score_completion(row, negative)
    pos_plus = runner.score_completion(
        row, positive, layer=args.layer, direction=vector, strength=args.strength
    )
    neg_plus = runner.score_completion(
        row, negative, layer=args.layer, direction=vector, strength=args.strength
    )
    pos_minus = runner.score_completion(
        row, positive, layer=args.layer, direction=vector, strength=-args.strength
    )
    neg_minus = runner.score_completion(
        row, negative, layer=args.layer, direction=vector, strength=-args.strength
    )
    base_pos_again = runner.score_completion(row, positive)
    cleanup = math.isclose(base_pos_again, base_pos, abs_tol=1e-4)

    baseline_margin = base_pos - base_neg
    plus_margin = pos_plus - neg_plus
    minus_margin = pos_minus - neg_minus
    margin_effective = plus_margin > baseline_margin
    passed = bool(
        structural["passed"] and hook_contract["passed"] and cleanup
        and margin_effective and plus_margin > minus_margin
    )
    report = {
        "kind": "real_model_single_row_injection_smoke_not_task_evaluation",
        "model": args.model,
        "row_id": row["id"],
        "target": positive,
        "negative": negative,
        "method": args.method,
        "layer": args.layer,
        "strength": args.strength,
        "activation_pooling": args.activation_pooling,
        "positive_answer_span": pos_span,
        "negative_answer_span": neg_span,
        "vector_validation": structural,
        "hook_contract": hook_contract,
        "hook_cleanup_after_scoring": cleanup,
        "baseline_prediction": baseline_prediction,
        "baseline_logprob_margin": baseline_margin,
        "positive_steering_margin": plus_margin,
        "negative_steering_margin": minus_margin,
        "positive_margin_shift": plus_margin - baseline_margin,
        "passed": passed,
        "caution": (
            "This one-row smoke checks token alignment and injection behavior; "
            "it does not assess held-out accuracy or generalization."
        ),
    }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
