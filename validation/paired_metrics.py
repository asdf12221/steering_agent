"""Per-question VSI metrics, flip analysis, and clustered paired bootstrap CIs."""
from __future__ import annotations

import math
import random
from typing import Any, Callable

import numpy as np


def _default_parse_number(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def score_single_question(
    prediction: Any,
    answer: Any,
    parse_number_fn: Callable[[Any], float | None] | None = None,
) -> dict[str, Any]:
    """Compute exact match, VSI MRA (0.50..0.95), and MAE validity for one item."""
    parser = parse_number_fn or _default_parse_number
    pred = parser(prediction)
    target = parser(answer)
    if pred is None or target is None or target == 0:
        return {
            "parsed_prediction": pred,
            "parsed_answer": target,
            "exact_match": 0.0,
            "mra": 0.0,
            "abs_error": None,
            "mae_valid": False,
        }
    abs_err = abs(pred - target)
    exact = float(math.isclose(pred, target, abs_tol=1e-8))
    thresholds = np.arange(0.50, 0.951, 0.05)
    rel_err = abs_err / abs(target)
    mra = float(np.mean(rel_err <= (1.0 - thresholds)))
    return {
        "parsed_prediction": pred,
        "parsed_answer": target,
        "exact_match": exact,
        "mra": mra,
        "abs_error": float(abs_err),
        "mae_valid": True,
    }


def summarize_field_metrics(
    rows: list[dict[str, Any]],
    field: str,
    parse_number_fn: Callable[[Any], float | None] | None = None,
) -> dict[str, Any]:
    """Summarize EM, MRA, MAE, and explicit mae_valid_count over a list of rows."""
    if not rows:
        return {
            "n": 0,
            "exact_match": 0.0,
            "mra": 0.0,
            "mae": None,
            "mae_valid_count": 0,
        }
    em_vals: list[float] = []
    mra_vals: list[float] = []
    err_vals: list[float] = []
    for row in rows:
        ans = row.get("answer", row.get("ground_truth", ""))
        item = score_single_question(row.get(field, ""), ans, parse_number_fn)
        em_vals.append(item["exact_match"])
        mra_vals.append(item["mra"])
        if item["mae_valid"] and item["abs_error"] is not None:
            err_vals.append(item["abs_error"])
    return {
        "n": len(rows),
        "exact_match": float(np.mean(em_vals)),
        "mra": float(np.mean(mra_vals)),
        "mae": float(np.mean(err_vals)) if err_vals else None,
        "mae_valid_count": len(err_vals),
    }


def compute_paired_bootstrap_report(
    rows: list[dict[str, Any]],
    baseline_field: str,
    candidate_field: str,
    *,
    group_column: str | None = "scene_name",
    bootstrap_resamples: int = 5000,
    seed: int = 42,
    parse_number_fn: Callable[[Any], float | None] | None = None,
) -> dict[str, Any]:
    """Compute paired deltas, beneficial/harmful flips, and clustered 95% bootstrap CI."""
    base_summary = summarize_field_metrics(rows, baseline_field, parse_number_fn)
    cand_summary = summarize_field_metrics(rows, candidate_field, parse_number_fn)

    per_item_deltas_mra: list[float] = []
    per_item_deltas_em: list[float] = []
    clusters: dict[str, list[tuple[float, float]]] = {}

    em_beneficial = 0
    em_harmful = 0
    mra_improved = 0
    mra_degraded = 0
    mra_tied = 0

    use_group = bool(
        group_column and rows and all(row.get(group_column) not in (None, "") for row in rows)
    )

    for idx, row in enumerate(rows):
        ans = row.get("answer", row.get("ground_truth", ""))
        b = score_single_question(row.get(baseline_field, ""), ans, parse_number_fn)
        c = score_single_question(row.get(candidate_field, ""), ans, parse_number_fn)
        d_em = c["exact_match"] - b["exact_match"]
        d_mra = c["mra"] - b["mra"]
        per_item_deltas_em.append(d_em)
        per_item_deltas_mra.append(d_mra)

        if d_em > 0.5:
            em_beneficial += 1
        elif d_em < -0.5:
            em_harmful += 1

        if d_mra > 1e-12:
            mra_improved += 1
        elif d_mra < -1e-12:
            mra_degraded += 1
        else:
            mra_tied += 1

        cluster_key = str(row[group_column]) if use_group else str(row.get("id", idx))
        clusters.setdefault(cluster_key, []).append((d_mra, d_em))

    cluster_keys = sorted(clusters.keys())
    mra_ci = [0.0, 0.0]
    em_ci = [0.0, 0.0]
    p_value_mra = 1.0

    if cluster_keys and bootstrap_resamples > 0:
        rng = random.Random(int(seed))
        cluster_arrays = [clusters[k] for k in cluster_keys]
        n_clusters = len(cluster_arrays)
        boot_mra = np.empty(bootstrap_resamples, dtype=np.float64)
        boot_em = np.empty(bootstrap_resamples, dtype=np.float64)
        for b_idx in range(bootstrap_resamples):
            mra_sum = 0.0
            em_sum = 0.0
            count = 0
            for _ in range(n_clusters):
                picked = cluster_arrays[rng.randrange(n_clusters)]
                for dm, de in picked:
                    mra_sum += dm
                    em_sum += de
                    count += 1
            boot_mra[b_idx] = mra_sum / max(1, count)
            boot_em[b_idx] = em_sum / max(1, count)
        mra_ci = [round(float(np.quantile(boot_mra, 0.025)), 6), round(float(np.quantile(boot_mra, 0.975)), 6)]
        em_ci = [round(float(np.quantile(boot_em, 0.025)), 6), round(float(np.quantile(boot_em, 0.975)), 6)]
        frac_le_zero = float(np.mean(boot_mra <= 0.0))
        frac_ge_zero = float(np.mean(boot_mra >= 0.0))
        p_value_mra = round(min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero)), 6)

    delta_mae = (
        round(cand_summary["mae"] - base_summary["mae"], 6)
        if cand_summary["mae"] is not None and base_summary["mae"] is not None
        else None
    )

    return {
        "n": len(rows),
        "baseline": base_summary,
        "candidate": cand_summary,
        "delta_exact_match": round(cand_summary["exact_match"] - base_summary["exact_match"], 6),
        "delta_mra": round(cand_summary["mra"] - base_summary["mra"], 6),
        "delta_mae": delta_mae,
        "em_flips": {
            "beneficial": em_beneficial,
            "harmful": em_harmful,
            "net": em_beneficial - em_harmful,
        },
        "mra_flips": {
            "improved": mra_improved,
            "degraded": mra_degraded,
            "tied": mra_tied,
        },
        "paired_bootstrap_95ci": {
            "resamples": int(bootstrap_resamples),
            "clustered_by": group_column if use_group else "question_id",
            "num_clusters": len(cluster_keys),
            "delta_mra_ci": mra_ci,
            "delta_exact_match_ci": em_ci,
            "two_sided_bootstrap_p_mra": p_value_mra,
        },
    }
