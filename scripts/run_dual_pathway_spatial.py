#!/usr/bin/env python3
"""Diagnosis-driven Dual-Pathway Cross-Modal Spatial Steering Agent (50/50/100).

Upgrades the single-token residual steering pipeline into a closed-loop
cross-modal agent that:
  1. Diagnoses spatial bottlenecks on the 50 fit examples (visual attention
     sink/unfocused, weak visual-token spatial signal, or language-prior
     override) with explicit attention-capture verification;
  2. Routes and composes across three complementary primitives:
       - visual_token_amplification
       - spatial_attention_recalibration (unlocks self_attn hooks)
       - gated_decoder_residual (fit-calibrated correctness probe gate)
  3. Runs online matched null controls (random direction, anti-steering, and
     permuted visual tokens) on a disjoint selection sub-split before parameter
     selection to prevent selection reuse and overfitting;
  4. Saves full per-question JSONL predictions, computes scene-clustered paired
     bootstrap 95% CIs and flip counts, and optionally runs a complete paired
     held-out ablation & null-control audit on the 100-question validation set.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.adaptation_expert import AdaptationExpert
from agent.llm_planner import make_planner
from agent.tool_registry import ToolRegistry, ToolSpec
from strategies.dual_pathway_steering import (
    DualPathwaySteeringSpec,
    build_head_recalibration_plan,
    build_visual_spatial_direction,
)
from strategies.pair_construction import build_negative_answers, negative_strategy_catalog
from strategies.prompt_correctness import (
    fit_correctness_probe,
    leave_one_out_scores,
    quantile_threshold,
)
from strategies.spatial_diagnostics import (
    diagnose_spatial_bottleneck,
    primitive_catalog,
    rank_spatial_attention_heads,
)
from strategies.vector_strategies import build_direction, strategy_catalog
from tools.model_inspector import inspect_model as inspect_model_profile
from validation.hook_validator import run_dual_pathway_hook_contract_checks
from validation.null_controls import (
    evaluate_online_null_controls,
    make_anti_steering_spec,
    make_matched_random_spec,
    make_permuted_visual_spec,
)
from validation.paired_metrics import (
    compute_paired_bootstrap_report,
    score_single_question,
    summarize_field_metrics,
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def effective_hooks_for_spec(spec: DualPathwaySteeringSpec | None) -> list[str]:
    """Return which physical hooks will actually fire (non-zero strength & valid params)."""
    if spec is None:
        return []
    active = set(spec.active_primitives)
    fired: list[str] = []
    if (
        "visual_token_amplification" in active
        and spec.visual_layer is not None
        and ((spec.visual_direction is not None and spec.visual_strength != 0.0) or spec.visual_contrast_gain != 0.0)
    ):
        fired.append("visual_token_amplification")
    if (
        "spatial_attention_recalibration" in active
        and spec.attention_layer is not None
        and spec.num_attention_heads is not None
        and (spec.head_scales or spec.head_directions)
        and spec.attention_strength != 0.0
    ):
        fired.append("spatial_attention_recalibration")
    if (
        "gated_decoder_residual" in active
        and spec.decoder_layer is not None
        and spec.decoder_direction is not None
        and spec.decoder_strength != 0.0
    ):
        fired.append("gated_decoder_residual")
    return fired


class DualPathwaySpatialExecutor:
    """Bounded ReAct tool backend for diagnosis-driven dual-pathway spatial steering."""

    def __init__(
        self,
        runner: Any,
        parts: dict[str, list[dict[str, Any]]],
        out_dir: Path,
        layers: list[int],
        strengths: list[float],
        seed: int = 42,
        max_new_tokens: int = 8,
        negative_strategy: str = "multi_negative",
        activation_pooling: str = "answer_last_token",
        null_control_samples: int = 10,
        disjoint_null_split: bool = True,
        run_heldout_ablations: bool = False,
        group_column: str | None = "scene_name",
        bootstrap_resamples: int = 5000,
        gate_quantile: float = 0.75,
        score_fn: Any = None,
        parse_number_fn: Any = None,
    ) -> None:
        self.runner = runner
        self.parts = parts
        self.out_dir = out_dir
        self.layers = list(layers)
        self.strengths = list(strengths)
        self.seed = int(seed)
        self.max_new_tokens = int(max_new_tokens)
        self.negative_strategy = negative_strategy
        self.activation_pooling = activation_pooling
        self.null_control_samples = int(null_control_samples)
        self.disjoint_null_split = bool(disjoint_null_split)
        self.run_heldout_ablations = bool(run_heldout_ablations)
        self.group_column = group_column
        self.bootstrap_resamples = int(bootstrap_resamples)
        self.gate_quantile = float(gate_quantile)
        self._score_fn = score_fn
        self._parse_number_fn = parse_number_fn

        self.fit_baseline_rows: list[dict[str, Any]] = []
        self.fit_correctness: list[int] = []
        self.fit_visual_states: dict[int, list[torch.Tensor]] = {}
        self.fit_prompt_states: dict[int, list[torch.Tensor]] = {}
        self.spatial_diagnosis: dict[str, Any] | None = None
        self.active_primitives: list[str] = ["visual_token_amplification", "gated_decoder_residual"]
        self.visual_directions: dict[int, torch.Tensor] = {}
        self.decoder_directions: dict[int, torch.Tensor] = {}
        self.decoder_gate_probes: dict[int, dict[str, Any]] = {}
        self.head_scales_by_layer: dict[int, dict[int, float]] = {}
        self.candidate_specs: dict[str, DualPathwaySteeringSpec] = {}
        self.null_control_report: dict[str, Any] | None = None
        self.policy: dict[str, Any] | None = None

    def _selection_partitions(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Split selection into disjoint null-control and parameter-selection subsets when feasible."""
        sel = self.parts["selection"]
        k = max(1, min(self.null_control_samples, len(sel)))
        if self.disjoint_null_split and len(sel) >= k + 4:
            return sel[:k], sel[k:], True
        return sel[:k], sel, False

    def _parse_num(self, value: Any) -> float | None:
        if self._parse_number_fn is not None:
            return self._parse_number_fn(value)
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None

    def _score_rows(self, rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
        if self._score_fn is not None:
            res = dict(self._score_fn(rows, field))
            # Always guarantee mae_valid_count is explicitly present.
            if "mae_valid_count" not in res:
                summary = summarize_field_metrics(rows, field, self._parse_number_fn)
                res["mae_valid_count"] = summary["mae_valid_count"]
            return res
        return summarize_field_metrics(rows, field, self._parse_number_fn)

    def inspect_model(self) -> dict[str, Any]:
        profile = inspect_model_profile(self.runner, enable_dual_pathway=True)
        write_json(self.out_dir / "model_profile.json", profile)
        return profile

    def analyze_task(self) -> dict[str, Any]:
        fit_rows = self.parts["fit"]
        null_rows, sel_rows, is_disjoint = self._selection_partitions()
        profile = {
            "fit_count": len(fit_rows),
            "selection_count": len(self.parts["selection"]),
            "selection_null_control_count": len(null_rows),
            "selection_parameter_eval_count": len(sel_rows),
            "selection_null_disjoint": is_disjoint,
            "validation_count": len(self.parts["validation"]),
            "strategy_catalog": strategy_catalog(),
            "negative_strategy_catalog": negative_strategy_catalog(),
            "primitive_catalog": primitive_catalog(),
            "activation_pooling_modes": ["answer_last_token", "answer_mean_pool"],
        }
        write_json(self.out_dir / "task_profile.json", profile)
        return profile

    def configure_search_space(
        self,
        layers: list[int] | None = None,
        strengths: list[float] | None = None,
        intervention_primitives: list[str] | None = None,
    ) -> dict[str, Any]:
        if layers is not None:
            self.layers = [int(v) for v in layers]
        if strengths is not None:
            self.strengths = [float(v) for v in strengths]
        if intervention_primitives is not None:
            self.active_primitives = list(intervention_primitives)
        payload = {
            "layers": self.layers,
            "strengths": self.strengths,
            "intervention_primitives": self.active_primitives,
        }
        write_json(self.out_dir / "search_space.json", payload)
        return payload

    def run_fit_baseline(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Fit baseline may only use the fit split.")
        rows_out = []
        correctness = []
        for row in self.parts["fit"]:
            pred = self.runner.generate(row, max_new_tokens=self.max_new_tokens)
            scored = score_single_question(pred, row["answer"], self._parse_number_fn)
            is_correct = int(scored["exact_match"] > 0.5)
            correctness.append(is_correct)
            rows_out.append({
                **row,
                "baseline": pred,
                "baseline_correct": is_correct,
                "baseline_mra": scored["mra"],
            })
        self.fit_baseline_rows = rows_out
        self.fit_correctness = correctness
        write_jsonl(self.out_dir / "fit_baseline.jsonl", rows_out)
        metrics = self._score_rows(rows_out, "baseline")
        write_json(self.out_dir / "fit_baseline_summary.json", metrics)
        return {"fit_examples": len(rows_out), **metrics}

    def diagnose_spatial_bottleneck(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Spatial bottleneck diagnosis is restricted to the fit split.")
        if not self.fit_correctness:
            raise RuntimeError("Run run_fit_baseline before diagnose_spatial_bottleneck.")

        self.fit_visual_states = {layer: [] for layer in self.layers}
        self.fit_prompt_states = {layer: [] for layer in self.layers}
        per_layer_attn_records: dict[int, list[dict[str, Any]]] = {layer: [] for layer in self.layers}
        attn_captured_examples = 0

        for row in self.parts["fit"]:
            diag = self.runner.collect_spatial_diagnostics(row, self.layers)
            if diag.get("attention_stats"):
                attn_captured_examples += 1
            for layer in self.layers:
                self.fit_visual_states[layer].append(diag["visual_states"][layer])
                self.fit_prompt_states[layer].append(diag["prompt_states"][layer])
                if layer in diag.get("attention_stats", {}):
                    per_layer_attn_records[layer].append(diag["attention_stats"][layer])

        layer_attn_summary: dict[int, dict[str, Any]] = {}
        for layer in self.layers:
            recs = per_layer_attn_records[layer]
            if not recs:
                continue
            summary: dict[str, Any] = {
                "visual_attention_mass": float(np.mean([r["visual_attention_mass"] for r in recs])),
                "sink_concentration": float(np.mean([r["sink_concentration"] for r in recs])),
                "normalized_visual_entropy": float(np.mean([r["normalized_visual_entropy"] for r in recs])),
            }
            pos_masses = [r["head_visual_mass"] for r, y in zip(recs, self.fit_correctness) if y == 1 and "head_visual_mass" in r]
            neg_masses = [r["head_visual_mass"] for r, y in zip(recs, self.fit_correctness) if y == 0 and "head_visual_mass" in r]
            pos_sinks = [r["head_sink_concentration"] for r, y in zip(recs, self.fit_correctness) if y == 1 and "head_sink_concentration" in r]
            neg_sinks = [r["head_sink_concentration"] for r, y in zip(recs, self.fit_correctness) if y == 0 and "head_sink_concentration" in r]
            if pos_masses and neg_masses:
                ranking = rank_spatial_attention_heads(
                    pos_masses,
                    neg_masses,
                    correct_head_sink=pos_sinks if pos_sinks and neg_sinks else None,
                    incorrect_head_sink=neg_sinks if pos_sinks and neg_sinks else None,
                )
                summary["head_ranking"] = ranking
                self.head_scales_by_layer[layer] = build_head_recalibration_plan(ranking)
            layer_attn_summary[layer] = summary

        mid_layer = self.layers[len(self.layers) // 2]
        report = diagnose_spatial_bottleneck(
            self.fit_visual_states[mid_layer],
            self.fit_prompt_states[mid_layer],
            self.fit_correctness,
            layer_attention_stats=layer_attn_summary,
        )
        report["attention_captured_examples"] = attn_captured_examples
        report["attention_extraction_succeeded"] = attn_captured_examples > 0
        report["head_scales_available_layers"] = sorted(self.head_scales_by_layer.keys())
        self.spatial_diagnosis = report
        self.active_primitives = list(report["recommended_primitives"])
        write_json(self.out_dir / "spatial_diagnosis.json", report)
        return report

    def build_steering_vectors(self, source_split: str = "fit") -> dict[str, Any]:
        if source_split != "fit":
            raise ValueError("Vector construction is restricted to the fit split.")
        if not self.fit_visual_states:
            raise RuntimeError("Run diagnose_spatial_bottleneck before build_steering_vectors.")

        pair_bank: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {layer: [] for layer in self.layers}
        for idx, row in enumerate(self.fit_baseline_rows):
            target = float(row["answer"])
            pos_str = str(int(target)) if target.is_integer() else f"{target:g}"
            neg_str = build_negative_answers(
                target,
                self._parse_num(row.get("baseline")),
                strategy=self.negative_strategy,
                seed=self.seed + idx,
                max_negatives=1,
            )[0]
            states = self.runner.collect_pair_states(row, pos_str, neg_str, pooling=self.activation_pooling)
            for layer in self.layers:
                pair_bank[layer].append(states[layer])

        num_heads = self.runner.num_attention_heads() if hasattr(self.runner, "num_attention_heads") else 1
        self.candidate_specs = {}
        for layer in self.layers:
            vis_res = build_visual_spatial_direction(self.fit_visual_states[layer], self.fit_correctness)
            self.visual_directions[layer] = vis_res["direction"]
            dec_dir = build_direction("mean_contrastive", pair_bank[layer])
            self.decoder_directions[layer] = dec_dir

            probe = fit_correctness_probe(self.fit_prompt_states[layer], self.fit_correctness)
            if probe is not None:
                loo = leave_one_out_scores(self.fit_prompt_states[layer], self.fit_correctness)
                threshold = quantile_threshold(loo, self.gate_quantile) if loo else 0.0
                self.decoder_gate_probes[layer] = {"probe": probe, "threshold": threshold}

            head_scales = self.head_scales_by_layer.get(layer, {})
            for strength in self.strengths:
                composed_name = f"dual_pathway__layer_{layer}__strength_{strength:g}"
                gate_entry = self.decoder_gate_probes.get(layer)
                self.candidate_specs[composed_name] = DualPathwaySteeringSpec(
                    active_primitives=tuple(self.active_primitives),
                    visual_layer=layer,
                    visual_direction=self.visual_directions[layer],
                    visual_strength=strength if "visual_token_amplification" in self.active_primitives else 0.0,
                    visual_contrast_gain=min(0.25, 0.5 * strength) if "visual_token_amplification" in self.active_primitives else 0.0,
                    attention_layer=layer,
                    num_attention_heads=num_heads,
                    head_scales=head_scales if "spatial_attention_recalibration" in self.active_primitives else {},
                    attention_strength=min(1.0, strength * 2.0) if ("spatial_attention_recalibration" in self.active_primitives and head_scales) else 0.0,
                    decoder_layer=layer,
                    decoder_direction=dec_dir,
                    decoder_strength=strength if "gated_decoder_residual" in self.active_primitives else 0.0,
                    gate_probe=gate_entry["probe"] if gate_entry else None,
                    gate_threshold=gate_entry["threshold"] if gate_entry else None,
                )

        return {
            "source_split": "fit",
            "layers": self.layers,
            "active_primitives": self.active_primitives,
            "candidate_count": len(self.candidate_specs),
            "effective_hooks_sample": {
                name: effective_hooks_for_spec(spec)
                for name, spec in list(self.candidate_specs.items())[:3]
            },
        }

    def analyze_vectors(self) -> dict[str, Any]:
        visual_norms = {str(k): round(float(torch.linalg.vector_norm(v)), 5) for k, v in self.visual_directions.items()}
        decoder_norms = {str(k): round(float(torch.linalg.vector_norm(v)), 5) for k, v in self.decoder_directions.items()}
        report = {
            "visual_direction_norms": visual_norms,
            "decoder_direction_norms": decoder_norms,
            "head_scales_by_layer": {str(k): v for k, v in self.head_scales_by_layer.items()},
            "active_primitives": self.active_primitives,
            "suggest_composition": False,
        }
        write_json(self.out_dir / "vector_analysis.json", report)
        return report

    def validate_injection(self, source_split: str = "selection") -> dict[str, Any]:
        if source_split != "selection":
            raise ValueError("Injection validation is restricted to the selection split.")
        report = run_dual_pathway_hook_contract_checks()
        if not report["passed"]:
            raise RuntimeError(f"Dual-pathway hook contract failed: {report}")
        write_json(self.out_dir / "injection_validation.json", report)
        return report

    def validate_null_controls(self, source_split: str = "selection") -> dict[str, Any]:
        if source_split != "selection":
            raise ValueError("Null-control validation is restricted to the selection split.")
        null_rows, _sel_rows, is_disjoint = self._selection_partitions()
        report = evaluate_online_null_controls(
            self.runner,
            null_rows,
            self.candidate_specs,
            negative_strategy=self.negative_strategy,
            seed=self.seed,
            sample_limit=len(null_rows),
            require_spatial_layout_sensitivity=True,
        )
        report["disjoint_from_parameter_selection"] = is_disjoint
        report["null_control_ids"] = [str(r.get("id", i)) for i, r in enumerate(null_rows)]
        self.null_control_report = report
        write_json(self.out_dir / "null_controls.json", report)
        return report

    def select_parameters(self, source_split: str = "selection") -> dict[str, Any]:
        if source_split != "selection":
            raise ValueError("Parameter selection is restricted to the selection split.")
        if self.null_control_report is None:
            raise RuntimeError("Run validate_null_controls before select_parameters.")
        eligible = list(self.null_control_report.get("passed_candidates", []))
        _null_rows, sel_rows, is_disjoint = self._selection_partitions()

        records = []
        for row in sel_rows:
            rec: dict[str, Any] = {**row, "baseline": self.runner.generate(row, max_new_tokens=self.max_new_tokens)}
            for name in eligible:
                rec[name] = self.runner.generate_dual_pathway(
                    row, self.candidate_specs[name], max_new_tokens=self.max_new_tokens
                )
            records.append(rec)

        write_jsonl(self.out_dir / "selection_predictions.jsonl", records)
        baseline_metrics = self._score_rows(records, "baseline")
        candidates = [
            {
                "candidate": name,
                "spec": self.candidate_specs[name].summary(),
                "effective_hooks": effective_hooks_for_spec(self.candidate_specs[name]),
                **self._score_rows(records, name),
            }
            for name in eligible
        ]
        best = max(candidates, key=lambda c: (c["mra"], c["exact_match"], c["candidate"])) if candidates else None
        enabled = bool(best is not None and best["mra"] > baseline_metrics["mra"] + 1e-12)
        self.policy = {
            "enabled": enabled,
            "selected_candidate": best["candidate"] if enabled else None,
            "selected_spec": best["spec"] if enabled else None,
            "effective_hooks": best["effective_hooks"] if enabled else [],
            "selection_eval_size": len(sel_rows),
            "selection_null_disjoint": is_disjoint,
            "selection_baseline": baseline_metrics,
            "best_candidate": best,
            "null_control_passed_count": len(eligible),
            "primary_bottleneck": (self.spatial_diagnosis or {}).get("primary_bottleneck"),
            "active_primitives": self.active_primitives,
            "frozen": False,
        }
        write_json(self.out_dir / "policy.json", self.policy)
        return {
            "policy_enabled": enabled,
            "selection_eval_size": len(sel_rows),
            "baseline_mra": baseline_metrics["mra"],
            "best_candidate": best,
            "effective_hooks": self.policy["effective_hooks"],
            "null_control_passed_count": len(eligible),
        }

    def freeze_policy(self) -> dict[str, Any]:
        if self.policy is None:
            raise RuntimeError("Cannot freeze policy before select_parameters.")
        self.policy["frozen"] = True
        write_json(self.out_dir / "frozen_policy.json", self.policy)
        return {
            "frozen": True,
            "enabled": self.policy["enabled"],
            "selected_candidate": self.policy["selected_candidate"],
            "effective_hooks": self.policy.get("effective_hooks", []),
        }

    def _build_heldout_ablation_specs(
        self, spec: DualPathwaySteeringSpec
    ) -> dict[str, DualPathwaySteeringSpec]:
        """Construct single-pathway ablations and matched null controls for held-out audit."""
        layer = (
            spec.visual_layer
            if spec.visual_layer is not None
            else (spec.attention_layer if spec.attention_layer is not None else spec.decoder_layer)
        )
        base_strength = max(
            abs(float(spec.visual_strength)),
            abs(float(spec.decoder_strength)),
            abs(float(spec.attention_strength)) * 0.5,
            0.25,
        )
        num_heads = self.runner.num_attention_heads() if hasattr(self.runner, "num_attention_heads") else 1
        gate_entry = self.decoder_gate_probes.get(int(layer)) if layer is not None else None
        head_scales = self.head_scales_by_layer.get(int(layer), {}) if layer is not None else {}

        ablations: dict[str, DualPathwaySteeringSpec] = {
            "ablation_visual_only": DualPathwaySteeringSpec(
                active_primitives=("visual_token_amplification",),
                visual_layer=layer,
                visual_direction=self.visual_directions.get(int(layer)) if layer is not None else spec.visual_direction,
                visual_strength=base_strength,
                visual_contrast_gain=min(0.25, 0.5 * base_strength),
            ),
            "ablation_decoder_only": DualPathwaySteeringSpec(
                active_primitives=("gated_decoder_residual",),
                decoder_layer=layer,
                decoder_direction=self.decoder_directions.get(int(layer)) if layer is not None else spec.decoder_direction,
                decoder_strength=base_strength,
                gate_probe=gate_entry["probe"] if gate_entry else None,
                gate_threshold=gate_entry["threshold"] if gate_entry else None,
            ),
            "control_matched_random": make_matched_random_spec(spec, seed=self.seed + 501),
            "control_anti_steering": make_anti_steering_spec(spec),
            "control_permuted_visual": make_permuted_visual_spec(spec, seed=self.seed + 601),
        }
        if head_scales:
            ablations["ablation_attention_only"] = DualPathwaySteeringSpec(
                active_primitives=("spatial_attention_recalibration",),
                attention_layer=layer,
                num_attention_heads=num_heads,
                head_scales=head_scales,
                attention_strength=min(1.0, base_strength * 2.0),
            )
        return ablations

    def final_validation(self) -> dict[str, Any]:
        if self.policy is None or not self.policy.get("frozen"):
            raise RuntimeError("Final validation requires a frozen policy.")
        enabled = bool(self.policy["enabled"])
        selected_name = self.policy.get("selected_candidate")
        spec = self.candidate_specs[selected_name] if enabled and selected_name else None
        ablation_specs = (
            self._build_heldout_ablation_specs(spec)
            if (self.run_heldout_ablations and spec is not None)
            else {}
        )

        rows_out = []
        for row in self.parts["validation"]:
            base_pred = self.runner.generate(row, max_new_tokens=self.max_new_tokens)
            agent_pred = (
                self.runner.generate_dual_pathway(row, spec, max_new_tokens=self.max_new_tokens)
                if spec is not None
                else base_pred
            )
            base_sc = score_single_question(base_pred, row["answer"], self._parse_number_fn)
            agent_sc = score_single_question(agent_pred, row["answer"], self._parse_number_fn)
            record: dict[str, Any] = {
                **row,
                "baseline": base_pred,
                "agent": agent_pred,
                "baseline_mra": base_sc["mra"],
                "agent_mra": agent_sc["mra"],
                "delta_mra": round(agent_sc["mra"] - base_sc["mra"], 6),
                "baseline_exact_match": base_sc["exact_match"],
                "agent_exact_match": agent_sc["exact_match"],
            }
            for abl_name, abl_spec in ablation_specs.items():
                record[abl_name] = self.runner.generate_dual_pathway(
                    row, abl_spec, max_new_tokens=self.max_new_tokens
                )
            rows_out.append(record)

        write_jsonl(self.out_dir / "final_validation_predictions.jsonl", rows_out)
        paired = compute_paired_bootstrap_report(
            rows_out,
            "baseline",
            "agent",
            group_column=self.group_column,
            bootstrap_resamples=self.bootstrap_resamples,
            seed=self.seed,
            parse_number_fn=self._parse_number_fn,
        )

        ablation_reports: dict[str, Any] = {}
        if ablation_specs:
            for abl_name, abl_spec in ablation_specs.items():
                ablation_reports[abl_name] = {
                    "effective_hooks": effective_hooks_for_spec(abl_spec),
                    "vs_baseline": compute_paired_bootstrap_report(
                        rows_out,
                        "baseline",
                        abl_name,
                        group_column=self.group_column,
                        bootstrap_resamples=self.bootstrap_resamples,
                        seed=self.seed,
                        parse_number_fn=self._parse_number_fn,
                    ),
                    "agent_minus_variant": compute_paired_bootstrap_report(
                        rows_out,
                        abl_name,
                        "agent",
                        group_column=self.group_column,
                        bootstrap_resamples=self.bootstrap_resamples,
                        seed=self.seed,
                        parse_number_fn=self._parse_number_fn,
                    ),
                }
            write_json(self.out_dir / "heldout_ablations.json", ablation_reports)

        report = {
            "baseline": paired["baseline"],
            "agent": paired["candidate"],
            "delta_mra": paired["delta_mra"],
            "delta_exact_match": paired["delta_exact_match"],
            "delta_mae": paired["delta_mae"],
            "em_flips": paired["em_flips"],
            "mra_flips": paired["mra_flips"],
            "paired_bootstrap_95ci": paired["paired_bootstrap_95ci"],
            "policy_enabled": enabled,
            "selected_candidate": selected_name,
            "effective_hooks": self.policy.get("effective_hooks", []),
            "primary_bottleneck": self.policy.get("primary_bottleneck"),
            "heldout_ablations_run": bool(ablation_reports),
            "predictions_artifact": str(self.out_dir / "final_validation_predictions.jsonl"),
        }
        write_json(self.out_dir / "metrics.json", report)
        return report

    def export_adapter(self) -> dict[str, Any]:
        if self.policy is None or not self.policy.get("frozen"):
            raise RuntimeError("Adapter export requires a frozen policy.")
        artifact = self.out_dir / "dual_pathway_adapter.pt"
        selected_name = self.policy.get("selected_candidate")
        torch.save(
            {
                "method": "dual_pathway_cross_modal_spatial_adapter",
                "policy": self.policy,
                "spatial_diagnosis": self.spatial_diagnosis,
                "null_controls": self.null_control_report,
                "selected_spec": self.candidate_specs[selected_name].summary() if selected_name else None,
                "visual_directions": self.visual_directions,
                "decoder_directions": self.decoder_directions,
                "head_scales_by_layer": self.head_scales_by_layer,
            },
            artifact,
        )
        return {"artifact": str(artifact), "policy_enabled": bool(self.policy["enabled"])}


def build_dual_pathway_registry(executor: DualPathwaySpatialExecutor) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        "inspect_model", "Inspect decoder depth, attention heads, and dual-pathway hook targets.",
        executor.inspect_model, enabled_when=lambda s: s.model_profile is None,
    ))
    registry.register(ToolSpec(
        "analyze_task", "Summarize fit/selection/validation splits and registered spatial primitives.",
        executor.analyze_task, enabled_when=lambda s: s.task_profile is None,
    ))
    registry.register(ToolSpec(
        "configure_search_space", "Configure layers, strengths, and candidate cross-modal primitives.",
        executor.configure_search_space,
        optional_args=("layers", "strengths", "intervention_primitives"),
        enabled_when=lambda s: s.model_profile is not None and s.task_profile is not None and s.search_space_observation is None,
    ))
    registry.register(ToolSpec(
        "run_fit_baseline", "Run baseline inference on the fit split only.",
        executor.run_fit_baseline, optional_args=("source_split",),
        enabled_when=lambda s: s.search_space_observation is not None and s.baseline_observation is None,
    ))
    registry.register(ToolSpec(
        "diagnose_spatial_bottleneck", "Diagnose visual attention sink, distributed visual-token signal, and language-prior override on fit split.",
        executor.diagnose_spatial_bottleneck, optional_args=("source_split",),
        enabled_when=lambda s: s.baseline_observation is not None and s.spatial_diagnosis is None,
    ))
    registry.register(ToolSpec(
        "build_steering_vectors", "Build visual-token directions, attention head recalibration scales, and gated decoder vectors on fit split.",
        executor.build_steering_vectors, optional_args=("source_split",),
        enabled_when=lambda s: s.spatial_diagnosis is not None and s.vector_observation is None,
    ))
    registry.register(ToolSpec(
        "analyze_vectors", "Inspect visual-token and decoder vector norms and head recalibration scales.",
        executor.analyze_vectors,
        enabled_when=lambda s: s.vector_observation is not None and s.vector_analysis is None,
    ))
    registry.register(ToolSpec(
        "validate_injection", "Verify dual-pathway hook contracts (token isolation, head isolation, symmetry, cleanup).",
        executor.validate_injection, optional_args=("source_split",),
        enabled_when=lambda s: s.vector_analysis is not None and s.injection_validation_observation is None,
    ))
    registry.register(ToolSpec(
        "validate_null_controls", "Run online matched random-direction, anti-steering, and permuted visual-token null controls on selection split.",
        executor.validate_null_controls, optional_args=("source_split",),
        enabled_when=lambda s: s.injection_validation_observation is not None and s.null_control_observation is None,
    ))
    registry.register(ToolSpec(
        "select_parameters", "Select best null-control-passing dual-pathway policy on selection split only.",
        executor.select_parameters, optional_args=("source_split",),
        enabled_when=lambda s: s.null_control_observation is not None and s.selection_observation is None,
    ))
    registry.register(ToolSpec(
        "freeze_policy", "Freeze selection-set policy before touching final validation.",
        executor.freeze_policy,
        enabled_when=lambda s: s.selection_observation is not None and not s.policy_frozen,
    ))
    registry.register(ToolSpec(
        "final_validation", "Evaluate frozen dual-pathway policy once on untouched validation split.",
        executor.final_validation,
        enabled_when=lambda s: s.policy_frozen and s.validation_observation is None,
    ))
    registry.register(ToolSpec(
        "export_adapter", "Export runtime dual-pathway spatial steering adapter.",
        executor.export_adapter,
        enabled_when=lambda s: s.validation_observation is not None and s.export_observation is None,
    ))
    return registry


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-jsonl", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, default=Path("."))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--question-type", default="object_counting")
    ap.add_argument("--group-column", default="scene_name")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 16, 24])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.25, 0.4])
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--null-control-samples", type=int, default=10)
    ap.add_argument("--no-disjoint-null-split", action="store_true",
                    help="Disable disjoint null-control / parameter-selection sub-splitting.")
    ap.add_argument("--run-heldout-ablations", action="store_true",
                    help="Also evaluate single-pathway ablations and matched null controls on the 100-question validation set.")
    ap.add_argument("--bootstrap-resamples", type=int, default=5000)
    ap.add_argument("--planner-mode", choices=["deterministic", "auto", "llm"], default="deterministic")
    ap.add_argument("--selection-only", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from scripts.run_react_adaptation import make_protocol_split, normalize_rows, read_jsonl, score_predictions
    from scripts.run_vsi import QwenVSI, parse_number

    qtype = None if args.question_type.lower() == "all" else args.question_type
    rows = normalize_rows(read_jsonl(args.data_jsonl), qtype)
    parts, split_meta = make_protocol_split(rows, seed=args.seed, group_column=args.group_column)
    write_json(args.out / "split.json", split_meta)

    runner = QwenVSI(args.model, args.video_root, args.num_frames, args.layers)
    runner.model_name = args.model
    executor = DualPathwaySpatialExecutor(
        runner=runner,
        parts=parts,
        out_dir=args.out,
        layers=args.layers,
        strengths=args.strengths,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        null_control_samples=args.null_control_samples,
        disjoint_null_split=not args.no_disjoint_null_split,
        run_heldout_ablations=args.run_heldout_ablations,
        group_column=args.group_column,
        bootstrap_resamples=args.bootstrap_resamples,
        score_fn=score_predictions,
        parse_number_fn=parse_number,
    )
    registry = build_dual_pathway_registry(executor)
    planner = make_planner(args.planner_mode)
    expert = AdaptationExpert(
        registry=registry,
        planner=planner,
        out_dir=args.out,
        max_steps=16,
        stop_after="freeze_policy" if args.selection_only else "export_adapter",
    )
    state = expert.run()
    print(json.dumps({
        "completed": state.finished,
        "steps": state.step,
        "primary_bottleneck": (state.spatial_diagnosis or {}).get("primary_bottleneck"),
        "attention_extraction_succeeded": (state.spatial_diagnosis or {}).get("attention_extraction_succeeded"),
        "recommended_primitives": (state.spatial_diagnosis or {}).get("recommended_primitives"),
        "effective_hooks": (state.selection_observation or {}).get("effective_hooks"),
        "null_controls_passed": (state.null_control_observation or {}).get("passed_candidates"),
        "final_validation": state.validation_observation,
        "output": str(args.out.resolve()),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
