"""Tests for the Diagnosis-Driven Dual-Pathway Cross-Modal Spatial Steering Agent."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from agent.adaptation_expert import AdaptationExpert
from agent.llm_planner import RuleBasedPlanner
from agent.plan_validator import PlanValidationError, PlanValidator
from scripts.run_dual_pathway_spatial import (
    DualPathwaySpatialExecutor,
    build_dual_pathway_registry,
)
from strategies.dual_pathway_steering import (
    DualPathwayHookManager,
    DualPathwaySteeringSpec,
    build_head_recalibration_plan,
    build_visual_spatial_direction,
)
from strategies.spatial_diagnostics import (
    compute_attention_diagnostics,
    diagnose_spatial_bottleneck,
    rank_spatial_attention_heads,
)
from tools.model_inspector import inspect_model
from validation.hook_validator import run_dual_pathway_hook_contract_checks
from validation.null_controls import (
    evaluate_online_null_controls,
    make_matched_random_direction,
)


class _DummyAttention(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyDecoderLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _DummyAttention()
        self.mlp = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.self_attn(x))


class _SyntheticSpatialVLMRunner:
    """Minimal multi-head VLM runner with controllable spatial signal for end-to-end tests."""

    supports_dual_pathway = True
    model_name = "synthetic-qwen3-vl-spatial"

    def __init__(self, hidden_dim: int = 8, num_heads: int = 4, num_layers: int = 3) -> None:
        self.hidden_dim = hidden_dim
        self._num_heads = num_heads
        self.decoder_layers = torch.nn.ModuleList([_DummyDecoderLayer() for _ in range(num_layers)])
        self.model = type(
            "DummyVLM",
            (),
            {
                "config": type(
                    "Cfg",
                    (),
                    {
                        "model_type": "qwen3_vl",
                        "text_config": type(
                            "TextCfg",
                            (),
                            {"hidden_size": hidden_dim, "num_attention_heads": num_heads},
                        )(),
                    },
                )()
            },
        )()
        # True spatial direction aligns with axis 0; language prior noise sits on axis 1.
        self.true_visual_dir = torch.zeros(hidden_dim)
        self.true_visual_dir[0] = 1.0
        self.true_decoder_dir = torch.zeros(hidden_dim)
        self.true_decoder_dir[0] = 1.0

    def num_attention_heads(self) -> int:
        return self._num_heads

    def _row_idx(self, row: dict[str, Any]) -> int:
        return int(row["idx"])

    def generate(self, row: dict[str, Any], max_new_tokens: int = 8) -> str:
        # Baseline gets even examples right, odd examples wrong by +1.
        ans = int(row["answer"])
        return str(ans) if self._row_idx(row) % 2 == 0 else str(ans + 1)

    def collect_spatial_diagnostics(self, row: dict[str, Any], layers: list[int]) -> dict[str, Any]:
        idx = self._row_idx(row)
        correct = idx % 2 == 0
        vis_states = {}
        prompt_states = {}
        attn_stats = {}
        for layer in layers:
            v = torch.zeros(self.hidden_dim)
            v[0] = 1.5 if correct else -1.5
            v[2] = 0.05 * (idx % 5)
            p = torch.zeros(self.hidden_dim)
            p[0] = 1.2 if correct else -1.2
            p[1] = 0.1 * (idx % 3)
            vis_states[layer] = v
            prompt_states[layer] = p
            # Head 0 is spatially sensitive; Head 3 is an attention sink on incorrect cases.
            head_mass = torch.tensor([0.75, 0.25, 0.20, 0.15]) if correct else torch.tensor([0.15, 0.25, 0.20, 0.45])
            head_sink = torch.tensor([0.10, 0.20, 0.20, 0.25]) if correct else torch.tensor([0.15, 0.22, 0.20, 0.85])
            attn_stats[layer] = {
                "visual_attention_mass": 0.18,
                "sink_concentration": 0.68,
                "normalized_visual_entropy": 0.40,
                "head_visual_mass": head_mass,
                "head_sink_concentration": head_sink,
            }
        return {
            "visual_states": vis_states,
            "prompt_states": prompt_states,
            "attention_stats": attn_stats,
            "num_visual_tokens": 4,
        }

    def collect_pair_states(
        self,
        row: dict[str, Any],
        positive_answer: str,
        negative_answer: str,
        pooling: str = "answer_last_token",
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        pos = torch.zeros(self.hidden_dim)
        pos[0] = 1.0
        neg = torch.zeros(self.hidden_dim)
        neg[0] = -1.0
        return {layer: (pos.clone(), neg.clone()) for layer in range(len(self.decoder_layers))}

    def _effective_spatial_lift(self, spec: DualPathwaySteeringSpec | None) -> float:
        if spec is None:
            return 0.0
        lift = 0.0
        if "visual_token_amplification" in spec.active_primitives and spec.visual_direction is not None:
            vis_align = float(torch.dot(spec.visual_direction, self.true_visual_dir))
            # Permuting visual tokens destroys spatial layout lift!
            layout_factor = 0.1 if spec.permute_visual_seed is not None else 1.0
            lift += layout_factor * float(spec.visual_strength) * vis_align
        if "spatial_attention_recalibration" in spec.active_primitives and spec.head_scales:
            # Boosting head 0 and dampening head 3 yields positive spatial grounding lift.
            h0 = float(spec.head_scales.get(0, 1.0)) - 1.0
            h3 = 1.0 - float(spec.head_scales.get(3, 1.0))
            layout_factor = 0.0 if spec.permute_visual_seed is not None else 1.0
            lift += layout_factor * float(spec.attention_strength) * (h0 + h3)
        if "gated_decoder_residual" in spec.active_primitives and spec.decoder_direction is not None:
            dec_align = float(torch.dot(spec.decoder_direction, self.true_decoder_dir))
            lift += 0.5 * float(spec.decoder_strength) * dec_align
        return lift

    def score_completion(self, row: dict[str, Any], completion: str, **_: Any) -> float:
        ans = str(int(row["answer"]))
        is_pos = completion == ans
        base = 0.5 if self._row_idx(row) % 2 == 0 else -0.5
        return base if is_pos else -base

    def score_completion_dual_pathway(
        self, row: dict[str, Any], completion: str, spec: DualPathwaySteeringSpec
    ) -> float:
        base = self.score_completion(row, completion)
        ans = str(int(row["answer"]))
        lift = self._effective_spatial_lift(spec)
        return base + lift if completion == ans else base - 0.5 * lift

    def generate_dual_pathway(
        self, row: dict[str, Any], spec: DualPathwaySteeringSpec, max_new_tokens: int = 8
    ) -> str:
        ans = int(row["answer"])
        if self._effective_spatial_lift(spec) > 0.15:
            return str(ans)
        return self.generate(row, max_new_tokens=max_new_tokens)


class DualPathwaySpatialAgentTests(unittest.TestCase):
    def test_hook_contract_checks_pass_for_all_three_primitives(self):
        report = run_dual_pathway_hook_contract_checks()
        self.assertTrue(report["passed"], msg=str(report))
        self.assertTrue(report["visual_text_isolation"])
        self.assertTrue(report["attention_head_isolation"])
        self.assertTrue(report["permute_visual_text_isolation"])

    def test_model_inspector_unlocks_dual_pathway_targets_when_supported(self):
        runner = _SyntheticSpatialVLMRunner()
        profile = inspect_model(runner)
        self.assertEqual(
            profile["supported_intervention_targets"],
            ["decoder_block_output", "visual_token_residual", "self_attn_heads"],
        )
        self.assertTrue(profile["dual_pathway_enabled"])
        self.assertEqual(profile["num_attention_heads"], 4)

    def test_bottleneck_diagnosis_routes_all_three_failure_regimes(self):
        labels = [1, 1, 1, 1, 0, 0, 0, 0]
        # Regime 1: High visual attention sink + low visual mass -> spatial_attention_recalibration first
        vis_sep = [torch.tensor([1.0 if y else -1.0, 0.1 * i, 0.0, 0.0]) for i, y in enumerate(labels)]
        dec_sep = [torch.tensor([0.2 if y else -0.2, 0.1 * i, 0.0, 0.0]) for i, y in enumerate(labels)]
        diag_sink = diagnose_spatial_bottleneck(
            vis_sep,
            dec_sep,
            labels,
            layer_attention_stats={
                0: {"visual_attention_mass": 0.12, "sink_concentration": 0.72, "normalized_visual_entropy": 0.35}
            },
        )
        self.assertEqual(diag_sink["primary_bottleneck"], "visual_attention_sink_or_unfocused")
        self.assertEqual(diag_sink["recommended_primitives"][0], "spatial_attention_recalibration")

        # Regime 2: Weak visual signal (noisy visual states) -> visual_token_amplification first
        gen = torch.Generator().manual_seed(0)
        noisy_vis = [torch.randn(8, generator=gen) for _ in labels]
        noisy_dec = [torch.randn(8, generator=gen) for _ in labels]
        diag_weak = diagnose_spatial_bottleneck(
            noisy_vis,
            noisy_dec,
            labels,
            layer_attention_stats={
                0: {"visual_attention_mass": 0.55, "sink_concentration": 0.15, "normalized_visual_entropy": 0.65}
            },
        )
        self.assertEqual(diag_weak["primary_bottleneck"], "weak_visual_spatial_signal")
        self.assertEqual(diag_weak["recommended_primitives"][0], "visual_token_amplification")

        # Regime 3: Strong visual & decoder probe separation with low baseline accuracy -> language_prior_override
        labels_low_acc = [1, 1, 0, 0, 0, 0, 0, 0]
        strong_vis = [torch.tensor([2.5 if y else -2.5, 0.05 * i, 0.0, 0.0]) for i, y in enumerate(labels_low_acc)]
        strong_dec = [torch.tensor([2.0 if y else -2.0, 0.05 * i, 0.0, 0.0]) for i, y in enumerate(labels_low_acc)]
        diag_prior = diagnose_spatial_bottleneck(
            strong_vis,
            strong_dec,
            labels_low_acc,
            layer_attention_stats={
                0: {"visual_attention_mass": 0.60, "sink_concentration": 0.12, "normalized_visual_entropy": 0.60}
            },
        )
        self.assertEqual(diag_prior["primary_bottleneck"], "language_prior_override")
        self.assertEqual(diag_prior["recommended_primitives"][0], "gated_decoder_residual")

    def test_attention_diagnostics_and_head_ranking(self):
        # Concentrated sink on token 0
        attn = torch.tensor([[0.40, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]])
        stats = compute_attention_diagnostics(attn, sink_top_fraction=0.125)
        self.assertGreater(stats["sink_concentration"], 0.80)
        ranking = rank_spatial_attention_heads(
            correct_head_visual_mass=torch.tensor([[0.8, 0.2, 0.2, 0.1], [0.7, 0.2, 0.2, 0.1]]),
            incorrect_head_visual_mass=torch.tensor([[0.1, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2, 0.5]]),
            correct_head_sink=torch.tensor([[0.1, 0.2, 0.2, 0.2], [0.1, 0.2, 0.2, 0.2]]),
            incorrect_head_sink=torch.tensor([[0.1, 0.2, 0.2, 0.85], [0.1, 0.2, 0.2, 0.80]]),
            top_k=2,
        )
        self.assertIn(0, ranking["boost_heads"])
        self.assertIn(3, ranking["dampen_heads"])
        scales = build_head_recalibration_plan(ranking)
        self.assertGreater(scales[0], 1.0)
        self.assertLess(scales[3], 1.0)

    def test_hook_manager_applies_all_primitives_and_cleans_up(self):
        runner = _SyntheticSpatialVLMRunner()
        x = torch.ones(1, 5, 8)
        vis_mask = torch.tensor([[True, True, False, False, False]])
        spec = DualPathwaySteeringSpec(
            active_primitives=(
                "visual_token_amplification",
                "spatial_attention_recalibration",
                "gated_decoder_residual",
            ),
            visual_layer=0,
            visual_direction=torch.ones(8),
            visual_strength=0.5,
            attention_layer=1,
            num_attention_heads=4,
            head_scales={0: 1.25},
            attention_strength=1.0,
            decoder_layer=2,
            decoder_direction=torch.ones(8),
            decoder_strength=0.25,
        )
        with DualPathwayHookManager(runner.decoder_layers, spec, visual_mask=vis_mask):
            out = x
            for layer in runner.decoder_layers:
                out = layer(out)
        self.assertFalse(torch.equal(out, x))
        # After exiting context manager, hooks must be removed completely.
        clean = x
        for layer in runner.decoder_layers:
            clean = layer(clean)
        self.assertTrue(torch.equal(clean, x))

    def test_online_null_controls_commit_true_spatial_and_abstain_spurious(self):
        runner = _SyntheticSpatialVLMRunner()
        rows = [{"id": f"s{i}", "idx": i, "answer": 3 + (i % 3)} for i in range(6)]
        true_spec = DualPathwaySteeringSpec(
            active_primitives=("visual_token_amplification", "spatial_attention_recalibration"),
            visual_layer=1,
            visual_direction=runner.true_visual_dir,
            visual_strength=0.4,
            attention_layer=1,
            num_attention_heads=4,
            head_scales={0: 1.3, 3: 0.7},
            attention_strength=0.8,
        )
        # Spurious spec points orthogonally (axis 2) with no true spatial alignment.
        spurious_dir = torch.zeros(8)
        spurious_dir[2] = 1.0
        spurious_spec = DualPathwaySteeringSpec(
            active_primitives=("visual_token_amplification",),
            visual_layer=1,
            visual_direction=spurious_dir,
            visual_strength=0.4,
        )
        rand_dir = make_matched_random_direction(runner.true_visual_dir, seed=9)
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(rand_dir)),
            float(torch.linalg.vector_norm(runner.true_visual_dir)),
            places=5,
        )
        report = evaluate_online_null_controls(
            runner,
            rows,
            {"true_spatial": true_spec, "spurious": spurious_spec},
            sample_limit=6,
            require_spatial_layout_sensitivity=True,
        )
        self.assertIn("true_spatial", report["passed_candidates"])
        self.assertNotIn("spurious", report["passed_candidates"])

    def test_end_to_end_dual_pathway_expert_loop_and_split_guards(self):
        runner = _SyntheticSpatialVLMRunner()
        parts = {
            "fit": [{"id": f"f{i}", "idx": i, "answer": 2 + (i % 4)} for i in range(10)],
            "selection": [{"id": f"s{i}", "idx": i, "answer": 2 + (i % 4)} for i in range(8)],
            "validation": [{"id": f"v{i}", "idx": i, "answer": 2 + (i % 4)} for i in range(10)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            executor = DualPathwaySpatialExecutor(
                runner=runner,
                parts=parts,
                out_dir=out_dir,
                layers=[0, 1],
                strengths=[0.2, 0.4],
                null_control_samples=4,
            )
            registry = build_dual_pathway_registry(executor)
            expert = AdaptationExpert(
                registry=registry,
                planner=RuleBasedPlanner(),
                out_dir=out_dir,
                max_steps=16,
            )
            state = expert.run()
            self.assertTrue(state.finished)
            self.assertIn("diagnose_spatial_bottleneck", state.completed_actions)
            self.assertIn("validate_null_controls", state.completed_actions)
            self.assertTrue(state.policy_frozen)
            self.assertGreater(state.validation_observation["delta_mra"], 0.0)
            self.assertTrue((out_dir / "spatial_diagnosis.json").exists())
            self.assertTrue((out_dir / "null_controls.json").exists())
            self.assertTrue((out_dir / "dual_pathway_adapter.pt").exists())

            # Verify PlanValidator rejects wrong data split on new tools.
            validator = PlanValidator()
            with self.assertRaises(PlanValidationError):
                validator.validate(
                    {"action": "diagnose_spatial_bottleneck", "arguments": {"source_split": "selection"}},
                    state,
                    [{"name": "diagnose_spatial_bottleneck", "required_arguments": [], "optional_arguments": ["source_split"]}],
                )
            with self.assertRaises(PlanValidationError):
                validator.validate(
                    {"action": "validate_null_controls", "arguments": {"source_split": "validation"}},
                    state,
                    [{"name": "validate_null_controls", "required_arguments": [], "optional_arguments": ["source_split"]}],
                )


    def test_disjoint_null_split_heldout_ablations_and_multiseed_summary(self):
        from scripts.summarize_dual_pathway_multiseed import summarize_multiseed_root

        runner = _SyntheticSpatialVLMRunner()
        parts = {
            "fit": [{"id": f"f{i}", "idx": i, "scene_name": f"fs{i // 2}", "answer": 2 + (i % 4)} for i in range(10)],
            "selection": [{"id": f"s{i}", "idx": i, "scene_name": f"ss{i // 2}", "answer": 2 + (i % 4)} for i in range(12)],
            "validation": [{"id": f"v{i}", "idx": i, "scene_name": f"vs{i // 2}", "answer": 2 + (i % 4)} for i in range(10)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (42, 43):
                out_dir = root / f"seed-{seed}"
                executor = DualPathwaySpatialExecutor(
                    runner=runner,
                    parts=parts,
                    out_dir=out_dir,
                    layers=[0, 1],
                    strengths=[0.2, 0.4],
                    seed=seed,
                    null_control_samples=4,
                    disjoint_null_split=True,
                    run_heldout_ablations=True,
                    bootstrap_resamples=200,
                )
                expert = AdaptationExpert(
                    registry=build_dual_pathway_registry(executor),
                    planner=RuleBasedPlanner(),
                    out_dir=out_dir,
                    max_steps=16,
                )
                state = expert.run()
                self.assertTrue(state.finished)
                # Verify disjoint null-control and parameter-selection rows
                null_report = json.loads((out_dir / "null_controls.json").read_text(encoding="utf-8"))
                self.assertTrue(null_report["disjoint_from_parameter_selection"])
                sel_rows = [
                    json.loads(line)
                    for line in (out_dir / "selection_predictions.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(sel_rows), 8)
                self.assertTrue(set(null_report["null_control_ids"]).isdisjoint({r["id"] for r in sel_rows}))
                # Verify per-question validation dump, CI, mae_valid_count, effective_hooks, and ablations
                metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["agent"]["mae_valid_count"], 10)
                self.assertIn("paired_bootstrap_95ci", metrics)
                self.assertIn("spatial_attention_recalibration", metrics["effective_hooks"])
                self.assertTrue((out_dir / "final_validation_predictions.jsonl").exists())
                ablations = json.loads((out_dir / "heldout_ablations.json").read_text(encoding="utf-8"))
                for key in (
                    "ablation_visual_only",
                    "ablation_attention_only",
                    "ablation_decoder_only",
                    "control_matched_random",
                    "control_anti_steering",
                    "control_permuted_visual",
                ):
                    self.assertIn(key, ablations)

            summary = summarize_multiseed_root(root, group_column="scene_name", bootstrap_resamples=200)
            self.assertEqual(summary["num_seeds"], 2)
            self.assertEqual(summary["positive_mra_seeds"], 2)
            self.assertGreater(summary["mean_delta_mra"], 0.0)
            self.assertIn("ablation_attention_only", summary["pooled_ablation_and_controls"])


if __name__ == "__main__":
    unittest.main()
