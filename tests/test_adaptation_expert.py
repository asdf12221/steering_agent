"""Tests for the Adaptation Expert, tool safety, and steering strategies."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from agent.adaptation_expert import AdaptationExpert, ExpertState
from agent.llm_planner import RuleBasedPlanner
from agent.plan_validator import PlanValidationError, PlanValidator
from agent.tool_registry import ToolRegistry, ToolSpec
from strategies.vector_composition import compose_vectors, cosine_similarity
from strategies.vector_strategies import build_direction
from tools.model_inspector import inspect_model


class ExpertLoopTests(unittest.TestCase):
    def make_registry(self):
        registry = ToolRegistry()
        registry.register(ToolSpec(
            "inspect_model", "inspect", lambda: {"layers": 4},
            enabled_when=lambda state: state.model_profile is None,
        ))
        registry.register(ToolSpec(
            "analyze_task", "analyze", lambda: {"task": "count"},
            enabled_when=lambda state: state.task_profile is None,
        ))
        registry.register(ToolSpec(
            "propose_task_features", "propose features",
            lambda features: {"features": features, "feature_count": len(features)},
            required_args=("features",),
            enabled_when=lambda state: state.task_profile is not None
            and state.task_feature_observation is None,
        ))
        registry.register(ToolSpec(
            "configure_search_space", "configure", lambda layers=None, strengths=None, vector_methods=None: {
                "layers": layers or [12, 20],
                "strengths": strengths or [0.1, 0.4],
                "vector_methods": vector_methods or ["mean_contrastive", "normalized_contrastive"],
            },
            optional_args=("layers", "strengths", "vector_methods"),
            enabled_when=lambda state: state.model_profile is not None
            and state.task_profile is not None and state.task_feature_observation is not None
            and state.search_space_observation is None,
        ))
        registry.register(ToolSpec(
            "run_fit_baseline", "baseline", lambda source_split="fit": {
                "fit": source_split, "baseline_count": 50
            },
            optional_args=("source_split",),
            enabled_when=lambda state: state.search_space_observation is not None
            and state.baseline_observation is None,
        ))
        registry.register(ToolSpec(
            "collect_activations", "collect activations", lambda source_split="fit": {
                "fit": source_split, "activation_count": 50
            },
            optional_args=("source_split",),
            enabled_when=lambda state: state.baseline_observation is not None
            and state.activation_observation is None,
        ))
        registry.register(ToolSpec(
            "collect_feature_activations", "collect feature activations",
            lambda source_split="fit": {"fit": source_split, "feature_pairs": 150},
            optional_args=("source_split",),
            enabled_when=lambda state: state.task_feature_observation is not None
            and state.baseline_observation is not None
            and state.feature_activation_observation is None,
        ))
        registry.register(ToolSpec(
            "build_steering_vectors", "build directions", lambda source_split="fit": {
                "fit": source_split, "methods": ["mean", "normalized", "task_feature"]
            },
            optional_args=("source_split",),
            enabled_when=lambda state: state.activation_observation is not None
            and state.feature_activation_observation is not None
            and state.vector_observation is None,
        ))
        registry.register(ToolSpec(
            "analyze_vectors", "analyze vectors",
            lambda: {
                "suggest_composition": True,
                "methods": ["task_feature__a", "task_feature__b"],
                "recommended_composition": {
                    "source_methods": ["task_feature__a", "task_feature__b"],
                    "weights": [0.5, 0.5],
                },
            },
            enabled_when=lambda state: state.vector_observation is not None
            and state.vector_analysis is None,
        ))
        registry.register(ToolSpec(
            "compose_vectors", "compose",
            lambda method="weighted_sum", source_methods=None, weights=None: {
                "method": method,
                "source_methods": source_methods or ["task_feature__a", "task_feature__b"],
                "weights": weights or [0.5, 0.5],
            },
            optional_args=("method", "source_methods", "weights"),
            enabled_when=lambda state: state.vector_analysis is not None
            and state.vector_analysis.get("suggest_composition")
            and state.composition_observation is None
            and state.selection_observation is None,
        ))
        registry.register(ToolSpec(
            "validate_injection", "preflight", lambda source_split="selection": {
                "source_split": source_split, "passed_candidates": [{"method": "mean", "layer": 1}]
            },
            optional_args=("source_split",),
            enabled_when=lambda state: state.vector_analysis is not None
            and state.injection_validation_observation is None
            and (state.composition_observation is not None or not state.vector_analysis.get("suggest_composition")),
        ))
        registry.register(ToolSpec(
            "select_parameters", "select", lambda source_split="selection": {
                "source_split": source_split, "best": "mean"
            },
            optional_args=("source_split",),
            enabled_when=lambda state: state.vector_analysis is not None
            and state.injection_validation_observation is not None
            and state.selection_observation is None,
        ))
        registry.register(ToolSpec(
            "freeze_policy", "freeze", lambda: {"frozen": True},
            enabled_when=lambda state: state.selection_observation is not None
            and not state.policy_frozen,
        ))
        registry.register(ToolSpec(
            "final_validation", "validate", lambda: {"n": 100},
            enabled_when=lambda state: state.policy_frozen
            and state.validation_observation is None,
        ))
        registry.register(ToolSpec(
            "export_adapter", "export", lambda: {"artifact": "adapter.pt"},
            enabled_when=lambda state: state.validation_observation is not None
            and state.export_observation is None,
        ))
        return registry

    def test_rule_planner_runs_bounded_tool_loop_and_records_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            expert = AdaptationExpert(
                registry=self.make_registry(),
                planner=RuleBasedPlanner(),
                out_dir=Path(tmp),
                max_steps=15,
            )
            state = expert.run()
            self.assertTrue(state.finished)
            self.assertTrue(state.policy_frozen)
            self.assertEqual(state.completed_actions, [
                "inspect_model", "analyze_task", "propose_task_features",
                "configure_search_space", "run_fit_baseline", "collect_activations",
                "collect_feature_activations", "build_steering_vectors",
                "analyze_vectors", "compose_vectors", "validate_injection", "select_parameters",
                "freeze_policy", "final_validation", "export_adapter",
            ])
            events = [
                json.loads(line)
                for line in (Path(tmp) / "react_trajectory.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(events), 15)
            self.assertTrue(all({"thought", "action", "observation"} <= set(row) for row in events))

    def test_validator_rejects_wrong_split_and_premature_validation(self):
        validator = PlanValidator()
        state = ExpertState()
        with self.assertRaises(PlanValidationError):
            validator.validate(
                {"action": "build_steering_vectors", "arguments": {"source_split": "selection"}},
                state,
                [{"name": "build_steering_vectors", "required_arguments": [],
                  "optional_arguments": ["source_split"]}],
            )
        with self.assertRaises(PlanValidationError):
            validator.validate(
                {"action": "final_validation", "arguments": {}},
                state,
                [{"name": "final_validation", "required_arguments": [],
                  "optional_arguments": []}],
            )

    def test_validator_requires_injection_preflight_before_selection(self):
        validator = PlanValidator()
        state = ExpertState()
        available = [{
            "name": "select_parameters",
            "required_arguments": [],
            "optional_arguments": ["source_split"],
        }]
        with self.assertRaises(PlanValidationError):
            validator.validate(
                {"action": "select_parameters", "arguments": {}},
                state,
                available,
            )

    def test_feature_proposal_validator_enforces_two_to_six_features(self):
        validator = PlanValidator()
        state = ExpertState(task_profile={"task": "general"})
        available = [{
            "name": "propose_task_features",
            "required_arguments": ["features"],
            "optional_arguments": [],
        }]
        def feature(index):
            return {
                "name": f"feature_{index}",
                "rationale": "A task-specific hypothesis.",
                "positive_instruction": "Use this behavior.",
                "control_instruction": "Do not use this behavior.",
            }

        for count in (1, 7):
            with self.subTest(count=count), self.assertRaises(PlanValidationError):
                validator.validate({
                    "action": "propose_task_features",
                    "arguments": {"features": [feature(index) for index in range(count)]},
                }, state, available)

        for count in (2, 6):
            with self.subTest(count=count):
                plan = validator.validate({
                    "action": "propose_task_features",
                    "arguments": {"features": [feature(index) for index in range(count)]},
                }, state, available)
                self.assertEqual(len(plan["arguments"]["features"]), count)

    def test_composition_validator_accepts_dynamic_sources_and_defaults_weights(self):
        validator = PlanValidator()
        state = ExpertState(vector_analysis={
            "methods": ["task_feature__tracking", "task_feature__verification"]
        })
        available = [{
            "name": "compose_vectors",
            "required_arguments": [],
            "optional_arguments": ["method", "source_methods", "weights"],
        }]
        plan = validator.validate({
            "action": "compose_vectors",
            "arguments": {
                "method": "weighted_sum",
                "source_methods": ["task_feature__tracking", "task_feature__verification"],
            },
        }, state, available)
        self.assertEqual(plan["arguments"]["weights"], [0.5, 0.5])

    def test_registry_rejects_unregistered_action_and_unknown_arguments(self):
        registry = ToolRegistry()
        registry.register(ToolSpec("safe_tool", "safe", lambda: {"ok": True}))
        with self.assertRaises(ValueError):
            registry.call("run_shell", {}, ExpertState())
        with self.assertRaises(ValueError):
            registry.call("safe_tool", {"command": "rm -rf"}, ExpertState())

    def test_validator_checks_layer_indices_and_strategy_names(self):
        state = ExpertState(
            model_profile={"num_decoder_layers": 4},
            task_profile={"strategy_catalog": [
                {"name": "mean_contrastive"},
                {"name": "normalized_contrastive"},
            ]},
        )
        available = [{
            "name": "configure_search_space",
            "required_arguments": [],
            "optional_arguments": ["layers", "strengths", "vector_methods"],
        }]
        validator = PlanValidator()
        valid = validator.validate({
            "action": "configure_search_space",
            "arguments": {
                "layers": [0, 3],
                "strengths": [0.1, 0.4],
                "vector_methods": ["mean_contrastive"],
            },
        }, state, available)
        self.assertEqual(valid["arguments"]["layers"], [0, 3])
        with self.assertRaises(PlanValidationError):
            validator.validate({
                "action": "configure_search_space",
                "arguments": {"layers": [4]},
            }, state, available)
        with self.assertRaises(PlanValidationError):
            validator.validate({
                "action": "configure_search_space",
                "arguments": {"vector_methods": ["arbitrary_python"]},
            }, state, available)


class ModelInspectorTests(unittest.TestCase):
    def test_attention_and_mlp_are_discovered_but_not_claimed_as_active_hooks(self):
        class DummyLayer:
            self_attn = object()
            mlp = object()

        class DummyModel:
            config = type("Config", (), {
                "model_type": "dummy_vl",
                "text_config": type("TextConfig", (), {"hidden_size": 64})(),
            })()

        runner = type("Runner", (), {
            "model": DummyModel(),
            "decoder_layers": [DummyLayer(), DummyLayer()],
            "model_name": "dummy-model",
        })()
        profile = inspect_model(runner)
        self.assertEqual(profile["supported_intervention_targets"], ["decoder_block_output"])
        self.assertIn("self_attn", profile["discovered_module_targets"])
        self.assertIn("mlp", profile["discovered_module_targets"])
        self.assertEqual(profile["num_decoder_layers"], 2)


class VectorStrategyTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            (torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])),
            (torch.tensor([0.0, 3.0]), torch.tensor([0.0, 0.0])),
            (torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])),
        ]

    def test_estimators_return_finite_same_shape_vectors(self):
        mean = build_direction("mean_contrastive", self.pairs)
        normalized = build_direction("normalized_contrastive", self.pairs)
        pca = build_direction("pca_direction", self.pairs)
        self.assertEqual(mean.shape, normalized.shape)
        self.assertEqual(mean.shape, pca.shape)
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(torch.isfinite(normalized).all())
        self.assertTrue(torch.isfinite(pca).all())

    def test_composer_preserves_reference_norm_and_rejects_shape_mismatch(self):
        left = torch.tensor([1.0, 0.0])
        right = torch.tensor([0.0, 1.0])
        combined = compose_vectors([left, right], [0.5, 0.5], preserve_norm=left)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(combined)), 1.0, places=6)
        self.assertAlmostEqual(cosine_similarity(left, right), 0.0, places=6)
        with self.assertRaises(ValueError):
            compose_vectors([left, torch.ones(3)], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
