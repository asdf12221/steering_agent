"""Unit tests for the generate-analyze-select-validate vector pipeline."""
import tempfile
import unittest

import torch

from agent.vector_factory import VectorFactory
from agent.candidate_manager import CandidateManager
from agent.multi_round_validator import MultiRoundValidator
from strategies.vector_analyzer import analyze_vector, analyze_vector_redundancy


class VectorFactoryTests(unittest.TestCase):
    def test_one_bad_estimator_does_not_abort_batch(self):
        def builder(method, layer):
            if method == "bad" and layer == 2:
                raise RuntimeError("synthetic estimator failure")
            return torch.tensor([1.0 + layer, 0.25])

        result = VectorFactory(max_candidates=8).build(
            ["good", "bad"], [1, 2], builder,
            expected_dimensions={1: 2, 2: 2},
        )
        self.assertEqual(result.summary()["built_count"], 3)
        self.assertEqual(result.summary()["failed_count"], 1)
        self.assertNotIn(2, result.vector_bank.get("bad", {}))
        self.assertEqual(result.failures[0]["candidate_id"], "bad::layer_2")

    def test_factory_rejects_unbounded_cartesian_product(self):
        with self.assertRaisesRegex(ValueError, "exceeding factory limit"):
            VectorFactory(max_candidates=2).build(
                ["a", "b"], [1, 2],
                lambda method, layer: torch.tensor([1.0, 0.0]),
            )


class VectorAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            (torch.tensor([2.0 + i * 0.1, 0.0]), torch.tensor([0.0, 0.0]))
            for i in range(6)
        ]

    def test_bootstrap_loo_and_projection_metrics(self):
        vector = torch.tensor([1.0, 0.0])
        report = analyze_vector(vector, self.pairs, seed=3, bootstrap_samples=24)
        self.assertTrue(report["eligible"])
        self.assertGreater(report["projection_gap"], 0)
        self.assertGreater(report["standardized_projection_gap"], 0)
        self.assertGreater(report["bootstrap_cosine_p10"], 0.99)
        self.assertGreater(report["leave_one_out_cosine_p10"], 0.99)
        self.assertEqual(report["analysis_source"], "fit_only")

    def test_redundancy_is_compared_only_within_layer(self):
        bank = {
            "mean": {4: torch.tensor([1.0, 0.0]), 8: torch.tensor([1.0, 0.0])},
            "robust": {4: torch.tensor([0.9, 0.1]), 8: torch.tensor([0.0, 1.0])},
        }
        report = analyze_vector_redundancy(bank)
        self.assertIn("mean::robust", report["4"])
        self.assertIn("mean::robust", report["8"])
        self.assertEqual(len(report["4"]), 1)
        self.assertEqual(len(report["8"]), 1)


class CandidateManagerTests(unittest.TestCase):
    def diagnostic(self, gap=1.0, quality=0.9):
        return {
            "finite": True,
            "norm": 1.0,
            "projection_gap": gap,
            "standardized_projection_gap": 2.0,
            "bootstrap_cosine_p10": quality,
            "leave_one_out_cosine_p10": quality,
            "max_robust_residual_z": 1.0,
            "eligible": gap > 0,
            "structural_validation": {"passed": True, "finite": True, "norm": 1.0},
        }

    def test_selection_preserves_layer_coverage_and_diversity(self):
        bank = {
            "mean": {
                4: torch.tensor([1.0, 0.0]),
                8: torch.tensor([0.0, 1.0]),
            },
            "robust": {
                4: torch.tensor([0.999, 0.01]),
                8: torch.tensor([0.8, 0.6]),
            },
            "lda": {4: torch.tensor([0.0, 1.0])},
        }
        diagnostics = {
            method: {str(layer): self.diagnostic() for layer in layers}
            for method, layers in bank.items()
        }
        result = CandidateManager(
            top_k=3, reserve_k=2, redundancy_threshold=0.98
        ).select(bank, diagnostics)
        selected = result["selected"]
        self.assertGreaterEqual(len({item["layer"] for item in selected}), 2)
        self.assertLessEqual(len(selected), 3)
        self.assertTrue(any(
            item["status"] == "reserve" for item in result["all_candidates"]
        ))
        self.assertEqual(result["selection_source"], "fit_only")
        self.assertFalse(result["selection_policy"]["selection_labels_or_final_validation_used"])

    def test_invalid_vector_never_reaches_selected_pool(self):
        bank = {"bad": {4: torch.tensor([float("nan"), 0.0])}}
        diagnostics = {"bad": {"4": {
            "finite": False, "norm": 0.0, "projection_gap": 0.0,
            "eligible": False,
            "structural_validation": {"passed": False, "reason": "non_finite"},
        }}}
        result = CandidateManager(top_k=2).select(bank, diagnostics)
        self.assertEqual(result["selected"], [])
        self.assertEqual(result["rejected_count"], 1)


class MultiRoundValidatorTests(unittest.TestCase):
    def test_crossfit_consistency_and_mixed_results_are_distinguished(self):
        folds = [
            {
                "fold": 0, "baseline_mra": 0.4,
                "candidates": [
                    {"method": "mean", "layer": 4, "strength": 0.1,
                     "mra": 0.42, "exact_match": 0.5,
                     "delta_mra": 0.02, "delta_exact_match": 0.03,
                     "quality_score": 0.9},
                    {"method": "robust", "layer": 8, "strength": 0.1,
                     "mra": 0.43, "exact_match": 0.5,
                     "delta_mra": 0.03, "delta_exact_match": 0.03,
                     "quality_score": 0.8},
                ],
            },
            {
                "fold": 1, "baseline_mra": 0.41,
                "candidates": [
                    {"method": "mean", "layer": 4, "strength": 0.1,
                     "mra": 0.43, "exact_match": 0.52,
                     "delta_mra": 0.02, "delta_exact_match": 0.02,
                     "quality_score": 0.9},
                    {"method": "robust", "layer": 8, "strength": 0.1,
                     "mra": 0.40, "exact_match": 0.48,
                     "delta_mra": -0.01, "delta_exact_match": -0.01,
                     "quality_score": 0.8},
                ],
            },
        ]
        result = MultiRoundValidator().summarize(folds)
        by_method = {item["method"]: item for item in result["candidates"]}
        self.assertEqual(by_method["mean"]["status"], "crossfit_consistent")
        self.assertEqual(by_method["mean"]["positive_folds"], 2)
        self.assertEqual(by_method["robust"]["status"], "promising_needs_revalidation")
        self.assertFalse(result["uses_final_validation"])
        self.assertEqual(result["fold_count"], 2)


if __name__ == "__main__":
    unittest.main()
