"""Tests for vector construction, answer-token extraction, and injection preflight."""
import unittest

import torch

from strategies.activation_extraction import answer_token_span, pool_answer_hidden
from strategies.pair_construction import build_negative_answers
from strategies.vector_diagnostics import diagnose_vector
from strategies.vector_strategies import build_direction, strategy_catalog
from validation.hook_validator import run_hook_contract_checks, steer_hidden
from validation.injection_validator import (
    validate_injection_candidates, select_preflight_eligible_candidates,
)
from validation.vector_validator import validate_vector


class FakeTokenizer:
    all_special_ids = [99]

    def encode(self, text, add_special_tokens=False):
        return {"42": [20, 21], "4": [20], "5": [22]}.get(str(text), [23])


class ConstructionTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            (torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])),
            (torch.tensor([2.2, 0.1]), torch.tensor([0.1, 0.0])),
            (torch.tensor([1.8, -0.1]), torch.tensor([0.0, 0.1])),
            (torch.tensor([2.1, 0.2]), torch.tensor([0.1, -0.1])),
        ]
        self.positives = [pair[0] for pair in self.pairs]
        self.negatives = [pair[1] for pair in self.pairs]

    def test_all_registered_estimators_return_finite_vectors(self):
        names = [item["name"] for item in strategy_catalog()]
        self.assertTrue({
            "actadd_single_pair", "mean_contrastive", "mass_mean_shift",
            "normalized_contrastive", "robust_mean_contrastive",
            "probe_direction", "regularized_lda", "pca_direction",
        }.issubset(set(names)))
        prompt_states = [
            torch.tensor([2.0 + 0.1 * i, 0.1]) for i in range(5)
        ] + [
            torch.tensor([-2.0 - 0.1 * i, -0.1]) for i in range(5)
        ]
        correctness_labels = [1] * 5 + [0] * 5
        for name in names:
            with self.subTest(method=name):
                vector = build_direction(
                    name,
                    self.pairs,
                    positive_activations=self.positives,
                    negative_activations=self.negatives,
                    prompt_states=prompt_states,
                    correctness_labels=correctness_labels,
                )
                self.assertEqual(tuple(vector.shape), (2,))
                self.assertTrue(torch.isfinite(vector).all())
                self.assertGreater(float(torch.linalg.vector_norm(vector)), 0.0)

    def test_probe_and_lda_point_toward_positive_class(self):
        for name in ("probe_direction", "regularized_lda"):
            vector = build_direction(
                name, self.pairs,
                positive_activations=self.positives,
                negative_activations=self.negatives,
            )
            gap = torch.stack(self.positives).mean(0) @ vector - torch.stack(self.negatives).mean(0) @ vector
            self.assertGreater(float(gap), 0.0)

    def test_diagnostics_and_structural_validation(self):
        vector = build_direction("robust_mean_contrastive", self.pairs)
        report = diagnose_vector(vector, self.pairs, seed=7, bootstrap_samples=8)
        self.assertTrue(report["finite"])
        self.assertGreater(report["projection_gap"], 0)
        self.assertTrue(validate_vector(vector, expected_dim=2)["passed"])
        self.assertFalse(validate_vector(torch.tensor([float("nan")]), 1)["passed"])

    def test_correctness_probe_separates_pre_answer_classes(self):
        from strategies.prompt_correctness import (
            fit_correctness_probe, leave_one_out_scores, binary_auc,
            quantile_threshold,
        )
        states = [torch.tensor([2.0 + 0.1 * i, 0.1]) for i in range(5)] + [
            torch.tensor([-2.0 - 0.1 * i, -0.1]) for i in range(5)
        ]
        labels = [1] * 5 + [0] * 5
        probe = fit_correctness_probe(states, labels)
        self.assertIsNotNone(probe)
        self.assertGreater(float(probe["direction"][0]), 0.0)
        scores = leave_one_out_scores(states, labels)
        self.assertIsNotNone(scores)
        self.assertGreater(binary_auc(labels, scores), 0.9)
        self.assertIsInstance(quantile_threshold(scores), float)

    def test_negative_builder_returns_distinct_plausible_foils(self):
        negatives = build_negative_answers(
            4, 6, strategy="multi_negative", seed=3, max_negatives=3
        )
        self.assertGreaterEqual(len(negatives), 2)
        self.assertLessEqual(len(negatives), 3)
        self.assertEqual(len(negatives), len(set(negatives)))
        self.assertNotIn("4", negatives)
        self.assertIn("6", negatives)

    def test_answer_span_excludes_trailing_chat_marker(self):
        span = answer_token_span(
            [10, 11, 20, 21, 99],
            [10, 11],
            "42",
            FakeTokenizer(),
        )
        self.assertEqual(span, (2, 4))
        hidden = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        self.assertTrue(torch.equal(
            pool_answer_hidden(hidden, span, "answer_last_token"),
            torch.tensor([6.0, 7.0]),
        ))
        self.assertTrue(torch.equal(
            pool_answer_hidden(hidden, span, "answer_mean_pool"),
            torch.tensor([5.0, 6.0]),
        ))

    def test_hook_contract_and_targeted_positions(self):
        report = run_hook_contract_checks()
        self.assertTrue(report["passed"])
        hidden = torch.zeros(1, 4, 2)
        updated = steer_hidden(hidden, torch.tensor([1.0, -1.0]), 0.5, start=1, end=3)
        self.assertTrue(torch.equal(updated[:, 0], hidden[:, 0]))
        self.assertTrue(torch.equal(updated[:, 3], hidden[:, 3]))
        self.assertTrue(torch.equal(updated[:, 1], torch.tensor([[0.5, -0.5]])))


class FakeRunner:
    def score_completion(self, row, completion, layer=None, direction=None, strength=0.0):
        base = 0.0 if completion == "1" else -0.2
        if direction is not None:
            base += (1.0 if completion == "1" else -1.0) * float(direction[0]) * strength
        return base


class InjectionPreflightTests(unittest.TestCase):
    def test_diagnostic_preflight_keeps_structural_vectors_for_selection(self):
        report = {
            "hook_contract": {"passed": True},
            "passed_candidates": [],
        }
        diagnostics = {
            "prompt_correctness_probe": {
                "24": {
                    "eligible": True,
                    "structural_validation": {"passed": True},
                }
            },
            "invalid": {
                "16": {
                    "eligible": False,
                    "structural_validation": {"passed": False},
                }
            },
        }
        self.assertEqual(
            select_preflight_eligible_candidates(report, diagnostics, "strict"), []
        )
        self.assertEqual(
            select_preflight_eligible_candidates(report, diagnostics, "diagnostic"),
            [{"method": "prompt_correctness_probe", "layer": 24}],
        )

    def test_positive_margin_shift_passes_preflight(self):
        rows = [{"id": "a", "answer": "1"}, {"id": "b", "answer": "1"}]
        bank = {"robust_mean_contrastive": {3: torch.tensor([1.0, 0.0])}}
        diagnostics = {"robust_mean_contrastive": {"3": {"eligible": True}}}
        report = validate_injection_candidates(
            runner=FakeRunner(),
            rows=rows,
            vector_bank=bank,
            vector_diagnostics=diagnostics,
            negative_strategy="near_miss",
            seed=1,
            strength=0.2,
            sample_limit=2,
        )
        self.assertTrue(report["hook_contract"]["passed"])
        self.assertEqual(len(report["passed_candidates"]), 1)
        self.assertTrue(report["candidate_results"][0]["passed"])


if __name__ == "__main__":
    unittest.main()
