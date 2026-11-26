"""Unit tests for error-mode basis construction and data-driven task weights."""
import unittest

import torch

from strategies.error_modes import (
    build_error_profile,
    classify_error_mode,
    make_error_record,
    validate_error_records,
)
from strategies.vector_basis import build_error_basis
from strategies.basis_diagnostics import diagnose_basis, diagnose_cross_fold_stability
from strategies.task_weighting import (
    build_oof_margin_matrix,
    learn_simplex_weights,
    make_oof_folds,
)
from strategies.pair_construction import build_error_mode_foils


class ErrorModeTests(unittest.TestCase):
    def test_numeric_error_modes_are_explicit_and_auditable(self):
        self.assertEqual(classify_error_mode("4", 5), "under_prediction")
        self.assertEqual(classify_error_mode("6", 5), "over_prediction")
        self.assertEqual(classify_error_mode("5", 5), "correct")
        self.assertEqual(classify_error_mode("cannot determine", 5), "format_failure")

        records = [
            make_error_record("a", "4", 5).to_dict(),
            make_error_record("b", "6", 5).to_dict(),
            make_error_record("c", "5", 5).to_dict(),
            make_error_record("d", "unknown", 5).to_dict(),
        ]
        self.assertTrue(validate_error_records(["a", "b", "c", "d"], records)["passed"])
        profile = build_error_profile(records)
        self.assertEqual(profile["counts"]["under_prediction"], 1)
        self.assertEqual(profile["counts"]["over_prediction"], 1)
        self.assertEqual(profile["counts"]["format_failure"], 1)
        self.assertEqual(profile["counts"]["correct"], 1)

    def test_error_mode_foils_preserve_raw_format_failure_and_numeric_baseline(self):
        format_foils = build_error_mode_foils(
            5, "I cannot determine the count", "format_failure", seed=4
        )
        self.assertEqual(format_foils, ["I cannot determine the count"])

        under_foils = build_error_mode_foils(
            5, "4", "under_prediction", seed=4, max_negatives=2
        )
        self.assertEqual(under_foils[0], "4")
        self.assertLess(len(under_foils), 3)

        correct_foils = build_error_mode_foils(
            5, "5", "correct", seed=4, max_negatives=1
        )
        self.assertEqual(len(correct_foils), 1)
        self.assertNotEqual(correct_foils[0], "5")

    def test_error_record_validation_rejects_duplicate_ids(self):
        records = [
            make_error_record("a", "4", 5).to_dict(),
            make_error_record("a", "6", 5).to_dict(),
        ]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_error_records(["a", "b"], records)


class BasisTests(unittest.TestCase):
    def _fixture(self):
        records = []
        activations = {}
        for index in range(8):
            mode = "under_prediction" if index < 4 else "over_prediction"
            records.append({
                "example_id": f"q{index}",
                "error_mode": mode,
            })
            positive = torch.tensor([2.0, 0.0])
            # Multiple foils are averaged within an example, not counted as
            # multiple independent training rows.
            negatives = [
                torch.tensor([0.0, 0.0]),
                torch.tensor([0.2, 0.0]),
                torch.tensor([0.4, 0.0]),
            ]
            if mode == "over_prediction":
                positive = torch.tensor([0.0, 2.0])
                negatives = [
                    torch.tensor([0.0, 0.0]),
                    torch.tensor([0.0, 0.2]),
                ]
            activations[f"q{index}"] = {
                "states": {3: {"positive": positive, "negatives": negatives}}
            }
        return records, activations

    def test_builds_error_atoms_and_global_control(self):
        records, activations = self._fixture()
        bank, metadata = build_error_basis(
            records, activations, [3],
            estimator="mean_contrastive",
            min_examples=3,
        )
        self.assertEqual(set(bank), {"under_prediction", "over_prediction", "global_error"})
        self.assertEqual(bank["under_prediction"][3].shape, (2,))
        self.assertEqual(metadata["support"]["global_error"], 8)

    def test_insufficient_error_mode_is_not_silently_fitted(self):
        records, activations = self._fixture()
        for record in records:
            if record["error_mode"] == "over_prediction":
                record["error_mode"] = "format_failure"
        bank, metadata = build_error_basis(
            records, activations, [3],
            estimator="mean_contrastive",
            min_examples=5,
        )
        self.assertNotIn("under_prediction", bank)
        self.assertNotIn("format_failure", bank)
        self.assertIn("global_error", bank)
        self.assertEqual(metadata["insufficient_support"]["under_prediction"], 4)

    def test_cross_fold_basis_stability_detects_direction_flips(self):
        full = {"under_prediction": torch.tensor([1.0, 0.0])}
        stable = diagnose_cross_fold_stability(full, {
            0: {"under_prediction": torch.tensor([1.0, 0.0])},
            1: {"under_prediction": torch.tensor([0.99, 0.01])},
        })
        self.assertTrue(stable["passed"])
        unstable = diagnose_cross_fold_stability(full, {
            0: {"under_prediction": torch.tensor([1.0, 0.0])},
            1: {"under_prediction": torch.tensor([-1.0, 0.0])},
        })
        self.assertFalse(unstable["passed"])
        self.assertFalse(unstable["atoms"]["under_prediction"]["stable"])

    def test_basis_diagnostics_are_layer_local_and_report_redundancy(self):
        bank = {
            "under_prediction": {3: torch.tensor([1.0, 0.0])},
            "global_error": {3: torch.tensor([0.99, 0.01])},
            "over_prediction": {4: torch.tensor([0.0, 1.0])},
        }
        report = diagnose_basis(bank, support={"under_prediction": 4, "global_error": 8})
        self.assertTrue(report["passed"])
        self.assertEqual(report["layers"]["3"]["atom_count"], 2)
        self.assertEqual(len(report["layers"]["4"]["modes"]), 1)
        self.assertEqual(len(report["layers"]["3"]["redundant_pairs"]), 1)


class TaskWeightingTests(unittest.TestCase):
    def test_grouped_oof_folds_never_split_a_group(self):
        groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]
        folds = make_oof_folds(10, n_splits=5, seed=11, groups=groups)
        for group in set(groups):
            assigned = {folds[i] for i, value in enumerate(groups) if value == group}
            self.assertEqual(len(assigned), 1)

    def test_oof_matrix_and_simplex_learner_prefer_predictive_atom(self):
        baseline = [0.0] * 10
        atom_margins = {
            "useful_atom": [0.5, 0.6, 0.4, 0.7, 0.5, 0.4, 0.6, 0.5, 0.7, 0.6],
            "harmful_atom": [-0.2, -0.1, -0.3, -0.2, -0.1, -0.2, -0.1, -0.3, -0.2, -0.1],
        }
        fold_ids = [i % 5 for i in range(10)]
        matrix = build_oof_margin_matrix(
            [f"q{i}" for i in range(10)],
            fold_ids,
            baseline,
            atom_margins,
        )
        result = learn_simplex_weights(
            matrix["margin_improvements"],
            correct_mask=[i < 3 for i in range(10)],
            fold_ids=fold_ids,
            regularization=0.01,
        )
        self.assertAlmostEqual(sum(result["weights"]), 1.0, places=5)
        self.assertTrue(all(value >= 0.0 for value in result["weights"]))
        weights_by_name = dict(zip(matrix["atom_names"], result["weights"]))
        self.assertGreater(weights_by_name["useful_atom"], weights_by_name["harmful_atom"])
        self.assertEqual(len(result["fold_weights"]), 5)
        self.assertTrue(result["signal_available"])


if __name__ == "__main__":
    unittest.main()
