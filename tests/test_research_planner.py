"""Regression tests for the evidence-driven Research Planner."""
import tempfile
import unittest

from agent.research_memory import ExperimentMemory, canonical_hash
from agent.research_planner import (
    DEFAULT_CONFIG, ResearchPlanner, candidate_library, _selection_only_summary,
)


class ResearchPlannerTests(unittest.TestCase):
    def _complete_trial(self, memory, config, result):
        trial = memory.start_trial({
            "proposal_id": "test-proposal",
            "hypothesis": "controlled planner test",
            "config": config,
        })
        memory.finish_trial(trial["trial_id"], result)
        return trial

    def test_coverage_sweep_crosses_every_method_with_every_allowed_layer(self):
        options = candidate_library(
            layers=[16, 24],
            allowed_methods=["mean_contrastive", "pca_direction"],
        )
        pairs = {
            (item["config"]["vector_methods"][0], item["config"]["layers"][0])
            for item in options
            if item["proposal_source"] == "coverage_sweep"
        }
        self.assertEqual(pairs, {
            ("mean_contrastive", 16),
            ("mean_contrastive", 24),
            ("pca_direction", 16),
            ("pca_direction", 24),
        })

    def test_positive_selection_result_triggers_local_strength_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            config = {
                **DEFAULT_CONFIG,
                "vector_methods": ["mean_contrastive"],
                "layers": [24],
            }
            self._complete_trial(memory, config, {
                "selection_mean_delta_mra": 0.02,
                "fold_results": [{
                    "fold": 0,
                    "delta_mra": 0.02,
                    "best_candidate": {
                        "method": "mean_contrastive",
                        "layer": 24,
                        "strength": 0.4,
                    },
                    "injection_passed_pairs": 1,
                }],
                # Deliberately huge; it must not affect the next proposal.
                "final_validation_metrics": {"mra": 0.99},
            })

            proposal = ResearchPlanner("deterministic").propose(
                memory, layers=[16, 24],
                task_profile={"task_id": "vsi", "answer_format": "numeric"},
            )
            self.assertIsNotNone(proposal)
            self.assertEqual(proposal["planning_context"]["stage"], "local_refinement")
            self.assertEqual(proposal["config"]["vector_methods"], ["mean_contrastive"])
            self.assertEqual(proposal["config"]["layers"], [24])
            self.assertIn(0.4, proposal["config"]["strengths"])
            self.assertEqual(proposal["variable_changed"], ["strengths"])
            self.assertEqual(proposal["planning_context"]["best_trial_id"], "trial-0001")
            self.assertNotIn("0.99", str(proposal["planning_context"]))
            self.assertFalse(proposal["planning_context"]["used_final_validation"])

    def test_refinement_advances_to_a_new_local_neighbour_after_each_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            config = {
                **DEFAULT_CONFIG,
                "vector_methods": ["mean_contrastive"],
                "layers": [24],
            }
            self._complete_trial(memory, config, {
                "selection_mean_delta_mra": 0.02,
                "fold_results": [{
                    "delta_mra": 0.02,
                    "best_candidate": {
                        "method": "mean_contrastive", "layer": 24, "strength": 0.4
                    },
                    "injection_passed_pairs": 1,
                }],
            })
            planner = ResearchPlanner("deterministic")
            first = planner.propose(memory, layers=[16, 24])
            first_trial = memory.start_trial(first)
            memory.finish_trial(first_trial["trial_id"], {
                "selection_mean_delta_mra": 0.0,
                "fold_results": [{
                    "delta_mra": 0.0,
                    "best_candidate": {
                        "method": "mean_contrastive", "layer": 24, "strength": 0.4
                    },
                    "injection_passed_pairs": 1,
                }],
            })
            second = planner.propose(memory, layers=[16, 24])
            self.assertEqual(second["planning_context"]["stage"], "local_refinement")
            self.assertNotEqual(
                canonical_hash(first["config"]), canonical_hash(second["config"])
            )
            self.assertEqual(second["config"]["vector_methods"], ["mean_contrastive"])
            self.assertEqual(second["config"]["layers"], [24])
            self.assertEqual(second["variable_changed"], ["strengths"])

    def test_nonpositive_selection_result_keeps_exploration_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            config = {
                **DEFAULT_CONFIG,
                "vector_methods": ["mean_contrastive"],
                "layers": [16],
            }
            self._complete_trial(memory, config, {
                "selection_mean_delta_mra": -0.01,
                "fold_results": [{"delta_mra": -0.01, "policy_enabled": False}],
            })
            proposal = ResearchPlanner("deterministic").propose(memory, layers=[16, 24])
            self.assertEqual(proposal["planning_context"]["stage"], "exploration")
            self.assertNotEqual(canonical_hash(config), canonical_hash(proposal["config"]))

    def test_llm_context_whitelists_selection_fields_only(self):
        summary = {
            "completed": 1,
            "recent_trials": [{
                "trial_id": "trial-0001",
                "status": "completed",
                "hypothesis": "test",
                "config": {"vector_methods": ["mean_contrastive"]},
                "result": {
                    "selection_mean_delta_mra": 0.02,
                    "final_validation_metrics": {"mra": 0.99},
                    "fold_results": [{
                        "delta_mra": 0.02,
                        "final_validation_mra": 0.98,
                        "best_candidate": {
                            "method": "mean_contrastive", "layer": 24, "strength": 0.4
                        },
                    }],
                },
            }],
        }
        safe = _selection_only_summary(summary)
        encoded = str(safe)
        self.assertIn("selection_mean_delta_mra", encoded)
        self.assertNotIn("final_validation_metrics", encoded)
        self.assertNotIn("final_validation_mra", encoded)
        self.assertNotIn("0.99", encoded)
        self.assertNotIn("0.98", encoded)


if __name__ == "__main__":
    unittest.main()
