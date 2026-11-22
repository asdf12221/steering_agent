"""Long-horizon research memory and planner tests (no model weights required)."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from agent.research_memory import ExperimentMemory, canonical_hash
from agent.research_planner import (
    ResearchPlanner, candidate_library, config_distance
)
from agent.task_context import build_task_profile
from scripts.run_iterative_adaptation import (
    build_trial_command, fold_manifest, selection_result
)


class ResearchMemoryTests(unittest.TestCase):
    def test_replay_idempotent_history_and_pending_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = ExperimentMemory(root)
            self.assertEqual(memory.summary()["total_attempts"], 0)
            config = candidate_library()[0]["config"]
            trial = memory.start_trial({"hypothesis": "test", "config": config})
            self.assertEqual(memory.pending()["trial_id"], trial["trial_id"])
            memory_reopened = ExperimentMemory(root)
            self.assertEqual(memory_reopened.start_trial({"hypothesis": "test", "config": config})["trial_id"], trial["trial_id"])
            memory_reopened.finish_trial(trial["trial_id"], {
                "selection_mean_delta_mra": 0.0001,
                "fold_results": [{"delta_mra": 0.0001}],
            })
            summary = ExperimentMemory(root).summary()
            self.assertEqual(summary["positive_selection_trials"], 1)
            self.assertEqual(summary["total_attempts"], 1)
            self.assertIsNone(ExperimentMemory(root).pending())
            self.assertEqual(summary["best_selection_trial"]["trial_id"], trial["trial_id"])
            with self.assertRaisesRegex(ValueError, "Repeated"):
                ExperimentMemory(root).start_trial({"hypothesis": "test again", "config": config})

    def test_research_continues_after_small_win_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            planner = ResearchPlanner("deterministic")
            first = planner.propose(memory)
            self.assertIsNotNone(first)
            trial = memory.start_trial(first)
            memory.finish_trial(trial["trial_id"], {
                "selection_mean_delta_mra": 0.00001,
                "fold_results": [{"delta_mra": 0.00001}],
            })
            next_proposal = planner.propose(memory)
            self.assertIsNotNone(next_proposal)
            self.assertNotEqual(canonical_hash(first["config"]), canonical_hash(next_proposal["config"]))
            self.assertIn("completed trials", next_proposal["reason"])
            next_trial = memory.start_trial(next_proposal)
            memory.fail_trial(next_trial["trial_id"], "preflight had no eligible candidate", "no_eligible_vectors")
            after_failure = planner.propose(memory)
            self.assertIsNotNone(after_failure)
            self.assertNotIn(canonical_hash(after_failure["config"]), {
                canonical_hash(first["config"]),
                canonical_hash(next_proposal["config"]),
            })
            self.assertEqual(memory.summary()["total_attempts"], 2)

    def test_batch_scan_memory_attributes_scores_per_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            config = {
                **candidate_library()[0]["config"],
                "vector_methods": ["mean_contrastive", "robust_mean_contrastive"],
            }
            trial = memory.start_trial({"hypothesis": "batch scan", "config": config})
            memory.finish_trial(trial["trial_id"], {
                "selection_mean_delta_mra": 0.2,
                "multi_round_validation": {
                    "candidates": [
                        {"method": "mean_contrastive", "mean_delta_mra": 0.01,
                         "fold_count": 2, "positive_folds": 2},
                        {"method": "robust_mean_contrastive", "mean_delta_mra": -0.03,
                         "fold_count": 2, "positive_folds": 0},
                    ]
                },
                "fold_results": [{"delta_mra": 0.2}, {"delta_mra": 0.2}],
            })
            evidence = memory.summary()["method_development_evidence"]
            self.assertAlmostEqual(
                evidence["mean_contrastive"]["mean_selection_delta_mra"], 0.01
            )
            self.assertAlmostEqual(
                evidence["robust_mean_contrastive"]["mean_selection_delta_mra"], -0.03
            )

    def test_config_distance_and_library_uniqueness(self):
        options = candidate_library(layers=[24, 16])
        hashes = [canonical_hash(x["config"]) for x in options]
        self.assertEqual(len(hashes), len(set(hashes)))
        self.assertGreaterEqual(len(options), 20)
        self.assertTrue(any(x["config"]["prompt_gate"] for x in options))
        self.assertGreater(config_distance(options[0]["config"], options[2]["config"]), 0)


class TaskIsolationTests(unittest.TestCase):
    def test_new_task_uses_its_own_fit_profile_and_zero_history(self):
        def make_profile(question_type):
            return build_task_profile(
                [{"id": str(i), "question_type": question_type,
                  "question": f"Question {i}", "answer": i}
                 for i in range(50)],
                task_id="auto", task_family="auto",
                model="Qwen/Qwen3-VL-4B-Instruct", tags=[],
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counting_memory = ExperimentMemory(root / "counting" / "memory")
            new_task_memory = ExperimentMemory(root / "distance" / "memory")
            planner = ResearchPlanner("deterministic")
            counting_profile = make_profile("counting")
            new_profile = make_profile("distance")
            first = planner.propose(
                counting_memory, layers=[8, 12], task_profile=counting_profile
            )
            trial = counting_memory.start_trial(first)
            counting_memory.finish_trial(trial["trial_id"], {
                "selection_mean_delta_mra": 0.31, "fold_results": []
            })
            new_first = planner.propose(
                new_task_memory, layers=[8, 12], task_profile=new_profile
            )
            self.assertEqual(new_task_memory.summary()["total_attempts"], 0)
            self.assertEqual(
                set(new_first["config"]["vector_methods"]),
                {item["name"] for item in __import__("strategies.vector_strategies", fromlist=["strategy_catalog"]).strategy_catalog()},
            )
            self.assertEqual(new_first["config"]["layers"], [8, 12])
            self.assertEqual(new_first["config"]["strengths"], [0.1])
            self.assertEqual(new_first["planning_context"]["research_stage"], "broad_vector_scan")
            self.assertEqual(new_first["planning_context"]["task_id"], "distance")
            self.assertNotIn("related_experience_ids", new_first["planning_context"])
            self.assertIsNone(new_first["config"]["target_vector_norm"])
            self.assertNotIn("VSI", new_first["reason"])

    def test_default_cli_has_no_history_or_experience_store(self):
        from unittest.mock import patch
        from scripts.run_iterative_adaptation import parse_args
        with patch("sys.argv", [
            "run_iterative_adaptation.py", "--data-jsonl", "input.jsonl",
            "--video-root", "video", "--model", "model",
            "--out", "result/new_task",
        ]):
            args = parse_args()
        self.assertFalse(hasattr(args, "history_context"))
        self.assertFalse(hasattr(args, "experience_store"))
        self.assertEqual(args.question_type, "all")
        self.assertEqual(args.task_id, "auto")
        self.assertIsNone(args.layers)

    def test_planner_refines_vector_candidates_after_broad_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = ExperimentMemory(tmp)
            planner = ResearchPlanner("deterministic")
            profile = build_task_profile(
                [{"question_type": "counting", "question": "How many?", "answer": 2}
                 for _ in range(50)],
                task_id="counting", task_family="counting",
                model="Qwen/Qwen3-VL-4B-Instruct",
            )
            scan = planner.propose(memory, layers=[8, 16, 24], task_profile=profile)
            self.assertEqual(scan["planning_context"]["research_stage"], "broad_vector_scan")
            self.assertEqual(len(scan["config"]["vector_methods"]), 9)
            self.assertEqual(scan["config"]["strengths"], [0.1])
            trial = memory.start_trial(scan)
            memory.finish_trial(trial["trial_id"], {
                "selection_mean_delta_mra": 0.01,
                "multi_round_validation": {
                    "candidates": [{
                        "method": "robust_mean_contrastive", "layer": 16,
                        "strength": 0.1, "mean_delta_mra": 0.015,
                        "positive_folds": 2, "quality_score": 0.92,
                        "status": "crossfit_consistent",
                    }]
                },
            })
            followup = planner.propose(
                memory, layers=[8, 16, 24], task_profile=profile
            )
            self.assertEqual(
                followup["planning_context"]["research_stage"],
                "candidate_strength_refinement",
            )
            self.assertEqual(
                followup["config"]["vector_methods"],
                ["robust_mean_contrastive"],
            )
            self.assertEqual(followup["config"]["layers"], [16])
            self.assertEqual(followup["config"]["strengths"], [0.05, 0.1, 0.2, 0.4])
            self.assertEqual(followup["config"]["candidate_top_k"], 1)

    def test_candidate_methods_scoped_to_current_task(self):
        profile = build_task_profile(
            [{"question_type": "distance", "question": "How far?", "answer": 2}
             for _ in range(50)],
            task_id="distance", task_family="distance",
            model="Qwen/Qwen3-VL-4B-Instruct",
        )
        proposals = candidate_library(
            layers=[3, 6], task_profile=profile,
            allowed_methods=["mean_contrastive", "mass_mean_shift"],
        )
        self.assertTrue(proposals)
        self.assertEqual(set(
            p["config"]["vector_methods"][0] for p in proposals
        ), {"mean_contrastive", "mass_mean_shift"})
        self.assertFalse(any(p["config"]["prompt_gate"] for p in proposals))


class RunnerSafetyTests(unittest.TestCase):
    def test_folds_swap_only_development_roles(self):
        base = {
            "fit_ids": [f"fit{i}" for i in range(50)],
            "selection_ids": [f"select{i}" for i in range(50)],
            "validation_ids": [f"never{i}" for i in range(100)],
        }
        folded = fold_manifest(base, 1)
        self.assertEqual(folded["fit_ids"], base["selection_ids"])
        self.assertEqual(folded["selection_ids"], base["fit_ids"])
        self.assertEqual(folded["validation_ids"], base["validation_ids"])

    def test_trial_command_is_allowlisted_selection_only(self):
        args = Namespace(
            data_jsonl=Path("/tmp/items.jsonl"), video_root=Path("/tmp/videos"),
            model="dummy", question_type="object_counting", seed=42,
            num_frames=8, max_new_tokens=8
        )
        config = next(
            item["config"] for item in candidate_library()
            if item["config"]["prompt_gate"]
        )
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "fold-0"
            select = build_trial_command(args, config, Path(root) / "split.json", output, "selection")
            self.assertIn("--selection-only", select)
            self.assertIn("--candidate-top-k", select)
            self.assertNotIn("--finalize-only", select)
            self.assertIn("--preflight-policy", select)
            self.assertIn("diagnostic", select)
            self.assertIn("--prompt-gate", select)
            self.assertIn("prompt_correctness_probe", select)
            finalize = build_trial_command(args, config, Path(root) / "split.json", output, "finalize")
            self.assertIn("--finalize-only", finalize)
            self.assertIn("--resume", finalize)
            self.assertNotIn("--selection-only", finalize)

    def test_policy_result_uses_selection_not_final_metrics(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "frozen_policy.json").write_text(json.dumps({
                "frozen": True, "selection_size": 50,
                "selection_baseline": {"mra": 0.36, "exact_match": 0.4},
                "best_candidate": {"mra": 0.364, "exact_match": 0.42,
                                   "method": "robust_mean_contrastive",
                                   "layer": 24, "strength": 0.1},
                "candidates": [{"mra": 0.364, "exact_match": 0.42,
                                "method": "robust_mean_contrastive",
                                "layer": 24, "strength": 0.1}],
                "enabled": True, "injection_validation_passed": 1,
            }), encoding="utf-8")
            result = selection_result(path, {}, 0)
            self.assertAlmostEqual(result["delta_mra"], 0.004)
            self.assertEqual(result["n"], 50)
            self.assertNotIn("final_validation", result)


if __name__ == "__main__":
    unittest.main()
