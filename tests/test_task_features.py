"""Tests for dynamic, task-conditioned feature hypotheses."""
import unittest

from agent.task_features import (
    feature_vector_key,
    infer_default_task_features,
    normalize_task_features,
)


class TaskFeatureTests(unittest.TestCase):
    def test_video_counting_profile_generates_fresh_feature_hypotheses(self):
        features = infer_default_task_features({
            "task_type_counts": {"object_counting": 50},
            "question_examples": ["How many unique objects appear in the video?"],
        })
        self.assertEqual(len(features), 3)
        self.assertTrue(all(item["source"] == "task_conditioned_planner_hypothesis" for item in features))
        self.assertTrue(all(item["vector_key"].startswith("task_feature__") for item in features))
        self.assertIn("temporal_instance_tracking", [item["name"] for item in features])

    def test_non_video_task_uses_task_appropriate_fallback_hypotheses(self):
        features = infer_default_task_features({
            "task_type_counts": {"reasoning": 20},
            "question_examples": ["Explain why the conclusion follows."],
        })
        names = [item["name"] for item in features]
        self.assertIn("evidence_grounding", names)
        self.assertIn("structured_decomposition", names)

    def test_feature_names_are_stable_and_normalized(self):
        self.assertEqual(feature_vector_key("Temporal Instance Tracking"), "task_feature__temporal_instance_tracking")

    def test_rejects_duplicate_names_and_unmatched_instruction_pairs(self):
        item = {
            "name": "reasoning",
            "rationale": "A useful task hypothesis.",
            "positive_instruction": "Reason in explicit steps.",
            "control_instruction": "Reason in explicit steps.",
        }
        valid_item = {
            "name": "verification",
            "rationale": "A second task hypothesis.",
            "positive_instruction": "Check the answer against the input.",
            "control_instruction": "Return the answer without a separate check.",
        }
        with self.assertRaisesRegex(ValueError, "distinct"):
            normalize_task_features([item, valid_item])
        with self.assertRaisesRegex(ValueError, "unique"):
            normalize_task_features([
                {**item, "control_instruction": "Answer directly."},
                {**item, "name": "Reasoning!", "control_instruction": "Answer directly."},
            ])

    def test_accepts_six_task_features(self):
        base = {
            "rationale": "A task-specific behavior.",
            "positive_instruction": "Use the behavior explicitly.",
            "control_instruction": "Do not use the behavior explicitly.",
        }
        features = normalize_task_features([
            {**base, "name": f"feature_{index}"} for index in range(6)
        ])
        self.assertEqual(len(features), 6)

    def test_rejects_fewer_than_two_task_features(self):
        item = {
            "name": "single_feature",
            "rationale": "A task-specific behavior.",
            "positive_instruction": "Use the behavior explicitly.",
            "control_instruction": "Do not use the behavior explicitly.",
        }
        with self.assertRaisesRegex(ValueError, "between 2 and 6"):
            normalize_task_features([item])

    def test_rejects_more_than_six_task_features(self):
        base = {
            "rationale": "A task-specific behavior.",
            "positive_instruction": "Use the behavior explicitly.",
            "control_instruction": "Do not use the behavior explicitly.",
        }
        with self.assertRaisesRegex(ValueError, "between 2 and 6"):
            normalize_task_features([
                {**base, "name": f"feature_{index}"} for index in range(7)
            ])


if __name__ == "__main__":
    unittest.main()
