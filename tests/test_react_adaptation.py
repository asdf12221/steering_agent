"""Unit tests for the ReAct few-shot protocol and planner."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_react_adaptation import (
    AgentState,
    ReActPlanner,
    make_protocol_split,
    normalize_rows,
)


def rows_with_groups():
    return [
        {
            "id": f"q{i:03d}",
            "question": f"How many objects are visible in clip {i}?",
            "answer": str(i % 6),
            "video": f"videos/{i}.mp4",
            "scene": f"scene_{i // 2:03d}",
            "question_type": "object_counting",
        }
        for i in range(200)
    ]


class ProtocolTests(unittest.TestCase):
    def test_seeded_split_has_exact_disjoint_50_50_100_roles(self):
        rows = normalize_rows(rows_with_groups())
        first, meta_a = make_protocol_split(rows, seed=17)
        second, meta_b = make_protocol_split(rows, seed=17)
        self.assertEqual(meta_a["ids"], meta_b["ids"])
        self.assertEqual(
            {key: len(value) for key, value in first.items()},
            {"fit": 50, "selection": 50, "validation": 100},
        )
        ids = [row["id"] for values in first.values() for row in values]
        self.assertEqual(len(ids), 200)
        self.assertEqual(len(set(ids)), 200)

    def test_group_split_never_splits_a_scene(self):
        rows = normalize_rows(rows_with_groups())
        parts, metadata = make_protocol_split(rows, seed=9, group_column="scene")
        self.assertEqual(metadata["group_overlap_counts"], {
            "fit_selection": 0,
            "fit_validation": 0,
            "selection_validation": 0,
        })
        group_sets = {
            role: {row["scene"] for row in values}
            for role, values in parts.items()
        }
        self.assertFalse(group_sets["fit"] & group_sets["selection"])
        self.assertFalse(group_sets["fit"] & group_sets["validation"])
        self.assertFalse(group_sets["selection"] & group_sets["validation"])

    def test_explicit_manifest_assigns_exact_roles(self):
        rows = normalize_rows(rows_with_groups())
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "split.json"
            manifest = {
                "fit_ids": [f"q{i:03d}" for i in range(50)],
                "selection_ids": [f"q{i:03d}" for i in range(50, 100)],
                "validation_ids": [f"q{i:03d}" for i in range(100, 200)],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            parts, metadata = make_protocol_split(
                rows, split_manifest=manifest_path
            )
        self.assertEqual(metadata["split_source"], "explicit_split_manifest")
        self.assertEqual([row["id"] for row in parts["fit"]], manifest["fit_ids"])
        self.assertEqual([row["id"] for row in parts["selection"]], manifest["selection_ids"])
        self.assertEqual([row["id"] for row in parts["validation"]], manifest["validation_ids"])

    def test_non_numeric_answers_are_rejected(self):
        bad = rows_with_groups()
        bad[0]["answer"] = "several"
        with self.assertRaisesRegex(ValueError, "numeric"):
            normalize_rows(bad)


class PlannerTests(unittest.TestCase):
    def test_planner_follows_all_adaptation_stages_in_order(self):
        planner = ReActPlanner()
        state = AgentState()
        expected = [
            "ANALYZE_TASK",
            "CONSTRUCT_VECTORS",
            "SELECT_PARAMETERS",
            "FINAL_VALIDATION",
            "EXPORT_ADAPTED_MODEL",
            "STOP",
        ]
        actual = []
        for action in expected:
            selected, _thought = planner.decide(state)
            actual.append(selected)
            if selected == "ANALYZE_TASK":
                state.task_profile = {}
            elif selected == "CONSTRUCT_VECTORS":
                state.vector_observation = {}
            elif selected == "SELECT_PARAMETERS":
                state.selection_observation = {}
            elif selected == "FINAL_VALIDATION":
                state.validation_observation = {}
            elif selected == "EXPORT_ADAPTED_MODEL":
                state.export_observation = {}
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
