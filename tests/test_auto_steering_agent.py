import json

import pytest
import torch

from auto_steering_agent import AutoSteeringAgent, StrategyPlanner, StrategyRegistry, load_deployable_policy
from steering_toolbox.task_adapter import DatasetSchema, TaskProfile


class ToyTaskAdapter:
    def __init__(self, *, improves: bool):
        self.profile = TaskProfile(
            task_name="toy-counting",
            model_id="toy-model",
            modality="LLM",
            metric_name="toy_accuracy",
            schema=DatasetSchema(input_field="question", target_field="answer"),
        )
        self.model_revision = None
        self.candidate_layers = (0, 1)
        self.improves = improves
        self.output_dir = None
        self.final_test_ids = set()

    def target_by_layer(self, layers):
        return {int(layer): f"layers.{int(layer)}" for layer in layers}

    def predict(self, row, policy=None):
        if self.output_dir is not None and str(row["id"]) in self.final_test_ids:
            assert (self.output_dir / "independent_validation_metrics.json").is_file()
            assert (self.output_dir / "deployment.json").is_file()
        if policy is None or not policy.enabled or not self.improves:
            return 0.5
        if policy.method == "caa" and policy.layer == 1:
            return 0.9
        return 0.55

    def score(self, prediction, row):
        return float(prediction)

    def contrastive_answers(self, row, baseline_prediction, seed):
        return "correct", "foil"

    def collect_pair_states(self, row, positive_completion, negative_completion, target_by_layer):
        return {
            layer: (
                torch.tensor([1.0, 0.0]),
                torch.tensor([0.0, 0.0]),
            )
            for layer in target_by_layer
        }


def make_rows(count=210):
    return [
        {
            "id": f"row-{index:03d}",
            "question": f"question {index}",
            "answer": str(index % 3),
        }
        for index in range(count)
    ]


def make_agent(**kwargs):
    return AutoSteeringAgent(
        seed=17,
        layers=(0, 1),
        strengths=(0.1,),
        strategies="auto",
        experiment_budget=4,
        n_bootstrap=300,
        direction_repeats=3,
        **kwargs,
    )


def test_auto_agent_uses_exact_50_50_100_remainder_and_selects_policy(tmp_path):
    adapter = ToyTaskAdapter(improves=True)
    output = tmp_path / "auto-run"
    result = make_agent().optimize(make_rows(), adapter, output)

    ids = json.loads((output / "split_ids.json").read_text())
    assert len(ids["direction_fit"]) == 50
    assert len(ids["parameter_selection"]) == 50
    assert len(ids["independent_validation"]) == 100
    assert len(ids["final_test"]) == 10
    all_ids = [value for split in ids.values() for value in split]
    assert len(all_ids) == len(set(all_ids)) == 210

    assert result.policy.enabled
    assert result.policy.method == "caa"
    assert result.policy.layer == 1
    assert result.deployable
    assert result.independent_validation["accepted_for_deployment"]
    assert (output / "final_test_metrics.json").is_file()
    assert (output / "run_summary.json").is_file()

    loaded = load_deployable_policy(output)
    assert loaded.enabled
    assert loaded.method == result.policy.method
    assert loaded.layer == result.policy.layer


def test_auto_agent_falls_back_when_no_candidate_improves(tmp_path):
    adapter = ToyTaskAdapter(improves=False)
    output = tmp_path / "fallback-run"
    result = make_agent().optimize(make_rows(), adapter, output)

    assert not result.policy.enabled
    assert not result.deployable
    assert not result.independent_validation["accepted_for_deployment"]
    with pytest.raises(RuntimeError, match="not deployable"):
        load_deployable_policy(output)


def test_final_test_is_not_touched_until_validation_is_saved(tmp_path):
    adapter = ToyTaskAdapter(improves=True)
    output = tmp_path / "ordered-run"
    result = make_agent().optimize(make_rows(), adapter, output)
    ids = json.loads((output / "split_ids.json").read_text())
    adapter.output_dir = output
    adapter.final_test_ids = set(ids["final_test"])

    # A second fresh run checks the ordering hook in the adapter itself.
    second_output = tmp_path / "ordered-run-2"
    adapter.output_dir = second_output
    make_agent().optimize(make_rows(), adapter, second_output)
    assert result.deployable


def test_exactly_200_rows_fails_closed_because_final_test_would_be_empty(tmp_path):
    adapter = ToyTaskAdapter(improves=True)
    with pytest.raises(ValueError, match="Need more than 200"):
        make_agent().optimize(make_rows(200), adapter, tmp_path / "too-small")


def test_strategy_planner_enforces_experiment_budget():
    adapter = ToyTaskAdapter(improves=True)
    agent = AutoSteeringAgent(
        layers=(0, 1, 2, 3),
        strengths=(0.05, 0.1, 0.2, 0.4),
        strategies="auto",
        experiment_budget=8,
    )
    from auto_steering_agent.planner import StrategyPlanner
    with pytest.raises(ValueError, match="exceeds experiment_budget"):
        StrategyPlanner().plan(
            adapter.profile, (0, 1, 2, 3), (0.05, 0.1, 0.2, 0.4),
            requested="auto", experiment_budget=8,
        )


def test_sae_is_not_in_v1_catalog_or_agent_strategy_plan():
    adapter = ToyTaskAdapter(improves=True)
    registry = StrategyRegistry()
    assert [item.method_id for item in registry.available("LLM")] == ["caa", "ridge-probe"]
    with pytest.raises(KeyError, match="not enabled"):
        registry.get("sae-feature")

    plan = StrategyPlanner(registry).plan(
        adapter.profile, (0,), (0.1,), requested="auto", experiment_budget=2,
    )
    assert plan.methods == ["caa", "ridge-probe"]
    assert "sae-feature" not in plan.skipped_methods
