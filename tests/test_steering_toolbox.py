import torch
from torch import nn

from steering_toolbox.artifacts import SteeringArtifact

from steering_toolbox import (
    ActAddEstimator, AdditiveTransform, BenefitPredictorGate, CAAEstimator,
    CASTEstimator, HeadwiseAdditiveTransform, ITIHeadEstimator,
    NormPreservingRotationTransform, PairedStateMapEstimator,
    RidgeDirectionEstimator, RidgeProbeEstimator, SteeringPipeline, SteeringRule,
    TokenAdaptiveAdditiveTransform, FrozenPolicyBuilder, FrozenSteeringPolicy,
    collect_activations, frozen_steering_session, split_experiment_records,
    DatasetSchema, load_records, build_labeled_direction,
    paired_score_report, validate_frozen_policy, generate_with_frozen_policy,
)
from steering_toolbox.adapters import HuggingFaceHookAdapter
from steering_toolbox.catalog import list_methods
from steering_toolbox.gates import AlwaysOnGate, AndGate, ThresholdGate
from steering_toolbox.transforms import ProjectionRemovalTransform, apply_logit_bias
from steering_toolbox.types import SteeringContext


def test_caa_and_actadd_estimators():
    positive = torch.tensor([[[2.0, 3.0], [4.0, 5.0]],
                             [[3.0, 4.0], [5.0, 6.0]]])
    negative = torch.zeros_like(positive)
    direction = CAAEstimator(pooling="last").fit(positive, negative)
    assert torch.allclose(direction, torch.tensor([4.5, 5.5]))
    positional = ActAddEstimator().fit(positive[0], negative[0])
    assert positional.shape == (2, 2)
    assert torch.allclose(positional, positive[0])


def test_ridge_direction_is_finite():
    torch.manual_seed(4)
    states = torch.randn(20, 8)
    labels = (states[:, 0] > 0).float()
    direction = RidgeDirectionEstimator(ridge=0.5).fit(states, labels)
    assert direction.shape == (8,)
    assert torch.isfinite(direction).all()
    assert torch.linalg.vector_norm(direction).item() > 0.99


def test_benefit_gate_matches_cas_v3_linear_score():
    model = {
        "center": torch.zeros(3),
        "weight": torch.tensor([1.0, 0.0, 0.0]),
        "activation_scale": torch.tensor(1.0),
        "target_mean": torch.tensor(0.0),
    }
    gate = BenefitPredictorGate.from_cas_v3(model, threshold=0.2)
    hidden = torch.tensor([[[0.1, 0.0, 0.0]], [[0.5, 0.0, 0.0]]])
    assert gate(hidden).flatten().tolist() == [False, True]


def test_additive_transform_and_norm_match():
    hidden = torch.ones(1, 2, 3)
    vector = torch.tensor([1.0, 0.0, 0.0])
    plain = AdditiveTransform().apply(hidden, vector, 0.5)
    assert torch.allclose(plain[0, 0], torch.tensor([1.5, 1.0, 1.0]))
    matched = AdditiveTransform(norm_match=True).apply(hidden, vector, 0.1)
    expected = torch.full((1, 2), torch.linalg.vector_norm(hidden[0, 0]).item() * 0.1)
    assert torch.allclose(torch.linalg.vector_norm(matched - hidden, dim=-1), expected)


def test_projection_removal_and_logit_bias():
    hidden = torch.tensor([[[2.0, 3.0]]])
    removed = ProjectionRemovalTransform().apply(hidden, torch.tensor([1.0, 0.0]), 1.0)
    assert torch.allclose(removed, torch.tensor([[[0.0, 3.0]]]))
    logits = torch.zeros(1, 4)
    biased = apply_logit_bias(logits, [1, 3], 2.0)
    assert torch.equal(biased, torch.tensor([[0.0, 2.0, 0.0, 2.0]]))


def test_composable_gates():
    hidden = torch.tensor([[[0.8, 0.0]], [[0.1, 0.0]]])
    gate = AndGate([AlwaysOnGate(), ThresholdGate(torch.tensor([1.0, 0.0]), 0.5)])
    assert gate(hidden).flatten().tolist() == [True, False]


class _Block(nn.Module):
    def forward(self, hidden):
        return (hidden + 0.0,)


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block()])

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden)[0]
        return hidden


def test_hf_adapter_only_changes_last_position_and_cleans_hooks():
    model = _ToyModel()
    adapter = HuggingFaceHookAdapter(model)
    rule = SteeringRule(
        name="test-add", target="layers.0", vector=torch.tensor([1.0, 0.0]),
        strength=0.5, gate=AlwaysOnGate(), positions="last",
    )
    pipeline = SteeringPipeline([rule])
    sample = torch.zeros(1, 3, 2)
    with adapter.session(pipeline, request_id="unit-test"):
        result = model(sample)
    assert torch.equal(result[0, 0], torch.tensor([0.0, 0.0]))
    assert torch.equal(result[0, 1], torch.tensor([0.0, 0.0]))
    assert torch.equal(result[0, 2], torch.tensor([0.5, 0.0]))
    baseline = model(sample)
    assert torch.equal(baseline, sample)
    assert len(model._forward_pre_hooks) == 0
    assert len(model.layers[0]._forward_hooks) == 0


def test_request_gate_is_cached_across_prefill_and_decode():
    model = _ToyModel()
    adapter = HuggingFaceHookAdapter(model)
    benefit_model = {
        "center": torch.zeros(2),
        "weight": torch.tensor([1.0, 0.0]),
        "activation_scale": torch.tensor(1.0),
        "target_mean": torch.tensor(0.0),
    }
    rule = SteeringRule(
        name="benefit", target="layers.0", vector=torch.tensor([0.0, 1.0]),
        strength=1.0, gate=BenefitPredictorGate(benefit_model, threshold=0.2),
        positions="last", gate_scope="request",
    )
    with adapter.session(SteeringPipeline([rule])) as state:
        prefill = model(torch.tensor([[[0.0, 0.0], [0.5, 0.0]]]))
        decode = model(torch.tensor([[[0.0, 0.0]]]))
        assert state.forward_index == 2
    assert torch.equal(prefill[0, -1], torch.tensor([0.5, 1.0]))
    assert torch.equal(decode[0, -1], torch.tensor([0.0, 1.0]))


def test_adapter_capture_first_prefill_only():
    model = _ToyModel()
    adapter = HuggingFaceHookAdapter(model)
    with adapter.capture("layers.0", positions="last", only_first_forward=True) as captured:
        model(torch.ones(1, 2, 2))
        model(torch.ones(1, 1, 2))
    assert len(captured["layers.0"]) == 1
    assert torch.equal(captured["layers.0"][0], torch.ones(1, 2))
    assert len(model._forward_pre_hooks) == 0
    assert len(model.layers[0]._forward_hooks) == 0


def test_visual_token_selector_limits_intervention():
    model = _ToyModel()
    adapter = HuggingFaceHookAdapter(model)
    rule = SteeringRule(
        name="visual-only", target="layers.0", vector=torch.tensor([1.0, 0.0]),
        strength=1.0, positions="all", gate_scope="token",
        selector=lambda hidden, context: context.metadata["visual_mask"],
    )
    sample = torch.zeros(1, 3, 2)
    with adapter.session(SteeringPipeline([rule]), metadata={
        "visual_mask": torch.tensor([[False, True, False]])
    }):
        result = model(sample)
    assert torch.equal(result, torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]]))


def test_artifact_roundtrip_and_rule_provenance(tmp_path):
    artifact = SteeringArtifact(
        name="toy-caa", target="layers.0", vector=torch.tensor([1.0, 2.0]),
        model_id="toy-model", model_revision="abc123", estimator="CAAEstimator",
        capture_site="decoder.layers.0", metadata={"dataset": "toy"},
    )
    path = tmp_path / "toy-steering.pt"
    artifact.save(path)
    loaded = SteeringArtifact.load(path)
    assert loaded.model_id == "toy-model"
    assert torch.equal(loaded.vector, artifact.vector)
    rule = loaded.to_rule(strength=0.2)
    assert rule.metadata["model_revision"] == "abc123"
    assert rule.strength == 0.2




def test_cast_estimator_separates_condition_probe_from_behavior_direction():
    states = torch.tensor([[-2.0, 0.0], [-1.0, 0.0], [-0.5, 0.0],
                           [0.5, 0.0], [1.0, 0.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    behavior_positive = torch.tensor([[0.0, 2.0], [0.0, 3.0], [0.0, 4.0]])
    behavior_negative = torch.zeros_like(behavior_positive)
    artifact = CASTEstimator(ridge=0.1).fit(
        states, labels, behavior_positive, behavior_negative,
        validation_states=states, validation_labels=labels,
    )
    rule = artifact.to_rule(name="cast", target="layers.0")
    assert torch.allclose(artifact.behavior_direction, torch.tensor([0.0, 3.0]))
    assert rule.gate(torch.tensor([[[2.0, 0.0], [-2.0, 0.0]]])).flatten().tolist() == [True, False]
    assert rule.metadata["method"] == "CAST-style"


def test_iti_head_estimator_selects_heads_on_validation_and_builds_input_rule():
    torch.manual_seed(7)
    train_labels = torch.tensor([0.0] * 12 + [1.0] * 12)
    valid_labels = torch.tensor([0.0] * 6 + [1.0] * 6)
    train = torch.randn(24, 3, 4) * 0.05
    valid = torch.randn(12, 3, 4) * 0.05
    train[:, 2, 0] += (train_labels * 2 - 1) * 2
    valid[:, 2, 0] += (valid_labels * 2 - 1) * 2
    artifact = ITIHeadEstimator(ridge=0.1).fit(
        train, train_labels, valid, valid_labels, top_k=1
    )
    assert artifact.selected_heads == (2,)
    rule = artifact.to_rule(name="iti", target="attn.o_proj")
    assert rule.hook_type == "input"
    assert isinstance(rule.transform, HeadwiseAdditiveTransform)


def test_headwise_pre_projection_hook_changes_only_selected_head():
    class _Projection(nn.Module):
        def forward(self, hidden):
            return hidden

    class _Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = _Projection()

        def forward(self, hidden):
            return self.o_proj(hidden)

    class _AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _Attention()

        def forward(self, hidden):
            return self.attn(hidden)

    model = _AttentionModel()
    adapter = HuggingFaceHookAdapter(model)
    rule = SteeringRule(
        name="iti-head", target="attn.o_proj",
        vector=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        strength=0.5,
        transform=HeadwiseAdditiveTransform(num_heads=2, selected_heads=(1,)),
        positions="all", gate_scope="token", hook_type="input",
    )
    with adapter.session(SteeringPipeline([rule])):
        output = model(torch.zeros(1, 2, 4))
    assert torch.equal(output, torch.tensor([[[0.0, 0.0, 0.0, 0.5],
                                               [0.0, 0.0, 0.0, 0.5]]]))


def test_capture_can_read_attention_projection_inputs():
    class _Projection(nn.Module):
        def forward(self, hidden):
            return hidden

    class _Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = _Projection()

        def forward(self, hidden):
            return self.o_proj(hidden)

    class _AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _Attention()

        def forward(self, hidden):
            return self.attn(hidden)

    model = _AttentionModel()
    adapter = HuggingFaceHookAdapter(model)
    sample = torch.arange(8.0).reshape(1, 2, 4)
    with adapter.capture("attn.o_proj", source="input", positions="all") as captured:
        model(sample)
    assert torch.equal(captured["attn.o_proj"][0], sample)


def test_token_adaptive_transform_scales_each_token():
    hidden = torch.zeros(1, 3, 2)
    context = SteeringContext(metadata={"token_sensitivity": torch.tensor([[0.0, 0.5, 1.0]])})
    result = TokenAdaptiveAdditiveTransform().apply(
        hidden, torch.tensor([1.0, 0.0]), 1.0, context
    )
    assert torch.allclose(result[0, :, 0], torch.tensor([0.0, 0.5, 1.0]))


def test_norm_preserving_rotation_preserves_norm_and_reaches_target():
    hidden = torch.tensor([[[3.0, 4.0]]])
    target = torch.tensor([0.0, 1.0])
    result = NormPreservingRotationTransform().apply(hidden, target, 1.0)
    assert torch.allclose(torch.linalg.vector_norm(result, dim=-1),
                          torch.linalg.vector_norm(hidden, dim=-1))
    assert torch.allclose(result, torch.tensor([[[0.0, 5.0]]]), atol=1e-5)


def test_paired_state_map_estimator_returns_low_rank_transform():
    torch.manual_seed(11)
    source = torch.randn(32, 6)
    target = source.clone()
    target[:, 0] += 0.25 * source[:, 1]
    transform = PairedStateMapEstimator(ridge=0.01).fit(source, target, rank=2)
    result = transform.apply(source, None, 1.0)
    assert result.shape == source.shape
    assert transform.left_factor.shape[1] <= 2
    assert transform.explained_energy > 0.9


def test_catalog_contains_native_llm_and_vlm_methods():
    methods = list_methods()
    assert len(methods) >= 15
    assert any(item["implementation_status"] == "native" and "LLM" in item["modalities"] for item in methods)
    assert any("VLM" in item["modalities"] for item in methods)
    assert all(item["id"] != "sae-feature" for item in methods)


def test_experiment_split_is_50_fit_50_selection_100_validation_and_remaining_test():
    records = [
        {"id": f"q{i}", "question": f"question {i}", "answer": str(i % 7), "scene": f"s{i}"}
        for i in range(260)
    ]
    first = split_experiment_records(
        records, direction_fit_size=50, parameter_selection_size=50,
        independent_validation_size=100, seed=13, group_field="scene",
    )
    second = split_experiment_records(
        records, direction_fit_size=50, parameter_selection_size=50,
        independent_validation_size=100, seed=13, group_field="scene",
    )
    assert (
        len(first.fit), len(first.parameter_selection),
        len(first.independent_validation), len(first.test),
    ) == (50, 50, 100, 60)
    assert first.manifest == second.manifest
    split_id_sets = [
        set(first.manifest[key]) for key in (
            "direction_fit_ids", "parameter_selection_ids",
            "independent_validation_ids", "final_test_ids",
        )
    ]
    for i, left in enumerate(split_id_sets):
        for right in split_id_sets[i + 1:]:
            assert not left & right
    assert set.union(*split_id_sets) == {row["id"] for row in records}
    assert all(value == 0 for value in first.manifest["group_overlap"].values())


def test_experiment_split_requires_a_nonempty_remaining_final_test():
    records = [
        {"id": f"q{i}", "question": f"question {i}", "answer": str(i % 7)}
        for i in range(200)
    ]
    try:
        split_experiment_records(records)
    except ValueError as exc:
        assert "final test split" in str(exc)
    else:
        raise AssertionError("A non-empty final test split must be required.")


def test_caa_direction_resampling_stability_is_reported():
    torch.manual_seed(31)
    positive = torch.randn(40, 8) + torch.tensor([2.0, 0, 0, 0, 0, 0, 0, 0])
    negative = torch.randn(40, 8)
    from steering_toolbox.construction import fit_caa_replicates, summarize_direction_stability
    directions = fit_caa_replicates(
        positive, negative, repeats=5, sample_fraction=0.8, seed=7
    )
    report = summarize_direction_stability(directions)
    assert report["n_replicates"] == 5
    assert report["mean_pairwise_cosine"] > 0.7


def test_validation_grid_search_chooses_only_from_validation_scores():
    from steering_toolbox.construction import grid_search_frozen_policy
    records = [{"id": f"s{i}"} for i in range(50)]
    directions = {8: torch.tensor([1.0, 0.0]), 16: torch.tensor([0.0, 1.0])}
    targets = {8: "layers.0", 16: "layers.1"}
    def evaluate(candidate, rows):
        gain = 0.2 if candidate.layer == 8 else 0.1
        return [gain for _ in rows]
    result = grid_search_frozen_policy(
        directions, targets, [0.1], records, [0.0] * 50, evaluate,
        n_bootstrap=100, seed=4,
    )
    assert result.enabled
    assert result.best_candidate.layer == 8
    assert result.best_candidate.target == "layers.0"
    assert result.candidate_results[0]["delta_ci"][0] > 0


def test_frozen_policy_builder_keeps_direction_fit_separate_from_selection():
    torch.manual_seed(37)
    fit_positive = torch.randn(50, 6) + torch.tensor([1.5, 0, 0, 0, 0, 0])
    fit_negative = torch.randn(50, 6)
    builder = FrozenPolicyBuilder(
        task_name="toy-task", model_id="toy-vlm", strengths=[0.1],
        metric_name="accuracy", n_bootstrap=100, seed=9,
        direction_repeats=3,
    )
    result = builder.build_caa(
        fit_pairs_by_layer={8: (fit_positive, fit_negative)},
        selection_records=[{"id": f"s{i}"} for i in range(50)],
        selection_baseline_scores=[0.0] * 50,
        target_by_layer={8: "layers.0"},
        evaluate_candidate=lambda candidate, rows: [0.5] * len(rows),
    )
    assert result.policy.enabled
    assert result.policy.metadata["direction_fit_pairs"] == 50
    assert result.policy.metadata["parameter_selection_examples"] == 50
    assert result.policy.metadata["direction_refit_after_selection"] is False
    assert result.policy.layer == 8
    assert result.policy.metadata["runtime_controller"] is False
    assert torch.allclose(
        result.policy.vector,
        (fit_positive - fit_negative).mean(dim=0),
        atol=1e-6,
    )


def test_frozen_policy_save_load_checksum_and_model_guard(tmp_path):
    policy = FrozenSteeringPolicy(
        task_name="counting", model_id="toy-model", model_revision="rev-a",
        method="caa", target="layers.0", layer=0, strength=0.15,
        vector=torch.tensor([1.0, 2.0]), enabled=True,
        selection_metrics={"mean_delta": 0.2},
    )
    path = tmp_path / "frozen"
    policy.save(path)
    loaded = FrozenSteeringPolicy.load(path)
    assert loaded.enabled
    assert torch.equal(loaded.vector, policy.vector)
    loaded.validate_model("toy-model", "rev-a")
    try:
        loaded.validate_model("other-model")
    except ValueError:
        pass
    else:
        raise AssertionError("Model mismatch should be rejected.")
    assert loaded.to_pipeline().rules[0].gate.__class__.__name__ == "AlwaysOnGate"


def test_frozen_runtime_applies_one_static_policy_and_disabled_policy_is_baseline():
    model = _ToyModel()
    adapter = HuggingFaceHookAdapter(model)
    policy = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", method="caa",
        target="layers.0", layer=0, strength=0.5,
        vector=torch.tensor([1.0, 0.0]), enabled=True,
    )
    sample = torch.zeros(1, 2, 2)
    with frozen_steering_session(adapter, policy, request_id="static-1"):
        steered = model(sample)
    assert torch.equal(steered, torch.tensor([[[0.0, 0.0], [0.5, 0.0]]]))
    disabled = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", method="caa",
        target="layers.0", layer=0, strength=0.5,
        vector=torch.tensor([1.0, 0.0]), enabled=False,
    )
    with frozen_steering_session(adapter, disabled):
        baseline = model(sample)
    assert torch.equal(baseline, sample)


def test_activation_collector_batches_and_restores_model_mode():
    model = _ToyModel()
    model.train()
    adapter = HuggingFaceHookAdapter(model)
    records = [
        {"hidden": torch.tensor([[1.0, 0.0], [2.0, 0.0]])},
        {"hidden": torch.tensor([[3.0, 0.0]])},
        {"hidden": torch.tensor([[4.0, 0.0], [5.0, 0.0]])},
    ]
    captured = collect_activations(
        model, adapter, records, "layers.0",
        batch_builder=lambda batch: {
            "hidden": torch.stack([row["hidden"] for row in batch])
        },
        batch_size=1, positions="last",
    )
    assert captured["layers.0"].shape == (3, 2)
    assert torch.equal(captured["layers.0"][:, 0], torch.tensor([2.0, 3.0, 5.0]))
    assert model.training


def test_heldout_validator_reports_without_mutating_policy():
    policy = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", method="caa",
        target="layers.0", layer=0, strength=0.1,
        vector=torch.tensor([1.0, 0.0]), enabled=True,
    )
    report = validate_frozen_policy(
        policy, [0.0] * 10, [0.2] * 10, n_bootstrap=100, seed=1
    )
    assert report["accepted_on_independent_validation"]
    assert report["accepted_on_heldout"]
    assert report["policy_mutated"] is False
    assert policy.enabled


def test_paired_score_report_rejects_unpaired_lengths():
    try:
        paired_score_report([0.0, 1.0], [1.0], n_bootstrap=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Unpaired scores must be rejected.")


def test_explicit_dataset_schema_loads_jsonl_and_preserves_media_fields(tmp_path):
    path = tmp_path / "task.jsonl"
    path.write_text(
        '{"uid":"a","query":"what is shown?","gold":"cat","scene_key":"scene-1","image":"a.jpg"}\n'
        '{"uid":"b","query":"where is it?","gold":"left","scene_key":"scene-2","image":"b.jpg"}\n',
        encoding="utf-8",
    )
    rows = load_records(
        path,
        schema=DatasetSchema(
            input_field="query", target_field="gold",
            id_field="uid", group_field="scene_key",
        ),
    )
    assert rows[0]["id"] == "a"
    assert rows[0]["input"] == "what is shown?"
    assert rows[0]["target"] == "cat"
    assert rows[0]["source_group"] == "scene-1"
    assert rows[0]["image"] == "a.jpg"


def test_labeled_direction_builder_supports_ridge_and_caa():
    torch.manual_seed(51)
    states = torch.randn(30, 5)
    labels = (states[:, 0] > 0).long()
    ridge = build_labeled_direction(states, labels, method="ridge", ridge=0.5)
    contrastive = build_labeled_direction(states, labels, method="caa", seed=3)
    assert ridge.shape == contrastive.shape == (5,)
    assert torch.isfinite(ridge).all() and torch.isfinite(contrastive).all()
    assert torch.dot(ridge, torch.tensor([1.0, 0, 0, 0, 0])) > 0



class _GenerationToyModel(_ToyModel):
    def generate(self, hidden, **kwargs):
        return self.forward(hidden)


def test_generate_with_frozen_policy_validates_and_applies_or_falls_back():
    model = _GenerationToyModel()
    adapter = HuggingFaceHookAdapter(model)
    sample = torch.zeros(1, 2, 2)
    enabled = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", method="caa",
        target="layers.0", layer=0, strength=0.5,
        vector=torch.tensor([1.0, 0.0]), enabled=True,
    )
    steered = generate_with_frozen_policy(
        model, adapter, enabled, model_id="toy-model", hidden=sample
    )
    assert torch.equal(steered, torch.tensor([[[0.0, 0.0], [0.5, 0.0]]]))

    disabled = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", method="caa",
        target="layers.0", layer=0, strength=0.5,
        vector=torch.tensor([1.0, 0.0]), enabled=False,
    )
    baseline = generate_with_frozen_policy(
        model, adapter, disabled, model_id="toy-model", hidden=sample
    )
    assert torch.equal(baseline, sample)
    assert len(model._forward_pre_hooks) == 0
    assert len(model.layers[0]._forward_hooks) == 0


def test_generate_with_frozen_policy_rejects_model_or_revision_mismatch():
    model = _GenerationToyModel()
    other_model = _GenerationToyModel()
    adapter = HuggingFaceHookAdapter(model)
    policy = FrozenSteeringPolicy(
        task_name="toy", model_id="toy-model", model_revision="rev-a",
        method="caa", target="layers.0", layer=0, strength=0.1,
        vector=torch.tensor([1.0, 0.0]), enabled=True,
    )
    try:
        generate_with_frozen_policy(
            model, adapter, policy, model_id="other-model", model_revision="rev-a",
            hidden=torch.zeros(1, 1, 2),
        )
    except ValueError as exc:
        assert "built for" in str(exc)
    else:
        raise AssertionError("A model ID mismatch must be rejected.")

    try:
        generate_with_frozen_policy(
            model, adapter, policy, model_id="toy-model",
            hidden=torch.zeros(1, 1, 2),
        )
    except ValueError as exc:
        assert "model revision" in str(exc)
    else:
        raise AssertionError("A pinned policy requires an explicit runtime revision.")

    try:
        generate_with_frozen_policy(
            other_model, adapter, policy, model_id="toy-model",
            model_revision="rev-a", hidden=torch.zeros(1, 1, 2),
        )
    except ValueError as exc:
        assert "adapter must wrap" in str(exc)
    else:
        raise AssertionError("An adapter bound to another model must be rejected.")
