import math

import torch

from scripts.cas_v3_utils import (
    benefit_auc,
    fit_benefit_regressor,
    leave_one_out_benefit_predictions,
    predict_benefit,
    quantile_thresholds,
)


def test_benefit_regressor_learns_paired_gain_direction():
    torch.manual_seed(13)
    states = torch.randn(40, 12)
    benefits = 0.8 * states[:, 0] - 0.4 * states[:, 1]
    model = fit_benefit_regressor(states, benefits, ridge=0.1)
    assert model is not None
    predictions = [predict_benefit(state, model) for state in states]
    assert torch.corrcoef(torch.tensor([predictions, benefits.tolist()]))[0, 1] > 0.9


def test_leave_one_out_benefit_predictions_are_finite_and_aligned():
    torch.manual_seed(17)
    states = torch.randn(16, 8)
    benefits = 1.2 * states[:, 0] - 0.7 * states[:, 2]
    scores = leave_one_out_benefit_predictions(states, benefits, ridge=0.5)
    assert scores is not None
    assert len(scores) == len(benefits)
    assert all(math.isfinite(score) for score in scores)
    assert benefit_auc(benefits.tolist(), scores) > 0.8


def test_leave_one_out_prediction_does_not_use_its_own_outcome():
    torch.manual_seed(19)
    states = torch.randn(12, 6)
    benefits = 0.9 * states[:, 0] + 0.3 * states[:, 2]
    original = leave_one_out_benefit_predictions(states, benefits, ridge=0.7)
    changed = benefits.clone()
    changed[0] = 10000.0
    revised = leave_one_out_benefit_predictions(states, changed, ridge=0.7)
    assert original is not None and revised is not None
    assert math.isclose(original[0], revised[0], rel_tol=1e-6, abs_tol=1e-6)


def test_benefit_auc_requires_both_outcome_classes():
    assert benefit_auc([0.0, 0.1, 0.0, 0.2], [0.1, 0.9, 0.2, 0.8]) == 1.0
    assert benefit_auc([-0.1, 0.0, -0.2], [0.1, 0.2, 0.3]) is None


def test_quantile_thresholds_are_non_negative_and_deterministic():
    thresholds = quantile_thresholds([-0.4, 0.1, 0.3, 0.7], [0.5, 0.75])
    assert math.isclose(thresholds["0.5"], 0.2, abs_tol=1e-6)
    assert math.isclose(thresholds["0.75"], 0.4, abs_tol=1e-6)
    assert quantile_thresholds([-0.5, -0.2, -0.1], [0.5])["0.5"] == 0.0


def test_benefit_regressor_rejects_misaligned_data_and_small_samples():
    assert fit_benefit_regressor(torch.randn(2, 4), [0.1, 0.2]) is None
    try:
        fit_benefit_regressor(torch.randn(5, 4), [0.1, 0.2])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected misaligned inputs to raise ValueError")
