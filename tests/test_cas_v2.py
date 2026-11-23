import math
import torch
from scripts.cas_v2_utils import (
    binary_auc, fit_correctness_probe, leave_one_out_scores,
    mcnemar_exact_p, mra_value, paired_bootstrap_ci, paired_stats,
    score_activation,
)

def test_correctness_probe_points_toward_correct_examples():
    torch.manual_seed(7)
    offset = torch.tensor([2.0, 0, 0, 0, 0, 0, 0, 0])
    negative = torch.randn(20, 8) - offset
    positive = torch.randn(20, 8) + offset
    states = torch.cat([positive, negative])
    labels = [1] * 20 + [0] * 20
    probe = fit_correctness_probe(states, labels, ridge=1.0)
    assert probe is not None
    assert probe["weight"][0] > 0
    assert score_activation(positive.mean(0), probe) > score_activation(negative.mean(0), probe)

def test_probe_rejects_single_class_or_too_few_examples():
    assert fit_correctness_probe(torch.randn(8, 4), [1] * 8) is None
    assert fit_correctness_probe(torch.randn(4, 4), [1, 1, 1, 0]) is None

def test_leave_one_out_accepts_a_list_of_tensors():
    torch.manual_seed(11)
    states = [torch.randn(8) + torch.tensor([float(label) * 2, 0, 0, 0, 0, 0, 0, 0])
              for label in ([1] * 8 + [0] * 8)]
    labels = [1] * 8 + [0] * 8
    scores = leave_one_out_scores(states, labels, ridge=1.0)
    assert scores is not None and len(scores) == len(labels)


def test_auc_and_mcnemar():
    assert binary_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert mcnemar_exact_p(3, 1) == 0.625
    assert mcnemar_exact_p(0, 0) == 1.0

def test_mra_zero_count_requires_exact_match():
    assert mra_value(0, 0) == 1.0
    assert mra_value(0, 1) == 0.0
    assert mra_value(4, 4) == 1.0

def test_bootstrap_ci_is_deterministic_and_bonferroni_adjusted():
    values = [0.01] * 20
    low, high = paired_bootstrap_ci(values, n_bootstrap=500, seed=9)
    assert math.isclose(low, 0.01) and math.isclose(high, 0.01)
    wide = paired_bootstrap_ci([0.0, 0.0, 0.0, 0.1], family_size=8, n_bootstrap=1000, seed=9)
    narrow = paired_bootstrap_ci([0.0, 0.0, 0.0, 0.1], family_size=1, n_bootstrap=1000, seed=9)
    assert wide[0] <= narrow[0]

def test_paired_stats_counts_regressions_and_improvements():
    rows = [
        {"answer": "1", "baseline": "1", "agent": "1"},
        {"answer": "1", "baseline": "1", "agent": "2"},
        {"answer": "2", "baseline": "1", "agent": "2"},
        {"answer": "3", "baseline": "0", "agent": "0"},
    ]
    result = paired_stats(rows, "baseline", "agent", n_bootstrap=500)
    assert result["exact_transitions"]["regression"] == 1
    assert result["exact_transitions"]["improvement"] == 1
    assert result["mcnemar_exact_p"] == 1.0
