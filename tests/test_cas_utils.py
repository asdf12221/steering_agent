import torch

from scripts.run_vsi import (
    average_contrast,
    compute_metrics,
    make_negative_answer,
    parse_number,
)


def test_parse_number():
    assert parse_number("The answer is 12.") == 12.0
    assert parse_number("3.5 meters") == 3.5
    assert parse_number("unknown") is None


def test_negative_answer_uses_wrong_baseline():
    assert make_negative_answer(4.0, 2.0, 42) == "2"


def test_negative_answer_uses_foil_for_correct_baseline():
    assert make_negative_answer(4.0, 4.0, 42) == "5"


def test_metrics_match_exact_and_mra():
    rows = [
        {"answer": "4", "prediction": "4"},
        {"answer": "4", "prediction": "5"},
    ]
    result = compute_metrics(rows)
    assert result["n"] == 2
    assert result["exact_match"] == 0.5
    assert 0.0 <= result["mra"] <= 1.0


def test_average_contrast():
    pairs = [
        (torch.tensor([3.0, 2.0]), torch.tensor([1.0, 1.0])),
        (torch.tensor([5.0, 4.0]), torch.tensor([1.0, 2.0])),
    ]
    direction = average_contrast(pairs)
    assert torch.allclose(direction, torch.tensor([3.0, 1.5]))
