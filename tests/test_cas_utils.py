import torch

from scripts.run_vsi import (
    average_contrast,
    compute_metrics,
    make_negative_answer,
    parse_number,
    sample_experiment_rows,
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


def test_sample_experiment_rows_is_exact_and_deterministic():
    rows = [{"id": str(i)} for i in range(200)]
    first = sample_experiment_rows(rows, 150, 42)
    second = sample_experiment_rows(rows, 150, 42)
    assert len(first) == 150
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert len({row["id"] for row in first}) == 150


def test_sample_experiment_rows_rejects_small_pool():
    rows = [{"id": str(i)} for i in range(149)]
    try:
        sample_experiment_rows(rows, 150, 42)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected insufficient data to raise ValueError")


def test_average_contrast():
    pairs = [
        (torch.tensor([3.0, 2.0]), torch.tensor([1.0, 1.0])),
        (torch.tensor([5.0, 4.0]), torch.tensor([1.0, 2.0])),
    ]
    direction = average_contrast(pairs)
    assert torch.allclose(direction, torch.tensor([3.0, 1.5]))
