import pytest
import torch

from src.metrics import ranking_metrics


def test_perfect_diagonal():
    result = ranking_metrics(torch.eye(4))
    assert result["r@1"] == 1.0
    assert result["mean_rank"] == 1.0


def test_all_wrong():
    sim = torch.ones(3, 3) - torch.eye(3)  # diagonal lowest, every other beats it
    result = ranking_metrics(sim)
    assert result["r@1"] == 0.0
    assert result["mean_rank"] == 3.0


def test_partial_match():
    sim = torch.tensor([[0.9, 0.1], [0.8, 0.2]])  # image0 right, image1 wrong
    result = ranking_metrics(sim)
    assert result["r@1"] == 0.5
    assert result["mean_rank"] == 1.5
    assert result["n"] == 2


def test_non_square_raises():
    with pytest.raises(ValueError):
        ranking_metrics(torch.zeros(2, 3))

def test_r_at_k():
    # image1 is rank 2 so R@1=0.5, R@2=1.0
    sim = torch.tensor([[0.9, 0.1], [0.8, 0.2]])
    result = ranking_metrics(sim, ks=(1, 2))
    assert result["r@1"] == 0.5
    assert result["r@2"] == 1.0