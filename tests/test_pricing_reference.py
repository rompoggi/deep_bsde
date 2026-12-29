"""Checks the bounds on the solution of the pricing example."""
import math

import pytest
import torch

import pricing_reference as ref
from experiments.pricing import Rb, T, g, mu, sigma, xi


def test_linear_price():
    """Same value as a direct simulation, with the law of the maximum of d independent normal variables."""
    torch.manual_seed(0)
    w = torch.special.ndtri(torch.rand(4_000_000, dtype=torch.float64) ** (1 / len(xi)))
    x = 100 * torch.exp((mu - sigma**2 / 2) * T + sigma * math.sqrt(T) * w)
    payoff = math.exp(-Rb * T) * g(x[:, None])
    error = payoff.std().item() / math.sqrt(len(payoff))
    assert ref.linear_price(T, xi[None]).item() == pytest.approx(payoff.mean().item(), abs=4 * error)


def test_bounds():
    lower, upper = ref.bounds(N=5, n_paths=512)
    assert (upper >= lower - 1e-9).all()
    assert upper.mean() - lower.mean() < 0.01
    assert lower.mean() > ref.linear_price(T, xi[None]).item()  # lending can only increase the price
    assert upper.mean() < 21.2
