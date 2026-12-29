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


def finite_differences(x0, h=0.01):
    """Solution of the PDE in dimension 1, with an explicit scheme in y = log(x)."""
    n = round(0.95 / h)
    y = math.log(x0) + h * torch.arange(-n, n + 1, dtype=torch.float64)
    cells = y + h * ((torch.arange(8)[:, None] + 0.5) / 8 - 0.5)
    u = g(cells.exp().reshape(-1, 1)).view(8, -1).mean(dim=0)  # mean of g on each cell, because of its kinks
    steps = math.ceil(1.25 * T * sigma**2 / h**2)
    for _ in range(steps):
        first = torch.nn.functional.pad((u[2:] - u[:-2]) / (2 * h), (1, 1))
        second = torch.nn.functional.pad((u[2:] + u[:-2] - 2 * u[1:-1]) / h**2, (1, 1))
        amount = first - u  # opposite of the money which is lent
        u = u + T / steps * (sigma**2 / 2 * (second - first) + torch.maximum(ref.Rl * amount, ref.Rb * amount))
    return u[n].item()


def test_bounds_against_finite_differences(monkeypatch):
    """Same code in dimension 1, where the PDE can be solved on a grid. The error of the bounds is proportional to 1 / N."""
    monkeypatch.setattr(ref, "d", 1)
    monkeypatch.setattr(ref, "xi", torch.full((1,), 130.0, dtype=torch.float64))
    (lower_20, upper_20), (lower_80, upper_80) = [[y.mean().item() for y in ref.bounds(N, 4096)] for N in (20, 80)]
    exact = finite_differences(130.0)
    assert exact - ref.linear_price(T, ref.xi[None]).item() > 0.1  # the difference between the rates matters here
    assert lower_80 + (lower_80 - lower_20) / 3 == pytest.approx(exact, abs=3e-3)
    assert upper_80 + (upper_80 - upper_20) / 3 == pytest.approx(exact, abs=3e-3)
