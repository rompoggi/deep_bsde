"""Checks each equation: the exact solutions solve the PDE, and the reference values are consistent."""
import importlib
import math
from pathlib import Path

import pytest
import torch

NAMES = sorted(path.stem for path in (Path(__file__).parents[1] / "experiments").glob("*.py"))
EXPERIMENTS = {name: importlib.import_module(f"experiments.{name}") for name in NAMES}
EXACT = [name for name in NAMES if hasattr(EXPERIMENTS[name], "u_exact")]

# sigma of dX = sigma dW, for the experiments with an exact solution (mu = 0)
SIGMA = {"burgers_d20": 20.0, "burgers_d50": 50.0, "quadratic_gradient": 1.0, "reaction_diffusion": 1.0}


@pytest.mark.parametrize("name", EXACT)
def test_exact_solution_solves_the_pde(name):
    exp = EXPERIMENTS[name]
    sigma = SIGMA[name]
    torch.manual_seed(0)

    for ratio in [0.1, 0.5, 0.9]:
        t = ratio * exp.T
        x = sigma * math.sqrt(t) * torch.randn(exp.d, dtype=torch.float64)

        def u(point):
            return exp.u_exact(t, point[None])[0]

        # central difference, because some of the solutions use math.exp(t) and need a float
        h = 1e-5
        du_dt = (exp.u_exact(t + h, x[None])[0] - exp.u_exact(t - h, x[None])[0]) / (2 * h)
        grad = torch.func.grad(u)(x)
        laplacian = torch.func.hessian(u)(x).trace()
        f = exp.f(t, x[None], u(x)[None], sigma * grad[None])[0]

        residual = du_dt + sigma**2 / 2 * laplacian + f
        assert abs(residual) < 1e-6


@pytest.mark.parametrize("name", EXACT)
def test_exact_solution_matches_the_reference_and_g(name):
    exp = EXPERIMENTS[name]
    x = exp.xi + torch.randn(16, exp.d, dtype=torch.float64)
    assert exp.u_exact(0.0, exp.xi[None]).item() == pytest.approx(exp.u_ref, abs=1e-12)
    torch.testing.assert_close(exp.u_exact(exp.T, x), exp.g(x))


@pytest.mark.parametrize("name", EXACT)
def test_step_uses_the_sigma_of_the_pde(name):
    exp = EXPERIMENTS[name]
    dw = torch.randn(4, exp.d, dtype=torch.float64)
    torch.testing.assert_close(exp.step(torch.zeros_like(dw), dw, 0.01), SIGMA[name] * dw)


def test_hjb_reference_value():
    """Cole-Hopf formula: u(0, 0) = -log E[exp(-g(sqrt(2) W_T))], where |W_T|^2 / T follows a chi-squared law."""
    exp = EXPERIMENTS["hjb"]
    torch.manual_seed(0)
    r2 = 2 * exp.T * torch.distributions.Chi2(torch.tensor(float(exp.d), dtype=torch.float64)).sample((1_000_000,))
    u = -torch.log((2 / (1 + r2)).mean()).item()
    assert u == pytest.approx(exp.u_ref, abs=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_shapes(name):
    exp = EXPERIMENTS[name]
    x = exp.xi.expand(5, -1)
    z = torch.randn(5, exp.d, dtype=torch.float64)
    assert exp.xi.shape == (exp.d,)
    assert exp.g(x).shape == (5,)
    assert exp.f(0.0, x, exp.g(x), z).shape == (5,)
    assert exp.step(x, z, 0.1).shape == (5, exp.d)
