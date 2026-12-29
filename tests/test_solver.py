"""Checks the solver and the models on small problems."""
from functools import partial

import pytest
import torch

from models import MODELS
from solver import DeepBSDE, cosine_schedule, learning_rate

D, T, N = 4, 1.0, 5


def zero_driver(t, x, y, z):
    return torch.zeros_like(y)


def squared_norm(x):
    return (x**2).sum(dim=1)


def brownian_step(x, dw, dt):
    return x + dw


def make_solver(model=MODELS["time_scalar"], f=zero_driver, g=squared_norm, n=N):
    torch.manual_seed(0)
    return DeepBSDE(n, f, g, brownian_step, torch.zeros(D, dtype=torch.float64), T, D, model=model)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n", [1, 2, N])
def test_models_shape_and_gradients(name, n):
    solver = make_solver(MODELS[name], n=n)
    dW, X = solver.sample_paths(8)
    assert solver(dW, X, return_path=True).shape == (8, n + 1)
    solver.loss(dW, X).backward()
    assert solver.u.grad is not None and solver.z0.grad is not None
    if n > 1:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in solver.model.parameters())


@pytest.mark.parametrize("payoff", ["value", "gradient", "skip"])
def test_payoff_options(payoff):
    solver = make_solver(partial(MODELS["time_scalar"], payoff=payoff))
    dW, X = solver.sample_paths(8)
    assert solver(dW, X).shape == (8,)


def test_recurrent_model_refuses_skip():
    with pytest.raises(ValueError):
        make_solver(partial(MODELS["recurrent"], payoff="skip"))


def test_paths_are_brownian():
    solver = make_solver()
    dW, X = solver.sample_paths(100_000)
    torch.testing.assert_close(X[:, 1:] - X[:, :-1], dW)
    assert dW.mean().item() == pytest.approx(0, abs=2e-3)
    assert dW.var().item() == pytest.approx(T / N, rel=1e-2)


def test_scheme_is_exact_for_a_linear_solution():
    """With f = 0 and g(x) = <a, x>, the solution is u = <a, x>, so Z = a gives a loss equal to zero."""
    a = torch.arange(1.0, D + 1, dtype=torch.float64)
    solver = make_solver(g=lambda x: x @ a)
    solver.model = ConstantGradient(a)
    with torch.no_grad():
        solver.u.fill_(0.0)
        solver.z0.copy_(a)
    dW, X = solver.sample_paths(32)
    assert solver.loss(dW, X).item() < 1e-20


def test_driver_sign():
    """With f = -r y and Z = 0, Y grows like exp(r t)."""
    r = 0.1
    solver = make_solver(f=lambda t, x, y, z: -r * y)
    solver.model = ConstantGradient(torch.zeros(D, dtype=torch.float64))
    with torch.no_grad():
        solver.u.fill_(1.0)
        solver.z0.zero_()
    y = solver(*solver.sample_paths(2))
    torch.testing.assert_close(y, torch.full_like(y, (1 + r * T / N) ** N))


def test_terminal_gradient():
    """sigma^T grad g is 2 x for g = |x|^2 and sigma = I."""
    solver = make_solver(partial(MODELS["time_scalar"], payoff="skip"))
    X = torch.randn(3, N - 1, D, dtype=torch.float64)
    torch.testing.assert_close(solver.model.terminal_gradient(X), 2 * X)


def test_training_finds_the_solution():
    """Heat equation with g = |x|^2: u(0, 0) = d T."""
    solver = make_solver(partial(MODELS["time_scalar"], payoff="skip"))
    U, losses = solver.fit(lr=3e-2, batch_size=256, steps=800, log_every=800, schedule="cosine")
    assert U[-1] == pytest.approx(D * T, rel=0.03)
    assert losses[-1][1] < losses[0][1] / 10


def test_zero_gradient():
    """With f = 0 and Z = 0, the best u is the mean of g(X), and the loss is its variance."""
    solver = make_solver()
    dW, X = solver.sample_paths(4096)
    G = squared_norm(X[:, -1])
    u, loss = solver.zero_gradient(dW, X)
    assert u == pytest.approx(G.mean().item(), rel=1e-4)
    assert loss == pytest.approx(G.var(correction=0).item(), rel=1e-4)


def test_start_sensitivity():
    """With f = -r y, moving the starting value by 1 moves Y_N by (1 + r dt)^N, for all the gradients."""
    solver = make_solver(f=lambda t, x, y, z: -0.1 * y)
    before = solver.u.item()
    assert solver.start_sensitivity(*solver.sample_paths(16)) == pytest.approx((1 + 0.1 * T / N) ** N)
    assert solver.u.item() == before


def test_start_from_mean():
    solver = make_solver()
    solver.start_from_mean(100_000)
    assert solver.u.item() == pytest.approx(D * T, rel=0.02)


def test_learning_rate():
    assert learning_rate(1e-2, 500) == 1e-2
    schedule = [(100, 1e-2), (200, 1e-3)]
    assert [learning_rate(schedule, step) for step in (1, 100, 101, 200, 300)] == [1e-2, 1e-2, 1e-3, 1e-3, 1e-3]
    assert cosine_schedule(0, 100) == pytest.approx(3.0)
    assert cosine_schedule(100, 100) == pytest.approx(0.03)


class ConstantGradient(torch.nn.Module):
    lr_scale = 1.0

    def __init__(self, z):
        super().__init__()
        self.register_buffer("z", z)

    def forward(self, s, X, z0):
        return self.z.expand(X.shape)
