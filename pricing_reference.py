"""
Lower and upper bounds on u(0, xi) for the pricing example, whose exact solution is not known.

The equation is the one of a control problem: the interest rate r is chosen in {Rl, Rb} at each time, to maximise the price.
- Lower bound: price obtained with a given strategy.
- Upper bound: the best rate is chosen path by path, knowing the future, after subtracting a martingale (dual method).
Both are Monte Carlo averages, and are equal when the martingale comes from the exact solution.

The martingale is built from the probabilities P(max_i X_T > m | X_t). They are integrals in dimension 1, so their
conditional expectations are exact. They give the solution V when money is always borrowed, and a correction V' = u - V
is added by regression, on paths which are not used for the bounds.

The rate only changes at the N time steps, so both bounds are for the equation discretised in time. The lower bound is also
a lower bound for the PDE, and the upper bound has to be read for increasing values of N.

    uv run pricing_reference.py          # N = 10, 20, 40, about 2 minutes
    uv run pricing_reference.py --N 80
"""
import argparse
import math

import numpy as np
import torch

from experiments.pricing import Rb, Rl, T, d, g, mu, sigma, xi

THETA = (mu - Rl) / sigma  # change of drift between the two rates. It is 0 for Rb, because mu = Rb


def quadrature(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor((x + 1) / 2 * (b - a) + a), torch.tensor(w * (b - a) / 2)


# g(x) is the integral of 1 on [120, 150] minus 1 above 150, over the levels m below max_i x_i.
# The levels between 105 and 120 are only used in the correction.
M0, W0 = quadrature(105, 120, 8)
M1, W1 = quadrature(120, 150, 32)
M2, W2 = quadrature(150, 260, 64)
LEVELS = torch.cat([M0, M1, M2])
WEIGHTS = torch.cat([0 * W0, W1, -W2])


def probabilities(tau, x, chunk=256):
    """P(max_i X_T > m | X_{T - tau} = x) for all the levels m, when the drift is Rb."""
    out = []
    for part in x.log().split(chunk):
        q = (LEVELS.log() - part[..., None] - (Rb - sigma**2 / 2) * tau) / (sigma * math.sqrt(tau))
        out.append(-torch.expm1(torch.special.ndtr(q).clamp_min(1e-300).log().sum(dim=1)))
    return torch.cat(out)


def linear_price(tau, x):
    """Solution when money is always borrowed."""
    return math.exp(-Rb * tau) * probabilities(tau, x) @ WEIGHTS


def simulate(N, n_paths):
    """For each time step: the probabilities at X_n, at X_n with the drift changed to Rl on one step, at X_{n+1}, and the weight for Rl."""
    dt = T / N
    x = xi.expand(n_paths, -1)
    p = probabilities(T, xi[None]).expand(n_paths, -1)
    steps = []
    for n in range(N):
        tau = T - n * dt
        p_lend = probabilities(tau, x * math.exp((Rl - Rb) * dt))
        dw = torch.randn(n_paths, d, dtype=xi.dtype) * math.sqrt(dt)
        weight = torch.exp(-Rl * dt - THETA * dw.sum(dim=1) - d * THETA**2 * dt / 2)
        x = x * torch.exp((mu - sigma**2 / 2) * dt + sigma * dw)
        # at the final time, the probabilities are not used: g is known
        p_next = probabilities(tau - dt, x) if n < N - 1 else torch.zeros_like(p)
        steps.append((p, p_lend, p_next, weight))
        p = p_next
    return steps, g(x)


def backward(steps, payoff, corrections, bound, fit=False):
    """Goes back from the final time. With fit=True, also computes the corrections (one vector of coefficients per time step)."""
    N = len(steps)
    dt = T / N
    y = payoff
    for n in reversed(range(N)):
        p, p_lend, p_next, weight = steps[n]
        c = corrections[n + 1]
        # approximation of u(t_{n+1}, X_{n+1}), and its conditional expectation with each rate
        discount = math.exp(-Rb * (T - (n + 1) * dt))
        coef = discount * WEIGHTS + c[:-1]
        value = payoff if n == N - 1 else p_next @ coef + c[-1]
        borrow = math.exp(-Rb * dt) * (p @ coef + c[-1])
        lend = math.exp(-Rl * dt) * (p_lend @ coef + c[-1])

        y_borrow = math.exp(-Rb * dt) * (y - value) + borrow
        y_lend = weight * (y - value) + lend
        y = torch.maximum(y_borrow, y_lend) if bound == "upper" else torch.where(lend > borrow, y_lend, y_borrow)

        if fit and n > 0:
            features = torch.cat([p, torch.ones(len(p), 1, dtype=p.dtype)], dim=1)
            target = y - math.exp(-Rb * (T - n * dt)) * p @ WEIGHTS
            gram = features.T @ features / len(p) + 1e-7 * torch.eye(features.shape[1], dtype=p.dtype)
            corrections[n] = torch.linalg.solve(gram, features.T @ target / len(p))
    return y


def bounds(N, n_paths, seed=0):
    """Returns the values of the lower and upper bounds on each path. Their means are the bounds."""
    torch.manual_seed(seed)
    corrections = [torch.zeros(len(LEVELS) + 1, dtype=xi.dtype) for _ in range(N + 1)]
    backward(*simulate(N, n_paths), corrections, "upper", fit=True)
    steps, payoff = simulate(N, n_paths)  # new paths, otherwise the bounds would be biased
    return backward(steps, payoff, corrections, "lower"), backward(steps, payoff, corrections, "upper")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Bounds on the solution of the pricing example")
    parser.add_argument("--N", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument("--paths", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    price = linear_price(T, xi[None]).item()
    print(f"Money always borrowed:       {price:.4f}")
    print(f"Best value with Z = 0:       {price * math.exp((Rb - Rl) * T):.4f}\n")
    print("| N | Lower bound | Upper bound |\n| --- | --- | --- |")
    for N in args.N:
        cells = [f"{y.mean():.4f} ± {1.96 * y.std() / math.sqrt(len(y)):.4f}" for y in bounds(N, args.paths, args.seed)]
        print(f"| {N} | {' | '.join(cells)} |", flush=True)
