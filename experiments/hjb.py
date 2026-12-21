"""
Hamilton-Jacobi-Bellman equation (Section 4.3)

    du/dt + Laplacian(u) = |grad u|^2
"""
import math
import torch

# Problem
d = 100
T = 1.0
N = 20
xi = torch.zeros(d, dtype=torch.float64)

def step(x, dw, dt):
    return x + math.sqrt(2) * dw

def f(t, x, y, z):
    # The paper prints f = -|z|^2, but z = sqrt(2) grad u, so the PDE above needs the 1/2.
    # The authors' code has it too.
    return -(z**2).sum(dim=1) / 2

def g(x):
    return torch.log((1 + (x**2).sum(dim=1)) / 2)

# Training
steps = 2000
batch_size = 64
lr = 1e-2
u_init = (0.0, 1.0)  # not in the paper, taken from the authors' code

# Reference value of u(0, xi): Cole-Hopf formula and Monte Carlo
u_ref = 4.5901
