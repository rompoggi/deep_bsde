"""
Allen-Cahn equation (Section 4.2)

    du/dt + Laplacian(u) + u - u^3 = 0
"""
import math
import torch

# Problem
d = 100
T = 0.3
N = 20
xi = torch.zeros(d, dtype=torch.float64)

def step(x, dw, dt):
    return x + math.sqrt(2) * dw

def f(t, x, y, z):
    return y - y**3

def g(x):
    return 1 / (2 + 2/5 * (x**2).sum(dim=1))

# Training
steps = 4000
batch_size = 64
lr = 5e-4
u_init = (0.3, 0.6)  # u(0, xi) is initialised uniformly in this range

# Reference value of u(0, xi): branching diffusion method
u_ref = 0.052802
