"""
Time-dependent reaction-diffusion equation (Section 4.7)

    du/dt + 1/2 Laplacian(u) + min(1, [u - u_exact]^2) = 0

with u_exact(t, x) = 1 + kappa + sin(lam * sum_i x_i) * exp(lam^2 * d * (t - T) / 2)
"""
import math
import torch

# Problem
d = 100
T = 1.0
N = 30
xi = torch.zeros(d, dtype=torch.float64)

kappa = 0.6
lam = 1 / math.sqrt(d)

def u_exact(t, x):
    return 1 + kappa + torch.sin(lam * x.sum(dim=1)) * math.exp(lam**2 * d * (t - T) / 2)

def step(x, dw, dt):
    return x + dw

def f(t, x, y, z):
    return torch.clamp((y - u_exact(t, x))**2, max=1)

def g(x):
    return u_exact(T, x)

# Training
steps = 24_000
batch_size = 64
lr = 1e-2
u_init = (0.0, 1.0)  # not in the paper, taken from the authors' code

# Exact value of u(0, xi)
u_ref = 1 + kappa
