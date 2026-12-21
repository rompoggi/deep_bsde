"""
Pricing of a European option with different interest rates
for borrowing (Rb) and lending (Rl) (Section 4.4)
"""
import math
import torch

# Problem
d = 100
T = 0.5
N = 20
xi = torch.full((d,), 100.0, dtype=torch.float64)

mu = 0.06
sigma = 0.2
Rl = 0.04
Rb = 0.06

def step(x, dw, dt):
    return x * torch.exp((mu - sigma**2 / 2) * dt + sigma * dw)

def f(t, x, y, z):
    z_sum = z.sum(dim=1) / sigma
    return -Rl * y - (mu - Rl) * z_sum + (Rb - Rl) * torch.relu(z_sum - y)

def g(x):
    x_max = x.max(dim=1).values
    return torch.relu(x_max - 120) - 2 * torch.relu(x_max - 150)

# Training
steps = 4000
batch_size = 64
lr = 5e-3
u_init = (15.0, 18.0)  # not in the paper, taken from the authors' code

# Reference value of u(0, xi): multilevel Picard method
u_ref = 21.299
