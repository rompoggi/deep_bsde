"""
Burgers-type equation (Section 4.5, case (60))

    du/dt + d^2/2 Laplacian(u) + (u - (2+d)/(2d)) * d * sum_i du/dx_i = 0
"""
import torch

# Problem
d = 50
T = 0.2
N = 30
xi = torch.zeros(d, dtype=torch.float64)

def step(x, dw, dt):
    # The paper prints sigma = d / sqrt(2), but the PDE above needs sigma = d.
    # The authors' code uses d too.
    return x + d * dw

def f(t, x, y, z):
    return (y - (2 + d) / (2 * d)) * z.sum(dim=1)

def u_exact(t, x):
    return torch.sigmoid(t + x.mean(dim=1))  # exp(a) / (1 + exp(a))

def g(x):
    return u_exact(T, x)

# Training
steps = 30_000
batch_size = 64
lr = [(15_000, 1e-2), (25_000, 1e-3), (30_000, 1e-4)]  # (last step, learning rate)
u_init = (2.0, 4.0)  # not in the paper, taken from the authors' code

# Exact value of u(0, xi)
u_ref = 0.5
