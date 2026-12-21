"""
Burgers-type equation (Section 4.5, case (59))

    du/dt + d^2/2 Laplacian(u) + (u - (2+d)/(2d)) * d * sum_i du/dx_i = 0
"""
import torch

# Problem
d = 20
T = 1.0
N = 80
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
steps = 60_000
batch_size = 64
lr = [(30_000, 1e-2), (50_000, 1e-3), (60_000, 1e-4)]  # (last step, learning rate)
u_init = (2.0, 4.0)  # not in the paper, taken from the authors' code (for d = 50)

# Exact value of u(0, xi)
u_ref = 0.5
