"""
Equation with quadratically growing derivatives (Section 4.6)

    du/dt + |grad u|^2 + 1/2 Laplacian(u) = dpsi/dt + |grad psi|^2 + 1/2 Laplacian(psi)

whose solution is u = psi, with psi(t, x) = sin([T - t + scale * |x|^2]^alpha)
"""
import math
import torch

# Problem
d = 100
T = 1.0
N = 30
xi = torch.zeros(d, dtype=torch.float64)

alpha = 0.4
scale = 1 / d  # the paper prints |x|^2 (scale = 1), the authors' code uses |x|^2 / d

def step(x, dw, dt):
    return x + dw

def f(t, x, y, z):
    # psi = phi(a) with a = T - t + scale * |x|^2 and phi(a) = sin(a^alpha)
    r = scale * (x**2).sum(dim=1)
    a = T - t + r
    dphi = alpha * a**(alpha - 1) * torch.cos(a**alpha)
    d2phi = alpha * (alpha - 1) * a**(alpha - 2) * torch.cos(a**alpha) - (alpha * a**(alpha - 1))**2 * torch.sin(a**alpha)

    dpsi_dt = -dphi
    grad_psi_squared = 4 * scale * r * dphi**2
    laplacian_psi = 2 * scale * d * dphi + 4 * scale * r * d2phi

    return (z**2).sum(dim=1) - grad_psi_squared - dpsi_dt - laplacian_psi / 2

def u_exact(t, x):
    return torch.sin((T - t + scale * (x**2).sum(dim=1))**alpha)

def g(x):
    return u_exact(T, x)

# Training
steps = 4000
batch_size = 64
lr = 5e-3
u_init = (2.0, 4.0)  # not in the paper, taken from the authors' code

# Exact value of u(0, xi)
u_ref = math.sin(T**alpha)
