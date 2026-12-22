"""
Models for the gradient: they all approximate Zn = (sigma^T grad_x u)(tn, Xn), for n = 1, ..., N-1.

model(s, X, z0) -> Z
    s:  (N-1,)        rescaled times tn / T
    X:  (B, N-1, d)   X1, ..., X_{N-1}
    z0: (B, d)        gradient at the starting point
    Z:  (B, N-1, d)   Z1, ..., Z_{N-1}
"""
import math
from functools import partial

import torch


class BaseModule(torch.nn.Module):
    """
    Neural Network Class approximation Zn = Vn(Xn)
    
    Input Shape:  (B, d)
    Output Shape: (B, d)
    """
    def __init__(self, d: int, h: int = None):
        super().__init__()
        self.d = d
        self.h = d + 10 if h is None else h

        self.layers = torch.nn.Sequential(
            # Input layer
            torch.nn.BatchNorm1d(self.d),
            # Hidden Layer 1: d->h
            torch.nn.Linear(self.d, self.h, bias=False),
            torch.nn.BatchNorm1d(self.h),
            torch.nn.ReLU(),
            
            # Hidden Layer 2: h->h
            torch.nn.Linear(self.h, self.h, bias=False),
            torch.nn.BatchNorm1d(self.h),
            torch.nn.ReLU(),
            
            # Final Layer: h->d
            torch.nn.Linear(self.h, self.d, bias=False),
            torch.nn.BatchNorm1d(self.d),
        )
        self.reset_parameters()

    def reset_parameters(self):
        """Initialisation and batch norm settings of the paper's code (Section 6.1)."""
        for m in self.layers:
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, 0.0, 5.0 / math.sqrt(m.in_features + m.out_features))
            elif isinstance(m, torch.nn.BatchNorm1d):
                torch.nn.init.normal_(m.bias, 0.0, 0.1)
                torch.nn.init.uniform_(m.weight, 0.1, 0.5)
                m.eps = 1e-6
                m.momentum = 0.01  # 0.99 in the paper: TensorFlow uses the opposite convention

    @property
    def device(self):
        return next(self.parameters())[0].device

    def forward(self, x):
        return self.layers(x) / self.d


class SeparateNets(torch.nn.Module):
    """Model of the paper: one network per time step."""

    payoff, scale_output = "none", False  # options of SharedNet
    lr_scale = 1.0  # same learning rate for the networks and for u(0, xi)

    def __init__(self, d: int, n_steps: int, sample_paths=None, g=None, step=None):
        super().__init__()
        self.nets = torch.nn.ModuleList(BaseModule(d) for _ in range(n_steps))
        self.h = d + 10

    def forward(self, s, X, z0):
        if len(self.nets) == 0:  # N = 1
            return X
        return torch.stack([net(X[:, n]) for n, net in enumerate(self.nets)], dim=1)


class SharedNet(torch.nn.Module):
    """
    A single, larger network for all the time steps, which takes the time as an input.

    time:      "scalar" gives t/T to the network, "fourier" gives cos(k pi t/T) and sin(k pi t/T) for k = 1, ..., n_freq
    recurrent: also gives Z_{n-1} to the network, which then predicts the correction Zn - Z_{n-1}

    payoff:       "value" also gives g(Xn) to the network, "gradient" gives g(Xn) and (grad g)(Xn),
                  "skip" predicts Zn = a * (sigma^T grad g)(Xn) + correction, where the network gives a and the correction
    scale_output: the output is multiplied by std(g(X)) / sqrt(d) instead of 1 / d. It is the order of magnitude of Zn,
                  which can be much larger than 1 / d

    There is no batch norm, because the distribution of Xn changes with n. X is rescaled with a mean
    and a std computed once before the training, and the hidden layers use layer norm.
    """

    def __init__(self, d: int, n_steps: int, sample_paths, g, step, time="fourier", recurrent=False, h: int = 256, n_freq: int = 8, lr_scale: float = 0.03,
                 payoff="none", scale_output=False):
        super().__init__()
        self.d = d
        self.time = time
        self.recurrent = recurrent
        self.lr_scale = lr_scale
        self.h = h
        self.g = g
        self.step = step
        self.payoff = payoff
        self.scale_output = scale_output
        if recurrent and payoff == "skip":
            raise ValueError("payoff=\"skip\" is not implemented for the recurrent model")

        _, X = sample_paths(1024)
        G = g(X[:, -1])
        self.register_buffer("g_mean", G.mean())
        self.register_buffer("g_std", G.std().clamp_min(1e-6))
        self.output_scale = self.g_std.item() / math.sqrt(d) if scale_output else 1 / d

        X = X[:, 1:-1].flatten(0, 1)
        self.register_buffer("x_mean", X.mean(dim=0))
        self.register_buffer("x_std", X.std(dim=0).clamp_min(1e-6))  # in case a coordinate is constant
        self.register_buffer("freq", math.pi * torch.arange(1, n_freq + 1))

        n_in = d + (1 if time == "scalar" else 2 * n_freq) + (d if recurrent else 0)
        n_in += {"none": 0, "value": 1, "gradient": 1 + d, "skip": 0}[payoff]

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(n_in, h), torch.nn.LayerNorm(h), torch.nn.ReLU(),
            torch.nn.Linear(h, h), torch.nn.LayerNorm(h), torch.nn.ReLU(),
            torch.nn.Linear(h, h), torch.nn.LayerNorm(h), torch.nn.ReLU(),
            torch.nn.Linear(h, d + 1 if payoff == "skip" else d),
        )

    def encode_time(self, s):
        if self.time == "scalar":
            return s[:, None]  # (N-1, 1)
        angles = s[:, None] * self.freq
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)  # (N-1, 2 * n_freq)

    def encode_payoff(self, X):
        """g(X) and its gradient, rescaled. X is not a parameter, so nothing has to be differentiated later."""
        with torch.enable_grad():
            X = X.detach().requires_grad_()
            G = self.g(X.flatten(0, 1)).view(X.shape[:2])
            dG, = torch.autograd.grad(G.sum(), X)
        G = (G.detach()[..., None] - self.g_mean) / self.g_std
        return G if self.payoff == "value" else torch.cat([G, dG * self.x_std / self.g_std], dim=2)

    def terminal_gradient(self, X):
        """(sigma^T grad g)(X), which is the gradient of g(step(X, dw, 0)) with respect to dw at 0."""
        with torch.enable_grad():
            x = X.detach().flatten(0, 1)
            dw = torch.zeros_like(x, requires_grad=True)
            grad, = torch.autograd.grad(self.g(self.step(x, dw, 0.0)).sum(), dw)
        return grad.view(X.shape)

    def forward(self, s, X, z0):
        if X.shape[1] == 0:  # N = 1
            return X

        x = (X - self.x_mean) / self.x_std
        t = self.encode_time(s).expand(X.shape[0], -1, -1)
        inputs = torch.cat([t, x], dim=2)
        if self.payoff in ("value", "gradient"):
            inputs = torch.cat([inputs, self.encode_payoff(X)], dim=2)

        if self.payoff == "skip":
            out = self.layers(inputs)
            return out[..., :1] * self.terminal_gradient(X) + out[..., 1:] * self.output_scale

        if not self.recurrent:
            return self.layers(inputs) * self.output_scale  # all the time steps at once

        z = z0
        Z = []
        for n in range(X.shape[1]):
            z = z + self.layers(torch.cat([inputs[:, n], z / self.output_scale], dim=1)) * self.output_scale
            Z.append(z)
        return torch.stack(Z, dim=1)


# lr_scale: learning rate of the network, relative to the one of u(0, xi). Chosen with a grid search.
MODELS = {
    "separate": SeparateNets,
    "time_scalar": partial(SharedNet, time="scalar", h=256, lr_scale=0.03),
    "time_fourier": partial(SharedNet, time="fourier", h=256, lr_scale=0.03),
    "recurrent": partial(SharedNet, time="fourier", recurrent=True, h=256, lr_scale=0.1),
}
