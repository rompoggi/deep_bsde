import torch
import math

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

    @property
    def device(self):
        return next(self.parameters())[0].device

    def forward(self, x):
        return self.layers(x) / self.d


class DeepBSDE(torch.nn.Module):
    """
    Solver for the PDE statisfied by:

    du/dt(t,x) + 1/2 (laplacian_x u_x)(t,x) + f(u, (grad_x u)(t,x)) = 0
    u(T, x) = g(x)
    """

    def __init__(self, N: int, f, g, xi, T: int, d: int, vn_initialiser = BaseModule):
        super().__init__()  # register as a module

        self.d = d  # Dimension
        self.f = f  # function from R x R^d to R
        self.g = g  # function from R^d to R, such that u(T, x) = g(x)

        self.T = T  # Horizon
        self.N = N  # number of discretisation steps
        self.dt = T / N # since reused often


        self.register_buffer("xi", xi.detach().clone())  # make sure that the constant xi gets moved to device for training, and deep copy.

        self.u = torch.nn.Parameter(torch.zeros())  # u_theta from the paper
        self.z0 = torch.nn.Parameter(torch.zeros(d))

        self.vn = torch.nn.ModuleList(
            vn_initialiser(d) for _ in range(N - 1)
        )  # since xi is deterministic, learning a neural net for Z0 = V0(xi) is useless and we can set Z0 as a random tensor

    @property
    def device(self):  # get the device used for our models
        return self.u.device  # get the device the model is on


    def forward(self, W):  # takes a d-dimensional brownian motion
        W = W.to(self.device)  # ensure that W is on the same device as our models.
        B = W.shape[0]  # get batch dim

        y = self.u.expand(B)  # cast as (B,) vector

        for n in range(self.N):
            x = self.xi + W[:, n]       # (B, d)
            dW = W[:, n + 1] - W[:, n]  # (B, d)

            if n == 0:
                z = self.z0.expand(B, -1)  # (B, d)
            else:
                z = self.vn[n - 1](x)      # (B, d)

            fz = self.f(y, z) # (B, )

            y = y - fz * self.dt + (z * dW).sum(dim=-1)

        return y

    def sample_brownian_motion(self, n_paths=None):

        dW = torch.randn(n_paths, self.N, self.d, device=self.device, dtype=self.xi.dtype) * math.sqrt(self.dt)
        # Shape: (B, N, d)

        W0 = torch.zeros(n_paths, 1, self.d, device=self.device)
        # Shape: (B, 1, d)
        
        W = torch.cat([W0, torch.cumsum(dW, dim=1)], dim=1) # adding
        # Shape: (B, N+1, d)
        return W


    def train(self, lr=1e-3, batch_size=128, steps=1_000, log_every: int=100):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self = self.to(device)

        self.train()
        opt = torch.optim.SGD(self.parameters(), lr)
        U = []

        for i in range(1, steps+1):
            W = self.sample_brownian_motion(n_paths=batch_size) # shape: (B, N+1, d)
            
            opt.zero_grad()  # set the gradients back to 0
            
            Yn = self(W)
            loss = torch.nn.functional.mse_loss(Yn, self.g(self.xi + W[:, -1]))

            loss.backward()  # compute the gradients from the loss
            opt.step()  # let the optimizer do the gradient update step
            
            U.append(self.u.item())  # look at the value of u(0, xi)

            if i % log_every == 0:
                print(f"Step {i}/{steps}: {loss.item():.5f}, u={U[-1]:.5f}")

        return U
