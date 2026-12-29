import torch
import math

from models import SeparateNets


def cosine_schedule(step, steps, start=3.0, end=0.03):
    """Factor applied to the learning rate: starts at 3 to move u(0, xi) quickly, ends at 0.03 to reduce the noise."""
    return end + (start - end) * (1 + math.cos(math.pi * step / steps)) / 2


def learning_rate(lr, step):
    """
    lr is either a constant, or a list of (last_step, value),
    e.g. [(100, 1e-2), (200, 1e-3)] is 1e-2 for steps 1..100, then 1e-3.
    """
    if isinstance(lr, (int, float)):
        return lr
    for last_step, value in lr:
        if step <= last_step:
            return value
    return lr[-1][1]


class DeepBSDE(torch.nn.Module):
    """
    Solver for the PDE satisfied by u, with u(T, x) = g(x) and:

    du/dt + 1/2 Trace(sigma sigma^T Hess_x u) + <mu, grad_x u> + f(t, x, u, sigma^T grad_x u) = 0

    mu and sigma only appear through `step`, which simulates dX = mu dt + sigma dW.

    Yn approximates u(tn, Xn) and Zn approximates (sigma^T grad_x u)(tn, Xn).
    """

    def __init__(self, N: int, f, g, step, xi, T: float, d: int, u_init=(0.0, 1.0), model=SeparateNets):
        super().__init__()  # register as a module

        self.d = d  # Dimension
        self.f = f  # f(t, x, y, z) -> (B,), with t a float, x and z of shape (B, d), y of shape (B,)
        self.g = g  # g(x) -> (B,), such that u(T, x) = g(x)
        self.step = step  # step(x, dw, dt) -> (B, d), gives X_{n+1} from X_n (Upsilon in the paper)

        self.T = T  # Horizon
        self.N = N  # number of discretisation steps
        self.dt = T / N # since reused often

        self.register_buffer("xi", xi.detach().clone())  # make sure that the constant xi gets moved to device for training, and deep copy.

        self.u = torch.nn.Parameter(xi.new_empty(()).uniform_(*u_init))  # u_theta from the paper, approximates u(0, xi)

        # X0 = xi is the same point for every path, so Z0 = V0(xi) is a single vector of R^d:
        # we learn that vector directly (starting from a random value) instead of a network V0.
        self.z0 = torch.nn.Parameter(xi.new_empty(d).uniform_(-0.1, 0.1))

        # Approximates Z1, ..., Z_{N-1}, see models.py
        self.model = model(d, N - 1, self.sample_paths, g, step)

        self.to(xi.dtype)

    @property
    def device(self):  # get the device used for our models
        return self.u.device  # get the device the model is on

    def forward(self, dW, X, return_path=False):  # takes brownian increments (B, N, d) and the paths X (B, N+1, d)
        B = dW.shape[0]  # get batch dim

        # Z does not depend on Y, so we can compute Z0, ..., Z_{N-1} first
        s = torch.arange(1, self.N, device=X.device, dtype=X.dtype) / self.N  # tn / T, for n = 1, ..., N-1
        z0 = self.z0.expand(B, -1)  # (B, d)
        Z = torch.cat([z0[:, None], self.model(s, X[:, 1:-1], z0)], dim=1)  # (B, N, d)

        y = self.u.expand(B)  # cast as (B,) vector
        Y = [y]

        for n in range(self.N):
            fz = self.f(n * self.dt, X[:, n], y, Z[:, n])  # (B, )
            y = y - fz * self.dt + (Z[:, n] * dW[:, n]).sum(dim=-1)
            Y.append(y)

        return torch.stack(Y, dim=1) if return_path else y  # (B, N+1) or (B,)

    def sample_paths(self, n_paths, generator=None):

        dW = torch.randn(n_paths, self.N, self.d, device=self.device, dtype=self.xi.dtype, generator=generator) * math.sqrt(self.dt)
        # Shape: (B, N, d)

        X = [self.xi.expand(n_paths, -1)]  # X0 = xi
        for n in range(self.N):
            X.append(self.step(X[-1], dW[:, n], self.dt))

        return dW, torch.stack(X, dim=1)  # Shapes: (B, N, d), (B, N+1, d)

    def loss(self, dW, X):
        return torch.nn.functional.mse_loss(self(dW, X), self.g(X[:, -1]))

    @torch.no_grad()
    def validation_loss(self, dW, X):
        self.eval()  # use the moving averages in the batch norms, as in the paper
        loss = self.loss(dW, X).item()
        self.train()
        return loss

    @torch.no_grad()
    def path_error(self, u_exact, n_paths=1024):
        """Relative L2 error between Yn and u(tn, Xn), over all the time steps of new paths."""
        self.eval()
        dW, X = self.sample_paths(n_paths, torch.Generator(self.device).manual_seed(1))
        Y = self(dW, X, return_path=True)
        U = torch.stack([u_exact(n * self.dt, X[:, n]) for n in range(self.N + 1)], dim=1)
        self.train()
        return (((Y - U)**2).mean() / (U**2).mean()).sqrt().item()

    @torch.no_grad()
    def zero_gradient(self, dW, X):
        """
        Best result possible with Z = 0: returns the constant u which minimises the loss, and this loss.
        A model which does not get a lower loss did not learn the gradient.
        """
        Z = torch.zeros_like(X[:, 0])
        G = self.g(X[:, -1])

        def loss(u):
            y = u.expand(len(X))
            for n in range(self.N):
                y = y - self.f(n * self.dt, X[:, n], y, Z) * self.dt
            return torch.nn.functional.mse_loss(y, G)

        # grid search, around the best point of the previous grid
        center, width = G.mean(), 3 * G.std() + G.mean().abs() / 2
        for _ in range(6):
            grid = center + width * torch.linspace(-1, 1, 21, device=X.device, dtype=X.dtype)
            losses = torch.stack([loss(u) for u in grid])
            center, width = grid[losses.argmin()], width / 10
        return center.item(), losses.min().item()

    @torch.no_grad()
    def start_sensitivity(self, dW, X, h=0.01):
        """
        Root mean square of dY_N / du(0, xi), for a fixed gradient.
        Close to 0, the gradient makes Y_N forget its starting value, and the loss does not depend on u(0, xi).
        A larger value does not mean that u(0, xi) is right.
        """
        self.eval()
        u = self.u.item()
        ends = []
        for shift in (-h, h):
            self.u.fill_(u + shift)
            ends.append(self(dW, X))
        self.u.fill_(u)
        self.train()
        return ((ends[1] - ends[0]) / (2 * h)).square().mean().sqrt().item()

    @torch.no_grad()
    def start_from_mean(self, n_paths=8192):
        """Sets u(0, xi) to the mean of g(X_T), instead of a random value. It needs no knowledge of the solution."""
        _, X = self.sample_paths(n_paths)
        self.u.fill_(self.g(X[:, -1]).mean())

    @torch.no_grad()
    def test(self, n_paths=8192):
        """Loss on new paths, best loss with a zero gradient on the same paths, and effect of the starting value."""
        dW, X = self.sample_paths(n_paths, torch.Generator(self.device).manual_seed(2))
        zero_u, zero_loss = self.zero_gradient(dW, X)
        return {"test_loss": self.validation_loss(dW, X), "zero_u": zero_u, "zero_loss": zero_loss,
                "start_sensitivity": self.start_sensitivity(dW, X)}

    def fit(self, lr=1e-3, batch_size=64, steps=1_000, log_every: int=100, valid_size: int=256, schedule="constant", log=None):
        """
        Returns the values of u(0, xi) after each step, and the validation losses as a list of (step, loss).

        schedule: "constant" uses lr as it is, "cosine" goes from 3 lr to 0.03 lr.
        log(step, metrics), if given, is called after each step with a dictionary of metrics.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self = self.to(device)

        self.train()
        # the network can have a smaller learning rate than u and z0 (see lr_scale in models.py)
        opt = torch.optim.Adam([
            {"params": [self.u, self.z0], "lr_scale": 1.0},
            {"params": self.model.parameters(), "lr_scale": self.model.lr_scale},
        ], eps=1e-8)
        U = []

        # fixed during the whole training, and identical for all the models and seeds
        valid_paths = self.sample_paths(valid_size, torch.Generator(device).manual_seed(0))
        losses = [(0, self.validation_loss(*valid_paths))]
        print(f"Step 0/{steps}: loss={losses[-1][1]:.4e}, u={self.u.item():.5f}")

        for i in range(1, steps+1):
            step_lr = learning_rate(lr, i) if schedule == "constant" else learning_rate(lr, 1) * cosine_schedule(i, steps)
            for group in opt.param_groups:
                group["lr"] = step_lr * group["lr_scale"]

            dW, X = self.sample_paths(batch_size)

            opt.zero_grad()  # set the gradients back to 0
            loss = self.loss(dW, X)
            loss.backward()  # compute the gradients from the loss
            opt.step()  # let the optimizer do the gradient update step

            U.append(self.u.item())  # look at the value of u(0, xi)
            metrics = {"u": U[-1], "train_loss": loss.item(), "lr": step_lr}

            if i % log_every == 0 or i == steps:
                losses.append((i, self.validation_loss(*valid_paths)))
                print(f"Step {i}/{steps}: loss={losses[-1][1]:.4e}, u={U[-1]:.5f}", flush=True)
                metrics["validation_loss"] = losses[-1][1]

            if log is not None:
                log(i, metrics)

        return U, losses
