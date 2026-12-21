from solver import DeepBSDE

import math
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Deep BSDE solver for Allen-Chan experiment (Section 4.2 of the paper)"
    )

    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true", default=True)

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    d = 100
    T = 3/10
    N = 20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    xi = torch.zeros(d, dtype=torch.float64)

    f = lambda y, z: y-y**3

    g_original = lambda x: 1/(2 + 2/5 * torch.sum(x**2, dim=1))
    g = lambda x: g_original(math.sqrt(2) * x)

    # the solver from the paper solves partial_t u + 1/2 delta_x u + f(u, grad_x u) = 0
    # the example below solves partial_t + delta_x u + u - u^3 = 0
    # Hence we have v(t,x) = u(t, sqrt(2) x), so we have to adapt g and xi a little.

    solver = DeepBSDE(N, f, g, xi / math.sqrt(2), T, d) # dividing xi = 0 by sqrt(2) for completeness, but is unecessary
    solver.to(device=device, dtype=xi.dtype)

    torch.nn.init.uniform_(solver.u, 0.3, 0.6)
    torch.nn.init.uniform_(solver.z0, -0.1, 0.1)

    U = solver.fit(args.lr, batch_size=args.batch_size, steps=args.steps, log_every=100)

    u_ref = 0.052802 # result found by them in table 1 of the paper.
    
    steps = range(1, len(U) + 1)
    errors = [abs(u - u_ref) / u_ref for u in U]


    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Allen-Cahn | d={d}, T={T}, N={N} | lr={args.lr}, batch size={args.batch_size}, steps={args.steps}, seed={args.seed}")

    # Estimated solution
    axes[0].plot(steps, U, label="Deep BSDE")

    axes[0].axhline(u_ref, label="Reference", color="red", linestyle="--", alpha=0.8)

    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel(r"$u_\theta(0,\xi)$")
    axes[0].set_title("Estimated solution")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Relative approximation error
    axes[1].semilogy(steps, errors)

    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Relative error")
    axes[1].set_title("Relative approximation error")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()


    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    filename = (f"allen_cahn_N{N}_steps{args.steps}_bs{args.batch_size}_lr{args.lr}_seed{args.seed}")

    fig.savefig(output_dir / f"{filename}.png", dpi=200, bbox_inches="tight")
    
    if args.show: 
        plt.show()

    print(f"Estimated solution: {U[-1]:.6f}")
    print(f"Reference solution: {u_ref:.6f}")
    print(f"Relative error:     {errors[-1]:.4%}")