from models import MODELS
from solver import DeepBSDE

import argparse
import importlib
import json
import time
from functools import partial
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import wandb


if __name__ == "__main__":

    # each file of experiments/ is an experiment
    names = sorted(path.stem for path in (Path(__file__).parent / "experiments").glob("*.py"))

    parser = argparse.ArgumentParser(description="Deep BSDE solver: runs one of the experiments of the paper")

    parser.add_argument("experiment", nargs="?", choices=names, default="allen_cahn")
    parser.add_argument("--model", choices=list(MODELS), default="separate", help="model of the gradient, see models.py")

    # by default, these are the values of the experiment file
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)

    # only for the shared networks, by default the values of models.py
    parser.add_argument("--lr-scale", type=float, help="learning rate of the network, relative to the one of u(0, xi)")
    parser.add_argument("--hidden", type=int, help="width of the network")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="log the run to Weights & Biases")
    parser.add_argument("--tag", default="manual", help="purpose of the run in Weights & Biases, e.g. search or final")
    parser.add_argument("--float32", action="store_true", help="about twice as fast, but the paper uses float64")

    args = parser.parse_args()

    exp = importlib.import_module(f"experiments.{args.experiment}")

    steps = exp.steps if args.steps is None else args.steps
    batch_size = exp.batch_size if args.batch_size is None else args.batch_size
    lr = exp.lr if args.lr is None else args.lr

    model_args = {name: value for name, value in [("lr_scale", args.lr_scale), ("h", args.hidden)] if value is not None}
    if model_args and args.model == "separate":
        parser.error("--lr-scale and --hidden are only for the shared networks")

    torch.manual_seed(args.seed)

    solver = DeepBSDE(exp.N, exp.f, exp.g, exp.step, exp.xi.float() if args.float32 else exp.xi, exp.T, exp.d, u_init=exp.u_init, model=partial(MODELS[args.model], **model_args))
    n_params = sum(p.numel() for p in solver.parameters())

    lr_name = lr if isinstance(lr, float) else "-".join(str(value) for _, value in lr)
    options = "".join(f"_{name}{value}" for name, value in model_args.items()) + ("_float32" if args.float32 else "")
    filename = f"{args.experiment}_{args.model}_N{exp.N}_steps{steps}_bs{batch_size}_lr{lr_name}{options}_seed{args.seed}"

    run = wandb.init(
        project="deep-bsde",
        group=args.experiment,  # to compare the models on an experiment
        name=f"{args.experiment}_{args.model}_lr{lr_name}_scale{solver.model.lr_scale}_h{solver.model.h}_steps{steps}_seed{args.seed}",
        job_type=args.tag,
        tags=[args.tag, args.experiment, args.model],
        config={
            "experiment": args.experiment, "model": args.model, "n_params": n_params, "d": exp.d, "T": exp.T, "N": exp.N, "u_init": exp.u_init, "u_ref": exp.u_ref,
            "steps": steps, "batch_size": batch_size, "lr": lr, "seed": args.seed,
            "lr_scale": solver.model.lr_scale, "hidden": solver.model.h, "dtype": "float32" if args.float32 else "float64",
            "results_file": f"results/{filename}.json",
        },
        mode=None if args.wandb else "disabled",
    )

    def relative_error(u):
        return abs(u - exp.u_ref) / abs(exp.u_ref)

    def log(step, metrics):
        run.log({**metrics, "relative_error": relative_error(metrics["u"])}, step=step)

    start = time.time()
    U, losses = solver.fit(lr, batch_size=batch_size, steps=steps, log_every=100, log=log)

    duration = time.time() - start

    errors = [relative_error(u) for u in U]

    # error on u(tn, Xn) along the paths, when the exact solution is known
    path_error = solver.path_error(exp.u_exact) if hasattr(exp, "u_exact") else None

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle(f"{args.experiment} | {args.model} | d={exp.d}, T={exp.T}, N={exp.N} | lr={lr_name}, batch size={batch_size}, steps={steps}, seed={args.seed}")

    # Estimated solution
    axes[0].plot(range(1, steps + 1), U, label="Deep BSDE")
    axes[0].axhline(exp.u_ref, label="Reference", color="red", linestyle="--", alpha=0.8)
    axes[0].set_ylabel(r"$u_\theta(0,\xi)$")
    axes[0].set_title("Estimated solution")
    axes[0].legend()

    # Relative approximation error
    axes[1].semilogy(range(1, steps + 1), errors)
    axes[1].set_ylabel("Relative error")
    axes[1].set_title("Relative approximation error")

    # Validation loss
    axes[2].semilogy(*zip(*losses))
    axes[2].set_ylabel("Loss")
    axes[2].set_title("Validation loss")

    for ax in axes:
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.3)

    plt.tight_layout()

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)


    fig.savefig(output_dir / f"{filename}.png", dpi=200, bbox_inches="tight")

    with open(output_dir / f"{filename}.json", "w") as file:  # read by compare.py
        json.dump({
            "experiment": args.experiment, "model": args.model, "seed": args.seed, "steps": steps, "batch_size": batch_size, "lr": lr,
            "model_args": model_args, "float32": args.float32, "tag": args.tag, "wandb_id": run.id, "u_ref": exp.u_ref, "n_params": n_params, "duration": duration, "path_error": path_error, "u": U, "losses": losses,
        }, file)

    print(f"Estimated solution: {U[-1]:.6f}")
    print(f"Reference solution: {exp.u_ref:.6f}")
    print(f"Relative error:     {errors[-1]:.4%}")
    if path_error is not None:
        print(f"Error along paths:  {path_error:.4%}")

    run.log({"figure": wandb.Image(fig)}, step=steps)
    if path_error is not None:
        run.summary["path_error"] = path_error
    run.finish()

    if args.show:
        plt.show()
