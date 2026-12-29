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
    parser.add_argument("--N", type=int, help="number of time steps")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)

    # only for the shared networks, by default the values of models.py
    parser.add_argument("--lr-scale", type=float, help="learning rate of the network, relative to the one of u(0, xi)")
    parser.add_argument("--hidden", type=int, help="width of the network")
    parser.add_argument("--payoff", choices=["value", "gradient", "skip"], help="use of g(x) in the network, see models.py")
    parser.add_argument("--scale-output", action="store_true", default=None, help="rescale the output of the network with the std of g")

    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant", help="cosine: from 3 lr to 0.03 lr")

    parser.add_argument("--u-init", choices=["random", "mean"], default="random", help="random: range of the experiment file, mean: mean of g(X_T)")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="log the run to Weights & Biases")
    parser.add_argument("--tag", default="manual", help="purpose of the run in Weights & Biases, e.g. search or final")
    parser.add_argument("--float32", action="store_true", help="about twice as fast, but the paper uses float64")

    args = parser.parse_args()

    exp = importlib.import_module(f"experiments.{args.experiment}")

    N = exp.N if args.N is None else args.N
    steps = exp.steps if args.steps is None else args.steps
    batch_size = exp.batch_size if args.batch_size is None else args.batch_size
    lr = exp.lr if args.lr is None else args.lr

    if isinstance(lr, (int, float)):
        lr_name = str(lr)
    else:
        lr = [(round(last_step * steps / exp.steps), value) for last_step, value in lr]  # keeps the decay when --steps is used
        lr_name = "-".join(f"{value}@{last_step}" for last_step, value in lr)

    model_args = {name: value for name, value in [("lr_scale", args.lr_scale), ("h", args.hidden), ("payoff", args.payoff), ("scale_output", args.scale_output)] if value is not None}
    if model_args and args.model == "separate":
        parser.error("--lr-scale, --hidden, --payoff and --scale-output are only for the shared networks")

    torch.manual_seed(args.seed)

    solver = DeepBSDE(N, exp.f, exp.g, exp.step, exp.xi.float() if args.float32 else exp.xi, exp.T, exp.d, u_init=exp.u_init, model=partial(MODELS[args.model], **model_args))
    if args.u_init == "mean":
        solver.start_from_mean()
    n_params = sum(p.numel() for p in solver.parameters())

    options = "".join(f"_{name}{value}" for name, value in model_args.items()) + ("_cosine" if args.schedule == "cosine" else "") + ("_umean" if args.u_init == "mean" else "") + ("_float32" if args.float32 else "")
    filename = f"{args.experiment}_{args.model}_d{exp.d}_T{exp.T}_N{N}_steps{steps}_bs{batch_size}_lr{lr_name}{options}_seed{args.seed}"

    # everything that defines the run, saved in W&B and in results/
    config = {
        "experiment": args.experiment, "model": args.model, "seed": args.seed,
        "d": exp.d, "T": exp.T, "N": N, "u_init": "mean" if args.u_init == "mean" else exp.u_init, "u_ref": exp.u_ref,
        "steps": steps, "batch_size": batch_size, "lr": lr,
        "lr_scale": solver.model.lr_scale, "hidden": solver.model.h, "payoff": solver.model.payoff, "scale_output": solver.model.scale_output, "schedule": args.schedule,
        "dtype": "float32" if args.float32 else "float64",
        "n_params": n_params,
    }

    run = wandb.init(
        project="deep-bsde",
        group=args.experiment,  # to compare the models on an experiment
        name=f"{args.experiment}_{args.model}_N{N}_lr{lr_name}_scale{solver.model.lr_scale}_h{solver.model.h}_steps{steps}"
             + ("_cosine" if args.schedule == "cosine" else "") + (f"_payoff-{args.payoff}" if args.payoff else "") + ("_scaled" if args.scale_output else "") + ("_umean" if args.u_init == "mean" else "") + f"_seed{args.seed}",
        job_type=args.tag,
        tags=[args.tag, args.experiment, args.model],
        config={**config, "results_file": f"results/{filename}.json"},
        mode=None if args.wandb else "disabled",
    )

    def relative_error(u):
        return abs(u - exp.u_ref) / abs(exp.u_ref)

    # the name of the experiment is a prefix, so that each experiment has its own section of charts in W&B
    run.define_metric("*", step_metric="training_step")

    def log(step, metrics):
        metrics = {**metrics, "relative_error": relative_error(metrics["u"])}
        run.log({"training_step": step, **{f"{args.experiment}/{name}": value for name, value in metrics.items()}})

    start = time.time()
    U, losses = solver.fit(lr, batch_size=batch_size, steps=steps, log_every=100, schedule=args.schedule, log=log)

    duration = time.time() - start

    errors = [relative_error(u) for u in U]

    # error on u(tn, Xn) along the paths, when the exact solution is known
    path_error = solver.path_error(exp.u_exact) if hasattr(exp, "u_exact") else None

    # was the gradient learned? 0 is no better than Z = 0, and 1 is a loss equal to 0
    test = solver.test()
    test["explained"] = 1 - test["test_loss"] / test["zero_loss"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    fig.suptitle(f"{args.experiment} | {args.model} | d={exp.d}, T={exp.T}, N={N} | lr={lr_name}, batch size={batch_size}, steps={steps}, seed={args.seed}")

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
        json.dump({**config, "tag": args.tag, "duration": duration, "path_error": path_error, **test, "u": U, "losses": losses}, file)

    print(f"Estimated solution: {U[-1]:.6f}")
    print(f"Reference solution: {exp.u_ref:.6f}")
    print(f"Relative error:     {errors[-1]:.4%}")
    if path_error is not None:
        print(f"Error along paths:  {path_error:.4%}")

    print(f"Variance explained: {test['explained']:.2%}")

    run.log({"training_step": steps, f"{args.experiment}/figure": wandb.Image(fig)})
    if path_error is not None:
        run.summary[f"{args.experiment}/path_error"] = path_error
    run.summary[f"{args.experiment}/explained"] = test["explained"]
    run.finish()

    if args.show:
        plt.show()
