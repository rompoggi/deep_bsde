"""
Compares the configurations of run_all.py, from the runs saved in results/ by main.py.

Prints the tables of the report, and saves summary.png, training.png and runs.csv (one line per run) in results/.
Only the runs with the parameters of the experiment files are used.
"""
import argparse
import csv
import importlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

from models import MODELS
from run_all import CONFIGS, EXPERIMENTS

# options of each configuration, as saved by main.py
OPTIONS = {
    "separate": {"model": "separate"},
    "time_scalar": {"model": "time_scalar"},
    "time_fourier": {"model": "time_fourier"},
    "recurrent": {"model": "recurrent"},
    "cosine": {"model": "time_scalar", "schedule": "cosine"},
    "cosine_skip": {"model": "time_scalar", "schedule": "cosine", "payoff": "skip"},
}
assert list(OPTIONS) == list(CONFIGS)

# configurations of the figure of the training curves
CURVES = {"separate": "#257de0", "time_scalar": "#f47230", "cosine_skip": "#00b894"}

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def expected_config(name, config):
    """Parameters of a run launched by run_all.py."""
    exp = importlib.import_module(f"experiments.{name}")
    options = {"schedule": "constant", "payoff": "none", "scale_output": False, **OPTIONS[config]}
    if options["model"] == "separate":
        options.update(hidden=exp.d + 10, lr_scale=1.0)
    else:
        options.update({key: MODELS[options["model"]].keywords[arg] for key, arg in [("hidden", "h"), ("lr_scale", "lr_scale")]})
    options.update({key: getattr(exp, key) for key in ["d", "T", "N", "u_init", "steps", "batch_size", "lr"]})
    return json.loads(json.dumps(options))  # tuples become lists, as in the saved files


def load_runs(folder, dtype):
    """Returns runs[experiment][config], a list with one run per seed."""
    expected = {(name, config): expected_config(name, config) for name in EXPERIMENTS for config in CONFIGS}
    runs = defaultdict(lambda: defaultdict(list))
    ignored = 0
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        found = [config for config in CONFIGS if (run["experiment"], config) in expected and run["dtype"] == dtype and "explained" in run
                 and all(run.get(key) == value for key, value in expected[run["experiment"], config].items())]
        if not found:
            ignored += 1
            continue
        run["errors"] = np.abs(np.array(run["u"]) / run["u_ref"] - 1)
        last = len(run["u"]) // 10
        run["error"] = run["errors"][-last:].mean()  # over the last 10% of the training, because u(0, xi) is noisy
        run["final_u"] = np.mean(run["u"][-last:])
        run["zero_error"] = abs(run["zero_u"] / run["u_ref"] - 1)
        runs[run["experiment"]][found[0]].append(run)
    if ignored:
        print(f"{ignored} files with other parameters were ignored\n")
    return runs


def summary(runs, key, fmt):
    """Mean and standard deviation over the seeds."""
    values = [run[key] for run in runs]
    if not values or any(value is None or np.isnan(value) for value in values):
        return "-"
    text = format(np.mean(values), fmt)
    return f"{text} ± {format(np.std(values, ddof=1), fmt)}" if len(values) > 1 else text


def print_table(title, runs, key, fmt, zero_key=None):
    print(f"{title}\n\n| Equation | {'Zero gradient | ' if zero_key else ''}{' | '.join(f'`{config}`' for config in CONFIGS)} |")
    print("| --- " * (len(CONFIGS) + 1 + bool(zero_key)) + "|")
    for name, configs in runs.items():
        zero = [summary([seeds[0] for seeds in configs.values()][:1], zero_key, fmt)] if zero_key else []
        print(f"| {name} | " + " | ".join(zero + [summary(configs[config], key, fmt) for config in CONFIGS]) + " |")
    print()


def save_csv(runs, path):
    columns = ["error", "final_u", "explained", "path_error"]
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["experiment", "config", "seed", *columns])
        for name, configs in runs.items():
            for config in CONFIGS:
                for run in sorted(configs[config], key=lambda run: run["seed"]):
                    values = ["" if run[column] is None else f"{run[column]:.5g}" for column in columns]
                    writer.writerow([name, config, run["seed"], *values])


def style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(which="both", colors=MUTED, length=0)


def plot_summary(runs, path):
    """One dot per seed: error on u(0, xi), and part of the variance explained by the gradient."""
    fig, axes = plt.subplots(2, len(runs), figsize=(2.6 * len(runs) + 1.4, 6), squeeze=False, sharey=True)
    positions = np.arange(len(CONFIGS))[::-1]

    for column, (name, configs) in enumerate(runs.items()):
        zero_error = next(iter(configs.values()))[0]["zero_error"]
        for ax, key, zero in [(axes[0, column], "error", zero_error), (axes[1, column], "explained", 0)]:
            for y, config in zip(positions, CONFIGS):
                values = np.array([run[key] for run in configs[config]])
                if not len(values):
                    continue
                if key == "explained" and values.mean() < -0.25:  # out of the figure: an arrow and the mean
                    ax.annotate(f"mean {values.mean():.0%}", xy=(-0.24, y), xytext=(0.06, y), color=MUTED, fontsize=9, va="center",
                                arrowprops={"arrowstyle": "->", "color": MUTED}, zorder=5)
                    continue
                ax.scatter(values, np.full(len(values), y), s=36, color="#257de0", alpha=0.45, linewidth=0, zorder=3)
                ax.plot([values.mean()] * 2, [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
            ax.axvline(zero, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
            style(ax)
            ax.grid(axis="y", visible=False)
        axes[0, column].set_xscale("log")
        axes[0, column].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
        axes[0, column].xaxis.set_major_locator(LogLocator(numticks=5))
        axes[0, column].xaxis.set_minor_formatter(NullFormatter())
        axes[0, column].set_title(name, color=INK, fontsize=11)
        axes[1, column].set_xlim(-0.25, 1.05)
        axes[1, column].set_xticks([0, 0.5, 1])
        axes[1, column].xaxis.set_major_formatter(PercentFormatter(1))

    for ax in axes[:, 0]:
        ax.set_yticks(positions, CONFIGS, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=4)
    for row, offset, text in zip(axes, [0.065, 0.02], ["Relative error on $u(0, \\xi)$ (lower is better)", "Variance explained by the gradient (higher is better)"]):
        box = row[0].get_position()
        fig.text(0.01, box.y1 + offset, text, color=INK, fontsize=12, fontweight="bold")
    handles = [plt.Line2D([], [], color="#257de0", marker="o", linestyle="", alpha=0.45), plt.Line2D([], [], color=INK, linewidth=2),
               plt.Line2D([], [], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))]
    fig.legend(handles, ["one seed", "mean", "zero gradient"], loc="upper right", ncol=3, frameon=False)
    fig.savefig(path, dpi=200)


def plot_training(runs, path):
    """Error and validation loss during the training: mean over the seeds, and range between the lowest and the highest seed."""
    fig, axes = plt.subplots(2, len(runs), figsize=(3.2 * len(runs), 6), squeeze=False, sharex="col")
    for column, (name, configs) in enumerate(runs.items()):
        for config, color in CURVES.items():
            seeds = configs[config]
            if not seeds:
                continue
            errors = np.array([run["errors"] for run in seeds])
            window = max(1, errors.shape[1] // 100)  # one point is the mean of 1% of the training
            errors = errors[:, :errors.shape[1] // window * window].reshape(len(seeds), -1, window).mean(axis=2)
            losses = np.array([run["losses"] for run in seeds])
            for ax, x, y in [(axes[0, column], (np.arange(errors.shape[1]) + 0.5) * window, errors), (axes[1, column], losses[0, :, 0], losses[:, :, 1])]:
                ax.semilogy(x, y.mean(axis=0), color=color, linewidth=2)
                ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=color, alpha=0.15, linewidth=0)
        axes[0, column].set_title(name, color=INK, fontsize=11)
        axes[1, column].set_xlabel("Training step", color=MUTED)
        for ax in axes[:, column]:
            style(ax)
            ax.locator_params(axis="x", nbins=4)
    axes[0, 0].set_ylabel(r"Relative error on $u(0, \xi)$", color=INK)
    axes[1, 0].set_ylabel("Validation loss", color=INK)
    fig.legend([plt.Line2D([], [], color=color, linewidth=2) for color in CURVES.values()], CURVES, loc="upper center", ncol=len(CURVES), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare the configurations on the runs of results/")
    parser.add_argument("--folder", type=Path, default=Path("results"))
    parser.add_argument("--float64", action="store_true", help="use the runs launched without --float32")
    args = parser.parse_args()

    found = load_runs(args.folder, "float64" if args.float64 else "float32")
    if not found:
        parser.exit(1, f"No complete run in {args.folder}/\n")
    runs = {name: found[name] for name in EXPERIMENTS if name in found}

    for name, configs in runs.items():
        print(f"{name}: " + ", ".join(f"{config} {len(configs[config])}" for config in CONFIGS))
    print("\nMean ± standard deviation over the seeds.\n")

    print_table("Relative error on u(0, xi), last 10% of the training", runs, "error", ".2%", "zero_error")
    print_table("Estimate of u(0, xi), last 10% of the training", runs, "final_u", ".4f", "zero_u")
    print_table("Variance explained by the gradient", runs, "explained", ".0%")
    print_table("Error along the paths", {name: configs for name, configs in runs.items() if next(iter(configs.values()))[0]["path_error"] is not None}, "path_error", ".1%")
    print_table("Duration (s)", runs, "duration", ".0f")

    save_csv(runs, args.folder / "runs.csv")
    plot_summary(runs, args.folder / "summary.png")
    plot_training(runs, args.folder / "training.png")
