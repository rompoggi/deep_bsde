"""
Compares the models, from the runs saved in results/ by main.py.

Prints a table, and saves results/comparison.png and results/summary.png.
Only the runs with the parameters of the experiment files are used.
"""
import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from models import MODELS

COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))


# options added later, missing in the first saved files
DEFAULT_OPTIONS = {"payoff": "none", "scale_output": False, "schedule": "constant"}


def expected_config(name, model):
    """Parameters of a run launched without changing the experiment file and the model."""
    exp = importlib.import_module(f"experiments.{name}")
    config = {key: getattr(exp, key) for key in ["d", "T", "N", "u_init", "steps", "batch_size", "lr"]}
    if model == "separate":
        config.update(hidden=exp.d + 10, lr_scale=1.0)
    else:
        config.update(hidden=MODELS[model].keywords["h"], lr_scale=MODELS[model].keywords["lr_scale"])
    config.update(DEFAULT_OPTIONS)
    return json.loads(json.dumps(config))  # tuples become lists, as in the saved files


def load_runs(folder, dtype):
    """Returns runs[experiment][model], a list with one run per seed."""
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*.json")):
        run = {**DEFAULT_OPTIONS, **json.loads(path.read_text())}
        try:
            expected = {**expected_config(run["experiment"], run["model"]), "dtype": dtype}
        except (ModuleNotFoundError, KeyError):
            print(f"Skipped {path.name}: unknown experiment or model")
            continue
        if all(run.get(key) == value for key, value in expected.items()):
            run["error"] = np.abs(np.array(run["u"]) / run["u_ref"] - 1)
            runs[run["experiment"]][run["model"]].append(run)
    return runs


def steps_to_reach(error, threshold=0.01):
    """First step after which the error stays below the threshold."""
    above = np.flatnonzero(~(error < threshold))  # also true for nan
    if len(above) == 0:
        return 0
    return above[-1] + 2 if above[-1] + 1 < len(error) else np.nan


# rows of results/summary.png: the models, and the options --schedule cosine and --payoff skip
SUMMARY = {**{model: (model, {}) for model in MODELS},
           "cosine": ("time_scalar", {"schedule": "cosine"}),
           "cosine_skip": ("time_scalar", {"schedule": "cosine", "payoff": "skip"})}


def plot_summary(folder, dtype):
    """One dot per run: error over the last 10% of the training, and variance explained by the gradient."""
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*.json")):
        run = {**DEFAULT_OPTIONS, **json.loads(path.read_text())}
        for label, (model, options) in SUMMARY.items():
            if run["model"] == model and "explained" in run:
                expected = {**expected_config(run["experiment"], model), **options, "dtype": dtype}
                if all(run.get(key) == value for key, value in expected.items()):
                    error = np.abs(np.array(run["u"][-(len(run["u"]) // 10):]) / run["u_ref"] - 1).mean()
                    runs[run["experiment"]][label].append((error, run["explained"], abs(run["zero_u"] / run["u_ref"] - 1)))
    if not runs:
        return

    fig, axes = plt.subplots(2, len(runs), figsize=(2.6 * len(runs) + 1.4, 6), squeeze=False, sharey=True)
    for column, (experiment, labels) in enumerate(runs.items()):
        zero_error = next(iter(labels.values()))[0][2]
        for ax, index, zero in [(axes[0, column], 0, zero_error), (axes[1, column], 1, 0)]:
            for y, label in enumerate(reversed(SUMMARY)):
                values = np.array([run[index] for run in labels[label]])
                if len(values) == 0:
                    continue
                if index == 1 and values.mean() < -0.25:
                    ax.text(-0.24, y, f"← mean {values.mean():.0%}", va="center", fontsize=9)
                    continue
                ax.scatter(values, np.full(len(values), y), color=COLORS["separate"], alpha=0.45, linewidth=0)
                ax.plot([values.mean()] * 2, [y - 0.28, y + 0.28], color="black", linewidth=2)
            ax.axvline(zero, color="gray", linestyle="--", linewidth=1.5)
            ax.grid(axis="x", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, column].set_xscale("log")
        axes[0, column].set_title(experiment)
        axes[0, column].set_xlabel(r"Relative error on $u(0,\xi)$")
        axes[1, column].set_xlim(-0.25, 1.05)
        axes[1, column].set_xlabel("Variance explained")
    axes[0, 0].set_yticks(range(len(SUMMARY)), reversed(SUMMARY))
    fig.tight_layout()
    fig.savefig(folder / "summary.png", dpi=200)


def summary(values, fmt):
    if any(value is None or np.isnan(value) for value in values):
        return "-"
    text = format(np.mean(values), fmt)
    return f"{text} ± {format(np.std(values, ddof=1), fmt)}" if len(values) > 1 else text


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare the models on the runs of results/")
    parser.add_argument("--folder", type=Path, default=Path("results"))
    parser.add_argument("--float32", action="store_true", help="use the runs launched with --float32")
    args = parser.parse_args()

    runs = load_runs(args.folder, "float32" if args.float32 else "float64")
    if not runs:
        parser.exit(1, f"No complete run in {args.folder}/\n")

    print("| Experiment | Model | Parameters | Seeds | Error on u(0, xi) | Steps to stay below 1% | Validation loss | Error along paths |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")

    fig, axes = plt.subplots(2, len(runs), figsize=(4 * len(runs), 6.5), squeeze=False, sharex="col")

    for column, (experiment, models) in enumerate(runs.items()):
        for model in MODELS:
            if model not in models:
                continue
            seeds = models[model]

            print(f"| {experiment} | {model} | {seeds[0]['n_params']:,} | {len(seeds)}"
                  f" | {summary([run['error'][-1] for run in seeds], '.2%')}"
                  f" | {summary([steps_to_reach(run['error']) for run in seeds], '.0f')}"
                  f" | {summary([run['losses'][-1][1] for run in seeds], '.2e')}"
                  f" | {summary([run['path_error'] for run in seeds], '.2%')} |")

            errors = np.array([run["error"] for run in seeds])
            losses = np.array([run["losses"] for run in seeds])
            curves = [(np.arange(1, errors.shape[1] + 1), errors), (losses[0, :, 0], losses[:, :, 1])]

            for ax, (x, y) in zip(axes[:, column], curves):
                ax.semilogy(x, y.mean(axis=0), color=COLORS[model], linewidth=1.5, label=model)
                if len(seeds) > 1:
                    ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=COLORS[model], alpha=0.15, linewidth=0)

        axes[0, column].set_title(experiment)
        axes[1, column].set_xlabel("Training step")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)

    axes[0, 0].set_ylabel(r"Relative error on $u(0,\xi)$")
    axes[1, 0].set_ylabel("Validation loss")

    handles = [plt.Line2D([], [], color=COLORS[model], linewidth=2, label=model) for model in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=len(MODELS), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.folder / "comparison.png", dpi=200)

    plot_summary(args.folder, "float32" if args.float32 else "float64")
