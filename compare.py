"""
Compares the models, from the runs saved in results/ by main.py.

Prints a table, and saves results/comparison.png.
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


def load_runs(folder):
    """Returns runs[experiment][model], a list with one run per seed."""
    runs = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text())
        exp = importlib.import_module(f"experiments.{run['experiment']}")
        default = json.loads(json.dumps([exp.steps, exp.batch_size, exp.lr]))
        if [run["steps"], run["batch_size"], run["lr"]] == default and not run["model_args"] and not run["float32"]:
            run["error"] = np.abs(np.array(run["u"]) / run["u_ref"] - 1)
            runs[run["experiment"]][run["model"]].append(run)
    return runs


def steps_to_reach(error, threshold=0.01):
    """First step after which the error stays below the threshold."""
    above = np.flatnonzero(error >= threshold)
    if len(above) == 0:
        return 0
    return above[-1] + 2 if above[-1] + 1 < len(error) else np.nan


def summary(values, fmt):
    if any(value is None or np.isnan(value) for value in values):
        return "-"
    text = format(np.mean(values), fmt)
    return f"{text} ± {format(np.std(values, ddof=1), fmt)}" if len(values) > 1 else text


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compare the models on the runs of results/")
    parser.add_argument("--folder", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = load_runs(args.folder)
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
