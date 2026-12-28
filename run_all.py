"""
Runs all the experiments needed for the report: 7 equations, 6 configurations and 5 seeds.

The runs whose result is already in results/ are skipped, so the script can be stopped and launched again.

    uv run run_all.py --list                     # what is left to run
    uv run run_all.py --jobs 4                   # 4 runs at the same time
    uv run run_all.py --experiments hjb pricing  # only some equations
    uv run run_all.py --shard 0/3                # first third of the runs, to use 3 machines
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent

# name of the configuration -> options of main.py, name of the model, and options in the names of the result files
CONFIGS = {
    "separate": (["--model", "separate"], "separate", ""),
    "time_scalar": (["--model", "time_scalar"], "time_scalar", ""),
    "time_fourier": (["--model", "time_fourier"], "time_fourier", ""),
    "recurrent": (["--model", "recurrent"], "recurrent", ""),
    "cosine": (["--model", "time_scalar", "--schedule", "cosine"], "time_scalar", "_cosine"),
    "cosine_skip": (["--model", "time_scalar", "--schedule", "cosine", "--payoff", "skip"], "time_scalar", "_payoffskip_cosine"),
}

# from the fastest to the slowest
EXPERIMENTS = ["hjb", "pricing", "allen_cahn", "quadratic_gradient", "reaction_diffusion", "burgers_d50", "burgers_d20"]


def result_file(experiment, config, seed):
    """Same name as in main.py, with the parameters of the experiment file."""
    exp = importlib.import_module(f"experiments.{experiment}")
    _, model, options = CONFIGS[config]
    lr = exp.lr if isinstance(exp.lr, (int, float)) else "-".join(f"{value}@{last_step}" for last_step, value in exp.lr)
    return Path("results") / f"{experiment}_{model}_d{exp.d}_T{exp.T}_N{exp.N}_steps{exp.steps}_bs{exp.batch_size}_lr{lr}{options}_float32_seed{seed}.json"


def launch(run, threads):
    experiment, config, seed = run
    output = result_file(*run)
    log = Path("results/logs") / f"{output.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    with open(log, "w") as file:
        code = subprocess.run(
            [sys.executable, str(ROOT / "main.py"), experiment, *CONFIGS[config][0], "--seed", str(seed), "--float32", "--tag", "final"],
            stdout=file, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": str(threads)},
        ).returncode

    ok = code == 0 and output.exists()
    print(f"{'done' if ok else 'FAILED'} {experiment} {config} seed {seed} ({(time.time() - start) / 60:.1f} min)", flush=True)
    return ok


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run all the experiments of the report")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1, help="number of runs at the same time")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads of each run")
    parser.add_argument("--shard", default="0/1", help="i/n: only the runs i, i + n, i + 2n...")
    parser.add_argument("--list", action="store_true", help="only print the runs left")
    args = parser.parse_args()

    index, count = map(int, args.shard.split("/"))
    runs = [(experiment, config, seed) for experiment in args.experiments for seed in range(args.seeds) for config in args.configs]
    # the shard is chosen before looking at the results, so that it does not change when the script is launched again
    left = [run for run in runs[index::count] if not result_file(*run).exists()]
    print(f"{len(left)} runs left out of {len(runs[index::count])}", flush=True)

    if args.list:
        for run in left:
            print(*run)
    else:
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda run: launch(run, args.threads), left))
        sys.exit(0 if all(results) else 1)
