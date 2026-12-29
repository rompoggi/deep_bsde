# Deep learning-based BSDE solver

Romain Poggi, Aymeric Sabrié, Thomas Turkieh (equal contributions)

PyTorch implementation of [Deep learning-based numerical methods for high-dimensional parabolic partial differential equations and backward stochastic differential equations](https://arxiv.org/abs/1706.04702).

We reproduce the experiments of the paper, then compare six ways to approximate the gradient, with 5 seeds each (210 runs):

- Starting from the gradient of the final condition divides the error by 7 on HJB (0.03%) and by 5 on the quadratic gradient example (0.02%).
- A single network taking the time as an input can replace the N - 1 networks of the paper on reaction-diffusion and Burgers with d = 50, but not on Burgers with d = 20, where 80 time steps are not enough.
- On four of the seven experiments, no network learns the gradient from scratch: a gradient equal to zero gives about the same error. These equations cannot rank the models.
- The reference value of the pricing example, 21.299, is about 0.6% too high: lower and upper bounds give 21.17 (`pricing_reference.py`).

![Relative error and variance explained by the gradient, for each seed](figures/summary.png)

Details and limits are in [REPORT.md](REPORT.md).

## Usage

Install [uv](https://docs.astral.sh/uv/) and run an experiment of the paper:

```bash
uv run main.py allen_cahn
```

| Experiment | Section | d | T | N | Steps | Learning rate |
| --- | --- | --- | --- | --- | --- | --- |
| `allen_cahn` (default) | 4.2 | 100 | 0.3 | 20 | 4000 | 5e-4 |
| `hjb` | 4.3 | 100 | 1 | 20 | 2000 | 1e-2 |
| `pricing` | 4.4 | 100 | 0.5 | 20 | 4000 | 5e-3 |
| `burgers_d20` | 4.5 | 20 | 1 | 80 | 60000 | 1e-2, 1e-3, 1e-4 |
| `burgers_d50` | 4.5 | 50 | 0.2 | 30 | 30000 | 1e-2, 1e-3, 1e-4 |
| `quadratic_gradient` | 4.6 | 100 | 1 | 30 | 4000 | 5e-3 |
| `reaction_diffusion` | 4.7 | 100 | 1 | 30 | 24000 | 1e-2 |

Each experiment is a file of `experiments/`, containing the equation and all its parameters. To change an experiment, edit its file. To add one, copy a file: its name becomes available in `main.py`.

### Models

Each model approximates the gradient $Z_n = \sigma^\top \nabla_x u(t_n, X_n)$. They are defined in `models.py`, and chosen with `--model`:

```bash
uv run main.py hjb --model time_fourier
```

| Model | Description |
| --- | --- |
| `separate` (default) | Model of the paper: N - 1 networks, one per time step |
| `time_scalar` | One larger network for all the time steps, with t/T as an input |
| `time_fourier` | Same, with cos(kπt/T) and sin(kπt/T) for k = 1, ..., 8 instead of t/T |
| `recurrent` | Same as `time_fourier`, and also takes the previous gradient as an input, to predict the change of gradient |

The last three use layer norm and a fixed rescaling of X instead of batch norm. Their network is trained with a smaller learning rate than u(0, ξ) (`--lr-scale`, 0.03 or 0.1 by default): with the same one, they compensate a wrong u(0, ξ) with a wrong gradient, and the training gets stuck.

To compare the models on the runs launched by `run_all.py` (tables, `results/summary.png` and `results/training.png`):

```bash
uv run compare.py
```

Only the runs with the parameters of the experiment files and the default settings of the models are compared.

### Other parameters

Some parameters can also be changed from the command line:

```bash
uv run main.py hjb --N 50 --steps 1000 --batch-size 128 --lr 5e-3 --seed 1
uv run main.py hjb --model time_scalar --lr-scale 0.1 --hidden 512
uv run main.py hjb --schedule cosine  # learning rate from 3 lr to 0.03 lr
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip  # starts from the gradient of g, best on HJB
uv run main.py burgers_d20 --model time_scalar --u-init mean  # starts from the mean of g(X_T), instead of a random value
uv run main.py hjb --float32  # about twice as fast
uv run main.py --help
```

Each run saves its figure and its values in `results/`. Use `--show` to display the figure.

### Weights & Biases

Runs can be logged to [Weights & Biases](https://wandb.ai) (free account needed):

```bash
uv run wandb login  # only once
uv run main.py hjb --wandb
```

Runs go to the `deep-bsde` project. Each experiment has its own section of charts (`hjb/u`, `hjb/relative_error`...), and its own group. The name and the config of a run give all its parameters, and the file of `results/` it produced. Use `--tag` to say what a run is for (`search`, `final`...), and filter on it in W&B.

Logged values: u(0, ξ), relative error, training loss and learning rate at each step, validation loss every 100 steps, and the parameters and figure of the run.

To launch all the runs of the report (7 equations, 6 configurations, 5 seeds), or only the ones which are missing in `results/`:

```bash
uv run run_all.py --jobs 4
```

To average several seeds as in the paper:

```bash
for seed in 1 2 3 4 5; do uv run main.py hjb --wandb --seed $seed; done
```

Without an internet connection, or without an account yet, add `WANDB_MODE=offline` before the command, and upload the runs later with `uv run wandb sync wandb/offline-run-*`.

## Tests

```bash
uv run pytest
```

The tests check that the exact solutions satisfy their PDE, recompute the reference value of HJB, check the bounds on the pricing example, and run the solver on small problems with a known solution.

## License

[MIT](LICENSE)
