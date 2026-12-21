# Deep learning-based BSDE solver

Romain Poggi, Aymeric Sabrié, Thomas Turkieh (equal contributions)

PyTorch implementation of [Deep learning-based numerical methods for high-dimensional parabolic partial differential equations and backward stochastic differential equations](https://arxiv.org/abs/1706.04702).

## Usage

Install [uv](https://docs.astral.sh/uv/) and run the Allen–Cahn experiment.

```bash
uv run main.py
```

Custom parameters and available options:

```bash
uv run main.py --steps 4000 --batch-size 64 --lr 5e-4 --seed 0
uv run main.py --help
```

Figures are saved in `results/`. Use `--show` to display them.