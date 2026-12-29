# Comparing models for the gradient

## Summary

1. **On four of the seven experiments, no network learns the gradient from scratch**, including the model of the paper. A gradient equal to zero gives about the same error on u(0, ξ). These equations (HJB, quadratic gradient, Allen-Cahn, pricing) cannot be used to rank the models.
2. **Starting from the known gradient at the final time, σᵀ∇g(x), solves this on HJB and the quadratic example.** The error is 7 and 5 times smaller than with the model of the paper (0.03% and 0.02%).
3. **One network taking t as an input can replace the N - 1 networks of the paper on some equations, not on all of them.** It is better on reaction-diffusion, as good on Burgers with d = 50, but much worse on Burgers with d = 20 (3% to 9% error instead of 0.4%). There, all the models need more time steps than the 80 of the paper.
4. **A low loss does not guarantee a good u(0, ξ).** On Burgers with d = 20, the shared networks have a lower loss than `separate`, and an error on u(0, ξ) about 10 times larger.
5. **The reference value of the pricing example, 21.299, is about 0.6% too high.** Lower and upper bounds give 21.17. This changes the ranking of the models.

## What was compared

| Configuration | Idea |
| --- | --- |
| `separate` | Paper: one network per time step |
| `time_scalar` | One network, with t/T as an input |
| `time_fourier` | One network, with cos(kπt/T) and sin(kπt/T), k = 1, ..., 8 |
| `recurrent` | `time_fourier`, which also takes the previous gradient and predicts its change |
| `cosine` | `time_scalar`, with a scheduled learning rate (from 3 to 0.03 times the usual one) |
| `cosine_skip` | `cosine`, which predicts Z = a σᵀ∇g(X) + correction instead of Z from scratch |

Each configuration was run with 5 seeds on the seven experiments: 210 runs. The values of each run are in [figures/runs.csv](figures/runs.csv).

## Main results

Relative error on u(0, ξ), averaged over the last 10% of the training. Mean ± standard deviation over the 5 seeds. "Zero gradient" means Z = 0 with the u(0, ξ) which minimises the loss.

| Equation | Zero gradient | `separate` | `time_scalar` | `time_fourier` | `recurrent` | `cosine` | `cosine_skip` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HJB | 0.25% | 0.21% ± 0.03% | 0.20% ± 0.02% | 0.20% ± 0.03% | 0.15% ± 0.02% | 0.22% ± 0.01% | **0.03% ± 0.01%** |
| Quadratic gradient | 0.11% | 0.09% ± 0.05% | 0.10% ± 0.03% | 0.11% ± 0.02% | 0.12% ± 0.03% | 0.11% ± 0.03% | **0.02% ± 0.01%** |
| Allen-Cahn | 0.07% | 0.39% ± 0.14% | 0.26% ± 0.07% | 0.17% ± 0.08% | 0.48% ± 0.22% | 0.20% ± 0.06% | 0.19% ± 0.09% |
| Pricing (see below) | 0.42% | 0.21% ± 0.06% | 0.94% ± 0.17% | 0.87% ± 0.10% | 0.94% ± 0.15% | 0.97% ± 0.09% | 0.88% ± 0.06% |
| Reaction-diffusion | 30.57% | 0.95% ± 0.02% | 0.43% ± 0.01% | 0.44% ± 0.01% | 4.03% ± 0.07% | **0.20% ± 0.00%** | **0.20% ± 0.02%** |
| Burgers, d = 50 | 4.59% | 0.37% ± 0.17% | 0.33% ± 0.04% | 1.15% ± 0.50% | 0.82% ± 0.48% | 0.50% ± 0.07% | 0.90% ± 0.32% |
| Burgers, d = 20 | 16.03% | **0.39% ± 0.16%** | 8.61% ± 5.31% | 3.48% ± 1.87% | 7.22% ± 12.33% | 5.61% ± 1.02% | 6.11% ± 3.38% |

Part of the variance explained by the gradient: 1 - loss / loss with a zero gradient, on 8192 new paths. It measures whether the gradient was learned: 0% is no better than Z = 0.

| Equation | `separate` | `time_scalar` | `time_fourier` | `recurrent` | `cosine` | `cosine_skip` |
| --- | --- | --- | --- | --- | --- | --- |
| HJB | -5% | 0% | 1% | 5% | 2% | **85%** |
| Quadratic gradient | -34% | -4% | -4% | -87% | 5% | **83%** |
| Allen-Cahn | -557% | -188% | -183% | -728% | -125% | -102% |
| Pricing | 0% | 2% | 2% | 2% | 2% | **28%** |
| Reaction-diffusion | 97% | 98% | 99% | 75% | 99% | 99% |
| Burgers, d = 50 | 98% | 98% | 98% | 99% | 98% | 98% |
| Burgers, d = 20 | 98% | 99% | 99% | 83% | 99% | 99% |

![Error and variance explained, for each seed](figures/summary.png)

Relative error along the paths, between Yₙ and u(tₙ, Xₙ), when the exact solution is known:

| Equation | `separate` | `time_scalar` | `time_fourier` | `recurrent` | `cosine` | `cosine_skip` |
| --- | --- | --- | --- | --- | --- | --- |
| Quadratic gradient | 2.7% ± 0.2% | 2.3% ± 0.0% | 2.3% ± 0.0% | 3.0% ± 0.2% | 2.1% ± 0.1% | **1.0% ± 0.0%** |
| Reaction-diffusion | 3.9% ± 0.2% | 2.8% ± 0.1% | 2.7% ± 0.1% | 9.9% ± 0.5% | **2.0% ± 0.0%** | **2.0% ± 0.0%** |
| Burgers, d = 50 | 9.1% ± 0.6% | **6.9% ± 0.0%** | 9.1% ± 0.4% | 7.4% ± 0.2% | 7.1% ± 0.3% | 9.2% ± 1.0% |
| Burgers, d = 20 | **11.6% ± 0.4%** | 13.6% ± 2.5% | 24.2% ± 3.0% | 23.1% ± 19.1% | 22.0% ± 3.1% | 28.1% ± 2.0% |

**Why a zero gradient works so well.** In dimension 100, |X| is almost the same on every path. When g depends on |x|, g(X) hardly varies, so its mean is enough to find u(0, ξ). The remaining signal is small, and hard to find in 100 dimensions.

**Burgers with d = 20.** This is the only experiment where the shared networks fail. Their final loss is lower than the one of `separate` (0.0019 instead of 0.0026), but u(0, ξ) is wrong by several percent. The next section studies this. One seed of `recurrent` also diverged during the training (29% error). Without it, its error is 1.7%.

## The shared networks on Burgers with d = 20

The error comes mostly from the time steps: with N = 320 instead of 80, the error of `time_scalar` goes from 8.6% to 2.8%. Why `separate` is less affected for the same N is still open.

**1. The gradient can erase the starting value.** On this equation, one step of the scheme is

Yₙ₊₁ = Yₙ - (Yₙ - (2+d)/(2d)) (ΣᵢZₙ,ᵢ) Δt + Zₙ·ΔWₙ

so a large ΣZ pulls Y towards the constant (2+d)/(2d) = 0.55, whatever u(0, ξ) is. The network can then correct the path in the later steps, and the loss does not depend on u(0, ξ) any more.

This is what we observe after 8000 steps at the first learning rate (1 seed). The last two columns show the loss when only u(0, ξ) is moved, with the trained gradient kept. The exact u(0, ξ) is 0.5, and the exact ΣZ₀ Δt is 0.062.

| Model | Learning rate of the network | u(0, ξ) | ΣZ₀ Δt | Loss | Loss at u(0, ξ) - 0.5 | Loss at u(0, ξ) + 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| `separate` | 1 × | 0.573 | 0.066 | 0.0069 | 0.0136 | 0.0142 |
| `time_scalar` | 0.03 × | 0.592 | 0.077 | 0.0024 | 0.0083 | 0.0080 |
| `time_scalar` | 1 × | 2.160 | 0.425 | 0.0023 | 0.0023 | 0.0025 |

In the last line, u(0, ξ) is 4 times too large, and the loss does not see it. The faster the network learns, the worse it is: with 12,000 steps and a learning rate of 0.03, 0.1, 0.3 and 1 times the one of u(0, ξ), we get u(0, ξ) = 0.64, 1.53, 2.30 and 2.39, all with 98.6% to 98.8% of the variance explained.

This is clear with a large learning rate. With the one of the main results (0.03 ×), the loss still depends on u(0, ξ), so this effect alone does not explain the error.

**2. The exact solution does not minimise the loss.** With the exact u(0, ξ) and the exact gradient, the loss is not 0 but 0.0022 for N = 80, because of the time steps. The shared networks reach 0.0019: they fit the errors of the scheme. Nothing then forces u(0, ξ) to be exact. The effect disappears when N increases (5 seeds, exact u(0, ξ) = 0.5):

| N | Loss of the exact solution | Loss of `time_scalar` | u(0, ξ), `time_scalar` | Error, `time_scalar` | Error, `separate` |
| --- | --- | --- | --- | --- | --- |
| 20 | 0.0098 | 0.0065 | 3.305 | 561% ± 14% | 34.9% ± 4.3% |
| 40 | 0.0045 | 0.0036 | 0.642 | 28.4% ± 1.9% | 21.5% ± 7.8% |
| 80 (paper) | 0.0022 | 0.0019 | 0.543 | 8.6% ± 5.3% | 0.4% ± 0.2% |
| 160 | 0.0011 | 0.0010 | 0.540 | 8.0% ± 3.3% | 1.3% ± 0.6% |
| 320 | 0.0005 | 0.0005 | 0.514 | 2.8% ± 1.2% | not run |

- With N = 20, `time_scalar` erases u(0, ξ), which stays close to its initial value (between 2 and 4).
- The error of `time_scalar` along the paths is about halved each time N is doubled: 25%, 14%, 7% and 4% from N = 40 to 320.
- `separate` also fails for a small N. The mean of u(0, ξ) goes from 0.33 to 0.61, 0.50 and 0.49, so its very small error with N = 80 may be partly a compensation of errors: it is larger with N = 160.
- Between N = 80 and 160, the error of `time_scalar` does not clearly decrease, and it stays larger than the one of `separate`. The time steps do not explain this difference.

**What did not work: starting from the mean of g(X_T)** (`--u-init mean`). u(0, ξ) is initialised between 2 and 4, as in the authors' code, while g is between 0 and 1. We thought that the network learned to erase this wrong value. A short training with 1 seed looked good (u(0, ξ) = 0.510 after 8000 steps), but the full training with 5 seeds does not confirm it:

| Error on u(0, ξ) | `separate` | `time_scalar` | `time_fourier` | `recurrent` |
| --- | --- | --- | --- | --- |
| d = 20, usual start | 0.39% ± 0.16% | 8.61% ± 5.31% | 3.48% ± 1.87% | 7.22% ± 12.33% |
| d = 20, start from the mean | 0.55% ± 0.29% | 11.41% ± 2.28% | 5.17% ± 0.56% | 51.34% ± 48.07% |
| d = 50, usual start | 0.37% ± 0.17% | 0.33% ± 0.04% | - | - |
| d = 50, start from the mean | 0.51% ± 0.46% | 0.21% ± 0.05% | - | - |

u(0, ξ) starts close to 0.5, then moves away from it while the loss hardly decreases. The starting value is not the cause of the error.

`main.py` also saves `start_sensitivity`, the effect of u(0, ξ) on Y_N for a fixed gradient. It is close to 0 when the starting value is erased (0.001 with N = 20). It does not compare the models for a given N: with N = 80, it is 0.10 for `separate` (0.4% error) and 0.08 for `time_scalar` (8.6% error).

## What worked

- **`--payoff skip`.** The network predicts Z = a σᵀ∇g(X) + correction, instead of Z from scratch.
- **Time as an input, on reaction-diffusion and Burgers with d = 50.** On reaction-diffusion, the error on u(0, ξ) is halved (0.43% instead of 0.95%). On Burgers with d = 50 it is the same, and the error along the paths is lower (6.9% instead of 9.1%).
- **A smaller learning rate for the network than for u(0, ξ)** (0.03 times). Without it, the network makes up for a wrong u(0, ξ) with a wrong gradient, and gets stuck.
- **The scheduled learning rate, on reaction-diffusion.** It halves the error again (0.20%). On HJB, 1% error is reached after about 330 steps instead of 980 (earlier runs), but the final error is the same. On Burgers with d = 50, the decreasing rate of the paper is better.

## What did not work

- **A larger network** (512 or 1024 instead of 256). On HJB the error stays at 0.21%, and the loss does not change. The problem was finding the gradient, not representing it.
- **cos/sin(kt) instead of t.** Better on Burgers with d = 20 and worse with d = 50. No clear difference elsewhere.
- **The previous gradient.** Slightly better on HJB, but stuck on reaction-diffusion (4% error with all the seeds), and unstable on Burgers with d = 20. It is also slow, because the time steps cannot be computed in parallel.
- **g(x), or g(x) and ∇g(x), as simple inputs.** No effect on pricing.

## Increasing N

This study comes from earlier runs, with fewer seeds than the main results.

![Error and size against N on HJB](figures/n_study.png)

| N = 100 on HJB, 4 threads | `separate` | `time_scalar` | `recurrent` |
| --- | --- | --- | --- |
| Parameters | 3,460,000 | 185,000 | 214,000 |
| Time per training step | 76 ms | 29 ms | 58 ms |

One network is indeed much cheaper for a large N. Without `skip`, more time steps do not help `separate` and `time_scalar`, because the error comes from the gradient. `recurrent` improves on HJB (0.20% to 0.07%), but gets worse on the quadratic example (0.10% to 0.21%). With `skip`, the error on HJB goes from 0.04% (N = 10 and 20) to 0.02% (N = 50 and 100).

## The reference value of pricing

The exact solution is not known. The paper uses u = 21.299, the mean of a multilevel Picard method whose standard deviation is 0.467 over 10 runs ([Table 6](https://arxiv.org/abs/1708.03223)). The standard error of this mean is about 0.15, so a value of 21.17 is compatible with it, and it is too noisy to measure errors below 1%.

We computed bounds in another way ([pricing_reference.py](pricing_reference.py)). The equation is the one of a control problem, where the interest rate is chosen at each time to maximise the price:

- **Lower bound:** the price obtained with a given strategy.
- **Upper bound:** the best rates are chosen on each path knowing the future, after subtracting a martingale. This is the [dual method for BSDEs](https://arxiv.org/abs/1310.3694).

Both would be equal with the martingale of the exact solution. When money is always borrowed, the equation is linear, and its solution (21.093) is an integral in dimension 1. We use it, with a small correction fitted on separate paths, to build the martingale.

| Time steps N | Lower bound | Upper bound |
| --- | --- | --- |
| 10 | 21.1533 ± 0.0008 | 21.1535 ± 0.0008 |
| 20 | 21.1622 ± 0.0010 | 21.1628 ± 0.0012 |
| 40 | 21.1666 ± 0.0008 | 21.1677 ± 0.0009 |
| 80 | 21.1688 ± 0.0011 | 21.1710 ± 0.0014 |

(± is a 95% confidence interval.) The bounds are for the equation discretised with N steps. The difference is halved when N is doubled, which gives **u(0, ξ) ≈ 21.17**. The lower bounds also hold for the PDE. For the upper bounds, the limit when N increases is an extrapolation, but 21.299 is about 30 times further than the last change.

**Checks.** The same code can be compared to a finite difference solution of the PDE in small dimension. We start from x = 130, where the difference between the two rates matters:

| Dimension | Money always borrowed | Bounds (limit in N) | Finite differences |
| --- | --- | --- | --- |
| 1 | 11.045 | 11.149 | 11.150 |
| 2 | 15.335 | 15.574 | 15.574 |
| 3 | 16.847 | 17.259 | 17.259 |

In dimension 100, a simulation which does not use this code (the stocks follow the chosen rate, and the strategy is learned by a small network) gives at least 21.160 ± 0.002 for N = 20, close to the bounds. No strategy we tried is close to 21.299. The method of the original paper also gives less than 21.299: 21.217 on average, with a standard deviation of 0.043 (Table 3).

This changes the ranking. The average estimates of u(0, ξ) are:

| | `separate` | `time_scalar` | `time_fourier` | `recurrent` | `cosine` | `cosine_skip` |
| --- | --- | --- | --- | --- | --- | --- |
| u(0, ξ) | 21.255 | 21.099 | 21.114 | 21.100 | 21.093 | 21.111 |
| Distance to 21.299 | 0.21% | 0.94% | 0.87% | 0.94% | 0.97% | 0.88% |
| Distance to 21.17 | 0.40% | 0.34% | 0.27% | 0.33% | 0.36% | 0.28% |

- With a zero gradient, the best constant is exp(-Rˡ T) E[g(X)] = 21.305. It is close to 21.299 by coincidence: `separate` looks accurate because it learns almost no gradient.
- The shared networks stay close to the linear solution, where money is always borrowed.

## Limits

- 5 seeds: the ± are standard deviations, and differences of the same size should not be trusted.
- The loss with a zero gradient is measured on 8192 paths. On pricing, this gives u = 21.39 instead of the exact 21.305, so its error in the first table is not precise.
- The learning rate of the network was chosen with 1 seed, mostly on Burgers with d = 50.
- `skip` was only tested with `time_scalar` and the scheduled learning rate.
- The study of N, the larger networks, and g(x) as an input come from earlier runs, with 1 to 3 seeds.
- The runs use float32, and the paper float64. On HJB with `separate`, the error is the same.

## Suggestions

1. **Use `time_scalar` with `--schedule cosine --payoff skip`** on HJB, the quadratic example and reaction-diffusion, and **`separate` on Burgers**.
2. **Always compare with a zero gradient**, and look at the variance explained, not only at the error on u(0, ξ).
3. **Burgers with d = 20**: use more than 80 time steps, or a more precise scheme for Y, and compare the loss to the one of the exact solution. Run `separate` with N = 320.
4. **Allen-Cahn**: use a smaller learning rate for the network. Its noise is larger than the gradient to learn.
5. **Pricing**: compare the models to 21.17 instead of 21.299.

## Reproducing

```bash
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --float32
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --N 50 --float32
uv run run_all.py --jobs 4  # all the runs with 5 seeds
uv run compare.py           # tables and figures
uv run pricing_reference.py # bounds on the pricing example
```

Training curves of the four models, from earlier runs with 1 to 3 seeds and without Burgers d = 20:

![Error and validation loss during the training](figures/comparison.png)
