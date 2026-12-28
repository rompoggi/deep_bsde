# Comparing models for the gradient

## Summary

1. **On four of the seven experiments, no network learns the gradient from scratch**, including the model of the paper. A gradient equal to zero gives about the same error on u(0, ξ). These equations (HJB, quadratic gradient, Allen-Cahn, pricing) cannot be used to rank the models.
2. **Starting from the known gradient at the final time, σᵀ∇g(x), solves this on HJB and the quadratic example.** The error is 7 and 5 times smaller than with the model of the paper (0.03% and 0.02%).
3. **One network taking t as an input can replace the N - 1 networks of the paper on some equations, not on all of them.** It is better on reaction-diffusion, as good on Burgers with d = 50, but much worse on Burgers with d = 20 (3% to 9% error instead of 0.4%).
4. **A low loss does not guarantee a good u(0, ξ).** On Burgers with d = 20, the shared networks have a lower loss than `separate`, and an error on u(0, ξ) about 10 times larger.
5. **The reference value of the pricing example is not precise enough** to compare the models. It is probably about 0.6% too high.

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

**Burgers with d = 20.** This is the only experiment where the shared networks fail. Their final loss is lower than the one of `separate` (0.0019 instead of 0.0026), but u(0, ξ) is wrong by several percent. With `time_scalar`, the error stops at about 14% after 10,000 steps, while the learning rate is still at its highest, so the decrease of the learning rate is not the cause. A possible reason is that a wrong gradient makes up for a wrong u(0, ξ). We did not test it. One seed of `recurrent` also diverged during the training (29% error). Without it, its error is 1.7%.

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

The exact solution is not known. The paper uses u = 21.299, the mean of a multilevel Picard method whose standard deviation is 0.467 ([Table 6](https://arxiv.org/abs/1708.03223)). This is too noisy to measure errors below 1%.

We estimated the value in another way. When money is always borrowed, the equation is linear, and its solution (21.093) and gradient are integrals in dimension 1. Lending when it is better only adds a small correction:

| Estimate of u(0, ξ) | Value | 95% interval |
| --- | --- | --- |
| Lower bound, from a strategy | 21.161 | ± 0.004 |
| Linear solution and first correction | 21.163 | ± 0.004 |
| Upper bound, from a dual method, N = 20 | 21.205 | ± 0.007 |

So 21.299 is probably about 0.6% too high. **This is still provisional**: the upper bound holds for the equation discretised with N = 20, and it gets looser for a larger N.

This changes the ranking. The average estimates of u(0, ξ) are:

| | `separate` | `time_scalar` | `time_fourier` | `recurrent` | `cosine` | `cosine_skip` |
| --- | --- | --- | --- | --- | --- | --- |
| u(0, ξ) | 21.255 | 21.099 | 21.114 | 21.100 | 21.093 | 21.111 |
| Distance to 21.299 | 0.21% | 0.94% | 0.87% | 0.94% | 0.97% | 0.88% |
| Distance to 21.163 | 0.43% | 0.30% | 0.23% | 0.30% | 0.33% | 0.24% |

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
3. **Burgers with d = 20**: find why u(0, ξ) gets stuck with the shared networks, first with other learning rates (`--lr-scale`).
4. **Allen-Cahn**: use a smaller learning rate for the network. Its noise is larger than the gradient to learn.
5. **Pricing**: confirm the new reference value with a tighter upper bound.

## Reproducing

```bash
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --float32
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --N 50 --float32
uv run run_all.py --jobs 4  # all the runs with 5 seeds
uv run compare.py           # tables and figures
```

Training curves of the four models, from earlier runs with 1 to 3 seeds and without Burgers d = 20:

![Error and validation loss during the training](figures/comparison.png)
