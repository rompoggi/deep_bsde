# Comparing models for the gradient

## Summary

1. **On four of the six equations, no network learned the gradient**, including the model of the paper. A gradient equal to zero gives about the same error on u(0, ξ). These equations cannot be used to rank the models.
2. **Starting from the known gradient at the final time, σᵀ∇g(x), solves this on HJB and the quadratic example.** The error is about 5 times smaller (0.04% and 0.02%).
3. **One network taking t as an input can replace the N - 1 networks of the paper.** It is as good on the gradient, and its size does not depend on N.
4. **A scheduled learning rate is worth using.** 1% error is reached about 3 times sooner on HJB, for all the models.
5. **A larger network does not help**, and a higher N only helps once the gradient is learned.

## What was compared

| Model | Idea |
| --- | --- |
| `separate` | Paper: one network per time step |
| `time_scalar` | One network, with t/T as an input |
| `time_fourier` | One network, with cos(kπt/T) and sin(kπt/T), k = 1, ..., 8 |
| `recurrent` | `time_fourier`, which also takes the previous gradient and predicts its change |

Options tested on `time_scalar`: width of the network (`--hidden`), scheduled learning rate (`--schedule cosine`, from 3 to 0.03 times the usual one), and use of g (`--payoff`).

3 seeds for the four models on the first four equations, 2 seeds for the options, and **only 1 seed on Burgers and reaction-diffusion**. `burgers_d20` was not run.

## Main results

Relative error on u(0, ξ), averaged over the last 10% of the training. "Zero gradient" means Z = 0 with the best possible u(0, ξ).

| Equation | Zero gradient | `separate` | `time_scalar` | `time_scalar`, scheduled | `time_scalar`, scheduled, `skip` |
| --- | --- | --- | --- | --- | --- |
| HJB | 0.22% | 0.22% | 0.20% | 0.23% | **0.04%** |
| Quadratic gradient | 0.12% | 0.06% | 0.09% | 0.11% | **0.02%** |
| Allen-Cahn | 0.17% | 0.40% | 0.22% | 0.23% | 0.17% |
| Pricing | 0.20% | 0.20% | 0.98% | 0.94% | 0.88% |
| Burgers, d = 50 | 4.03% | **0.17%** | 0.34% | 0.57% | 1.17% |
| Reaction-diffusion | 11.78% | 0.94% | 0.44% | **0.20%** | **0.20%** |

Part of the variance explained by the gradient (1 - loss / loss with a zero gradient). It measures whether the gradient was learned: 0% is no better than Z = 0.

| Equation | `separate` | `time_scalar`, scheduled | `time_scalar`, scheduled, `skip` |
| --- | --- | --- | --- |
| HJB | < 0 | 3% | **84%** |
| Quadratic gradient | < 0 | 2% | **82%** |
| Allen-Cahn | < 0 | < 0 | < 0 |
| Pricing | 0% | < 0 | **29%** |
| Burgers, d = 50 | 98% | 98% | 98% |
| Reaction-diffusion | 98% | 99% | 99% |

**Why a zero gradient works so well.** In dimension 100, |X| is almost the same on every path. When g depends on |x|, g(X) hardly varies, so its mean is enough to find u(0, ξ). The remaining signal is small, and hard to find in 100 dimensions.

## What worked

- **`--payoff skip`.** The network predicts Z = a σᵀ∇g(X) + correction, instead of Z from scratch.
- **Time as an input.** On the two equations where the gradient is learned, the loss falls much earlier than with `separate`, and the error along the paths is lower (6.9% instead of 9.3% on Burgers, 2.8% instead of 3.8% on reaction-diffusion).
- **A smaller learning rate for the network than for u(0, ξ)** (0.03 times). Without it, the network makes up for a wrong u(0, ξ) with a wrong gradient, and gets stuck.
- **The scheduled learning rate.** On HJB, 1% error is reached after about 330 steps instead of 980. At the end, u(0, ξ) is much less noisy. Exception: on Burgers, the decreasing rate of the paper is better.

## What did not work

- **A larger network** (512 or 1024 instead of 256). On HJB the error stays at 0.21%, and the loss does not change. The problem was finding the gradient, not representing it.
- **cos/sin(kt) instead of t.** No clear difference.
- **The previous gradient.** Faster on HJB and the quadratic example (where the gradient is not learned), but stuck on reaction-diffusion (4% error). It is also as slow as `separate`, because the time steps cannot be computed in parallel.
- **g(x), or g(x) and ∇g(x), as simple inputs.** No effect on pricing.

## Increasing N

![Error and size against N on HJB](figures/n_study.png)

| N = 100 on HJB, 4 threads | `separate` | `time_scalar` | `recurrent` |
| --- | --- | --- | --- |
| Parameters | 3,460,000 | 185,000 | 214,000 |
| Time per training step | 76 ms | 29 ms | 58 ms |

One network is indeed much cheaper for a large N. Without `skip`, more time steps do not help `separate` and `time_scalar`, because the error comes from the gradient. `recurrent` improves on HJB (0.20% to 0.07%), but gets worse on the quadratic example (0.10% to 0.21%). With `skip`, the error on HJB goes from 0.04% (N = 10 and 20) to 0.02% (N = 50 and 100).

## Open question: pricing

- The new models always consider that money has to be borrowed. This gives u = 21.09 instead of 21.30, the 1% error we observe.
- `separate` and the zero gradient are close to the reference, but they explain none of the variance: their good result does not come from a good gradient.
- `skip` learns a better gradient (29% of the variance), but u(0, ξ) does not get closer to the reference (21.11). We do not know if the remaining error on the gradient explains it.

## Limits

- 1 to 3 seeds: differences of about 0.1% should not be trusted, and neither should rankings on Burgers and reaction-diffusion.
- The learning rate of the network was chosen with 1 seed, mostly on Burgers.
- `skip` was only tested with `time_scalar` and the scheduled learning rate.
- The runs use float32, and the paper float64. On HJB with `separate`, the error is the same.

## Suggestions

1. **Use `time_scalar` with `--schedule cosine --payoff skip`**, except on Burgers, where `--schedule cosine` should be left out.
2. **Always compare with a zero gradient**, and look at the variance explained, not only at the error on u(0, ξ).
3. **Compare the models on Burgers and reaction-diffusion**, with 3 to 5 seeds, or on examples where g(X) really varies: a smaller d, or a g which does not depend on |x| only.
4. **Allen-Cahn**: use a smaller learning rate for the network. Its noise is larger than the gradient to learn.
5. **Pricing**: train `skip` longer, with larger batches, and compute an independent reference value.

## Reproducing

```bash
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --float32
uv run main.py hjb --model time_scalar --schedule cosine --payoff skip --N 50 --float32
uv run run_all.py --jobs 4  # all the runs with 5 seeds
uv run compare.py           # tables and figures
```

In Weights & Biases, the runs have the tags `final`, `size_schedule`, `payoff`, `N_study`, `search` and `float64_check`. Training curves of the four models:

![Error and validation loss during the training](figures/comparison.png)
