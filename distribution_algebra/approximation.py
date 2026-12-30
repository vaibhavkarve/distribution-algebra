#!/usr/bin/env python3
r"""Approximate a distribution by a simpler one, and measure how far off it is.

`normal_approx(X)` returns the `Normal` with the same mean and variance as `X`:

$$
X \approx \mathcal{N}\bigl(E[X], \mathrm{Var}(X)\bigr).
$$

By the central limit theorem this is close for sums of many independent terms:
`IrwinHall` with many terms, `Gamma` with a large shape, `Binomial` and `Poisson`
with large parameters. It is an approximation, not an exact rule, so it is never
applied implicitly. `ks_distance` measures the error.

```python
from distribution_algebra import Uniform, ks_distance, normal_approx

# The sum of 12 Uniform(0, 1), minus 6, is exactly IrwinHall, with mean 0 and variance 1.
total = sum(Uniform(low=0, high=1) for _ in range(12)) - 6
approx = normal_approx(total)          # Normal(mean=0, var=1).
gap = ks_distance(total, approx)       # About 0.0023.
exact = total.quantile(0.975)          # 1.953.
normal = approx.quantile(0.975)        # 1.960.
```
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from distribution_algebra.distribution import UnivariateDistribution, VectorizedDistribution
from distribution_algebra.normal import Normal
from distribution_algebra.numeric import NumericSum

# `ks_distance` between two distributions is within this much of the true value.
_TOLERANCE = 1e-5


def normal_approx(x: UnivariateDistribution[Any] | VectorizedDistribution[Any]) -> Normal:
    r"""Return the Normal distribution with the same mean and variance as `x`.

    This approximates a distribution already in the library, and involves no data:
    to estimate the parameters of a Normal from observations, use `Normal.fit`. The
    quantiles and tails of the result are only as good as the central limit theorem
    allows, which `ks_distance(x, normal_approx(x))` measures. A discrete `x` gets a
    continuous Normal, so compare $P(X \le k)$ with the Normal's cdf at $k + 1/2$
    (a continuity correction). The result is a new variable, independent of `x`.

    Params:
       x: a distribution with a finite, positive variance. A sampled distribution
          uses the mean and variance of its sample.

    Raises:
       ValueError: if the mean or variance of `x` is not finite, as for a `Cauchy`,
          or the variance is zero.

    Example:
       ```python
       from distribution_algebra import Gamma, Normal, normal_approx

       waiting = Gamma(shape=100, scale=0.5)
       assert normal_approx(waiting) == Normal(mean=50, var=25)
       ```
    """
    # Every named distribution defines both, though the base class doesn't require them.
    mean, var = float(x.mean), float(x.var)  # ty: ignore[missing-union-attribute]
    if not (np.isfinite(mean) and np.isfinite(var)):
        raise ValueError(f"A Normal approximation needs a finite mean and variance, got {mean} and {var}.")
    return Normal(mean=mean, var=var)


def _cdfs(
    dist: UnivariateDistribution[Any] | NumericSum, points: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Return $P(X < t)$ and $P(X \le t)$ at each point $t$ for the distribution `dist`."""
    at = np.asarray(dist.cdf(points), dtype=np.float64)
    if dist.is_continuous:
        return at, at
    return np.asarray(dist.cdf(np.ceil(points) - 1), dtype=np.float64), at


def ks_distance(
    x: UnivariateDistribution[Any] | VectorizedDistribution[Any],
    y: UnivariateDistribution[Any],
) -> float:
    r"""Return the Kolmogorov-Smirnov distance $\sup_t |F_X(t) - F_Y(t)|$.

    This is the largest amount by which the two cumulative distribution functions
    differ, so no probability of the form $P(X \le t)$ is off by more when `y`
    stands in for `x`. It is 0 for identical distributions and at most 1. It is the
    quantity that `Fit.ks` reports for a distribution fitted to data.

    Params:
       x: a distribution. For a sampled one, $F_X$ is the empirical cdf of its sample.
       y: a named distribution to compare with, such as `normal_approx(x)`.

    Returns:
       the distance, within $10^{-5}$ when `x` is a named distribution.

    Example:
       ```python
       from distribution_algebra import Poisson, ks_distance, normal_approx

       calls = Poisson(lam=400)
       gap = ks_distance(calls, normal_approx(calls))  # About 0.013.
       ```
    """
    match x:
        case NumericSum() if x.error_bound is not None:
            return _supremum(x, y)
        case VectorizedDistribution():
            values, counts = np.unique(x.sample.astype(np.float64), return_counts=True)
            after = np.cumsum(counts) / counts.sum()
            before = after - counts / counts.sum()
            below, at = _cdfs(y, values)
            return float(max(np.abs(before - below).max(), np.abs(after - at).max()))
        case _ if x == y:
            # Equal gaps of 0 everywhere would make the search halve every interval.
            return 0.0
        case _:
            return _supremum(x, y)


def _supremum(x: UnivariateDistribution[Any] | NumericSum, y: UnivariateDistribution[Any]) -> float:
    r"""Return $\sup_t |F_X(t) - F_Y(t)|$ by branch and bound.

    Both cdfs only increase, so on an interval $(a, b)$ the gap is at most
    $\max(F_X(b^-) - F_Y(a), F_Y(b^-) - F_X(a))$. Intervals whose bound exceeds the
    largest gap seen are halved; the rest are dropped.
    """
    # Outside these quantiles both cdfs are within the tolerance of 0, or of 1.
    ends = [float(d.quantile(q)) for d in (x, y) for q in (_TOLERANCE / 2, 1 - _TOLERANCE / 2)]

    def evaluate(t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the rows $t$, $F_X(t^-)$, $F_X(t)$, $F_Y(t^-)$ and $F_Y(t)$."""
        return np.stack([t, *_cdfs(x, t), *_cdfs(y, t)])

    def largest(columns: NDArray[np.float64]) -> float:
        """Return the largest gap at, or just below, the evaluated points."""
        _, x_below, x_at, y_below, y_at = columns
        return float(max(np.abs(x_at - y_at).max(initial=0), np.abs(x_below - y_below).max(initial=0)))

    start = evaluate(np.linspace(min(ends), max(ends), 129))
    best = largest(start)
    left, right = start[:, :-1], start[:, 1:]
    while left.size:
        a, _, x_a, _, y_a = left
        b, x_b, _, y_b, _ = right
        middle = a / 2 + b / 2
        split = (np.maximum(x_b - y_a, y_b - x_a) > best + _TOLERANCE) & (a < middle) & (middle < b)
        half = evaluate(middle[split])
        best = max(best, largest(half))
        left = np.concatenate([left[:, split], half], axis=1)
        right = np.concatenate([half, right[:, split]], axis=1)
    return best
