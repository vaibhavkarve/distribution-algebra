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

`lognormal_approx(X)` returns a single `Lognormal` for a sum of Lognormals, which has
no closed form. The terms can be independent, or correlated through jointly Normal
logs. There are two methods:

* **Fenton-Wilkinson** matches the mean and variance of the sum. It is simple and its
  upper tail is usually the better of the two for a few similar terms.
* **Schwartz-Yeh** matches the mean and variance of the *logarithm* of the sum, adding
  one term at a time and treating each partial sum as Lognormal. It is usually closer
  in the body, especially when the terms have a large spread.

```python
from distribution_algebra import Lognormal, ks_distance, lognormal_approx

total = Lognormal(mean=1, var=2) + Lognormal(mean=1, var=2) + Lognormal(mean=1, var=2)
ks_distance(total, lognormal_approx(total, method="fenton-wilkinson"))
ks_distance(total, lognormal_approx(total, method="schwartz-yeh"))
```

The sum itself is already computed within `error_bound` (see `NumericSum`), so use
these when you want a named distribution, for example to multiply it by another
Lognormal exactly.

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

from math import log, sqrt
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from distribution_algebra.conditioning import _form_cov, _form_mean, _normal_form, _NormalForm
from distribution_algebra.distribution import (
    UnivariateDistribution,
    VectorizedDistribution,
    _Node,
    _ref,
)
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.normal import Normal
from distribution_algebra.numeric import NumericSum

# `ks_distance` between two distributions is within this much of the true value.
_TOLERANCE = 1e-5
# Standard Normal points and weights for the Schwartz-Yeh integrals.
_Z = np.linspace(-12.0, 12.0, 4801)
_WEIGHTS = np.exp(-(_Z**2) / 2) / np.exp(-(_Z**2) / 2).sum()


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


def _log_terms(ref: Any) -> list[_NormalForm] | None:
    """Return the logarithm of each term of `ref`, a sum of Lognormals, or None.

    Each logarithm is a linear form in independent Normals, as in `conditioning`, so
    that terms which share variables have the right covariance. `ref` is a stored
    operand: a number, a variable, or the `_Node` of an expression.
    """
    match ref:
        case Lognormal():
            # The log of a Lognormal variable is a Normal variable of its own.
            mu, var = ref.normal_mean, ref.normal_var
            return [({id(ref): 1.0}, 0.0, {id(ref): Normal(mean=mu, var=var)})]
        case _Node(op_name="_exp", operands=(inner,)):
            form = _normal_form(inner)
            return None if form is None else [form]
        case _Node(op_name="__add__" | "__radd__", operands=(left, right)):
            first, second = _log_terms(left), _log_terms(right)
            return None if first is None or second is None else first + second
        case _Node(op_name="__mul__" | "__rmul__", operands=(inner, int() | float() as c)):
            return _shifted(_log_terms(inner), c)
        case _Node(op_name="__truediv__", operands=(inner, int() | float() as c)):
            return _shifted(_log_terms(inner), 1 / c)
        case _Node(op_name="__pow__", operands=(inner, int() | float() as k)):
            terms = _log_terms(inner)
            return None if terms is None or len(terms) != 1 else [_scaled(terms[0], k)]
        case _Node(op_name="__rtruediv__", operands=(inner, int() | float() as c)):
            terms = _log_terms(inner)
            if terms is None or len(terms) != 1:
                return None
            return _shifted([_scaled(terms[0], -1.0)], c)
        case _Node(op_name="__mul__" | "__truediv__" as op_name, operands=(left, right)):
            first, second = _log_terms(left), _log_terms(right)
            if first is None or second is None or len(first) != 1 or len(second) != 1:
                return None
            sign = 1.0 if op_name == "__mul__" else -1.0
            coeffs = dict(first[0][0])
            for key, coeff in second[0][0].items():
                coeffs[key] = coeffs.get(key, 0.0) + sign * coeff
            return [(coeffs, first[0][1] + sign * second[0][1], first[0][2] | second[0][2])]
        case _:
            return None


def _scaled(term: _NormalForm, factor: float) -> _NormalForm:
    """Return the log of `exp(term) ** factor`."""
    coeffs, const, leaves = term
    return {key: factor * coeff for key, coeff in coeffs.items()}, factor * const, leaves


def _shifted(terms: list[_NormalForm] | None, factor: float) -> list[_NormalForm] | None:
    """Return the log terms of `factor` times a sum, or None unless `factor` is positive."""
    if terms is None or factor <= 0:
        return None
    return [(coeffs, const + log(factor), leaves) for coeffs, const, leaves in terms]


def _moments(mu: NDArray[np.float64], cov: NDArray[np.float64]) -> tuple[float, float]:
    r"""Return the mean and variance of $\sum_i e^{Y_i}$ for $Y \sim \mathcal{N}(\mu, C)$."""
    means = np.exp(mu + np.diag(cov) / 2)
    return float(means.sum()), float(means @ np.expm1(cov) @ means)


def _schwartz_yeh(mu: NDArray[np.float64], cov: NDArray[np.float64]) -> tuple[float, float]:
    r"""Return the approximate mean and variance of $\log \sum_i e^{Y_i}$.

    `mu` and `cov` are the means and covariances of the jointly Normal $Y_i$. Terms
    are added one at a time: with $Z$ the log of the partial sum, treated as Normal,
    and $W = Y_k - Z$, the new log is $Z + \log(1 + e^W)$.
    """
    mean, var = float(mu[0]), float(cov[0, 0])
    with_rest = np.array(cov[0], dtype=np.float64)  # Cov of the partial sum's log with each Y.
    for k in range(1, len(mu)):
        shared = float(with_rest[k])
        spread = sqrt(max(var + float(cov[k, k]) - 2 * shared, 0.0))
        w = float(mu[k]) - mean + spread * _Z
        soft = np.logaddexp(0.0, w)
        added = float(soft @ _WEIGHTS)
        # The mean slope of log(1 + e^w), which by Stein's lemma carries the covariances.
        share = float(np.exp(w - soft) @ _WEIGHTS)
        mean += added
        var += float((soft - added) ** 2 @ _WEIGHTS) + 2 * (shared - var) * share
        with_rest = (1 - share) * with_rest + share * cov[k]
    return mean, var


def lognormal_approx(
    x: UnivariateDistribution[Any] | VectorizedDistribution[Any],
    method: Literal["fenton-wilkinson", "schwartz-yeh"] = "fenton-wilkinson",
) -> Lognormal:
    r"""Return a Lognormal distribution that approximates the positive variable `x`.

    It is meant for sums of Lognormals, each optionally scaled by a positive number,
    such as `X + 2 * Y`. Their logs may be correlated, as for `exp(A) + exp(B)` with
    jointly Normal `A` and `B`. The result is a new variable, independent of `x`.

    Params:
       x: a sum of Lognormals. Fenton-Wilkinson also accepts any positive variable,
          and uses its mean and variance.
       method: `"fenton-wilkinson"` matches the mean and variance of `x`.
          `"schwartz-yeh"` matches the mean and variance of `log x`, term by term.

    Raises:
       ValueError: if `x` can be zero or negative, if its mean or variance is not
          finite and positive, or if `method` is Schwartz-Yeh and `x` is not a sum
          of Lognormals.

    Example:
       ```python
       from distribution_algebra import Lognormal, lognormal_approx

       portfolio = Lognormal(mean=100, var=400) + Lognormal(mean=50, var=900)
       lognormal_approx(portfolio)  # Lognormal(mean=150, var=1300)
       lognormal_approx(portfolio, method="schwartz-yeh").quantile(0.95)
       ```
    """
    terms = _log_terms(x if isinstance(x, Lognormal) else _ref(x))
    if terms is not None:
        mu = np.array([_form_mean(term) for term in terms])
        cov = np.array([[_form_cov(a, b) for b in terms] for a in terms])
        if method == "schwartz-yeh":
            mean, var = _schwartz_yeh(mu, cov)
            return Lognormal.from_normal_mean_var(mean, var)
        mean, var = _moments(mu, cov)
    elif method == "schwartz-yeh":
        raise ValueError(f"Schwartz-Yeh needs a sum of Lognormals, not {x!r}.")
    else:
        low = x.sample.min() if isinstance(x, VectorizedDistribution) else x.support[0]
        if low < 0:
            raise ValueError("A Lognormal approximation needs a positive variable.")
        mean, var = float(x.mean), float(x.var)  # ty: ignore[missing-union-attribute]
    if not (0 < mean < np.inf and 0 < var < np.inf):
        raise ValueError(
            f"A Lognormal approximation needs a positive finite mean and variance, got {mean} and {var}."
        )
    return Lognormal(mean=mean, var=var)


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
