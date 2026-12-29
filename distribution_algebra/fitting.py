#!/usr/bin/env python3
r"""Fit a named distribution to data.

Every fittable class has a `fit` classmethod that takes observed values and returns
a `Fit`: the fitted distribution together with how well it matches the data.

```python
from distribution_algebra import Fit, Lognormal

incomes: list[int] = [41_000, 56_000, 72_000, 95_000, 130_000, 210_000]
fit: Fit[Lognormal] = Lognormal.fit(incomes)
fit.distribution  # Lognormal(mean=100397.6, var=3394327624.5)
fit.ks            # About 0.136: the largest gap between the data's CDF and the fit's.
```

Raw samples are the main input, and `fit` also accepts `weights`. When there is no
raw data, a distribution can be built from summary information instead:

* `from_moments(mean, var)` matches a mean and a variance (`Gamma`,
  `InverseGamma`, `Beta`, `Uniform`, `NegativeBinomial`).
* `from_quantiles(low=(p, x), high=(p, x))` matches two quantiles, such as the 10th
  and 90th percentile of a report (`Normal`, `Lognormal`, `Gamma`,
  `InverseGamma`, `Cauchy`).
* `fit_brackets(edges, counts)` fits counts of observations in value ranges, such
  as household counts per income bracket (`Normal`, `Lognormal`, `Gamma`,
  `InverseGamma`, `Beta`, `ChiSquared`, `Cauchy`, `Uniform`). The
  last range may be open-ended.

Most classes estimate by maximum likelihood. Where a method of moments exists, pass
`method="moments"` to use it instead.

To see a fit, pass the `Fit` to `plot` from `distribution_algebra.plotting` or
`distribution_algebra.altair_plotting`.

`Exponential`, `Geometric` and `Die` are constructors of other classes, so they
have no `fit` of their own: use `Gamma.fit`, `NegativeBinomial.fit` and
`Categorical.fit`.
"""

from collections.abc import Callable, Sequence
from typing import Any, Generic, Literal, TypeVar

import numpy as np
import scipy.optimize
import scipy.stats
from attr import frozen
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.distribution import UnivariateDistribution

D = TypeVar("D", bound=UnivariateDistribution[Any])

Method = Literal["mle", "moments"]
"""How to estimate the parameters: maximum likelihood, or by matching moments."""

Quantile = tuple[float, float]
"""A probability and the value below which that share of the distribution lies."""


@frozen(eq=False)
class Fit(Generic[D]):
    r"""A fitted distribution and how well it matches the data it was fitted to.

    Attributes:
       distribution: the fitted distribution.
       n: the number of observations with positive weight (the total count, for
          bracketed data).
       log_likelihood: the weighted log-likelihood of the data under the fit. For
          bracketed data it is the log-likelihood of the counts per bracket.
       ks: the Kolmogorov-Smirnov statistic $\sup_x |\hat F(x) - F(x)|$, the largest
          gap between the data's cumulative distribution $\hat F$ and the fitted
          one $F$. For bracketed data it is the largest gap at a bracket edge.
          It lies between 0 (a perfect match) and 1.
       sample: the observations, or `None` for bracketed data.
       weights: the weight of each observation, adding up to 1, or `None` for
          bracketed data.
       edges: the bracket edges, or `None` for raw observations.
       counts: the number of observations in each bracket, or `None` for raw
          observations.
       converged: `False` if the expectation-maximization of a mixture fit stopped at
          its iteration cap while the likelihood was still improving. `True` for
          every other fit.
    """

    distribution: D
    n: int
    log_likelihood: float
    ks: float
    sample: NDArray[np.float64] | None = None
    weights: NDArray[np.float64] | None = None
    edges: NDArray[np.float64] | None = None
    counts: NDArray[np.float64] | None = None
    converged: bool = True


def prepare(
    data: ArrayLike, weights: ArrayLike | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the observations with positive weight, and their weights adding up to 1.

    Params:
       data: the observed values.
       weights: how much each observation counts. Defaults to equal weights.

    Raises:
       ValueError: if there is no data, a value is not finite, or the weights are
          negative, are not one per value, or are all zero.
    """
    x = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("Cannot fit a distribution to no data.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Cannot fit a distribution to data with infinite or missing values.")
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w.shape != x.shape:
        raise ValueError(f"Need one weight per value, got {w.size} weights for {x.size} values.")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("Weights must be finite and not negative.")
    if not np.any(w > 0):
        raise ValueError("At least one weight must be positive.")
    keep = w > 0
    return x[keep], w[keep] / w[keep].sum()


def mean_var(x: NDArray[np.float64], w: NDArray[np.float64]) -> tuple[float, float]:
    """Return the weighted mean and the weighted (divide-by-n) variance of `x`.

    Raises:
       ValueError: if the values are all equal, so the variance is not positive.
    """
    mean = float(np.sum(w * x))
    var = float(np.sum(w * (x - mean) ** 2))
    if not var > 0:
        raise ValueError("The data are all equal, so there is no spread to fit.")
    return mean, var


def check_moments(mean: float, var: float) -> None:
    """Check that a mean and variance can describe a distribution.

    Raises:
       ValueError: if either is not finite or the variance is not positive.
    """
    if not (np.isfinite(mean) and np.isfinite(var) and var > 0):
        raise ValueError(f"Need a finite mean and a positive variance, got {mean=}, {var=}.")


def require_whole(x: NDArray[np.float64], *, low: float = 0, high: float = np.inf) -> None:
    """Check that every value is a whole number in `[low, high]`.

    Raises:
       ValueError: if one is not.
    """
    if np.any(x != np.floor(x)) or np.any(x < low) or np.any(x > high):
        raise ValueError(f"Counts must be whole numbers from {low} to {high}.")


def require_range(
    x: NDArray[np.float64], *, low: float, high: float = np.inf, closed: bool = False
) -> None:
    """Check that every value lies between `low` and `high`.

    Params:
       x: the values.
       low: the lower end.
       high: the upper end.
       closed: whether `low` and `high` themselves are allowed.

    Raises:
       ValueError: if a value lies outside.
    """
    inside = (x >= low) & (x <= high) if closed else (x > low) & (x < high)
    if not np.all(inside):
        bracket = "[]" if closed else "()"
        raise ValueError(
            f"This distribution needs values in {bracket[0]}{low}, {high}{bracket[1]}."
        )


def weighted_quantile(x: NDArray[np.float64], w: NDArray[np.float64], q: float) -> float:
    """Return the smallest value of `x` below which a share `q` of the weight lies."""
    order = np.argsort(x)
    cumulative = np.cumsum(w[order])
    index = min(int(np.searchsorted(cumulative, q)), len(x) - 1)
    return float(x[order][index])


def check_quantiles(low: Quantile, high: Quantile, *, positive: bool = False) -> None:
    """Check that two (probability, value) pairs can identify a distribution.

    Raises:
       ValueError: if the probabilities are not increasing inside (0, 1), the
          values are not increasing, or (with `positive`) a value is not positive.
    """
    (p1, x1), (p2, x2) = low, high
    if not 0 < p1 < p2 < 1:
        raise ValueError(f"Need 0 < low probability < high probability < 1, got {p1}, {p2}.")
    if not x1 < x2:
        raise ValueError(f"The high quantile must exceed the low one, got {x1}, {x2}.")
    if positive and not x1 > 0:
        raise ValueError(f"The quantiles must be positive, got {x1}.")


def maximize(
    neg_log_likelihood: Callable[[NDArray[np.float64]], float],
    start: Sequence[float],
    *,
    xatol: float = 1e-10,
    fatol: float = 1e-12,
    maxiter: int = 5_000,
) -> NDArray[np.float64]:
    """Return the parameters minimizing `neg_log_likelihood`, searching from `start`.

    The search stops when its steps in the parameters are below `xatol` and in the
    value below `fatol`, or after `maxiter` steps.
    """
    result = scipy.optimize.minimize(
        neg_log_likelihood,
        np.asarray(start, dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": xatol, "fatol": fatol, "maxiter": maxiter},
    )
    return np.asarray(result.x, dtype=np.float64)


def solve(equation: Callable[[float], float], low: float, high: float, name: str) -> float:
    """Return the root of `equation` between `low` and `high`.

    Params:
       equation: a continuous function with opposite signs at `low` and `high`.
       low: the lower end of the search.
       high: the upper end of the search.
       name: what the root is, for the error message.

    Raises:
       ValueError: if `equation` has the same sign at both ends.
    """
    if equation(low) * equation(high) > 0:
        raise ValueError(f"No {name} between {low:g} and {high:g} fits this data.")
    return float(scipy.optimize.brentq(equation, low, high))


def summarize(
    dist: D,
    x: NDArray[np.float64],
    w: NDArray[np.float64],
    *,
    discrete: bool = False,
) -> Fit[D]:
    """Return the `Fit` of `dist` to the observations `x` with weights `w`.

    Params:
       dist: the fitted distribution.
       x: the observations.
       w: their weights, adding up to 1.
       discrete: whether the distribution takes whole numbers, so that its CDF
          jumps at each value.
    """
    with np.errstate(divide="ignore"):
        log_pdf = np.log(np.asarray(dist.pdf(x), dtype=np.float64))
    log_likelihood = float(len(x) * np.sum(w * log_pdf))

    values, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w)
    after = np.cumsum(mass)
    before = after - mass
    model_after = np.asarray(dist.cdf(values), dtype=np.float64)
    model_before = np.asarray(dist.cdf(values - 1), dtype=np.float64) if discrete else model_after
    ks = float(max(np.abs(after - model_after).max(), np.abs(before - model_before).max()))
    return Fit(
        distribution=dist, n=len(x), log_likelihood=log_likelihood, ks=ks, sample=x, weights=w
    )


def check_brackets(
    edges: ArrayLike, counts: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the bracket edges and counts as arrays, checking they make sense.

    Raises:
       ValueError: if there is not one more edge than counts, the edges do not
          increase, a count is negative, or fewer than two brackets hold
          observations.
    """
    e = np.asarray(edges, dtype=np.float64).ravel()
    c = np.asarray(counts, dtype=np.float64).ravel()
    if len(e) != len(c) + 1 or len(c) < 2:
        raise ValueError("Need at least two counts and one more edge than counts.")
    if np.any(np.diff(e) <= 0):
        raise ValueError("Bracket edges must be increasing.")
    if np.any(c < 0) or not np.all(np.isfinite(c)):
        raise ValueError("Counts must be finite and not negative.")
    if np.count_nonzero(c) < 2:
        raise ValueError("Need observations in at least two brackets to fit a distribution.")
    return e, c


def bracket_quantiles(
    edges: NDArray[np.float64], counts: NDArray[np.float64]
) -> tuple[Quantile, Quantile]:
    """Return the 25% and 75% quantiles of bracketed data, interpolating inside brackets."""
    shares = np.concatenate([[0.0], np.cumsum(counts) / counts.sum()])
    finite = np.isfinite(edges)
    return (
        (0.25, float(np.interp(0.25, shares[finite], edges[finite]))),
        (0.75, float(np.interp(0.75, shares[finite], edges[finite]))),
    )


def bracket_probabilities(dist: UnivariateDistribution[Any], edges: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the probability `dist` gives each bracket between consecutive `edges`.

    The first edge may be `-inf` and the last `inf`.
    """
    cdf = np.zeros_like(edges)
    inner = np.isfinite(edges)
    cdf[inner] = dist.cdf(edges[inner])
    cdf[edges == np.inf] = 1.0
    return np.diff(cdf)


def bracket_summary(
    dist: D, edges: NDArray[np.float64], counts: NDArray[np.float64]
) -> Fit[D]:
    """Return the `Fit` of `dist` to counts of observations per bracket.

    Params:
       dist: the fitted distribution.
       edges: the bracket edges, increasing. The first may be `-inf` and the last
          `inf`.
       counts: the number of observations in each bracket.
    """
    total = float(counts.sum())
    with np.errstate(all="ignore"):
        probabilities = bracket_probabilities(dist, edges)
        log_likelihood = float(np.sum(counts * np.log(np.maximum(probabilities, 1e-300))))
    shares = np.cumsum(counts)[:-1] / total
    interior = np.isfinite(edges[1:-1])
    ks = float(np.abs(shares[interior] - dist.cdf(edges[1:-1][interior])).max())
    return Fit(
        distribution=dist,
        n=int(round(total)),
        log_likelihood=log_likelihood,
        ks=ks,
        edges=edges,
        counts=counts,
    )


def fit_grouped(
    make: Callable[[NDArray[np.float64]], D],
    start: Sequence[float],
    edges: NDArray[np.float64],
    counts: NDArray[np.float64],
    *,
    xatol: float = 1e-10,
    fatol: float = 1e-12,
    maxiter: int = 5_000,
) -> Fit[D]:
    """Return the maximum likelihood `Fit` to counts of observations per bracket.

    Params:
       make: builds a distribution from unconstrained parameters.
       start: the unconstrained parameters to search from.
       edges: the bracket edges, increasing. The first may be `-inf` and the last
          `inf`.
       counts: the number of observations in each bracket.
       xatol: the step in the parameters below which the search stops.
       fatol: the gain in log-likelihood per observation below which it stops.
       maxiter: the most steps the search takes.
    """

    def neg_log_likelihood(theta: NDArray[np.float64]) -> float:
        """Return minus the log-likelihood of the bracket counts."""
        with np.errstate(all="ignore"):
            try:
                probabilities = bracket_probabilities(make(theta), edges)
            except (ValueError, OverflowError):
                return np.inf
            return float(-np.sum(counts * np.log(np.maximum(probabilities, 1e-300))))

    total = float(counts.sum())

    def average(theta: NDArray[np.float64]) -> float:
        """Return minus the log-likelihood per observation, so tolerances do not depend on the counts."""
        return neg_log_likelihood(theta) / total

    theta = maximize(average, start, xatol=xatol, fatol=fatol, maxiter=maxiter)
    return bracket_summary(make(theta), edges, counts)
