#!/usr/bin/env python3
r"""The distribution of a random sum, computed without sampling.

`random_sum` uses this for a count and a summand with no exact named result. There are
two methods.

**Series.** When the sum of $n$ copies of the summand has a name (Normal, Cauchy, Gamma,
ChiSquared, Poisson, Binomial and Negative Binomial summands), the random sum is the
mixture

$$P(S \le s) = \sum_n P(N = n) \cdot P(S_n \le s),$$

over the counts that hold all but `Config.tail_probability` of each tail of $N$.

**Grid.** Otherwise the summand's probability is collected at the points of a grid with
step $h$, and the transform of $S$ is the count's probability generating function
$G_N$ applied to the transform of the summand, $\varphi_S = G_N(\varphi_X)$. An FFT
turns it back into probabilities. A Chernoff bound,
$P(S \ge L) \le G_N(E[e^{\theta X}]) e^{-\theta L}$, chooses a grid long enough that
almost nothing wraps around. When a long tail would make the grid too coarse, more of
it is cut, and `error_bound` includes what was cut.

Whole-number summands sit on grid points, so their only errors are the cut tails and
floating-point rounding. For a continuous summand each of the $n$ terms moves by at most
$h/2$ to reach the grid. Those moves are independent with a mean close to 0, so by
Hoeffding's inequality their total is almost always of the order of $h \sqrt{n}$, not
$h n$. That gives the error bound, and the grid is refined until the bound is at most
`Config.numeric_tolerance`.
"""

from __future__ import annotations

import warnings
from math import ceil, inf, isfinite, log, sqrt
from typing import Any, cast

import attr
import numpy as np
from numpy.typing import NDArray
from scipy import fft, integrate, special, stats

from distribution_algebra.binomial import Binomial
from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.distribution import UnivariateDistribution
from distribution_algebra.gamma import Gamma
from distribution_algebra.negative_binomial import NegativeBinomial
from distribution_algebra.normal import Normal
from distribution_algebra.numeric import _ROUNDING, _masses, _span, _window
from distribution_algebra.poisson import Poisson

# The series has at most this many terms, and the grid's count at most this many.
_MAX_COUNTS = 100_000
# The first grid tried has about this many steps across the bulk of the sum.
_FIRST_GRID = 2**14


@attr.frozen
class Series:
    """A random sum as a mixture, over the count, of named n-fold sums.

    Params:
       summand: the distribution of each term.
       counts: the counts from 1 up that carry the probability.
       weights: the probability of each of those counts.
       empty: the probability that the count is 0, which is an atom of the sum at 0.
       error_bound: the most by which `probability` can be wrong.
    """

    summand: UnivariateDistribution[Any]
    counts: NDArray[np.int_]
    weights: NDArray[np.float64]
    empty: float
    error_bound: float

    def _laws(self, n: NDArray[np.int_]) -> Any:
        """Return scipy's distribution of the sum of `n` terms, one for each entry of `n`."""
        match self.summand:
            case Normal(mean=mean, var=var):
                return stats.norm(n * mean, np.sqrt(n * var))
            case Cauchy(loc=loc, scale=scale):
                return stats.cauchy(n * loc, n * scale)
            case Gamma(shape=shape, scale=scale):
                return stats.gamma(n * shape, scale=scale)
            case ChiSquared(df=df):
                return stats.chi2(n * df)
            case Poisson(lam=lam):
                return stats.poisson(n * lam)
            case Binomial(n=tries, p=p):
                return stats.binom(n * tries, p)
            case _:  # NegativeBinomial, the last family `solve` sends here.
                waits = cast(NegativeBinomial, self.summand)
                return stats.nbinom(n * waits.r, waits.p)

    def _mix(self, x: NDArray[np.float64], method: str) -> NDArray[np.float64]:
        """Return the weighted sum of scipy's `method` at each point of `x`."""
        if not len(self.counts):
            return np.zeros(x.shape)
        values = getattr(self._laws(self.counts), method)(x[..., np.newaxis])
        return np.asarray(values @ self.weights, dtype=np.float64)

    def probability(self, x: NDArray[np.float64], *, upper: bool) -> NDArray[np.float64]:
        r"""Return $P(S > x)$ if `upper`, else $P(S \le x)$."""
        atom = np.where(x < 0 if upper else x >= 0, self.empty, 0.0)
        return atom + self._mix(x, "sf" if upper else "cdf")

    def density(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density of the continuous part, or the mass of a discrete sum."""
        if self.summand.is_continuous:
            return self._mix(x, "pdf")
        whole = np.where(np.floor(x) == x, self._mix(x, "pmf"), 0.0)
        return whole + np.where(x == 0, self.empty, 0.0)


@attr.frozen
class Lattice:
    """A random sum on the grid points `values`, spaced `step` apart.

    Params:
       values: the grid points.
       mass: the probability at each point, without the atom of a continuous sum.
       step: the distance between points.
       empty: the atom at 0 of a continuous sum, or 0 for a discrete one.
       is_continuous: whether the terms are continuous.
       error_bound: the most by which `probability` can be wrong.
    """

    values: NDArray[np.float64]
    mass: NDArray[np.float64]
    step: float
    empty: float
    is_continuous: bool
    error_bound: float

    def probability(self, x: NDArray[np.float64], *, upper: bool) -> NDArray[np.float64]:
        r"""Return $P(S > x)$ if `upper`, else $P(S \le x)$, summing from that tail."""
        total = np.cumsum(self.mass[::-1] if upper else self.mass)
        total = np.concatenate([[0.0], total])
        total = total[::-1] if upper else total
        if self.is_continuous:
            edges = np.append(self.values - self.step / 2, self.values[-1] + self.step / 2)
            result = np.interp(x, edges, total)
        else:
            result = total[np.searchsorted(self.values, x, side="right")]
        atom = np.where(x < 0 if upper else x >= 0, self.empty, 0.0)
        return np.asarray(atom + result, dtype=np.float64)

    def density(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density of the continuous part, or the mass of a discrete sum."""
        if self.is_continuous:
            return np.asarray(
                np.interp(x, self.values, self.mass / self.step, left=0.0, right=0.0)
            )
        index = np.clip(np.searchsorted(self.values, x), 0, len(self.values) - 1)
        return np.where(self.values[index] == x, self.mass[index], 0.0)


def _count_range(count: UnivariateDistribution[Any], tail: float) -> tuple[int, int]:
    """Return the counts holding all but `tail` of the probability of `count` at each end."""
    return int(count.quantile(tail)), int(count.quantile(1 - tail))


def _series(
    count: UnivariateDistribution[Any],
    summand: UnivariateDistribution[Any],
    tolerance: float,
    tail: float,
) -> Series | None:
    """Return the mixture for the sum, or None if it can't meet `tolerance`."""
    low, high = _count_range(count, tail)
    if high - low >= _MAX_COUNTS:
        return None
    counts = np.arange(low, high + 1)
    weights = np.array(count.pdf(counts), dtype=np.float64)
    bound = max(0.0, 1.0 - float(weights.sum())) + _ROUNDING
    if not bound <= tolerance:
        return None
    empty = float(weights[0]) if low == 0 else 0.0
    keep = counts > 0
    return Series(summand, counts[keep], weights[keep], empty, bound)


def _log_pgf(count: UnivariateDistribution[Any], high: int, log_z: float) -> float:
    r"""Return $\log G_N(e^{\text{log_z}})$, the count's generating function at a real point."""
    match count:
        case Poisson(lam=lam):
            return float(lam * np.expm1(log_z))  # inf is a useless bound, not an error
        case Binomial(n=n, p=p):
            return float(n * np.logaddexp(np.log1p(-p), np.log(p) + log_z))
        case NegativeBinomial(r=r, p=p):
            rest = float((1 - p) * np.exp(log_z))
            return r * (log(p) - log(1 - rest)) if rest < 1 else inf
        case _:
            k = np.arange(high + 1)
            return float(special.logsumexp(k * log_z, b=count.pdf(k)))


def _pgf(
    count: UnivariateDistribution[Any], high: int, z: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Return the count's probability generating function at each complex `z`."""
    match count:
        case Poisson(lam=lam):
            return np.exp(lam * (z - 1))
        case Binomial(n=n, p=p):
            return (1 - p + p * z) ** n
        case NegativeBinomial(r=r, p=p):
            return (p / (1 - (1 - p) * z)) ** r
        case _:
            weights = count.pdf(np.arange(high + 1))
            total = np.zeros_like(z)
            for weight in weights[::-1]:
                total = total * z + weight
            return total


def _limits(
    count: UnivariateDistribution[Any],
    high: int,
    mass: NDArray[np.float64],
    first: int,
    spread: float,
    tail: float,
) -> tuple[int, int]:
    """Return the range of grid indices holding all but about `tail` of the sum at each end.

    `mass` is the summand's mass function starting at grid index `first`, and `spread`
    is the standard deviation of the sum in grid steps.
    """
    index = first + np.arange(len(mass))
    ends = []
    for sign in (1, -1):
        # No sum of at most `high` terms goes past this.
        best = float(high * max(0, int((sign * index).max())))
        for theta in np.geomspace(1e-2, 1e2, 25) / spread:
            log_m = float(special.logsumexp(sign * theta * index, b=mass))
            best = min(best, (_log_pgf(count, high, log_m) - log(tail)) / theta)
        ends.append(sign * ceil(best))
    return ends[1], ends[0]


def _mean_shift(
    summand: UnivariateDistribution[Any],
    span: tuple[float, float],
    mean: float,
) -> float:
    """Return how far rounding to the grid can move the mean of one term.

    `mean` is the mean of the term on the grid. It is compared with the mean of the
    summand cut to `span`, the integral of its survival function.
    """
    low, high = span
    levels = (1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6)
    breaks = sorted({float(summand.quantile(q)) for q in levels} | {low, high})
    breaks = [point for point in breaks if low <= point <= high]
    exact, error = low, 0.0
    with warnings.catch_warnings():
        # An integral that is hard to take shows up in its error estimate.
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        for left, right in zip(breaks, breaks[1:], strict=False):
            value, estimate = integrate.quad(summand._sf, left, right)
            exact, error = exact + value, error + estimate
    return abs(mean - exact) + error


def _lattice(
    count: UnivariateDistribution[Any],
    summand: UnivariateDistribution[Any],
    tolerance: float,
    grid_points: int,
    tail: float,
    clip: float,
) -> Lattice | None:
    """Return the grid for the sum, or None if it can't meet `tolerance`.

    `tail` is the probability cut from each tail of the count, and `clip` the
    probability cut from each tail of the sum by cutting the tails of its terms.
    """
    _, high = _count_range(count, tail)
    if not 0 < high < _MAX_COUNTS:
        return None
    span = _span(summand, clip / high)
    width = span[1] - span[0]
    mean, var = float(summand.mean), float(summand.var)  # ty: ignore[missing-attribute]
    count_mean, count_var = float(count.mean), float(count.var)  # ty: ignore[missing-attribute]
    spread = sqrt(count_mean * var + count_var * mean**2)
    if not (0 < width < inf and isfinite(spread) and spread > 0):
        return None
    continuous = summand.is_continuous
    # The chance, allowed for in the bound, that the rounding errors add up to more.
    slack = tolerance / 10 if continuous else 0.0
    # Rarely are there more terms than this, so the rounding errors are those of this
    # many terms at most, except with probability `slack`.
    typical = int(count.quantile(1 - slack)) if continuous else high
    cut = 4 * tail + 2 * clip + _ROUNDING + 2 * slack
    if tolerance <= cut:
        return None
    # About the length of the bulk of the sum, for choosing the first step.
    bulk = min(10 * spread + width, high * max(map(abs, span)))
    points = min(_FIRST_GRID, grid_points)
    while True:
        # A long tail makes the step coarser, so that one term still fits on the grid.
        step = max(bulk / points, width / grid_points) if continuous else 1.0
        if width / step > grid_points or max(map(abs, span)) / step > 2**50:
            return None
        mass, first = _masses(summand, 1.0, span, step)
        start, stop = _limits(count, high, mass, first, spread / step, tail)
        length = max(stop - start, len(mass)) + 1
        if length > 2 * grid_points or not abs(mass.sum() - 1) < 1e-8:
            return None
        size = fft.next_fast_len(length, real=True)
        padded = np.zeros(size)
        np.add.at(padded, (first + np.arange(len(mass))) % size, mass)
        transform = _pgf(count, high, np.asarray(fft.rfft(padded), dtype=np.complex128))
        total = fft.irfft(transform, size)[np.arange(start, start + size) % size]
        total = np.clip(total, 0.0, None)
        empty = 0.0
        if continuous:
            empty = float(count.pdf(np.array([0]))[0])
            if 0 <= -start < size:
                total[-start] = max(total[-start] - empty, 0.0)
        bound = cut
        if continuous:
            grid_mean = float((first + np.arange(len(mass))) @ mass) * step
            drift = typical * _mean_shift(summand, span, grid_mean) / step
            reach = drift + min(typical / 2, sqrt(typical * log(2 / slack) / 2))
            bound += _window(total, ceil(2 * max(reach, 1)) + 1)
        if bound <= tolerance:
            values = np.asarray((start + np.arange(size)) * step, dtype=np.float64)
            return Lattice(values, total, step, empty, continuous, bound)
        if not continuous or points >= grid_points:
            return None
        points = min(grid_points, points * 2 ** max(1, ceil(np.log2(bound / tolerance))))


def solve(
    count: UnivariateDistribution[Any],
    summand: UnivariateDistribution[Any],
    *,
    tolerance: float,
    grid_points: int,
    tail: float,
) -> Series | Lattice | None:
    """Return the sum of `count` copies of `summand`, or None if only sampling can.

    Params:
       count: the distribution of the number of terms.
       summand: the distribution of each term.
       tolerance: the most by which the cdf may be wrong.
       grid_points: the most grid steps to use.
       tail: the probability cut from each tail.
    """
    match summand:
        case (
            Normal() | Cauchy() | Gamma() | ChiSquared()
            | Poisson() | Binomial() | NegativeBinomial()
        ):
            return _series(count, summand, tolerance, tail)
    kind = type(summand)
    if not (kind._has_exact_ppf() and hasattr(kind, "mean") and hasattr(kind, "var")):
        return None
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        result = _lattice(count, summand, tolerance, grid_points, tail, tail)
        # A long tail can make the grid too coarse. Cutting more of it, still well
        # within the tolerance, lets the grid be finer.
        if result is None and tolerance / 20 > tail:
            result = _lattice(count, summand, tolerance, grid_points, tail, tolerance / 20)
    return result
