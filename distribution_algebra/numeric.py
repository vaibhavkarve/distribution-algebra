#!/usr/bin/env python3
r"""Sums with no closed form, computed numerically instead of by sampling.

A sum or difference of independent named distributions, each optionally scaled or
shifted by numbers, such as `Gamma + Lognormal`, `Normal - Uniform` or
`2 * Beta + Poisson`, is a `NumericSum`. Its `cdf`, `pdf`, `quantile`, `ci` and `median`
come from an FFT convolution on a grid, so they are the same on every run, and
`error_bound` says how far off the `cdf` can be. Its `mean` and `var` are exact.

```python
from distribution_algebra import Gamma, Lognormal, P

total = Gamma(shape=2, scale=1) + Lognormal(mean=1, var=0.5)
total.quantile(0.99)  # The same on every run, with no seed.
total.error_bound     # The cdf is within this of the true cdf, everywhere.
P(total > 10)
```

How it is computed:

1. Each term is cut at the quantiles that leave `Config.tail_probability` in each tail,
   and its probability is collected at the points of a grid with step $h$.
2. The grid masses are convolved with an FFT. Equal independent terms are convolved
   together, as one power of their transform. The transform is long enough to hold every
   total, so nothing wraps around (no aliasing).
3. Rounding to the grid moves the sum by at most $kh/2$, where $k$ counts the terms that
   do not already sit on grid points. So the true cdf lies between the grid's cdf at
   $x - kh/2$ and at $x + kh/2$, up to the probability cut from the tails. The largest
   gap this allows is `error_bound`. It is a guarantee, and the typical error is much
   smaller.
4. The grid is refined until `error_bound` is at most `Config.numeric_tolerance`, using
   at most `Config.grid_points` steps. If that is not enough, the best grid found is
   still used, with its larger `error_bound`, as long as that is no more than about the
   error of the sample, $1 / \\sqrt{n}$ for `Config.sample_size` $= n$. So asking for a
   stricter tolerance never gives a less accurate answer.

Two refinements let sums of many or long-tailed terms, such as Lognormals, meet the
tolerance. The roundings of a few dozen independent terms mostly cancel, so by
Hoeffding's inequality the bound grows like $h \\sqrt{k}$ rather than $h k$. And when a
grid over every possible total would be too coarse, the grid covers only the totals
that a Chernoff bound says carry the probability.

When no grid is that accurate, for example for a `Cauchy` or other very heavy tail,
`error_bound` is None and `cdf`, `quantile`, `ci` and `median` come from the sample, as
for any other `VectorizedDistribution`. Operations that have no exact or numeric rule,
such as a product, also use the sample, which is always available as `sample`.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from functools import cached_property
from math import ceil, inf, isfinite, log, sqrt
from typing import Any, Protocol, TypeVar

import attr
import numpy as np
from numpy.typing import NDArray
from scipy import fft, integrate, special

from distribution_algebra.config import Config
from distribution_algebra.distribution import (
    UnivariateDistribution,
    VectorizedDistribution,
    _check_quantile,
    _linear_terms,
    _Node,
    _tail,
)

# The first grid tried has about this many steps.
_FIRST_GRID = 2**14
# A discrete term is tabulated value by value, and no further than this.
_MAX_ATOMS = 4_000_000
# Allowance for floating-point rounding in the FFT and the cumulative sums.
_ROUNDING = 1e-10
# A tolerance stricter than this still cuts as much of a long tail as this one does.
_USUAL_TOLERANCE = 1e-3


@attr.frozen
class _Grid:
    """The distribution of a sum on the points `values`, spaced `step` apart."""

    values: NDArray[np.float64]
    mass: NDArray[np.float64]
    step: float
    error_bound: float


class _Bounded(Protocol):
    """A computed distribution that says how far off it can be."""

    @property
    def error_bound(self) -> float:
        """The most by which its cdf can be wrong."""
        ...


_Computed = TypeVar("_Computed", bound=_Bounded)


def _sampling_error(size: int) -> float:
    """Return about how far off the cdf of a sample of `size` values is."""
    return 1 / sqrt(max(size, 1))


def _refine(
    attempt: Callable[[int], _Computed | None], grid_points: int, tolerance: float
) -> _Computed | None:
    """Return the most accurate grid that finer and finer steps give.

    `attempt(points)` computes a grid of about `points` steps, or returns None when that
    is too much. Refining stops once a grid meets `tolerance`, or can't get any finer.
    """
    points = min(_FIRST_GRID, grid_points)
    best, done = None, 0
    while points > done:
        grid = attempt(points)
        if grid is None:
            if best is None:
                return None
            grid_points = points // 2  # Too fine, so look in between.
            points = grid_points
            continue
        best = grid if best is None else min(grid, best, key=lambda each: each.error_bound)
        if grid.error_bound <= tolerance:
            break
        done = points
        # The bound shrinks roughly in proportion to the step.
        factor = 2 ** max(1, ceil(np.log2(grid.error_bound / max(tolerance, _ROUNDING))))
        points = min(grid_points, points * factor)
    return best


def _span(law: UnivariateDistribution[Any], tail: float) -> tuple[float, float]:
    """Return the range holding all but `tail` of the probability of `law` at each end."""
    low, high = law.support
    return float(law.quantile(tail)), float(np.clip(law._isf(tail), low, high))


def _masses(
    law: UnivariateDistribution[Any],
    factor: float,
    span: tuple[float, float],
    step: float,
) -> tuple[NDArray[np.float64], int]:
    """Return the probability of `factor * X` at each grid point, and the first point's index.

    Point `j` sits at `j * step` and collects the values that round to it. The
    probability outside `span` (a range of `X`) goes to the end points.
    """
    low, high = span
    ends = sorted((round(factor * low / step), round(factor * high / step)))
    first, last = int(ends[0]), int(ends[1])
    if law.is_continuous:
        edges = (np.arange(first, last) + 0.5) * step / factor
        below = np.asarray(law.cdf(edges), dtype=np.float64)
        above = np.asarray(law._sf(edges), dtype=np.float64)
        if factor < 0:
            below, above = above, below
        below = np.concatenate([[0.0], below, [1.0]])
        above = np.concatenate([[1.0], above, [0.0]])
        # Difference whichever tail is smaller, which keeps far tails accurate.
        mass = np.where(below[1:] < 0.5, np.diff(below), -np.diff(above))
    else:
        atoms = np.arange(int(low), int(high) + 1)
        weights = np.array(law.pdf(atoms), dtype=np.float64)
        weights[0] += float(law.cdf(low - 1))
        weights[-1] += float(law._sf(high))
        index = np.clip(np.rint(factor * atoms / step).astype(np.int64), first, last) - first
        mass = np.bincount(index, weights=weights, minlength=last - first + 1)
    return np.asarray(np.clip(mass, 0.0, None), dtype=np.float64), first


def _convolve(
    parts: list[tuple[NDArray[np.float64], int, int]], start: int, length: int
) -> NDArray[np.float64]:
    """Return the mass function of the sum of independent lattice variables.

    Each part is a mass function, the grid index of its first entry and how many
    independent copies of it are added. The result starts at grid index `start` and is
    at least `length` long. The transform is circular, so any total outside that range
    wraps around into it.
    """
    size = fft.next_fast_len(length, real=True)
    transform = np.ones(size // 2 + 1, dtype=np.complex128)
    for mass, first, count in parts:
        padded = np.zeros(size)
        padded[(first + np.arange(len(mass))) % size] = mass
        transform *= fft.rfft(padded) ** count
    total = fft.irfft(transform, size)[np.arange(start, start + size) % size]
    total = np.clip(total, 0.0, None)
    return total / total.sum()


def _limits(
    parts: list[tuple[NDArray[np.float64], int, int]], spread: float, tail: float
) -> tuple[int, int]:
    r"""Return the range of grid indices holding all but `tail` of a sum at each end.

    Each part is a mass function, the grid index of its first entry and how many
    independent copies of it are added. `spread` is the standard deviation of the sum
    in grid steps. This is the Chernoff bound, $P(S \ge L) \le E[e^{\theta S}]
    e^{-\theta L}$, at the best of several $\theta > 0$.
    """
    ends = []
    for sign in (1, -1):
        indices = [sign * (first + np.arange(len(mass))) for mass, first, _ in parts]
        # No sum goes past this.
        best = float(sum(count * int(index.max()) for index, (_, _, count) in zip(indices, parts, strict=True)))
        for theta in np.geomspace(1e-2, 1e2, 25) / spread:
            log_mgf = sum(
                count * float(special.logsumexp(theta * index, b=mass))
                for index, (mass, _, count) in zip(indices, parts, strict=True)
            )
            best = min(best, (log_mgf - log(tail)) / theta)
        ends.append(sign * ceil(best))
    return ends[1], ends[0]


def _window(mass: NDArray[np.float64], width: int) -> float:
    """Return the most probability that `width` neighboring grid points hold."""
    total = np.concatenate([[0.0], np.cumsum(mass)])
    width = min(width, len(mass))
    return float((total[width:] - total[:-width]).max())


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


def _solve(
    terms: list[tuple[float, UnivariateDistribution[Any]]],
    shift: float,
    tolerance: float,
    grid_points: int,
    tail: float,
    *,
    wrapped: bool,
) -> _Grid | None:
    """Return a grid for `sum(a * X) + shift`, or None if there is none.

    The grid is refined until its error bound is at most `tolerance`. When it can't be,
    the most accurate grid is returned, whose `error_bound` is larger.

    The grid normally spans every possible total. When `wrapped`, it spans only the
    totals that carry the probability, which allows a much finer step for a sum of
    long-tailed terms, at the cost of `2 * tail` more error.
    """
    # Equal terms share one table of masses.
    groups = Counter((factor, repr(law)) for factor, law in terms)
    laws = {(factor, repr(law)): law for factor, law in terms}
    spans = {key: _span(laws[key], tail) for key in groups}
    widths = {key: abs(key[0]) * (spans[key][1] - spans[key][0]) for key in groups}
    total_width = sum(count * widths[key] for key, count in groups.items())
    discrete = all(not laws[key].is_continuous for key in groups)
    whole = all(float(factor).is_integer() for factor, _ in groups)
    # A sum of whole numbers lives on the whole numbers. Other discrete sums have
    # uneven gaps between their values, which this grid does not describe.
    if discrete and not (whole and float(shift).is_integer()):
        return None
    if not (0 < total_width < inf and isfinite(shift)):
        return None
    if any(
        not laws[key].is_continuous and spans[key][1] - spans[key][0] > _MAX_ATOMS
        for key in groups
    ):
        return None
    farthest = max(abs(key[0] * end) for key in groups for end in spans[key])
    cut = 2 * tail * sum(groups.values()) + _ROUNDING
    # The length the grid has to cover, for choosing the step.
    span, widest = total_width, max(widths.values())
    spread = 0.0
    if wrapped:
        if discrete:
            return None  # A discrete sum's step is 1, so there is nothing to gain.
        variance = sum(
            count * key[0] ** 2 * float(getattr(laws[key], "var"))  # noqa: B009
            for key, count in groups.items()
        )
        if not 0 < variance < inf:
            return None
        spread = sqrt(variance)
        span = min(10 * spread + widest, total_width)
        cut += 2 * tail

    def attempt(points: int) -> _Grid | None:
        """Return the grid of about `points` steps, or None if it is too large."""
        step = 1.0 if discrete else span / points
        if wrapped:
            step = max(step, widest / grid_points)  # One term must still fit.
        if not discrete and step < 1 and any(not laws[key].is_continuous for key in groups):
            step = 1 / ceil(1 / step)  # Puts every whole number on a grid point.
        # Point numbers this far out would not be exact as floats or integers.
        if (widest if wrapped else total_width) / step > 2 * grid_points or farthest / step > 2**50:
            return None
        parts, inexact = [], 0
        rounded = []  # The continuous terms, each with its count and mean on the grid.
        for key, count in groups.items():
            factor = key[0]
            mass, first = _masses(laws[key], factor, spans[key], step)
            if not abs(mass.sum() - 1) < 1e-8:
                return None  # The distribution's own cdf is not accurate here.
            parts.append((mass, first, count))
            on_grid = not laws[key].is_continuous and abs(factor / step - round(factor / step)) < 1e-9
            inexact += 0 if on_grid else count
            if laws[key].is_continuous:
                grid_mean = float((first + np.arange(len(mass))) @ mass) * step
                rounded.append((key, count, grid_mean / factor))
        if wrapped:
            start, stop = _limits(parts, spread / step, tail)
            length = max(stop - start, *(len(mass) for mass, _, _ in parts)) + 1
            if length > 2 * grid_points:
                return None
        else:
            start = sum(count * first for _, first, count in parts)
            length = 1 + sum(count * (len(mass) - 1) for mass, _, count in parts)
        total = _convolve(parts, start, length)
        reach = max(inexact / 2, 1) if inexact else 0
        allowed = 0.0
        # The roundings of many independent terms mostly cancel. By Hoeffding's
        # inequality their total stays this close to its mean, except with probability
        # `slack`, which helps once there are a few dozen terms.
        slack = max(tolerance, _ROUNDING) / 10
        hoeffding = sqrt(inexact * log(2 / slack) / 2)
        if hoeffding < reach and sum(count for _, count, _ in rounded) == inexact:
            drift = sum(
                count * abs(key[0]) * _mean_shift(laws[key], spans[key], grid_mean)
                for key, count, grid_mean in rounded
            )
            if drift / step + hoeffding < reach:
                reach, allowed = drift / step + hoeffding, slack
        bound = cut + allowed + (_window(total, ceil(2 * reach) + 1) if inexact else 0.0)
        values = np.asarray((start + np.arange(len(total))) * step + shift, dtype=np.float64)
        return _Grid(values=values, mass=total, step=step, error_bound=bound)

    return _refine(attempt, grid_points, tolerance)


@attr.frozen(kw_only=True, eq=False)
class NumericSum(VectorizedDistribution[Any]):
    """A sum of independent named distributions, computed on a grid.

    You get one by adding or subtracting distributions that have no closed-form sum;
    you don't need to create it yourself. It is also a `VectorizedDistribution`, so it
    works everywhere a sample does.

    Params:
       sample: a sample of the sum, used by operations that have no exact or numeric rule.
       is_continuous: whether the sum is continuous.
       source: the expression the sum was built from.
    """

    source: _Node = attr.field(repr=False)
    # The `Config` settings in force when the sum was made.
    _tolerance: float = attr.field(factory=lambda: Config.numeric_tolerance, repr=False)
    _grid_points: int = attr.field(factory=lambda: Config.grid_points, repr=False)
    _tail_probability: float = attr.field(factory=lambda: Config.tail_probability, repr=False)

    @cached_property
    def _terms(self) -> tuple[list[tuple[float, UnivariateDistribution[Any]]], float]:
        """The terms `(a, X)` and the constant `b` with `self = sum(a * X) + b`."""
        return _linear_terms(self.source)

    @cached_property
    def _grid(self) -> _Grid | None:
        """The grid, computed on first use, or None when sampling is as good."""
        terms, shift = self._terms
        tail = self._tail_probability
        # A grid that misses the tolerance is still used when it beats the sample.
        accepted = max(self._tolerance, _sampling_error(len(self.sample)))
        # A long tail can make the grid too coarse. Cutting more of it, still well
        # within the tolerance, lets the grid be finer. How much more is best depends
        # on the terms, so try what the usual and the accepted error each allow.
        usual = max(self._tolerance, min(accepted, _USUAL_TOLERANCE))
        cuts = [max(tail, error / (40 * len(terms))) for error in (usual, accepted)]
        attempts = [(tail, False), (tail, True), *((cut, True) for cut in cuts)]
        best = None
        with np.errstate(over="ignore", under="ignore"):
            # Each attempt is tried only if the ones before it can't meet the tolerance.
            for cut, wrapped in dict.fromkeys(attempts):
                grid = _solve(
                    terms, shift, self._tolerance, self._grid_points, cut, wrapped=wrapped
                )
                if grid is not None:
                    best = grid if best is None else min(grid, best, key=lambda each: each.error_bound)
                if best is not None and best.error_bound <= self._tolerance:
                    break
        return best if best is not None and best.error_bound <= accepted else None

    @property
    def error_bound(self) -> float | None:
        """The most by which `cdf` can differ from the true cdf, or None if sampled."""
        return None if self._grid is None else self._grid.error_bound

    @property
    def support(self) -> tuple[float, float]:
        """The smallest and largest values the sum can take."""
        terms, shift = self._terms
        low = high = shift
        for factor, law in terms:
            ends = sorted(factor * float(end) for end in law.support)
            low, high = low + ends[0], high + ends[1]
        return low, high

    @property
    def mean(self) -> np.float64:
        """The exact mean, the sum of the means of the terms."""
        terms, shift = self._terms
        return np.float64(shift + sum(a * np.float64(getattr(law, "mean")) for a, law in terms))  # noqa: B009

    @property
    def var(self) -> np.float64:
        """The exact variance, the sum of the variances of the independent terms."""
        terms, _ = self._terms
        return np.float64(sum(a**2 * np.float64(getattr(law, "var")) for a, law in terms))  # noqa: B009

    @property
    def std(self) -> np.float64:
        """The square root of `var`."""
        return np.float64(np.sqrt(self.var))

    @property
    def median(self) -> np.float64:
        """The median, from `quantile`."""
        return self.quantile(0.5)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X \le x)$ at each point of `x`, within `error_bound`.

        Params:
           x: a number or an array of points.
        """
        return self._probability(x, upper=False)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X > x)$ at each point of `x`, keeping small upper tails accurate."""
        return self._probability(x, upper=True)

    def _probability(self, x: Any, *, upper: bool) -> NDArray[np.float64]:
        r"""Return $P(X > x)$ if `upper`, else $P(X \le x)$, summing from that tail."""
        grid = self._grid
        if grid is None:
            sampled = super().cdf(x)
            return 1.0 - sampled if upper else sampled
        points = np.asarray(x, dtype=np.float64)
        total = np.cumsum(grid.mass[::-1] if upper else grid.mass)
        total = np.concatenate([[0.0], total])
        total = total[::-1] if upper else total
        if self.is_continuous:
            edges = np.append(grid.values - grid.step / 2, grid.values[-1] + grid.step / 2)
            result = np.interp(points, edges, total)
        else:
            result = total[np.searchsorted(grid.values, points, side="right")]
        low, high = self.support
        beyond = np.where(points >= high, not upper, np.minimum(result, 1.0))
        return np.where(points < low, float(upper), beyond)

    def pdf(self, linspace: Any) -> NDArray[np.float64]:
        """Return the density (or, for a discrete sum, the mass) at each point.

        Params:
           linspace: a number or an array of points.

        Raises:
           ValueError: if the sum could not be computed within the tolerance, so only a
              sample of it is known.
        """
        grid = self._grid
        if grid is None:
            raise ValueError(
                "This sum could not be computed within Config.numeric_tolerance, so it has "
                "no pdf. Raise the tolerance or Config.grid_points with config_context."
            )
        points = np.asarray(linspace, dtype=np.float64)
        low, high = self.support
        if self.is_continuous:
            density = np.interp(points, grid.values, grid.mass / grid.step, left=0.0, right=0.0)
        else:
            index = np.clip(np.searchsorted(grid.values, points), 0, len(grid.values) - 1)
            density = np.where(grid.values[index] == points, grid.mass[index], 0.0)
        return np.where((points < low) | (points > high), 0.0, density)

    def quantile(self, q: float) -> np.float64:
        """Return the `q`-th quantile: the smallest value with at least `q` below it.

        Its accuracy in probability is `error_bound`, so quantiles of probabilities
        closer than that to 0 or 1 are rough.

        Params:
           q: probability in the closed interval [0, 1].

        Raises:
           ValueError: if `q` is outside [0, 1].
        """
        grid = self._grid
        if grid is None:
            return super().quantile(q)
        _check_quantile(q)
        low, high = self.support
        if q in (0, 1):
            return np.float64(high if q else low)
        # Search from whichever tail is nearer, which keeps small tails accurate.
        upper = q > 0.5
        mass = grid.mass[::-1] if upper else grid.mass
        total = np.cumsum(mass)
        target = 1 - q if upper else q
        slack = 0 if self.is_continuous else _ROUNDING
        side = "right" if upper else "left"
        index = min(int(np.searchsorted(total, target + (slack if upper else -slack), side)), len(mass) - 1)
        value = grid.values[::-1][index] if upper else grid.values[index]
        if self.is_continuous:
            before = total[index] - mass[index]
            share = (target - before) / mass[index] if mass[index] > 0 else 0.5
            value += (0.5 - share if upper else share - 0.5) * grid.step
        return np.float64(np.clip(value, low, high))

    def ci(self, level: float = 0.95) -> tuple[np.float64, np.float64]:
        """Return the central (equal-tailed) interval holding `level` of the probability.

        Params:
           level: coverage probability in the open interval (0, 1).

        Raises:
           ValueError: if `level` is outside (0, 1).
        """
        tail = _tail(level)
        return self.quantile(tail), self.quantile(1.0 - tail)
