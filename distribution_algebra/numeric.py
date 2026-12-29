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
   at most `Config.grid_points` steps.

When the tolerance can't be met, for example for a `Cauchy` or other very heavy tail,
`error_bound` is None and `cdf`, `quantile`, `ci` and `median` come from the sample, as
for any other `VectorizedDistribution`. Operations that have no exact or numeric rule,
such as a product, also use the sample, which is always available as `sample`.
"""

from __future__ import annotations

from collections import Counter
from functools import cached_property
from math import ceil, inf, isfinite
from typing import Any

import attr
import numpy as np
from numpy.typing import NDArray
from scipy import fft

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


@attr.frozen
class _Grid:
    """The distribution of a sum on the points `values`, spaced `step` apart."""

    values: NDArray[np.float64]
    mass: NDArray[np.float64]
    step: float
    error_bound: float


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


def _convolve(parts: list[tuple[NDArray[np.float64], int]]) -> NDArray[np.float64]:
    """Return the mass function of the sum of independent lattice variables.

    Each part is a mass function and how many independent copies of it are added.
    """
    length = 1 + sum(count * (len(mass) - 1) for mass, count in parts)
    size = fft.next_fast_len(length, real=True)
    transform = np.ones(size // 2 + 1, dtype=np.complex128)
    for mass, count in parts:
        transform *= fft.rfft(mass, size) ** count
    total = np.clip(fft.irfft(transform, size)[:length], 0.0, None)
    return total / total.sum()


def _window(mass: NDArray[np.float64], width: int) -> float:
    """Return the most probability that `width` neighboring grid points hold."""
    total = np.concatenate([[0.0], np.cumsum(mass)])
    width = min(width, len(mass))
    return float((total[width:] - total[:-width]).max())


def _solve(
    terms: list[tuple[float, UnivariateDistribution[Any]]],
    shift: float,
    tolerance: float,
    grid_points: int,
    tail: float,
) -> _Grid | None:
    """Return the grid for `sum(a * X) + shift`, or None if it can't meet `tolerance`."""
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
    if tolerance < cut:
        return None  # No grid could be that accurate.
    points = min(_FIRST_GRID, grid_points)
    while True:
        step = 1.0 if discrete else total_width / points
        if not discrete and step < 1 and any(not laws[key].is_continuous for key in groups):
            step = 1 / ceil(1 / step)  # Puts every whole number on a grid point.
        # Point numbers this far out would not be exact as floats or integers.
        if total_width / step > 2 * grid_points or farthest / step > 2**50:
            return None
        parts, start, inexact = [], 0, 0
        for key, count in groups.items():
            factor = key[0]
            mass, first = _masses(laws[key], factor, spans[key], step)
            if not abs(mass.sum() - 1) < 1e-8:
                return None  # The distribution's own cdf is not accurate here.
            parts.append((mass, count))
            start += count * first
            on_grid = not laws[key].is_continuous and abs(factor / step - round(factor / step)) < 1e-9
            inexact += 0 if on_grid else count
        total = _convolve(parts)
        reach = max(inexact / 2, 1) if inexact else 0
        bound = cut + (_window(total, ceil(2 * reach) + 1) if inexact else 0.0)
        if bound <= tolerance:
            values = np.asarray((start + np.arange(len(total))) * step + shift, dtype=np.float64)
            return _Grid(values=values, mass=total, step=step, error_bound=bound)
        if not inexact or points >= grid_points:
            return None
        # The bound shrinks roughly in proportion to the step.
        points = min(grid_points, points * 2 ** max(1, ceil(np.log2(bound / tolerance))))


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
        """The grid, computed on first use, or None when the tolerance can't be met."""
        terms, shift = self._terms
        with np.errstate(over="ignore", under="ignore"):
            return _solve(terms, shift, self._tolerance, self._grid_points, self._tail_probability)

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
