#!/usr/bin/env python3
r"""The continuous Uniform distribution, equally likely anywhere in an interval.

A Uniform variable on $[a, b]$ with $a < b$ has density

$$
f(x) = \frac{1}{b - a}, \qquad a \le x \le b,
$$

mean $(a + b) / 2$ and variance $(b - a)^2 / 12$. Every stretch of the interval
of the same length is equally likely. $\mathrm{Uniform}(0, 1)$ is the Beta
distribution $\mathrm{Beta}(1, 1)$.

Exact rules:

* $a \cdot \mathrm{Uniform}(l, h) + b = \mathrm{Uniform}(a l + b,\ a h + b)$ for numbers
  $a \ne 0$ and $b$. When $a < 0$ the endpoints swap, so
  $-\mathrm{Uniform}(l, h) = \mathrm{Uniform}(-h, -l)$. Division by a nonzero number and
  subtraction of or from a number are covered too.
* $|\mathrm{Uniform}(-h, h)| = \mathrm{Uniform}(0, h)$, and the absolute value of
  a Uniform on one side of 0 is itself or its negation.

* $\mathrm{Uniform}(a_1, a_1 + w) + \mathrm{Uniform}(a_2, a_2 + w)$ for independent
  Uniforms of the same width $w$ is the Irwin-Hall distribution with $n = 2$ (see
  `IrwinHall`), a triangle on $[a_1 + a_2,\ a_1 + a_2 + 2w]$. Further Uniforms of
  that width add to $n$. Differences of such Uniforms are covered too.

Sums of independent Uniforms of different widths are not Uniform, so they fall back to
Monte Carlo sampling, like every other operation.
"""

from __future__ import annotations

from math import sqrt
from typing import Any, Self, cast

import numpy as np
import scipy
from attr import Attribute, field, frozen
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.fitting import (
    Fit,
    Method,
    check_brackets,
    check_moments,
    fit_grouped,
    mean_var,
    prepare,
    summarize,
)


@frozen(kw_only=True)
class Uniform(UnivariateDistribution[np.float64]):
    r"""Continuous Uniform distribution on the interval $[a, b]$.

    Params:
       low: the lower end $a$ of the interval.
       high: the upper end $b$ of the interval. Must be greater than `low`.

    Example:
       ```python
       from distribution_algebra import Uniform

       # A bus comes every 12 minutes and you reach the stop at a random moment,
       # so your wait is equally likely to be anything from 0 to 12 minutes.
       wait = Uniform(low=0.0, high=12.0)

       # Adding a fixed 25-minute ride shifts the interval: Uniform(25, 37).
       trip = wait + 25

       # Converting to hours scales it: Uniform(0, 0.2).
       hours = wait / 60
       ```
    """

    low: float = field()
    high: float = field()

    @high.validator
    def _high_gt_low(self, _: Attribute[float], high: float) -> None:
        """Reject an interval whose `high` end is not greater than its `low` end.

        Raises:
           ValueError: if `high <= low`.
        """
        if not high > self.low:
            raise ValueError(f"'high' must be greater than 'low', got {high=}, {self.low=}")

    @property
    def width(self) -> float:
        r"""Width $b - a$ of the interval."""
        return self.high - self.low

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from the interval."""
        return resolve_rng(rng).uniform(low=self.low, high=self.high, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density, $1 / (b - a)$ inside the interval and 0 outside."""
        return cast(
            NDArray[np.float64],
            scipy.stats.uniform.pdf(linspace, loc=self.low, scale=self.width),
        )

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return $P(X \le x) = (x - a) / (b - a)$, clipped to 0 below the interval and 1 above it."""
        return np.asarray(
            scipy.stats.uniform.cdf(x, loc=self.low, scale=self.width),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse survival function $b - q (b - a)$."""
        return self.high - q * self.width

    def _ppf(self, q: float) -> float:
        """Return the exact inverse CDF $a + q (b - a)$."""
        return self.low + q * self.width

    @property
    def mean(self) -> float:
        r"""Mean $(a + b) / 2$, the midpoint of the interval."""
        return (self.low + self.high) / 2

    @property
    def var(self) -> float:
        r"""Variance $(b - a)^2 / 12$."""
        return self.width**2 / 12

    @property
    def median(self) -> float:
        r"""Median $(a + b) / 2$, the midpoint of the interval."""
        return self.mean

    @property
    def mode(self) -> float:
        r"""The midpoint $(a + b) / 2$.

        The density is the same everywhere in $[a, b]$, so every point of the
        interval is a mode. The midpoint is returned as a representative.
        """
        return self.mean

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The closed interval $[a, b]$."""
        return np.float64(self.low), np.float64(self.high)

    def _affine(self, scale: float, shift: float) -> Uniform:
        """Return `scale * self + shift` for a nonzero number `scale`."""
        ends = sorted((scale * self.low + shift, scale * self.high + shift))
        return Uniform(low=ends[0], high=ends[1])

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Adding a number $b$ shifts the interval:
        $\mathrm{Uniform}(l, h) + b = \mathrm{Uniform}(l + b, h + b)$. Adding an
        independent Uniform or Irwin-Hall of the same width gives an `IrwinHall`.
        Anything else falls back to sampling.
        """
        # Imported here because `irwinhall` imports this module.
        from distribution_algebra.irwinhall import IrwinHall, same_width

        match other:
            case int() | float():
                return self._affine(1.0, other)
            case Uniform() if same_width(other, self):
                return IrwinHall(n=2, low=self.low + other.low, width=self.width)
            case IrwinHall() if same_width(other, self):
                return other + self
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        r"""Return `self - other`.

        Subtracting a number $b$ shifts the interval:
        $\mathrm{Uniform}(l, h) - b = \mathrm{Uniform}(l - b, h - b)$. Subtracting an
        independent Uniform or Irwin-Hall of the same width adds its mirror image.
        Anything else falls back to sampling.
        """
        from distribution_algebra.irwinhall import IrwinHall, same_width

        match other:
            case int() | float():
                return self._affine(1.0, -other)
            case Uniform() | IrwinHall() if same_width(other, self):
                return self + (-other)
            case _:
                return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c \ne 0$, $c \cdot \mathrm{Uniform}(l, h)$ is Uniform on the
        interval from $c l$ to $c h$, with the endpoints swapped when $c < 0$.
        Multiplying by $0$ gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == 0:
                return point_mass(0)
            case int() | float():
                return self._affine(other, 0.0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c \ne 0$, $\mathrm{Uniform}(l, h) / c$ is Uniform on the
        interval from $l / c$ to $h / c$, with the endpoints swapped when $c < 0$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                ends = sorted((self.low / other, self.high / other))
                return Uniform(low=ends[0], high=ends[1])
            case _:
                return super().__truediv__(other)

    def __neg__(self) -> Uniform:
        r"""Return $-\mathrm{Uniform}(l, h) = \mathrm{Uniform}(-h, -l)$."""
        return self._affine(-1.0, 0.0)

    def __abs__(self) -> Any:
        r"""Return `abs(self)`.

        An interval centred on 0 folds onto its upper half,
        $|\mathrm{Uniform}(-h, h)| = \mathrm{Uniform}(0, h)$. An interval on one side
        of 0 gives `self` or `-self`. Any other interval falls back to sampling.
        """
        if self.low == -self.high:
            return Uniform(low=0.0, high=self.high)
        return super().__abs__()

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[Uniform]:
        """Fit a Uniform to `data`.

        Maximum likelihood takes the smallest and largest value as the ends, so the
        fitted interval never contains the whole range of a new sample. The method of
        moments matches the mean and variance.

        Params:
           data: the observed values.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: if there is no data, a value is not finite, the weights are
              invalid, or the values are all equal.
        """
        x, w = prepare(data, weights)
        mean, var = mean_var(x, w)
        if method == "moments":
            return summarize(cls.from_moments(mean, var), x, w)
        return summarize(cls(low=float(x.min()), high=float(x.max())), x, w)

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[Uniform]:
        """Fit a Uniform to counts of observations in value ranges, by maximum likelihood.

        The low end lies in the lowest range that holds observations and the high end
        in the highest, so both of those ranges must have finite edges. When only two
        neighbouring ranges hold observations, every width that keeps their ratio fits
        equally well, and the result is one of them.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid, or the lowest or highest
              range holding observations is open-ended.
        """
        e, c = check_brackets(edges, counts)
        used = np.flatnonzero(c)
        first, last = int(used[0]), int(used[-1])
        if not (np.isfinite(e[first]) and np.isfinite(e[last + 1])):
            raise ValueError(
                "A Uniform needs finite edges around the brackets that hold observations."
            )
        start_low, width_low = float(e[first]), float(e[first + 1] - e[first])
        start_high, width_high = float(e[last]), float(e[last + 1] - e[last])

        def make(theta: NDArray[np.float64]) -> Uniform:
            """Return the Uniform whose ends sit a logistic share of the way through their ranges."""
            share = 1 / (1 + np.exp(-theta))
            return cls(
                low=start_low + width_low * float(share[0]),
                high=start_high + width_high * float(share[1]),
            )

        return fit_grouped(make, [0.0, 0.0], e, c)

    @classmethod
    def from_moments(cls, mean: float, var: float) -> Self:
        """Return the Uniform with the given mean and variance.

        Raises:
           ValueError: if the variance is not positive.
        """
        check_moments(mean, var)
        half_width = sqrt(3 * var)
        return cls(low=mean - half_width, high=mean + half_width)
