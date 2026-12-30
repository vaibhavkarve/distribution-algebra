#!/usr/bin/env python3
r"""The Irwin-Hall distribution, the sum of several independent equally wide Uniforms.

Add $n$ independent Uniform variables that each lie in an interval of the same width
$w$, with lower ends $a_1, \dots, a_n$. The total lies between $a = a_1 + \dots + a_n$
and $a + n w$, and has cdf

$$
F(x) = \frac{1}{n!} \sum_{k=0}^{\lfloor t \rfloor} (-1)^k \binom{n}{k} (t - k)^n,
\qquad t = \frac{x - a}{w},
$$

for $a \le x \le a + n w$. Two Uniforms give a triangle, three give a curve made of
three parabolas, and the shape approaches the Normal bell as $n$ grows. The mean is
$a + n w / 2$ and the variance is $n w^2 / 12$. A single Uniform is the case $n = 1$,
so `IrwinHall` starts at $n = 2$.

`Uniform` is deliberately its own class and not a constructor returning
`IrwinHall(1, ...)`, as `Exponential` returns a `Gamma`. A Uniform is far more common
than an Irwin-Hall, and keeping it a class keeps `isinstance`, the repr, its exact
closed-form cdf and quantile, its `low` and `high` fields, and its fitting methods
(`fit`, `fit_brackets`, `from_moments`), which a constructor function cannot hold.

Exact rules, for independent operands:

* $\mathrm{Uniform} + \mathrm{Uniform}$ with the same width is an `IrwinHall` with
  $n = 2$, and adding another Uniform of that width, or another Irwin-Hall with it,
  adds to $n$. The lower ends add.
* $c \cdot X + b$ for a number $c \ne 0$ is again an Irwin-Hall with width $|c| w$.
  A negative $c$ mirrors it, since the shape is symmetric.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, isclose
from typing import Any, cast

import numpy as np
import scipy.special
import scipy.stats
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.uniform import Uniform


def same_width(first: Uniform | IrwinHall, second: Uniform | IrwinHall) -> bool:
    """Return True if two summands have equal widths, up to a relative 1e-9.

    A Uniform stores its ends, so its width is a difference that carries the rounding
    error of its ends, and widths that are equal on paper can differ in the last digits.
    """
    return isclose(first.width, second.width, rel_tol=1e-9)


@frozen(kw_only=True)
class IrwinHall(UnivariateDistribution[np.float64]):
    r"""Sum of $n$ independent Uniforms that each have width $w$.

    Params:
       n: the number of Uniforms added, a whole number of at least 2.
       low: the lowest possible total, the sum of the Uniforms' lower ends.
       width: the width $w$ of each Uniform. The total lies between `low` and
          `low + n * width`.

    Example:
       ```python
       from distribution_algebra import Uniform

       # Three independent legs of a trip each take between 10 and 20 minutes,
       # with no time more likely than another.
       leg_a = Uniform(low=10, high=20)
       leg_b = Uniform(low=10, high=20)
       leg_c = Uniform(low=10, high=20)

       # Equal widths, so the total is exactly IrwinHall(n=3, low=30, width=10).
       trip = leg_a + leg_b + leg_c

       # Half the time the trip takes under 45 minutes.
       trip.cdf(45)  # 0.5
       ```
    """

    n: int = field(validator=validators.ge(2))
    low: float = field()
    width: float = field(validator=validators.gt(0.0))

    _scipy = scipy.stats.irwinhall

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `irwinhall` keyword arguments for these parameters."""
        return {"n": self.n, "loc": self.low, "scale": self.width}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent totals of `n` Uniforms."""
        steps = resolve_rng(rng).uniform(size=(self.n, size))
        return cast(NDArray[np.float64], self.low + self.width * steps.sum(axis=0))

    def _lower_quantile(self, q: float) -> float:
        r"""Return the `q`-quantile of the sum of `n` unit Uniforms, for `q` in $[0, 1/2]$.

        Below 1 the cdf is $t^n / n!$, which inverts in closed form. scipy's `ppf` searches
        for the root there, and fails to converge far in the tail.
        """
        with np.errstate(divide="ignore"):
            log_t = float(np.log(q) + scipy.special.gammaln(self.n + 1)) / self.n
        if log_t <= 0:
            return exp(log_t)
        return float(scipy.stats.irwinhall.ppf(q, self.n))

    def _ppf(self, q: float) -> float:
        """Return the inverse of the cumulative distribution function at `q`, using the symmetry above 1/2."""
        steps = self._lower_quantile(q) if q <= 0.5 else self.n - self._lower_quantile(1 - q)
        return self.low + self.width * steps

    def _isf(self, q: float) -> float:
        """Return the inverse of the survival function at `q`, accurate in the upper tail."""
        steps = self.n - self._lower_quantile(q) if q <= 0.5 else self._lower_quantile(1 - q)
        return self.low + self.width * steps

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.irwinhall.pdf(linspace, n=self.n, loc=self.low, scale=self.width),
        )

    @property
    def mean(self) -> float:
        r"""Mean $a + n w / 2$."""
        return self.low + self.n * self.width / 2

    @property
    def var(self) -> float:
        r"""Variance $n w^2 / 12$."""
        return self.n * self.width**2 / 12

    @property
    def median(self) -> float:
        """The middle of the support, since the distribution is symmetric."""
        return self.mean

    @property
    def mode(self) -> float:
        """The middle of the support, where the symmetric single-peaked density is highest."""
        return self.mean

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The interval from `low` to `low + n * width`."""
        return np.float64(self.low), np.float64(self.low + self.n * self.width)

    def _affine(self, scale: float, shift: float) -> IrwinHall:
        """Return `scale * self + shift` for a nonzero number `scale`."""
        high = self.low + self.n * self.width
        low = min(scale * self.low + shift, scale * high + shift)
        return IrwinHall(n=self.n, low=low, width=abs(scale) * self.width)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Adding a number shifts the interval. Adding an independent Uniform or
        Irwin-Hall of the same width adds to $n$ and to the lower end. Anything else
        falls back to sampling.
        """
        match other:
            case int() | float():
                return self._affine(1.0, other)
            case Uniform() if same_width(other, self):
                return IrwinHall(n=self.n + 1, low=self.low + other.low, width=self.width)
            case IrwinHall() if same_width(other, self):
                return IrwinHall(n=self.n + other.n, low=self.low + other.low, width=self.width)
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        r"""Return `self - other`.

        Subtracting a number shifts the interval, and subtracting an independent
        Uniform or Irwin-Hall of the same width is adding its mirror image. Anything
        else falls back to sampling.
        """
        match other:
            case int() | float():
                return self._affine(1.0, -other)
            case Uniform() | IrwinHall() if same_width(other, self):
                return self + (-other)
            case _:
                return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c \ne 0$ the result is an Irwin-Hall with width $|c| w$.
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

        For a number $c \ne 0$ the result is an Irwin-Hall with width $w / |c|$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other != 0:
                return self._affine(1 / other, 0.0)
            case _:
                return super().__truediv__(other)

    def __neg__(self) -> IrwinHall:
        """Return the mirror image of this distribution."""
        return self._affine(-1.0, 0.0)
