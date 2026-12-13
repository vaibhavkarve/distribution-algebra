#!/usr/bin/env python3
r"""The half-normal distribution, the size of a centred Normal.

If $Z \sim \mathcal{N}(0, \sigma^2)$, then $|Z|$ is half-normal with scale
$\sigma > 0$. Its density is twice the Normal's on the positive half-line,

$$
f(x) = \frac{\sqrt{2}}{\sigma \sqrt{\pi}} \exp\left(-\frac{x^2}{2\sigma^2}\right),
\qquad x \ge 0,
$$

with mean $\sigma \sqrt{2 / \pi}$ and variance $\sigma^2 (1 - 2 / \pi)$.

Exact rules, for a number $c > 0$:

* $\bigl|\mathcal{N}(0, \sigma^2)\bigr| = \mathrm{HalfNormal}(\sigma)$ (see `Normal.__abs__`).
* $c \cdot \mathrm{HalfNormal}(\sigma) = \mathrm{HalfNormal}(c \sigma)$, and so
  $\mathrm{HalfNormal}(\sigma) / c = \mathrm{HalfNormal}(\sigma / c)$.
* $\mathrm{HalfNormal}(\sigma)^2 = \sigma^2 \chi^2(1) = \mathrm{Gamma}(1/2, 2\sigma^2)$,
  the same as the square of $\mathcal{N}(0, \sigma^2)$.
* $|\mathrm{HalfNormal}(\sigma)|$ is itself, as for every variable that is never negative.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import pi, sqrt
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.gamma import Gamma


@frozen(kw_only=True)
class HalfNormal(UnivariateDistribution[np.float64]):
    r"""Half-normal distribution with scale $\sigma$: the law of $|Z|$ for $Z \sim \mathcal{N}(0, \sigma^2)$.

    Params:
       scale: the scale $\sigma > 0$, the standard deviation of the centred Normal
          whose absolute value this is. Note that this is a standard deviation, not
          a variance.

    Example:
       ```python
       from distribution_algebra import HalfNormal, Normal

       # A machined rod is cut to length with an error of Normal(0, 0.04) mm.
       error = Normal(mean=0, var=0.04)

       # How far off the cut is, in either direction: HalfNormal(0.2), exact.
       miss = abs(error)
       assert miss == HalfNormal(scale=0.2)

       # In micrometres the scale grows by 1000: HalfNormal(200).
       miss_um = 1000 * miss
       ```
    """

    scale: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values, the absolute values of centred Normal draws."""
        return np.abs(resolve_rng(rng).normal(loc=0.0, scale=self.scale, size=size))

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`, and 0 below 0."""
        return cast(NDArray[np.float64], scipy.stats.halfnorm.pdf(linspace, scale=self.scale))

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact cumulative distribution function $P(X \le x) = \mathrm{erf}(x / \sigma\sqrt{2})$.

        Computed with `erf` itself, which stays accurate for tiny $x$, where
        $2\Phi(x / \sigma) - 1$ (as in `scipy.stats.halfnorm`) loses its digits.
        """
        points = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
        return np.asarray(scipy.special.erf(points / (self.scale * sqrt(2))), dtype=np.float64)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        r"""Return the exact survival function $P(X > x) = \mathrm{erfc}(x / \sigma\sqrt{2})$, accurate far into the upper tail."""
        points = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
        return np.asarray(scipy.special.erfc(points / (self.scale * sqrt(2))), dtype=np.float64)

    def _isf(self, q: float) -> float:
        r"""Return the exact inverse survival function $\sigma\sqrt{2}\,\mathrm{erfc}^{-1}(q)$."""
        return self.scale * sqrt(2) * float(scipy.special.erfcinv(q))

    def _ppf(self, q: float) -> float:
        r"""Return the exact inverse CDF $\sigma\sqrt{2}\,\mathrm{erf}^{-1}(q)$, accurate for tiny `q`."""
        return self.scale * sqrt(2) * float(scipy.special.erfinv(q))

    @property
    def mean(self) -> float:
        r"""Mean $\sigma \sqrt{2 / \pi}$."""
        return self.scale * sqrt(2 / pi)

    @property
    def var(self) -> float:
        r"""Variance $\sigma^2 (1 - 2 / \pi)$."""
        return self.scale**2 * (1 - 2 / pi)

    @property
    def median(self) -> float:
        r"""Median $\sigma \sqrt{2}\, \mathrm{erf}^{-1}(1/2)$, about $0.674\sigma$."""
        return self._ppf(0.5)

    @property
    def mode(self) -> float:
        """Mode $0$, where the density is highest."""
        return 0.0

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \mathrm{HalfNormal}(\sigma) =
        \mathrm{HalfNormal}(c \sigma)$. Multiplying by $0$ gives the constant $0$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return HalfNormal(scale=self.scale * other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\mathrm{HalfNormal}(\sigma) / c =
        \mathrm{HalfNormal}(\sigma / c)$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return HalfNormal(scale=self.scale / other)
            case _:
                return super().__truediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        The square is that of the centred Normal it folds:
        $\mathrm{HalfNormal}(\sigma)^2 = \sigma^2 \chi^2(1) = \mathrm{Gamma}(1/2, 2\sigma^2)$,
        and $\mathrm{HalfNormal}(1)^2 = \chi^2(1)$. Other powers fall back to sampling.
        """
        match other:
            case int() | float() if other == 2 and self.scale == 1:
                return ChiSquared(df=1.0)
            case int() | float() if other == 2:
                return Gamma(shape=0.5, scale=2 * self.scale**2)
            case _:
                return super().__pow__(other)
