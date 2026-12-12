#!/usr/bin/env python3
r"""The Gamma distribution, with closed-form scaling and same-scale sums.

A Gamma variable with shape $k > 0$ and scale $\theta > 0$ has density

$$
f(x) = \frac{x^{k - 1} e^{-x / \theta}}{\Gamma(k)\, \theta^k}, \qquad x > 0,
$$

mean $k\theta$ and variance $k\theta^2$. It models positive quantities such as
waiting times and sizes. The Exponential distribution with mean $\theta$ is
$\mathrm{Gamma}(1, \theta)$, and the Chi-squared distribution with $\nu$ degrees of
freedom is $\mathrm{Gamma}(\nu / 2, 2)$.

Exact rules, for independent operands:

* $c \cdot \mathrm{Gamma}(k, \theta) = \mathrm{Gamma}(k, c\theta)$ for $c > 0$, and so
  $\mathrm{Gamma}(k, \theta) / c = \mathrm{Gamma}(k, \theta / c)$.
* $\mathrm{Gamma}(k_1, \theta) + \mathrm{Gamma}(k_2, \theta) = \mathrm{Gamma}(k_1 + k_2, \theta)$
  when both have the same scale. An `Exponential` with rate $1 / \theta$ counts as
  $\mathrm{Gamma}(1, \theta)$ here, and a `ChiSquared` with $\nu$ degrees of freedom
  counts as $\mathrm{Gamma}(\nu / 2, 2)$.

Every other operation falls back to Monte Carlo sampling.
"""

from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass


@frozen(kw_only=True)
class Gamma(UnivariateDistribution[np.float64]):
    r"""Gamma distribution with shape $k$ and scale $\theta$.

    Params:
       shape: the shape parameter $k > 0$. For integer $k$ this is the number of
          independent Exponential waiting times being added up.
       scale: the scale parameter $\theta > 0$, the mean of each of those waiting
          times. The rate is $1 / \theta$.

    Example:
       ```python
       from distribution_algebra import Gamma

       # Each of 3 independent tasks takes an Exponential time with mean 2 hours,
       # which is Gamma(shape=1, scale=2).
       task_a = Gamma(shape=1, scale=2.0)
       task_b = Gamma(shape=1, scale=2.0)
       task_c = Gamma(shape=1, scale=2.0)

       # Same scale, so the shapes add up: the total is exactly Gamma(3, 2).
       total = task_a + task_b + task_c

       # Converting hours to minutes scales the distribution: Gamma(3, 120).
       minutes = 60 * total
       ```
    """

    shape: float = field(validator=validators.gt(0.0))
    scale: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Gamma distribution."""
        return resolve_rng(rng).gamma(shape=self.shape, scale=self.scale, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.gamma.pdf(linspace, a=self.shape, scale=self.scale),
        )

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.gamma.cdf(x, a=self.shape, scale=self.scale),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.gamma.sf(x, a=self.shape, scale=self.scale),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(
            scipy.stats.gamma.isf(q, a=self.shape, scale=self.scale)
        )

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`."""
        return float(scipy.stats.gamma.ppf(q, a=self.shape, scale=self.scale))

    @property
    def mean(self) -> float:
        r"""Mean $k\theta$."""
        return self.shape * self.scale

    @property
    def var(self) -> float:
        r"""Variance $k\theta^2$."""
        return self.shape * self.scale**2

    @property
    def median(self) -> float:
        """Exact median, computed from the inverse CDF.

        The Gamma median has no closed form, so we use scipy's exact value.
        """
        return float(scipy.stats.gamma.median(a=self.shape, scale=self.scale))

    @property
    def mode(self) -> float:
        r"""Mode $(k - 1)\theta$ for $k \ge 1$, else $0$.

        When $k < 1$ the density grows without bound as $x \to 0$, so the mode is
        at the edge of the support, $0$.
        """
        return max(self.shape - 1, 0.0) * self.scale

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Two independent Gamma variables with the same scale $\theta$ add up to
        $\mathrm{Gamma}(k_1 + k_2, \theta)$. An independent `Exponential` with rate
        $1 / \theta$ is $\mathrm{Gamma}(1, \theta)$, so adding it gives
        $\mathrm{Gamma}(k_1 + 1, \theta)$. Likewise an independent `ChiSquared` with
        $\nu$ degrees of freedom is $\mathrm{Gamma}(\nu / 2, 2)$, so when $\theta = 2$
        adding it gives $\mathrm{Gamma}(k_1 + \nu / 2, 2)$. Anything else falls back to
        sampling.
        """
        # Imported here because `exponential` and `chisquared` import this module.
        from distribution_algebra.chisquared import ChiSquared
        from distribution_algebra.exponential import Exponential

        match other:
            case Gamma() if other.scale == self.scale:
                return Gamma(shape=self.shape + other.shape, scale=self.scale)
            case Exponential() if other.scale == self.scale:
                return Gamma(shape=self.shape + 1, scale=self.scale)
            case ChiSquared() if self.scale == 2:
                return Gamma(shape=self.shape + other.df / 2, scale=self.scale)
            case _:
                return super().__add__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \mathrm{Gamma}(k, \theta) = \mathrm{Gamma}(k, c\theta)$.
        Multiplying by $0$ gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Gamma(shape=self.shape, scale=self.scale * other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\mathrm{Gamma}(k, \theta) / c = \mathrm{Gamma}(k, \theta / c)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Gamma(shape=self.shape, scale=self.scale / other)
            case _:
                return super().__truediv__(other)
