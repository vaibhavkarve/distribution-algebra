#!/usr/bin/env python3
r"""The Exponential distribution, the waiting time of a Poisson process.

An Exponential variable with rate $\lambda > 0$ has density

$$
f(x) = \lambda e^{-\lambda x}, \qquad x \ge 0,
$$

mean $1 / \lambda$ and variance $1 / \lambda^2$. It is the waiting time until the
next event when events happen at an average rate of $\lambda$ per unit time, and
it is memoryless: $P(X > s + t \mid X > s) = P(X > t)$. It is the Gamma
distribution with shape $1$: $\mathrm{Exp}(\lambda) = \mathrm{Gamma}(1, 1 / \lambda)$.

Exact rules, for independent operands:

* $c \cdot \mathrm{Exp}(\lambda) = \mathrm{Exp}(\lambda / c)$ for $c > 0$, and so
  $\mathrm{Exp}(\lambda) / c = \mathrm{Exp}(c\lambda)$.
* $\mathrm{Exp}(\lambda) + \mathrm{Exp}(\lambda) = \mathrm{Gamma}(2, 1 / \lambda)$ when
  both have the same rate, and more generally
  $\mathrm{Exp}(\lambda) + \mathrm{Gamma}(k, 1 / \lambda) = \mathrm{Gamma}(k + 1, 1 / \lambda)$.
  So the sum of $n$ independent $\mathrm{Exp}(\lambda)$ is $\mathrm{Gamma}(n, 1 / \lambda)$.
* $\mathrm{Exp}(1 / 2)$ is $\chi^2(2)$, so $\mathrm{Exp}(1 / 2) + \chi^2(k) = \chi^2(k + 2)$.

Every other operation falls back to Monte Carlo sampling.
"""

from math import log
from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.gamma import Gamma


@frozen(kw_only=True)
class Exponential(UnivariateDistribution[np.float64]):
    r"""Exponential distribution with rate $\lambda$.

    Params:
       rate: the rate $\lambda > 0$, the average number of events per unit time.
          The mean waiting time is $1 / \lambda$.

    Example:
       ```python
       from distribution_algebra import Exponential

       # Customers arrive at a rate of 6 per hour, so the wait for each next
       # customer is Exponential(rate=6), with mean 10 minutes.
       first = Exponential(rate=6.0)
       second = Exponential(rate=6.0)

       # Same rate, so the wait for the second customer is exactly Gamma(2, 1/6).
       two_customers = first + second

       # Converting hours to minutes scales the distribution: Exponential(rate=0.1).
       minutes = 60 * first
       ```
    """

    rate: float = field(validator=validators.gt(0.0))

    @property
    def scale(self) -> float:
        r"""Scale $1 / \lambda$, the mean waiting time."""
        return 1 / self.rate

    def to_gamma(self) -> Gamma:
        r"""Return the same distribution as $\mathrm{Gamma}(1, 1 / \lambda)$."""
        return Gamma(shape=1.0, scale=self.scale)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent waiting times."""
        return resolve_rng(rng).exponential(scale=self.scale, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(NDArray[np.float64], scipy.stats.expon.pdf(linspace, scale=self.scale))

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.expon.cdf(x, scale=self.scale),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.expon.sf(x, scale=self.scale),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(
            scipy.stats.expon.isf(q, scale=self.scale)
        )

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`."""
        return float(scipy.stats.expon.ppf(q, scale=self.scale))

    @property
    def mean(self) -> float:
        r"""Mean $1 / \lambda$."""
        return self.scale

    @property
    def var(self) -> float:
        r"""Variance $1 / \lambda^2$."""
        return self.scale**2

    @property
    def median(self) -> float:
        r"""Median $\ln 2 / \lambda$."""
        return log(2) * self.scale

    @property
    def mode(self) -> float:
        """Mode $0$: the density is largest at the edge of the support."""
        return 0.0

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Two independent Exponentials with the same rate $\lambda$ add up to
        $\mathrm{Gamma}(2, 1 / \lambda)$, and an Exponential plus an independent
        $\mathrm{Gamma}(k, 1 / \lambda)$ is $\mathrm{Gamma}(k + 1, 1 / \lambda)$.
        With rate $1 / 2$ it is $\chi^2(2)$, so adding an independent `ChiSquared` with
        $k$ degrees of freedom gives $\chi^2(k + 2)$. Anything else falls back to
        sampling.
        """
        # Imported here because `chisquared` imports this module.
        from distribution_algebra.chisquared import ChiSquared

        match other:
            case Exponential() if other.rate == self.rate:
                return Gamma(shape=2.0, scale=self.scale)
            case Gamma() if other.scale == self.scale:
                return Gamma(shape=other.shape + 1, scale=other.scale)
            case ChiSquared() if self.scale == 2:
                return ChiSquared(df=other.df + 2)
            case _:
                return super().__add__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \mathrm{Exp}(\lambda) = \mathrm{Exp}(\lambda / c)$.
        Multiplying by $0$ gives the constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Exponential(rate=self.rate / other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\mathrm{Exp}(\lambda) / c = \mathrm{Exp}(c\lambda)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return Exponential(rate=self.rate * other)
            case _:
                return super().__truediv__(other)
