#!/usr/bin/env python3
r"""The Chi-squared distribution, the sum of squared standard Normals.

A Chi-squared variable with $k > 0$ degrees of freedom has density

$$
f(x) = \frac{x^{k/2 - 1} e^{-x/2}}{2^{k/2}\, \Gamma(k/2)}, \qquad x > 0,
$$

mean $k$ and variance $2k$. For whole-number $k$ it is the sum of the squares of
$k$ independent standard Normals, $Z_1^2 + \dots + Z_k^2$. It is the Gamma
distribution with shape $k / 2$ and scale $2$:
$\chi^2(k) = \mathrm{Gamma}(k / 2, 2)$, and $\chi^2(2)$ is the Exponential with
rate $1 / 2$.

Exact rules, for independent operands:

* $\chi^2(k_1) + \chi^2(k_2) = \chi^2(k_1 + k_2)$. An `Exponential` with rate $1 / 2$
  counts as $\chi^2(2)$, and adding a $\mathrm{Gamma}(a, 2)$ gives
  $\mathrm{Gamma}(a + k / 2, 2)$.
* $c \cdot \chi^2(k) = \mathrm{Gamma}(k / 2, 2c)$ for $c > 0$, and so
  $\chi^2(k) / c = \mathrm{Gamma}(k / 2, 2 / c)$.
* $Z^2 = \chi^2(1)$ for a standard Normal $Z$ (see `Normal.__pow__`).

Every other operation falls back to Monte Carlo sampling.
"""

from typing import Any, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.exponential import Exponential
from distribution_algebra.gamma import Gamma


@frozen(kw_only=True)
class ChiSquared(UnivariateDistribution[np.float64]):
    r"""Chi-squared distribution with $k$ degrees of freedom.

    Params:
       df: the degrees of freedom $k > 0$. For whole-number $k$ this is the number
          of independent squared standard Normals being added up.

    Example:
       ```python
       from distribution_algebra import ChiSquared, Normal

       # A dart lands at a horizontal and a vertical error from the bullseye, each
       # a standard Normal. Squaring a standard Normal gives exactly ChiSquared(1).
       across = Normal(mean=0, var=1) ** 2
       down = Normal(mean=0, var=1) ** 2

       # The squared distance from the bullseye adds the two: ChiSquared(2).
       squared_distance = across + down

       # Adding one more independent axis, say depth, gives ChiSquared(3).
       in_3d = squared_distance + ChiSquared(df=1)
       ```
    """

    df: float = field(validator=validators.gt(0.0))

    def to_gamma(self) -> Gamma:
        r"""Return the same distribution as $\mathrm{Gamma}(k / 2, 2)$."""
        return Gamma(shape=self.df / 2, scale=2.0)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Chi-squared distribution."""
        return resolve_rng(rng).chisquare(df=self.df, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(NDArray[np.float64], scipy.stats.chi2.pdf(linspace, df=self.df))

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(scipy.stats.chi2.cdf(x, df=self.df), dtype=np.float64)

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(scipy.stats.chi2.sf(x, df=self.df), dtype=np.float64)

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(scipy.stats.chi2.isf(q, df=self.df))

    def _ppf(self, q: float) -> float:
        """Return scipy's exact inverse CDF at `q`."""
        return float(scipy.stats.chi2.ppf(q, df=self.df))

    @property
    def mean(self) -> float:
        r"""Mean $k$."""
        return self.df

    @property
    def var(self) -> float:
        r"""Variance $2k$."""
        return 2 * self.df

    @property
    def median(self) -> float:
        """Exact median, computed from the inverse CDF.

        The Chi-squared median has no closed form, so we use scipy's exact value.
        """
        return float(scipy.stats.chi2.median(df=self.df))

    @property
    def mode(self) -> float:
        r"""Mode $k - 2$ for $k \ge 2$, else $0$.

        When $k < 2$ the density grows without bound as $x \to 0$, so the mode is at
        the edge of the support, $0$.
        """
        return max(self.df - 2, 0.0)

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __add__(self, other: Any) -> Any:
        r"""Return `self + other`.

        Independent Chi-squared variables add up, $\chi^2(k_1) + \chi^2(k_2) =
        \chi^2(k_1 + k_2)$. An independent `Exponential` with rate $1 / 2$ is
        $\chi^2(2)$, so adding it gives $\chi^2(k + 2)$, and adding an independent
        $\mathrm{Gamma}(a, 2)$ gives $\mathrm{Gamma}(a + k / 2, 2)$. Anything else
        falls back to sampling.
        """
        match other:
            case ChiSquared():
                return ChiSquared(df=self.df + other.df)
            case Exponential() if other.scale == 2:
                return ChiSquared(df=self.df + 2)
            case Gamma() if other.scale == 2:
                return Gamma(shape=other.shape + self.df / 2, scale=2.0)
            case _:
                return super().__add__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \chi^2(k) = \mathrm{Gamma}(k / 2, 2c)$, and
        $1 \cdot \chi^2(k)$ is $\chi^2(k)$ itself. Multiplying by $0$ gives the
        constant $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == 1:
                return self
            case int() | float() if other > 0:
                return Gamma(shape=self.df / 2, scale=2.0 * other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\chi^2(k) / c = \mathrm{Gamma}(k / 2, 2 / c)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == 1:
                return self
            case int() | float() if other > 0:
                return Gamma(shape=self.df / 2, scale=2.0 / other)
            case _:
                return super().__truediv__(other)
