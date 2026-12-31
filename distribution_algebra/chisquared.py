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
rate $1 / 2$, $\mathrm{Gamma}(1, 2)$.

Exact rules, for independent operands:

* $c / \chi^2(k) = \mathrm{InverseGamma}(k / 2, c / 2)$ for $c > 0$, and
  $\chi^2(k)^{-1} = \mathrm{InverseGamma}(k / 2, 1 / 2)$.
* $\chi^2(k_1) + \chi^2(k_2) = \chi^2(k_1 + k_2)$, and adding a $\mathrm{Gamma}(a, 2)$
  gives $\mathrm{Gamma}(a + k / 2, 2)$. That covers an `Exponential` with rate $1 / 2$,
  which is $\mathrm{Gamma}(1, 2)$.
* $c \cdot \chi^2(k) = \mathrm{Gamma}(k / 2, 2c)$ for $c > 0$, and so
  $\chi^2(k) / c = \mathrm{Gamma}(k / 2, 2 / c)$.
* $Z^2 = \chi^2(1)$ for a standard Normal $Z$ (see `Normal.__pow__`).
* $\chi^2(2) - \chi^2(2) = \mathrm{Laplace}(0, 2)$, and the same when one side is a
  $\mathrm{Gamma}(1, 2)$.
* $\chi^2(2)^p = \mathrm{Weibull}(1 / p, 2^p)$ for $p > 0$.
* $e^{\chi^2(2)} = \mathrm{Pareto}(1 / 2, 1)$.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, log
from typing import Any, cast

import numpy as np
import scipy
import scipy.optimize
import scipy.special
from attr import field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.fitting import (
    Fit,
    Method,
    bracket_quantiles,
    check_brackets,
    fit_grouped,
    prepare,
    require_range,
    solve,
    summarize,
)
from distribution_algebra.gamma import Gamma
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.laplace import Laplace
from distribution_algebra.pareto import Pareto
from distribution_algebra.weibull import Weibull, power_of_weibull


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

    _scipy = scipy.stats.chi2

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `chi2` keyword arguments for these parameters."""
        return {"df": self.df}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Chi-squared distribution."""
        return resolve_rng(rng).chisquare(df=self.df, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(NDArray[np.float64], scipy.stats.chi2.pdf(linspace, df=self.df))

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
        \chi^2(k_1 + k_2)$. Adding an independent $\mathrm{Gamma}(a, 2)$ gives
        $\mathrm{Gamma}(a + k / 2, 2)$, which covers an `Exponential` with rate $1 / 2$.
        Anything else falls back to sampling.
        """
        match other:
            case ChiSquared():
                return ChiSquared(df=self.df + other.df)
            case Gamma() if other.scale == 2:
                return Gamma(shape=other.shape + self.df / 2, scale=2.0)
            case Weibull(shape=1, scale=2):
                return Gamma(shape=1 + self.df / 2, scale=2.0)
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        r"""Return `self - other`.

        With 2 degrees of freedom this is an Exponential with rate $1 / 2$, so
        subtracting an independent one of those, or another $\chi^2(2)$, gives
        $\mathrm{Laplace}(0, 2)$. Anything else falls back to sampling.
        """
        if self.df == 2:
            match other:
                case ChiSquared(df=2) | Gamma(shape=1, scale=2) | Weibull(shape=1, scale=2):
                    return Laplace(loc=0.0, scale=2.0)
        return super().__sub__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \chi^2(k) = \mathrm{Gamma}(k / 2, 2c)$, and
        $1 \cdot \chi^2(k)$ is $\chi^2(k)$ itself (every distribution keeps itself under `* 1`). Multiplying by $0$ gives the
        constant $0$. Anything else falls back to sampling.
        """
        match other:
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
            case int() | float() if other > 0:
                return Gamma(shape=self.df / 2, scale=2.0 / other)
            case _:
                return super().__truediv__(other)

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a number $c > 0$, $c / \chi^2(k) = \mathrm{InverseGamma}(k / 2, c / 2)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return InverseGamma(shape=self.df / 2, scale=other / 2)
            case _:
                return super().__rtruediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        With 2 degrees of freedom this is $\mathrm{Gamma}(1, 2)$, an Exponential, so a
        power $p > 0$ is $\mathrm{Weibull}(1 / p, 2^p)$. Anything else falls back to
        sampling. The power $-1$, with any degrees of freedom, is
        $\mathrm{InverseGamma}(k / 2, 1 / 2)$.
        """
        match other:
            case int() | float() if other == -1:
                return 1 / self
            case int() | float() if self.df == 2 and (powered := power_of_weibull(1.0, 2.0, other)):
                return powered
            case _:
                return super().__pow__(other)

    def _exp(self) -> Any:
        r"""Return $e^X$: with 2 degrees of freedom, an Exponential, this is $\mathrm{Pareto}(1 / 2, 1)$.

        Other degrees of freedom are sampled.
        """
        if self.df == 2:
            return Pareto(shape=0.5)
        return super()._exp()

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[ChiSquared]:
        r"""Fit a Chi-squared to positive `data`.

        Maximum likelihood solves $\psi(k / 2) = \overline{\log x} - \log 2$ for the
        degrees of freedom $k$, where $\psi$ is the digamma function. The method of
        moments sets $k$ to the mean of the data.

        Params:
           data: the observed values, all positive.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: if there is no data, a value is not positive and finite, the
              weights are invalid, or the degrees of freedom fall outside the range
              searched (from 1e-10 to 1e12).
        """
        x, w = prepare(data, weights)
        require_range(x, low=0.0)
        if method == "moments":
            return summarize(cls(df=float(np.sum(w * x))), x, w)
        target = float(np.sum(w * np.log(x))) - log(2)

        def df_equation(k: float) -> float:
            """Return the maximum likelihood equation for `df`, zero at the answer."""
            return float(scipy.special.digamma(k / 2)) - target

        return summarize(cls(df=solve(df_equation, 1e-10, 1e12, "degrees of freedom")), x, w)

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [log(self.df)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> ChiSquared:
        """Return the ChiSquared with the unbounded parameters `theta`."""
        return cls(df=exp(float(theta[0])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[ChiSquared]:
        """Fit a Chi-squared to counts of observations in value ranges, by maximum likelihood.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
              The first should be 0 and the last may be `inf`.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid.
        """
        e, c = check_brackets(edges, counts)
        (_, x1), (_, x2) = bracket_quantiles(e, c)

        return fit_grouped(cls._from_unconstrained, [log(max((x1 + x2) / 2, 1e-3))], e, c)
