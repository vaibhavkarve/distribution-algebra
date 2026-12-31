#!/usr/bin/env python3
r"""The Gamma distribution, with closed-form scaling and same-scale sums.

A Gamma variable with shape $k > 0$ and scale $\theta > 0$ has density

$$
f(x) = \frac{x^{k - 1} e^{-x / \theta}}{\Gamma(k)\, \theta^k}, \qquad x > 0,
$$

mean $k\theta$ and variance $k\theta^2$. It models positive quantities such as
waiting times and sizes. The Exponential distribution with mean $\theta$ is
$\mathrm{Gamma}(1, \theta)$, which is what `Exponential` returns, and the
Chi-squared distribution with $\nu$ degrees of freedom is $\mathrm{Gamma}(\nu / 2, 2)$.

Exact rules, for independent operands:

* $c \cdot \mathrm{Gamma}(k, \theta) = \mathrm{Gamma}(k, c\theta)$ for $c > 0$, and so
  $\mathrm{Gamma}(k, \theta) / c = \mathrm{Gamma}(k, \theta / c)$.
* $\mathrm{Gamma}(k_1, \theta) + \mathrm{Gamma}(k_2, \theta) = \mathrm{Gamma}(k_1 + k_2, \theta)$
  when both have the same scale. A `ChiSquared` with $\nu$ degrees of freedom counts
  as $\mathrm{Gamma}(\nu / 2, 2)$ here.
* $\mathrm{Gamma}(1, \theta) - \mathrm{Gamma}(1, \theta) = \mathrm{Laplace}(0, \theta)$, the
  difference of two Exponentials with the same rate. A `ChiSquared` with 2 degrees of
  freedom counts as $\mathrm{Gamma}(1, 2)$ here.
* $\mathrm{Gamma}(1, \theta)^p = \mathrm{Weibull}(1 / p, \theta^p)$ for $p > 0$. A
  `ChiSquared` with 2 degrees of freedom counts as $\mathrm{Gamma}(1, 2)$ here.
* $c / \mathrm{Gamma}(k, \theta) = \mathrm{InverseGamma}(k, c / \theta)$ for $c > 0$, and
  $\mathrm{Gamma}(k, \theta)^{-1} = \mathrm{InverseGamma}(k, 1 / \theta)$.
* $X / (X + Y) = \mathrm{Beta}(k_1, k_2)$ for $X = \mathrm{Gamma}(k_1, \theta)$ and
  $Y = \mathrm{Gamma}(k_2, \theta)$ with the same scale, where both uses of $X$ are the
  same variable. `X` and `Y` may be sums, as in $X_1 / (X_1 + X_2 + X_3)$, and a
  `ChiSquared` with $\nu$ degrees of freedom counts as $\mathrm{Gamma}(\nu / 2, 2)$.
* $e^{\mathrm{Gamma}(1, \theta)} = \mathrm{Pareto}(1 / \theta, 1)$: the exponential of an
  Exponential is a Pareto. A `ChiSquared` with 2 degrees of freedom counts as
  $\mathrm{Gamma}(1, 2)$ here.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, log
from typing import Any, Self, cast

import numpy as np
import scipy
import scipy.optimize
import scipy.special
import scipy.stats
from attr import field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.fitting import (
    Fit,
    Method,
    Quantile,
    bracket_quantiles,
    check_brackets,
    check_moments,
    check_quantiles,
    fit_grouped,
    mean_var,
    prepare,
    require_range,
    solve,
    summarize,
)
from distribution_algebra.inverse_gamma import InverseGamma
from distribution_algebra.laplace import Laplace
from distribution_algebra.pareto import Pareto
from distribution_algebra.weibull import Weibull, power_of_weibull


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

    _scipy = scipy.stats.gamma

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `gamma` keyword arguments for these parameters."""
        return {"a": self.shape, "scale": self.scale}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Gamma distribution."""
        return resolve_rng(rng).gamma(shape=self.shape, scale=self.scale, size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.gamma.pdf(linspace, a=self.shape, scale=self.scale),
        )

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
        $\mathrm{Gamma}(k_1 + k_2, \theta)$. An independent `ChiSquared` with
        $\nu$ degrees of freedom is $\mathrm{Gamma}(\nu / 2, 2)$, so when $\theta = 2$
        adding it gives $\mathrm{Gamma}(k_1 + \nu / 2, 2)$. Anything else falls back to
        sampling.
        """
        # Imported here because `chisquared` imports this module.
        from distribution_algebra.chisquared import ChiSquared

        match other:
            case Gamma() if other.scale == self.scale:
                return Gamma(shape=self.shape + other.shape, scale=self.scale)
            case ChiSquared() if self.scale == 2:
                return Gamma(shape=self.shape + other.df / 2, scale=self.scale)
            case Weibull(shape=1) if other.scale == self.scale:
                return Gamma(shape=self.shape + 1, scale=self.scale)
            case _:
                return super().__add__(other)

    def __sub__(self, other: Any) -> Any:
        r"""Return `self - other`.

        The difference of two independent Exponentials with the same rate,
        $\mathrm{Gamma}(1, \theta) - \mathrm{Gamma}(1, \theta)$, is
        $\mathrm{Laplace}(0, \theta)$. A `ChiSquared` with 2 degrees of freedom is
        $\mathrm{Gamma}(1, 2)$. Anything else falls back to sampling.
        """
        # Imported here because `chisquared` imports this module.
        from distribution_algebra.chisquared import ChiSquared

        match other:
            case Gamma(shape=1) if self.shape == 1 and other.scale == self.scale:
                return Laplace(loc=0.0, scale=self.scale)
            case ChiSquared(df=2) if self.shape == 1 and self.scale == 2:
                return Laplace(loc=0.0, scale=2.0)
            case Weibull(shape=1) if self.shape == 1 and other.scale == self.scale:
                return Laplace(loc=0.0, scale=self.scale)
            case _:
                return super().__sub__(other)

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

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a number $c > 0$, $c / \mathrm{Gamma}(k, \theta) = \mathrm{InverseGamma}(k, c / \theta)$.
        Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return InverseGamma(shape=self.shape, scale=other / self.scale)
            case _:
                return super().__rtruediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        A power $p > 0$ of an Exponential is Weibull,
        $\mathrm{Gamma}(1, \theta)^p = \mathrm{Weibull}(1 / p, \theta^p)$. The power
        $-1$ of any Gamma is $\mathrm{InverseGamma}(k, 1 / \theta)$. Other shapes and
        powers fall back to sampling.
        """
        match other:
            case int() | float() if other == -1:
                return 1 / self
            case int() | float() if self.shape == 1 and (powered := power_of_weibull(1.0, self.scale, other)):
                return powered
            case _:
                return super().__pow__(other)

    def _exp(self) -> Any:
        r"""Return $e^X$: the Pareto with shape $1 / \theta$ for an Exponential, $k = 1$.

        Other shapes are sampled.
        """
        if self.shape == 1:
            return Pareto(shape=1 / self.scale)
        return super()._exp()

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[Gamma]:
        r"""Fit a Gamma to positive `data`.

        Maximum likelihood solves $\log k - \psi(k) = \log \bar x - \overline{\log x}$
        for the shape $k$, where $\psi$ is the digamma function and the bars are
        weighted averages, and sets the scale to $\bar x / k$. The method of moments
        matches the mean and variance.

        Params:
           data: the observed values, all positive.
           weights: how much each value counts. Defaults to equal weights.
           method: `"mle"` or `"moments"`.

        Raises:
           ValueError: if there is no data, a value is not positive and finite, the
              weights are invalid, the values are all equal or nearly so, or no shape
              from 1e-10 to 1e12 fits.

        Example:
           ```python
           from distribution_algebra import Fit, Gamma

           # Months from permit to completion.
           months: list[int] = [14, 18, 22, 25, 31, 40]
           fit: Fit[Gamma] = Gamma.fit(months)
           fit.distribution.mean  # 25.0
           ```
        """
        x, w = prepare(data, weights)
        require_range(x, low=0.0)
        mean, var = mean_var(x, w)
        if method == "moments":
            return summarize(cls.from_moments(mean, var), x, w)
        gap = log(mean) - float(np.sum(w * np.log(x)))
        if not gap > 1e-12:
            raise ValueError("The data are all equal or nearly so, so there is no spread to fit.")

        def shape_equation(k: float) -> float:
            """Return the maximum likelihood equation for the shape, zero at the answer."""
            return log(k) - float(scipy.special.digamma(k)) - gap

        shape = solve(shape_equation, 1e-10, 1e12, "shape")
        return summarize(cls(shape=shape, scale=mean / shape), x, w)

    @classmethod
    def from_moments(cls, mean: float, var: float) -> Self:
        """Return the Gamma with the given mean and variance.

        Raises:
           ValueError: if the mean is not positive or the variance is not positive.
        """
        check_moments(mean, var)
        return cls(shape=mean**2 / var, scale=var / mean)

    @classmethod
    def from_quantiles(cls, low: Quantile, high: Quantile) -> Self:
        """Return the Gamma with the given two quantiles.

        The ratio of the two values fixes the shape, and either value then fixes the
        scale.

        Params:
           low: a probability and the positive value below which that share lies.
           high: the same for a larger probability and value.

        Raises:
           ValueError: if the probabilities are not increasing inside (0, 1), the
              values are not positive and increasing, or no shape from 0.01 to
              100,000 gives their ratio.
        """
        check_quantiles(low, high, positive=True)
        (p1, x1), (p2, x2) = low, high

        def ratio_gap(k: float) -> float:
            """Return how far the quantile ratio of Gamma(k) is from the target."""
            return float(scipy.stats.gamma.ppf(p1, k) / scipy.stats.gamma.ppf(p2, k)) - x1 / x2

        shape = solve(ratio_gap, 1e-2, 1e5, "shape")
        return cls(shape=shape, scale=x2 / float(scipy.stats.gamma.ppf(p2, shape)))

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [log(self.shape), log(self.scale)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> Gamma:
        """Return the Gamma with the unbounded parameters `theta`."""
        return cls(shape=exp(float(theta[0])), scale=exp(float(theta[1])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[Gamma]:
        """Fit a Gamma to counts of observations in value ranges, by maximum likelihood.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
              The first should be 0 and the last may be `inf`.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid.
        """
        e, c = check_brackets(edges, counts)
        start = cls.from_quantiles(*bracket_quantiles(e, c))

        return fit_grouped(cls._from_unconstrained, start._unconstrained(), e, c)
