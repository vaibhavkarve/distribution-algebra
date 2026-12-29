#!/usr/bin/env python3
r"""The inverse gamma distribution, the reciprocal of a Gamma and the usual prior for a variance.

An inverse gamma variable with shape $\alpha > 0$ and scale $\beta > 0$ has density

$$
f(x) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{-\alpha - 1} e^{-\beta / x}, \qquad x > 0.
$$

It is $1 / X$ for $X$ a $\mathrm{Gamma}(\alpha, 1 / \beta)$. Its mean
$\beta / (\alpha - 1)$ is infinite for $\alpha \le 1$ and its variance is infinite for
$\alpha \le 2$. It is the conjugate prior for the unknown variance of a Normal.

Exact rules, for numbers $c > 0$:

* $c / \mathrm{Gamma}(k, \theta) = \mathrm{InverseGamma}(k, c / \theta)$, and
  $\mathrm{Gamma}(k, \theta)^{-1} = \mathrm{InverseGamma}(k, 1 / \theta)$. A
  `ChiSquared` with $\nu$ degrees of freedom counts as $\mathrm{Gamma}(\nu / 2, 2)$
  here, and a `Weibull` with shape 1 as $\mathrm{Gamma}(1, \theta)$.
* $c / \mathrm{InverseGamma}(\alpha, \beta) = \mathrm{Gamma}(\alpha, c / \beta)$, and
  $\mathrm{InverseGamma}(\alpha, \beta)^{-1} = \mathrm{Gamma}(\alpha, 1 / \beta)$.
* $c \cdot \mathrm{InverseGamma}(\alpha, \beta) = \mathrm{InverseGamma}(\alpha, c\beta)$,
  and so $\mathrm{InverseGamma}(\alpha, \beta) / c = \mathrm{InverseGamma}(\alpha, \beta / c)$.

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, inf, log
from typing import Any, Self, cast

import numpy as np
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


@frozen(kw_only=True)
class InverseGamma(UnivariateDistribution[np.float64]):
    r"""Inverse gamma distribution with shape $\alpha$ and scale $\beta$.

    Params:
       shape: the shape $\alpha > 0$. The smaller it is, the heavier the tail.
       scale: the scale $\beta > 0$. It is the reciprocal of the scale of the Gamma
          that the variable is one over, so that Gamma's rate.

    Example:
       ```python
       from distribution_algebra import Gamma, InverseGamma

       # The precision (1 / variance) of a sensor's noise, as learned from past runs.
       precision = Gamma(shape=5, scale=0.5)

       # The variance is exactly InverseGamma(5, 2), with mean 0.5.
       variance = 1 / precision

       # In squared millimeters rather than squared centimeters: InverseGamma(5, 200).
       variance_mm = 100 * variance
       ```
    """

    shape: float = field(validator=validators.gt(0.0))
    scale: float = field(validator=validators.gt(0.0))

    _scipy = scipy.stats.invgamma

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `invgamma` keyword arguments for these parameters."""
        return {"a": self.shape, "scale": self.scale}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this inverse gamma distribution."""
        gamma = resolve_rng(rng).gamma(shape=self.shape, size=size)
        # A tiny shape can draw a Gamma of 0, whose reciprocal is infinite.
        with np.errstate(divide="ignore", over="ignore"):
            return self.scale / gamma

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        with np.errstate(over="ignore"):
            return cast(
                NDArray[np.float64],
                scipy.stats.invgamma.pdf(linspace, a=self.shape, scale=self.scale),
            )

    @property
    def mean(self) -> float:
        r"""Mean $\beta / (\alpha - 1)$, infinite for $\alpha \le 1$."""
        if self.shape <= 1:
            return inf
        return self.scale / (self.shape - 1)

    @property
    def var(self) -> float:
        r"""Variance $\beta^2 / ((\alpha - 1)^2 (\alpha - 2))$, infinite for $\alpha \le 2$."""
        if self.shape <= 2:
            return inf
        return self.mean**2 / (self.shape - 2)

    @property
    def median(self) -> float:
        """Exact median, computed from the inverse CDF, as there is no closed form."""
        return float(self.quantile(0.5))

    @property
    def mode(self) -> float:
        r"""Mode $\beta / (\alpha + 1)$."""
        return self.scale / (self.shape + 1)

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        r"""The half-line $[0, \infty)$, with the largest float standing in for infinity."""
        return np.float64(0.0), np.float64(np.finfo(np.float64).max)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        For a number $c > 0$, $c \cdot \mathrm{InverseGamma}(\alpha, \beta) =
        \mathrm{InverseGamma}(\alpha, c\beta)$. Multiplying by $0$ gives the constant
        $0$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return InverseGamma(shape=self.shape, scale=self.scale * other)
            case int() | float() if other == 0:
                return point_mass(0)
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        For a number $c > 0$, $\mathrm{InverseGamma}(\alpha, \beta) / c =
        \mathrm{InverseGamma}(\alpha, \beta / c)$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other > 0:
                return InverseGamma(shape=self.shape, scale=self.scale / other)
            case _:
                return super().__truediv__(other)

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a number $c > 0$, $c / \mathrm{InverseGamma}(\alpha, \beta) =
        \mathrm{Gamma}(\alpha, c / \beta)$. Anything else falls back to sampling.
        """
        # Imported here because `gamma` imports this module.
        from distribution_algebra.gamma import Gamma

        match other:
            case int() | float() if other > 0:
                return Gamma(shape=self.shape, scale=other / self.scale)
            case _:
                return super().__rtruediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        The power $-1$ is the reciprocal, $\mathrm{Gamma}(\alpha, 1 / \beta)$. Other
        powers fall back to sampling.
        """
        match other:
            case int() | float() if other == -1:
                return 1 / self
            case _:
                return super().__pow__(other)

    @classmethod
    def fit(
        cls, data: ArrayLike, *, weights: ArrayLike | None = None, method: Method = "mle"
    ) -> Fit[InverseGamma]:
        r"""Fit an inverse gamma to positive `data`.

        Maximum likelihood is a Gamma fit to the reciprocals $1 / x$: its shape is
        $\alpha$ and its rate is $\beta$. The method of moments matches the mean and
        variance.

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
           from distribution_algebra import Fit, InverseGamma

           # Variances measured in repeated runs.
           variances: list[float] = [0.3, 0.4, 0.5, 0.5, 0.7, 1.2]
           fit: Fit[InverseGamma] = InverseGamma.fit(variances)
           fit.distribution.mode
           ```
        """
        # Imported here because `gamma` imports this module.
        from distribution_algebra.gamma import Gamma

        x, w = prepare(data, weights)
        require_range(x, low=0.0)
        if method == "moments":
            return summarize(cls.from_moments(*mean_var(x, w)), x, w)
        reciprocal = Gamma.fit(1 / x, weights=w).distribution
        return summarize(cls(shape=reciprocal.shape, scale=1 / reciprocal.scale), x, w)

    @classmethod
    def from_moments(cls, mean: float, var: float) -> Self:
        """Return the inverse gamma with the given mean and variance.

        Its shape is always above 2, since a smaller shape has no finite variance.

        Raises:
           ValueError: if the mean is not positive or the variance is not positive.
        """
        check_moments(mean, var)
        shape = mean**2 / var + 2
        return cls(shape=shape, scale=mean * (shape - 1))

    @classmethod
    def from_quantiles(cls, low: Quantile, high: Quantile) -> Self:
        """Return the inverse gamma with the given two quantiles.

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

        def ratio_gap(a: float) -> float:
            """Return how far the quantile ratio with shape `a` is from the target."""
            # The p-quantile is the scale over the Gamma's upper p-quantile.
            ratio = scipy.special.gammainccinv(a, p2) / scipy.special.gammainccinv(a, p1)
            return float(ratio) - x1 / x2

        shape = solve(ratio_gap, 1e-2, 1e5, "shape")
        return cls(shape=shape, scale=x2 * float(scipy.special.gammainccinv(shape, p2)))

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [log(self.shape), log(self.scale)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> InverseGamma:
        """Return the inverse gamma with the unbounded parameters `theta`."""
        return cls(shape=exp(float(theta[0])), scale=exp(float(theta[1])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[InverseGamma]:
        """Fit an inverse gamma to counts of observations in value ranges, by maximum likelihood.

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
