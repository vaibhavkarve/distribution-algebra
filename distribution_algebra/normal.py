#!/usr/bin/env python3
r"""The Normal (Gaussian) distribution.

A Normal variable with mean $\mu$ and variance $\sigma^2 > 0$ has density

$$
f(x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right).
$$

Exact rules, for independent operands and numbers $a \ne 0$, $b$:

* $\mathcal{N}(\mu_1, \sigma_1^2) \pm \mathcal{N}(\mu_2, \sigma_2^2)
  = \mathcal{N}(\mu_1 \pm \mu_2,\ \sigma_1^2 + \sigma_2^2)$.
* $a \cdot \mathcal{N}(\mu, \sigma^2) + b = \mathcal{N}(a\mu + b,\ a^2\sigma^2)$, and
  likewise for division by $a$ and subtraction of $b$.
* $\mathcal{N}(0, \sigma^2)^2 = \sigma^2 \chi^2(1)$.
* $|\mathcal{N}(0, \sigma^2)|$ is $\mathcal{N}(0, \sigma^2)$ truncated to $[0, \infty)$,
  exactly (see `distribution_algebra.truncate`).
* $\mathcal{N}(0, \sigma_1^2) / \mathcal{N}(0, \sigma_2^2) = \mathrm{Cauchy}(0, \sigma_1 / \sigma_2)$.
* $\mathcal{N}(0, s^2) / \sqrt{\mathrm{Gamma}(k/2, \theta)} = \mathrm{t}_k\bigl(0,\ s\sqrt{2 / (k\theta)}\bigr)$,
  Student's t; a $\chi^2(k)$ is the Gamma with scale $2$.
* $c^{\mathcal{N}(\mu, \sigma^2)}$ is Lognormal for a positive base $c \ne 1$, and
  so is $\exp\bigl(\mathcal{N}(\mu, \sigma^2)\bigr)$ (see `distribution_algebra.exp`).

Every other operation falls back to Monte Carlo sampling.
"""

from __future__ import annotations

from math import exp, log, sqrt
from typing import Any, Self, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import ArrayLike, NDArray

from distribution_algebra.cauchy import Cauchy
from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import (
    UnivariateDistribution,
    gamma_under_square_root,
    point_mass,
)
from distribution_algebra.fitting import (
    Fit,
    Quantile,
    bracket_quantiles,
    check_brackets,
    check_quantiles,
    fit_grouped,
    mean_var,
    prepare,
    summarize,
)
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal
from distribution_algebra.studentt import StudentT


@frozen(kw_only=True)
class Normal(UnivariateDistribution[np.float64]):
    r"""Normal distribution with mean $\mu$ and variance $\sigma^2$.

    Params:
       mean: the mean $\mu$, which is also the median and the mode.
       var: the variance $\sigma^2$, which must be positive. Note that this is
          the variance, not the standard deviation.

    Example:
       ```python
       from distribution_algebra import Normal

       # Two independent measurement errors add up exactly: Normal(0, 5).
       error = Normal(mean=0, var=1) + Normal(mean=0, var=4)

       # Converting centimeters to millimeters scales the variance by 10**2: Normal(0, 500).
       error_mm = 10 * error
       ```
    """

    mean: float
    var: float = field(validator=validators.gt(0.0))

    _scipy = scipy.stats.norm

    def _scipy_params(self) -> dict[str, float]:
        """Return scipy's `norm` keyword arguments for these parameters."""
        return {"loc": self.mean, "scale": sqrt(self.var)}

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values from this Normal distribution."""
        return resolve_rng(rng).normal(loc=self.mean, scale=sqrt(self.var), size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`."""
        return cast(
            NDArray[np.float64],
            scipy.stats.norm.pdf(
                linspace, loc=self.mean, scale=sqrt(self.var)
            ),
        )

    def __add__(self, other: Any) -> Any:
        """Return `self + other`.

        Two independent Normals add exactly, with means and variances adding up.
        Adding a number shifts the mean. Anything else falls back to sampling.
        """
        match other:
            case Normal():
                return Normal(
                    mean=self.mean + other.mean, var=self.var + other.var
                )
            case int() | float():
                return Normal(mean=self.mean + other, var=self.var)
            case _:
                return super().__add__(other)

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        Multiplying by a number $c \ne 0$ gives $\mathcal{N}(c\mu, c^2\sigma^2)$, and
        multiplying by $0$ gives the constant $0$. Anything else, including the
        product of two Normals, falls back to sampling.
        """
        match other:
            case int() | float() if other == 0:
                return point_mass(0)
            case int() | float():
                return Normal(
                    mean=self.mean * other, var=self.var * other**2
                )
            case _:
                return super().__mul__(other)

    def __sub__(self, other: Any) -> Any:
        """Return `self - other`.

        The difference of two independent Normals is Normal, with the means
        subtracted and the variances added. Subtracting a number shifts the mean.
        Anything else falls back to sampling.
        """
        match other:
            case Normal():
                return Normal(
                    mean=self.mean - other.mean, var=self.var + other.var
                )
            case int() | float():
                return Normal(mean=self.mean - other, var=self.var)
            case _:
                return super().__sub__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        Dividing by a number $c$ gives $\mathcal{N}(\mu / c, \sigma^2 / c^2)$. The ratio
        of two independent centered Normals is Cauchy,
        $\mathcal{N}(0, \sigma_1^2) / \mathcal{N}(0, \sigma_2^2) = \mathrm{Cauchy}(0, \sigma_1 / \sigma_2)$.
        A centered Normal over the square root of an independent Gamma is Student's t,
        $\mathcal{N}(0, s^2) / \sqrt{\mathrm{Gamma}(k/2, \theta)} =
        \mathrm{t}_k(0, s\sqrt{2 / (k\theta)})$, and likewise for a $\chi^2$ (a
        Gamma with scale $2$) or either one scaled by a positive number.
        Anything else, including the ratio of Normals with nonzero means, falls back
        to sampling.
        """
        match other:
            case Normal() if self.mean == 0 and other.mean == 0:
                return Cauchy(loc=0.0, scale=sqrt(self.var) / sqrt(other.var))
            case _ if self.mean == 0 and (gamma := gamma_under_square_root(other)) is not None:
                return StudentT(
                    df=2 * gamma.shape, loc=0.0, scale=sqrt(self.var / (gamma.shape * gamma.scale))
                )
            case int() | float():
                return Normal(
                    mean=self.mean / other, var=self.var / other**2
                )
            case _:
                return super().__truediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        The square of a standard Normal is Chi-squared with one degree of freedom,
        $\mathcal{N}(0, 1)^2 = \chi^2(1)$. More generally a centered Normal squares to
        $\mathcal{N}(0, \sigma^2)^2 = \sigma^2 \chi^2(1) = \mathrm{Gamma}(1/2, 2\sigma^2)$.
        Other powers, and squares of Normals with a nonzero mean, fall back to sampling.
        """
        match other:
            case int() | float() if other == 2 and self.mean == 0 and self.var == 1:
                return ChiSquared(df=1.0)
            case int() | float() if other == 2 and self.mean == 0:
                return Gamma(shape=0.5, scale=2 * self.var)
            case _:
                return super().__pow__(other)

    def __rpow__(self, other: Any) -> Any:
        r"""Return `other ** self`.

        For a positive base $c \ne 1$, $c^{\mathcal{N}(\mu, \sigma^2)}$ is
        $\exp\bigl(\mathcal{N}(\mu \log c,\ \sigma^2 \log^2 c)\bigr)$, which is a Lognormal
        distribution.
        Other bases fall back to the vectorized computation.
        """
        match other:
            case int() | float() if other > 0 and other != 1:
                log_c: float = log(other)
                normal_mean: float = self.mean * log_c
                normal_var: float = self.var * log_c**2
                try:
                    # Both moments come out finite, or this raises.
                    return Lognormal.from_normal_mean_var(normal_mean, normal_var)
                except (OverflowError, ValueError):
                    # Parameters not representable as floats; use sampling instead.
                    return super().__rpow__(other)
            case _:
                return super().__rpow__(other)

    def _exp(self) -> Any:
        r"""Return $\exp\bigl(\mathcal{N}(\mu, \sigma^2)\bigr)$, the Lognormal with these $\mu$ and $\sigma^2$.

        Falls back to sampling when the Lognormal's mean or variance is too large
        or too small for a float.
        """
        try:
            return Lognormal.from_normal_mean_var(self.mean, self.var)
        except (OverflowError, ValueError):
            return super()._exp()

    def __neg__(self) -> Normal:
        r"""Return $-\mathcal{N}(\mu, \sigma^2) = \mathcal{N}(-\mu, \sigma^2)$."""
        return Normal(mean=-self.mean, var=self.var)

    def __abs__(self) -> Any:
        r"""Return `abs(self)`.

        A centered Normal folds onto its upper half, so
        $|\mathcal{N}(0, \sigma^2)|$ is $\mathcal{N}(0, \sigma^2)$ truncated to
        $[0, \infty)$, an exact `Truncated`. A Normal with a nonzero mean falls back
        to sampling.
        """
        if self.mean == 0:
            from distribution_algebra.truncation import truncate

            return truncate(self, low=0.0)
        return super().__abs__()

    @property
    def median(self) -> float:
        r"""Median $\mu$."""
        return self.mean

    @property
    def mode(self) -> float:
        r"""Mode $\mu$."""
        return self.mean

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The whole real line, with the most negative and largest floats standing in for infinity."""
        return np.finfo(np.float64).min, np.finfo(np.float64).max  # (-inf, +inf)

    @classmethod
    def from_sample(cls, sample: NDArray[np.float64]) -> Self:
        """Fit a Normal to `sample` by its mean and unbiased (n - 1) variance.

        Params:
           sample: observed values. Needs at least two values that are not all equal,
              since the variance must be positive.
        """
        sample_mean: float = sample.mean()
        sample_variance: float = sample.var()
        sample_length: int = len(sample)
        unbiased_variance = sample_length * sample_variance / (sample_length - 1)
        return cls(mean=sample_mean, var=unbiased_variance)

    @classmethod
    def fit(cls, data: ArrayLike, *, weights: ArrayLike | None = None) -> Fit[Normal]:
        r"""Fit a Normal to `data` by maximum likelihood.

        The estimates are the sample mean and the sample variance with divisor $n$
        (not $n - 1$), which are also the method of moments estimates.

        Params:
           data: the observed values.
           weights: how much each value counts. Defaults to equal weights.

        Raises:
           ValueError: if there is no data, a value is not finite, the weights are
              invalid, or the values are all equal.

        Example:
           ```python
           from distribution_algebra import Fit, Normal

           readings: list[float] = [4.9, 5.1, 5.4, 4.7, 5.0]
           fit: Fit[Normal] = Normal.fit(readings)
           fit.distribution  # Normal(mean=5.02, var=0.0536)
           ```
        """
        x, w = prepare(data, weights)
        mean, var = mean_var(x, w)
        return summarize(cls(mean=mean, var=var), x, w)

    @classmethod
    def from_quantiles(cls, low: Quantile, high: Quantile) -> Self:
        """Return the Normal with the given two quantiles.

        Params:
           low: a probability and the value below which that share lies, such as
              `(0.1, 40.0)` for a 10th percentile of 40.
           high: the same for a larger probability and value.

        Raises:
           ValueError: if the probabilities are not increasing inside (0, 1) or the
              values are not increasing.
        """
        check_quantiles(low, high)
        (p1, x1), (p2, x2) = low, high
        z1, z2 = scipy.stats.norm.ppf([p1, p2])
        sd = (x2 - x1) / (z2 - z1)
        return cls(mean=x1 - sd * z1, var=sd**2)

    def _unconstrained(self) -> list[float]:
        """Return the parameters as unbounded numbers, for a likelihood search to move."""
        return [self.mean, log(self.var)]

    @classmethod
    def _from_unconstrained(cls, theta: NDArray[np.float64]) -> Normal:
        """Return the Normal with the unbounded parameters `theta`."""
        return cls(mean=float(theta[0]), var=exp(float(theta[1])))

    @classmethod
    def fit_brackets(cls, edges: ArrayLike, counts: ArrayLike) -> Fit[Normal]:
        """Fit a Normal to counts of observations in value ranges, by maximum likelihood.

        Params:
           edges: the range boundaries in increasing order, one more than `counts`.
              The first may be `-inf` and the last `inf`.
           counts: the number of observations between each pair of edges.

        Raises:
           ValueError: if the edges and counts are invalid.
        """
        e, c = check_brackets(edges, counts)
        start = cls.from_quantiles(*bracket_quantiles(e, c))

        return fit_grouped(cls._from_unconstrained, start._unconstrained(), e, c)
