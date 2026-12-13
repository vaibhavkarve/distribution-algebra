#!/usr/bin/env python3
r"""The Lognormal distribution, a positive variable whose logarithm is Normal.

If $\log X \sim \mathcal{N}(\mu, \sigma^2)$ then $X$ is Lognormal. It models
positive quantities that grow by multiplication, such as prices, incomes or
task durations. Here a Lognormal is described by its own mean and variance,
not by $\mu$ and $\sigma^2$; `from_normal_mean_var` builds one from the latter.

Exact rules, for independent operands and numbers $c$:

* $c \cdot X$ and $X / c$ are Lognormal for $c > 0$, and $0 \cdot X = 0$.
* $c / X$ is Lognormal for $c > 0$.
* $X^c$ is Lognormal for $c \ne 0$, and $X^0 = 1$.
* Products and quotients of independent Lognormals are Lognormal.
* $\log X$ is $\mathcal{N}(\mu, \sigma^2)$ (see `distribution_algebra.log`).

Sums of Lognormals are not Lognormal, so they fall back to Monte Carlo sampling.
"""

from math import exp, expm1, inf, isclose, isfinite, log, log1p, nextafter, sqrt
from typing import Any, Self

import numpy as np
import scipy
from attr import cmp_using, field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.config import Config, RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass


@frozen(kw_only=True)
class Lognormal(UnivariateDistribution[np.float64]):
    """Lognormal distribution with the given mean and variance.

    Params:
       mean: the mean of the Lognormal variable itself, which must be positive.
       var: the variance of the Lognormal variable itself, which must be positive.

    Example:
       ```python
       from distribution_algebra import Lognormal

       # A house price averages 400k with a standard deviation of 100k.
       price = Lognormal(mean=400.0, var=100.0**2)

       # A 5% fee scales it and stays Lognormal.
       fee = 0.05 * price
       ```
    """

    mean: float = field(
        validator=validators.gt(0.0),
        eq=cmp_using(eq=lambda a, b: isclose(a, b, abs_tol=Config.abs_tol)),
    )
    var: float = field(
        validator=validators.gt(0.0),
        eq=cmp_using(eq=lambda a, b: isclose(a, b, abs_tol=Config.abs_tol)),
    )

    @property
    def normal_mean(self) -> float:
        r"""Mean $\mu$ of the Normal distribution of $\log X$.

        Equal to $\log\bigl(m^2 / \sqrt{m^2 + v}\bigr)$, where $m$ and $v$ are the
        Lognormal's mean and variance.
        """
        # log(μ² / sqrt(μ² + σ²))
        return 2 * log(self.mean) - log(self.mean**2 + self.var) / 2

    @property
    def normal_var(self) -> float:
        r"""Variance $\sigma^2$ of the Normal distribution of $\log X$.

        Equal to $\log(1 + v / m^2)$, where $m$ and $v$ are the Lognormal's mean and
        variance.
        """
        return log1p(self.var / self.mean**2)

    @property
    def median(self) -> float:
        r"""Median $e^{\mu}$."""
        return exp(self.normal_mean)

    @property
    def mode(self) -> float:
        r"""Mode $e^{\mu - \sigma^2}$."""
        return exp(self.normal_mean - self.normal_var)

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        """The positive half-line: the smallest positive float up to the largest float."""
        return np.float64(nextafter(0.0, inf)), np.float64(np.finfo(np.float64).max)

    @classmethod
    def from_normal_mean_var(cls, μ: float, σ̂2: float) -> Self:
        r"""Return the Lognormal $e^Y$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$.

        Params:
           μ: mean of the underlying Normal.
           σ̂2: variance of the underlying Normal.

        Raises:
           OverflowError: if the resulting Lognormal variance is too large for a float.
        """
        var = expm1(σ̂2) * exp(2 * μ + σ̂2)
        if not isfinite(var):
            raise OverflowError(
                f"Lognormal variance overflows for normal mean {μ} and variance {σ̂2}."
            )
        return cls(mean=exp(μ + σ̂2 / 2), var=var)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        """Draw `size` independent values, as exponentials of Normal draws."""
        return resolve_rng(rng).lognormal(
            mean=self.normal_mean, sigma=sqrt(self.normal_var), size=size
        )

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the density at each point of `linspace`, and 0 at points that are not positive.

        The density is evaluated in log space, so it stays accurate (and finite)
        right down to the smallest positive float.
        """
        # Evaluate the density in log space. scipy's lognorm.pdf computes
        # log(s * x), which underflows to log(0) = -inf for tiny x (such as the
        # support minimum) when s < 1, and so returns inf instead of ~0.
        x = np.asarray(linspace, dtype=np.float64)
        positive = x > 0
        log_x = np.log(np.where(positive, x, 1.0))
        log_pdf = (
            -log_x
            - 0.5 * log(2 * np.pi * self.normal_var)
            - (log_x - self.normal_mean) ** 2 / (2 * self.normal_var)
        )
        return np.where(positive, np.exp(log_pdf), 0.0)

    def cdf(self, x: Any) -> NDArray[np.float64]:
        r"""Return scipy's exact cumulative distribution function $P(X \le x)$ at each point of `x`."""
        return np.asarray(
            scipy.stats.lognorm.cdf(
                x, s=sqrt(self.normal_var), scale=exp(self.normal_mean)
            ),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return scipy's exact survival function $P(X > x)$, accurate far into the upper tail."""
        return np.asarray(
            scipy.stats.lognorm.sf(x, s=sqrt(self.normal_var), scale=exp(self.normal_mean)),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return scipy's exact inverse survival function at `q`."""
        return float(
            scipy.stats.lognorm.isf(q, s=sqrt(self.normal_var), scale=exp(self.normal_mean))
        )

    def _ppf(self, q: float) -> float:
        """Return the exact inverse CDF at `q`, the exponential of the Normal quantile."""
        # exp of the underlying normal's quantile. At q = 0 this is exp(-inf) = 0,
        # which `quantile` clips to the support minimum.
        z = float(scipy.stats.norm.ppf(q))
        return float(np.exp(self.normal_mean + sqrt(self.normal_var) * z))

    def __mul__(self, other: Any) -> Any:
        r"""Return `self * other`.

        Multiplying by a number $c > 0$ adds $\log c$ to $\mu$, so the result is
        Lognormal. Multiplying by $0$ gives the constant $0$. The product of two
        independent Lognormals is Lognormal, with $\mu$ and $\sigma^2$ adding up.
        Anything else falls back to sampling.

        Raises:
           ValueError: if `other` is a negative number.
        """
        match other:
            case int() | float() if other > 0:
                return Lognormal.from_normal_mean_var(
                    self.normal_mean + log(other), self.normal_var
                )
            case int() | float() if other == 0:
                return point_mass(0)
            case int() | float():
                raise ValueError(
                    f"Can only multiply Lognormal distribution {self}"
                    f" with a positive number, not {other}."
                )
            case Lognormal():
                return Lognormal.from_normal_mean_var(
                    self.normal_mean + other.normal_mean,
                    self.normal_var + other.normal_var,
                )
            case _:
                return super().__mul__(other)

    def __truediv__(self, other: Any) -> Any:
        r"""Return `self / other`.

        Dividing by a nonzero number $c$ is multiplying by $1 / c$. The quotient of
        two independent Lognormals is Lognormal, with $\mu_1 - \mu_2$ and
        $\sigma_1^2 + \sigma_2^2$. Anything else falls back to sampling.
        """
        match other:
            case int() | float():
                return self * (1 / other)
            case Lognormal():
                return Lognormal.from_normal_mean_var(
                    self.normal_mean - other.normal_mean,
                    self.normal_var + other.normal_var,
                )
            case _:
                return super().__truediv__(other)

    def __rtruediv__(self, other: Any) -> Any:
        r"""Return `other / self`.

        For a positive number $c$, `c / Lognormal` is $\exp\bigl(\log c - \mathcal{N}(\mu, \sigma^2)\bigr)$,
        which is again Lognormal. Other values fall back to the vectorized computation.
        """
        match other:
            case int() | float() if other > 0:
                return Lognormal.from_normal_mean_var(
                    log(other) - self.normal_mean, self.normal_var
                )
            case _:
                return super().__rtruediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        For a number $c \ne 0$, $X^c$ is Lognormal with $c\mu$ and $c^2\sigma^2$.
        $X^0$ is the constant $1$. Anything else falls back to sampling.
        """
        match other:
            case int() | float() if other == 0:
                return point_mass(1)
            case int() | float():
                return Lognormal.from_normal_mean_var(
                    other * self.normal_mean, other**2 * self.normal_var
                )
            case _:
                return super().__pow__(other)

    def _log(self) -> Any:
        r"""Return $\log X$, which is $\mathcal{N}(\mu, \sigma^2)$ by definition."""
        # Imported here: the normal module imports this one.
        from distribution_algebra.normal import Normal

        return Normal(mean=self.normal_mean, var=self.normal_var)
