#!/usr/bin/env python3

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
        # log(μ² / sqrt(μ² + σ²))
        return 2 * log(self.mean) - log(self.mean**2 + self.var) / 2

    @property
    def normal_var(self) -> float:
        return log1p(self.var / self.mean**2)

    @property
    def median(self) -> float:
        return exp(self.normal_mean)

    @property
    def mode(self) -> float:
        return exp(self.normal_mean - self.normal_var)

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        return np.float64(nextafter(0.0, inf)), np.float64(np.finfo(np.float64).max)

    @classmethod
    def from_normal_mean_var(cls, μ: float, σ̂2: float) -> Self:
        var = expm1(σ̂2) * exp(2 * μ + σ̂2)
        if not isfinite(var):
            raise OverflowError(
                f"Lognormal variance overflows for normal mean {μ} and variance {σ̂2}."
            )
        return cls(mean=exp(μ + σ̂2 / 2), var=var)

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        return resolve_rng(rng).lognormal(
            mean=self.normal_mean, sigma=sqrt(self.normal_var), size=size
        )

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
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
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            scipy.stats.lognorm.cdf(
                x, s=sqrt(self.normal_var), scale=exp(self.normal_mean)
            ),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        return np.asarray(
            scipy.stats.lognorm.sf(x, s=sqrt(self.normal_var), scale=exp(self.normal_mean)),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        return float(
            scipy.stats.lognorm.isf(q, s=sqrt(self.normal_var), scale=exp(self.normal_mean))
        )

    def _ppf(self, q: float) -> float:
        # exp of the underlying normal's quantile. At q = 0 this is exp(-inf) = 0,
        # which `quantile` clips to the support minimum.
        z = float(scipy.stats.norm.ppf(q))
        return float(np.exp(self.normal_mean + sqrt(self.normal_var) * z))

    def __mul__(self, other: Any) -> Any:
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
        match other:
            case int() | float() if other == 0:
                return point_mass(1)
            case int() | float():
                return Lognormal.from_normal_mean_var(
                    other * self.normal_mean, other**2 * self.normal_var
                )
            case _:
                return super().__pow__(other)
