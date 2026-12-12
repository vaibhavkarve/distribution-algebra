#!/usr/bin/env python3
from __future__ import annotations

from math import isfinite, log, sqrt
from typing import Any, Self, cast

import numpy as np
import scipy
from attr import field, frozen, validators
from numpy.typing import NDArray

from distribution_algebra.chisquared import ChiSquared
from distribution_algebra.config import RngLike, resolve_rng
from distribution_algebra.distribution import UnivariateDistribution, point_mass
from distribution_algebra.gamma import Gamma
from distribution_algebra.lognormal import Lognormal


@frozen(kw_only=True)
class Normal(UnivariateDistribution[np.float64]):
    mean: float
    var: float = field(validator=validators.gt(0.0))

    def draw(self, size: int, rng: RngLike = None) -> NDArray[np.float64]:
        return resolve_rng(rng).normal(loc=self.mean, scale=sqrt(self.var), size=size)

    def pdf(self, linspace: NDArray[np.float64]) -> NDArray[np.float64]:
        return cast(
            NDArray[np.float64],
            scipy.stats.norm.pdf(
                linspace, loc=self.mean, scale=sqrt(self.var)
            ),
        )

    def cdf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact cdf, P(X <= x), at each point of `x`."""
        return np.asarray(
            scipy.stats.norm.cdf(x, loc=self.mean, scale=sqrt(self.var)),
            dtype=np.float64,
        )

    def _sf(self, x: Any) -> NDArray[np.float64]:
        """Return the exact survival function, P(X > x), at each point of `x`."""
        return np.asarray(
            scipy.stats.norm.sf(x, loc=self.mean, scale=sqrt(self.var)),
            dtype=np.float64,
        )

    def _isf(self, q: float) -> float:
        """Return the exact inverse of the survival function at `q`."""
        return float(
            scipy.stats.norm.isf(q, loc=self.mean, scale=sqrt(self.var))
        )

    def _ppf(self, q: float) -> float:
        return float(scipy.stats.norm.ppf(q, loc=self.mean, scale=sqrt(self.var)))

    def __add__(self, other: Any) -> Any:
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
        match other:
            case int() | float():
                return Normal(
                    mean=self.mean / other, var=self.var / other**2
                )
            case _:
                return super().__truediv__(other)

    def __pow__(self, other: Any) -> Any:
        r"""Return `self ** other`.

        The square of a standard Normal is Chi-squared with one degree of freedom,
        $\mathcal{N}(0, 1)^2 = \chi^2(1)$. More generally a centred Normal squares to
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
                    result = Lognormal.from_normal_mean_var(normal_mean, normal_var)
                except (AssertionError, OverflowError, ValueError):
                    # Parameters not representable as floats; use sampling instead.
                    return super().__rpow__(other)
                if isfinite(result.mean) and isfinite(result.var):
                    return result
                return super().__rpow__(other)
            case _:
                return super().__rpow__(other)

    def __neg__(self) -> Normal:
        return Normal(mean=-self.mean, var=self.var)

    @property
    def median(self) -> float:
        return self.mean

    @property
    def mode(self) -> float:
        return self.mean

    @property
    def support(self) -> tuple[np.float64, np.float64]:
        return np.finfo(np.float64).min, np.finfo(np.float64).max  # (-inf, +inf)

    @classmethod
    def from_sample(cls, sample: NDArray[np.float64]) -> Self:
        sample_mean: float = sample.mean()
        sample_variance: float = sample.var()
        sample_length: int = len(sample)
        unbiased_variance = sample_length * sample_variance / (sample_length - 1)
        return cls(mean=sample_mean, var=unbiased_variance)
